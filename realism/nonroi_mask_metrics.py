#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""ROI-split MMD add-on for the realism wide table (nr_* / roi_* columns).

Every iv_* column in backfill_thismachine.csv is computed on the full 4096-dim vector, and the
best predictor (iv_mmd2_s0.25_bGABA, 2.80-3.10 ppm) lies almost entirely INSIDE the CycleGAN
ROI (3.95:3.65, 3.35:2.85, 2.55:1.80 ppm), where every ROI-inject arm satisfies
fake - sim == 0.5 * highpass(real) by construction. That column therefore reads the injected
texture dose, not the generator's transfer. This script splits the feature space with the
same ROI windows c2st_logit_probe.py uses and recomputes multiscale MMD^2 (+ spread guard,
1-NN) on

  nr_*  : the non-ROI complement (both channels), whole + per band with ROI bins removed
  roi_* : the ROI interior only (contrast column)

into the per-directory caches, then rewrites the wide CSV via backfill_metrics.main() and
prints arm-level Spearman vs ds_4met / ds_GABA next to the standing iv_ baselines.
Reference and subsampling are identical to stage 1 (BigGABA edit_off, 400, SEED).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "realism"))

from two_sample_panel import (  # noqa: E402
    load_matrix, reference_bandwidths, mmd2_multiscale, spread_ratio,
)
from realism_gap_decomposition import BANDS, band_mask  # noqa: E402
from c2st_logit_probe import ROI_WINDOWS  # noqa: E402 — same windows as the C2ST probe
import backfill_metrics as B  # noqa: E402

MIN_BINS = 50          # per channel; bands with fewer non-ROI bins are skipped
TAG_DONE = "nr_mmd2_s0.25"


def roi_keep(length: int) -> np.ndarray:
  keep = np.zeros(length, bool)
  for lo, hi in ROI_WINDOWS:
    keep |= band_mask(lo, hi, length)
  return keep


def split_block(real: np.ndarray, fake: np.ndarray) -> dict:
  L = B.SPEC_LEN
  roi = roi_keep(L)
  out: dict[str, float] = {}

  def block(prefix: str, m1: np.ndarray) -> None:
    sel = np.concatenate([m1, m1])
    r, f = real[:, sel], fake[:, sel]
    bw = reference_bandwidths(r, B.SCALES)
    for s, v in zip(B.SCALES, mmd2_multiscale(r, f, bw)):
      out[f"{prefix}mmd2_s{s}"] = float(v)
    for s, v in zip(B.SCALES, spread_ratio(r, f, bw)):
      out[f"{prefix}spread_s{s}"] = float(v)
    out[f"{prefix}nn1"] = B.nn1_acc(r, f)
    out[f"{prefix}nbins"] = int(m1.sum())

  block("nr_", ~roi)
  block("roi_", roi)
  for (name, lo, hi), short in zip(BANDS, B.BAND_SHORT):
    m = band_mask(lo, hi, L) & ~roi
    if m.sum() < MIN_BINS:
      continue
    sel = np.concatenate([m, m])
    r, f = real[:, sel], fake[:, sel]
    bw = reference_bandwidths(r, B.SCALES)
    for s, v in zip(B.SCALES, mmd2_multiscale(r, f, bw)):
      out[f"nr_mmd2_s{s}_b{short}"] = float(v)
    out[f"nr_nbins_b{short}"] = int(m.sum())
  return out


def main() -> None:
  real = load_matrix(B.BIGGABA, max_n=B.MAX_N, seed=B.SEED)
  roi = roi_keep(B.SPEC_LEN)
  print(f"ROI bins {int(roi.sum())} / non-ROI bins {int((~roi).sum())} of {B.SPEC_LEN}", flush=True)

  self_cache = B.CACHE / "REF_SELF.json"
  met = json.loads(self_cache.read_text())
  if TAG_DONE not in met:
    idx = np.random.default_rng(B.SEED).permutation(len(real))
    h = len(real) // 2
    met.update(split_block(real[idx[:h]], real[idx[h:2 * h]]))
    self_cache.write_text(json.dumps(met))
    print("[self-reference nr/roi done]", flush=True)

  dirs = sorted(d for d in B.RUNS.iterdir() if d.is_dir() and list(d.glob("*.joblib")))
  for d in dirs:
    cache = B.CACHE / f"{d.name}.json"
    if not cache.exists():
      continue
    met = json.loads(cache.read_text())
    if TAG_DONE in met:
      continue
    try:
      fake = load_matrix(str(sorted(d.glob("*.joblib"))[0]), key="edit_off",
                         max_n=B.MAX_N, seed=B.SEED)
      if fake.shape[1] != real.shape[1]:
        print(f"[skip {d.name}] shape {fake.shape}", flush=True)
        continue
      met.update(split_block(real, fake))
      cache.write_text(json.dumps(met))
      print(f"[nr {d.name}] nr_s0.25 {met['nr_mmd2_s0.25']:.4f} roi_s0.25 {met['roi_mmd2_s0.25']:.4f}",
            flush=True)
    except Exception as e:  # noqa: BLE001
      print(f"[fail {d.name}] {e}", flush=True)

  B.main()  # rewrite the wide CSV from the updated caches

  from scipy.stats import spearmanr
  rows = [r for r in csv.DictReader(open(B.OUT / "backfill_thismachine.csv")) if r.get(TAG_DONE)]
  ref = json.loads(self_cache.read_text())
  cols = ["iv_mmd2_s0.25_bGABA", "iv_mmd2_s0.25", "iv_mmd2_s0.25_bMM", "iv_mmd2_s0.25_bwater",
          "roi_mmd2_s0.25", "nr_mmd2_s0.25", "nr_mmd2_s1.0", "nr_mmd2_s4.0", "nr_mmd2_s64.0",
          "nr_nn1", "roi_nn1"] + sorted(c for c in rows[0] if c.startswith("nr_mmd2_s0.25_b"))
  print("\nREF_SELF floor:", {c: round(ref[c], 4) for c in cols if c in ref})
  for label, sub in (("all", rows),
                     ("comp<=0.16", [r for r in rows if float(r["ds_4met"]) <= 0.16]),
                     ("comp<=0.17", [r for r in rows if float(r["ds_4met"]) <= 0.17])):
    print(f"\n[{label}] n={len(sub)}   Spearman vs ds_4met / ds_GABA")
    for c in cols:
      xs = [float(r[c]) for r in sub if r.get(c)]
      if len(xs) < len(sub):
        continue
      r4 = spearmanr(xs, [float(r["ds_4met"]) for r in sub]).statistic
      rg = spearmanr(xs, [float(r["ds_GABA"]) for r in sub]).statistic
      print(f"  {c:28s} {r4:+.2f} / {rg:+.2f}")


if __name__ == "__main__" and "--stage" not in sys.argv:
  main()


# ----------------------------------------------------------------------------- stage nrx
# Non-ROI minus the non-basis components (MM 0.9-1.8, mI 3.48-3.65), i.e. the instrument-
# nuisance region only (baseline / dispersion / water tail / fine texture). Two references
# (BigGABA in-vivo, 37-spectrum leak-free phantom selection set), N_RESAMPLE candidate/reference
# subsamples for a sampling SD. Columns: nrx_mmd2_s{s}, nrx_mmd2_s{s}_sd, nrx_spread_s{s},
# phnrx_mmd2_s{s}, phnrx_mmd2_s{s}_sd, phnrx_spread_s{s}.
NONBASIS_WINDOWS = [(0.90, 1.80), (3.48, 3.65)]
PH = ROOT / "outputs/realism/feat_cache/phantom_sel_off.npy"
N_RESAMPLE = 5
TAG_NRX = "nrx_mmd2_s0.25"


def nrx_keep(length: int) -> np.ndarray:
  keep = ~roi_keep(length)
  for lo, hi in NONBASIS_WINDOWS:
    keep &= ~band_mask(lo, hi, length)
  return keep


def _mmd_stats(real: np.ndarray, fake: np.ndarray, sel: np.ndarray, prefix: str,
               n_ref: int, rng: np.random.Generator) -> dict:
  """N_RESAMPLE draws of (reference n_ref, candidate n_ref) -> mean/SD per scale + spread."""
  acc = {s: [] for s in B.SCALES}
  spr = {s: [] for s in B.SCALES}
  for _ in range(N_RESAMPLE):
    ri = rng.choice(len(real), min(n_ref, len(real)), replace=False)
    fi = rng.choice(len(fake), min(n_ref, len(fake)), replace=False)
    r, f = real[ri][:, sel], fake[fi][:, sel]
    bw = reference_bandwidths(r, B.SCALES)
    for s, v, w in zip(B.SCALES, mmd2_multiscale(r, f, bw), spread_ratio(r, f, bw)):
      acc[s].append(float(v))
      spr[s].append(float(w))
  out = {}
  for s in B.SCALES:
    out[f"{prefix}mmd2_s{s}"] = float(np.mean(acc[s]))
    out[f"{prefix}mmd2_s{s}_sd"] = float(np.std(acc[s], ddof=1))
    out[f"{prefix}spread_s{s}"] = float(np.mean(spr[s]))
  return out


def main_nrx() -> None:
  sel = np.concatenate([nrx_keep(B.SPEC_LEN)] * 2)
  print(f"nrx bins {int(sel.sum() // 2)} per channel", flush=True)
  real_all = load_matrix(B.BIGGABA, max_n=0, seed=B.SEED)          # all 636, resampled below
  ph = np.load(PH).reshape(37, -1).astype(np.float32)

  self_cache = B.CACHE / "REF_SELF.json"
  met = json.loads(self_cache.read_text())
  if TAG_NRX not in met:
    rng = np.random.default_rng(B.SEED)
    idx = rng.permutation(len(real_all)); h = len(real_all) // 2
    met.update(_mmd_stats(real_all[idx[:h]], real_all[idx[h:2 * h]], sel, "nrx_", B.MAX_N // 2, rng))
    idx = rng.permutation(len(ph)); h = len(ph) // 2
    met.update(_mmd_stats(ph[idx[:h]], ph[idx[h:]], sel, "phnrx_", h, rng))
    self_cache.write_text(json.dumps(met))
    print("[self-reference nrx done]", flush=True)

  dirs = sorted(d for d in B.RUNS.iterdir() if d.is_dir() and list(d.glob("*.joblib")))
  for d in dirs:
    cache = B.CACHE / f"{d.name}.json"
    if not cache.exists():
      continue
    met = json.loads(cache.read_text())
    if TAG_NRX in met:
      continue
    try:
      fake = load_matrix(str(sorted(d.glob("*.joblib"))[0]), key="edit_off", max_n=2000, seed=B.SEED)
      if fake.shape[1] != real_all.shape[1]:
        print(f"[skip {d.name}] shape {fake.shape}", flush=True)
        continue
      rng = np.random.default_rng(B.SEED)
      met.update(_mmd_stats(real_all, fake, sel, "nrx_", B.MAX_N, rng))
      met.update(_mmd_stats(ph, fake, sel, "phnrx_", len(ph), rng))
      cache.write_text(json.dumps(met))
      print(f"[nrx {d.name}] iv {met['nrx_mmd2_s0.25']:.4f}±{met['nrx_mmd2_s0.25_sd']:.4f} "
            f"ph {met['phnrx_mmd2_s0.25']:.4f}±{met['phnrx_mmd2_s0.25_sd']:.4f}", flush=True)
    except Exception as e:  # noqa: BLE001
      print(f"[fail {d.name}] {e}", flush=True)

  B.main()

  # closure table: (clean - cand) / (clean - self), per reference and scale
  rows = {r["arm_dir"]: r for r in csv.DictReader(open(B.OUT / "backfill_thismachine.csv"))}
  ref = json.loads(self_cache.read_text())
  clean = rows["clean_sim_off_replacement"]
  picks = [("paste", "cyc_5met_4096sobol_persample_aug1p0_off"), ("bandswap_lowfield", "bandswap_lowfield"),
           ("S2-b s123", "cyc_5met_4096sobol_s2b_revoff_off_seed123"),
           ("Arm A s123", "cyc_5met_4096sobol_snStrongD_off_seed123"), ("symmetric_d", "symmetric_d_ep020"),
           ("adv-OFF", "cyc_5met_4096sobol_advOFF_off_seed123"), ("NOroi", "NOroi_ep030")]
  for pre, lab in (("nrx_", "ref = BigGABA in-vivo (400 vs 400, 5 resamples)"),
                   ("phnrx_", "ref = phantom selection set (37 vs 37, 5 resamples)")):
    print(f"\n[{lab}]  closure % per scale  (± = resample SD in closure units at s0.25)")
    print(f"{'arm':20s}" + "".join(f"  s{str(s):>5s}" for s in B.SCALES) + "   spread0.25")
    for name, k in picks:
      r = rows.get(k)
      if r is None or not r.get(f"{pre}mmd2_s0.25"):
        continue
      cl = []
      for s in B.SCALES:
        t, b, c = float(clean[f"{pre}mmd2_s{s}"]), ref[f"{pre}mmd2_s{s}"], float(r[f"{pre}mmd2_s{s}"])
        cl.append(100 * (t - c) / (t - b))
      sd = 100 * float(r[f"{pre}mmd2_s0.25_sd"]) / (float(clean[f"{pre}mmd2_s0.25"]) - ref[f"{pre}mmd2_s0.25"])
      print(f"{name:20s}" + "".join(f"{v:7.0f}%" for v in cl) + f"   {float(r[pre + 'spread_s0.25']):6.2f}   (±{sd:.1f})")


if __name__ == "__main__" and "--stage" in sys.argv and sys.argv[sys.argv.index("--stage") + 1] == "nrx":
  main_nrx()
  sys.exit(0)


# ----------------------------------------------------------------------------- stage diff
# DIFF-spectrum realism. Every corpus export is OFF-only; MRSNet's ON is the noisy dataset ON
# (spectra_noisy.joblib) paired by dataset index, and dataset.py:1198-1206 normalises the pair
# by denom = max|edit_off| where edit_off is the (already max-normalised) gan tensor -- so the
# training ON keeps its RAW scale while OFF sits at max 1. Two candidate DIFFs are measured:
#   dtr_  as trained:        ON_raw / max|OFF_export|  -  OFF_export
#   dph_  physical scale:    ON_raw / max|OFF_raw|     -  OFF_export     (what a consistent
#                                                         pair normalisation would give)
# Reference = raw paired BigGABA (420), joint norm denom = max|OFF_raw|, DIFF = ON - OFF.
# Features: DIFF [real, imag] on the nrx mask (primary) and the whole axis (secondary).
CACHE2 = ROOT / "outputs/cache/two_sample_panel"
TAG_DIFF = "dtr_nrx_mmd2_s0.25"


def _cplx(a2: np.ndarray) -> np.ndarray:            # (n, 2, L) -> (n, L) complex
  return a2[:, 0] + 1j * a2[:, 1]


def _feat(c: np.ndarray) -> np.ndarray:             # (n, L) complex -> (n, 2L) [real, imag]
  return np.concatenate([np.real(c), np.imag(c)], axis=1).astype(np.float32)


def _ref_diff() -> np.ndarray:
  on = _cplx(np.load(CACHE2 / "biggaba_pair_on_raw_2048.npy"))
  off = _cplx(np.load(CACHE2 / "biggaba_pair_off_raw_2048.npy"))
  denom = np.abs(off).max(1, keepdims=True)
  return _feat(on / denom - off / denom)


def _cand_diffs(off_exp: np.ndarray, on_raw: np.ndarray, off_raw: np.ndarray) -> dict:
  d_tr = np.abs(off_exp).max(1, keepdims=True)
  d_ph = np.abs(off_raw).max(1, keepdims=True)
  return {"dtr_": _feat(on_raw / d_tr - off_exp), "dph_": _feat(on_raw / d_ph - off_exp)}


def _diff_block(ref: np.ndarray, cands: dict, sel_nrx: np.ndarray, rng: np.random.Generator) -> dict:
  out = {}
  sel_all = np.ones(ref.shape[1], bool)
  for pre, fake in cands.items():
    for reg, sel in (("nrx_", sel_nrx), ("all_", sel_all)):
      out.update(_mmd_stats(ref, fake, sel, pre + reg, B.MAX_N, rng))
  return out


def main_diff() -> None:
  sel_nrx = np.concatenate([nrx_keep(B.SPEC_LEN)] * 2)
  idx = np.load(CACHE2 / "sim_10000-1_sub2000_idx.npy")
  on_raw = np.load(CACHE2 / "sim_10000-1_noisy_on_raw_2048_sub2000.npy")
  off_raw = np.load(CACHE2 / "sim_10000-1_noisy_off_raw_2048_sub2000.npy")
  ref = _ref_diff()
  print(f"ref DIFF {ref.shape}, candidate subset {len(idx)}", flush=True)

  extra = B.OUT / "diff_extra_rows.json"
  ex = json.loads(extra.read_text()) if extra.exists() else {}
  if "REF_SELF" not in ex:
    rng = np.random.default_rng(B.SEED)
    p = rng.permutation(len(ref)); h = len(ref) // 2
    ex["REF_SELF"] = {}
    for reg, sel in (("nrx_", sel_nrx), ("all_", np.ones(ref.shape[1], bool))):
      st = _mmd_stats(ref[p[:h]], ref[p[h:2 * h]], sel, "d_" + reg, h, rng)
      ex["REF_SELF"].update({k.replace("d_", "dtr_", 1): v for k, v in st.items()})
      ex["REF_SELF"].update({k.replace("d_", "dph_", 1): v for k, v in st.items()})
  if "NOFLOW_noisy" not in ex:                      # what the no-flow baseline MRSNet sees
    rng = np.random.default_rng(B.SEED)
    d = np.abs(off_raw).max(1, keepdims=True)
    nf = _feat(on_raw / d - off_raw / d)
    st = {}
    for reg, sel in (("nrx_", sel_nrx), ("all_", np.ones(ref.shape[1], bool))):
      st.update(_mmd_stats(ref, nf, sel, "d_" + reg, B.MAX_N, rng))
    ex["NOFLOW_noisy"] = {}
    ex["NOFLOW_noisy"].update({k.replace("d_", "dtr_", 1): v for k, v in st.items()})
    ex["NOFLOW_noisy"].update({k.replace("d_", "dph_", 1): v for k, v in st.items()})
  extra.write_text(json.dumps(ex))

  import joblib
  dirs = sorted(d for d in B.RUNS.iterdir() if d.is_dir() and list(d.glob("*.joblib")))
  for d in dirs:
    cache = B.CACHE / f"{d.name}.json"
    if not cache.exists():
      continue
    met = json.loads(cache.read_text())
    if TAG_DIFF in met:
      continue
    try:
      obj = joblib.load(sorted(d.glob("*.joblib"))[0])
      arr = np.asarray(obj["edit_off"], np.float32)
      arr = arr[:, 0] if arr.ndim == 4 else arr
      if arr.shape[0] != 10000 or arr.shape[-1] != B.SPEC_LEN:
        print(f"[skip {d.name}] shape {arr.shape} not index-aligned", flush=True)
        continue
      off_exp = _cplx(arr[idx])
      rng = np.random.default_rng(B.SEED)
      met.update(_diff_block(ref, _cand_diffs(off_exp, on_raw, off_raw), sel_nrx, rng))
      cache.write_text(json.dumps(met))
      print(f"[diff {d.name}] dtr_nrx {met['dtr_nrx_mmd2_s0.25']:.4f} dph_nrx {met['dph_nrx_mmd2_s0.25']:.4f} "
            f"dtr_all {met['dtr_all_mmd2_s0.25']:.4f}", flush=True)
    except Exception as e:  # noqa: BLE001
      print(f"[fail {d.name}] {e}", flush=True)

  B.main()

  rows = {r["arm_dir"]: r for r in csv.DictReader(open(B.OUT / "backfill_thismachine.csv"))}
  ex = json.loads(extra.read_text())
  clean = rows["clean_sim_off_replacement"]
  picks = [("paste", "cyc_5met_4096sobol_persample_aug1p0_off"), ("bandswap_lowfield", "bandswap_lowfield"),
           ("S2-b s123", "cyc_5met_4096sobol_s2b_revoff_off_seed123"),
           ("Arm A s123", "cyc_5met_4096sobol_snStrongD_off_seed123"), ("symmetric_d", "symmetric_d_ep020"),
           ("adv-OFF", "cyc_5met_4096sobol_advOFF_off_seed123"), ("NOroi", "NOroi_ep030")]
  for pre in ("dtr_nrx_", "dph_nrx_", "dtr_all_"):
    print(f"\n[{pre}] raw MMD² (s0.25 / s1 / s4 / s16 / s64) ± resample SD at s0.25; closure% at s0.25/s4/s64 vs clean-SIM-as-trained")
    def line(name, get):
      v = [get(f"{pre}mmd2_s{s}") for s in B.SCALES]
      cl = [100 * (float(clean[f"{pre}mmd2_s{s}"]) - get(f"{pre}mmd2_s{s}")) /
            (float(clean[f"{pre}mmd2_s{s}"]) - ex["REF_SELF"][f"{pre}mmd2_s{s}"]) for s in ("0.25", "4.0", "64.0")]
      print(f"  {name:18s}" + "".join(f"{x:8.4f}" for x in v) + f"  ±{get(pre + 'mmd2_s0.25_sd'):.4f}"
            + "   closure " + " ".join(f"{c:6.0f}%" for c in cl) + f"   spread {get(pre + 'spread_s0.25'):.2f}")
    line("REF_SELF", lambda k: ex["REF_SELF"][k])
    line("NOFLOW_noisy", lambda k: ex["NOFLOW_noisy"][k])
    line("clean SIM (gan)", lambda k: float(clean[k]))
    for name, k in picks:
      if k in rows and rows[k].get(pre + "mmd2_s0.25"):
        line(name, lambda kk, r=rows[k]: float(r[kk]))


if __name__ == "__main__" and "--stage" in sys.argv and sys.argv[sys.argv.index("--stage") + 1] == "diff":
  main_diff()
  sys.exit(0)


# ----------------------------------------------------------------------------- stage nrxref
# Same nrx metric against two alternative references, to isolate the PRESS admixture in the
# default `biggaba:` OFF set (420 MP_EDIT_OFF + 216 press_csv EDIT_OFF, stage 2f):
#   nrxmp_  reference = MEGA-PRESS OFF only, exact-deduplicated (410)
#   nrxpr_  reference = PRESS OFF only (216)
TAG_MP = "nrxmp_mmd2_s0.25"


def _load_csv_set(pattern: str) -> np.ndarray:
  import glob
  from mrsnet.generative_data import _fid_csv_to_2ch, apply_2ch_normalization
  root = Path(__file__).resolve().parents[1] / "data/data-biggaba/processed_big_gaba"
  out = []
  for p in sorted(glob.glob(str(root / pattern), recursive=True)):
    a = _fid_csv_to_2ch(p, B.SPEC_LEN)
    if a is not None:
      out.append(np.asarray(a, np.float32))
  arr = apply_2ch_normalization(np.stack(out), "max")
  flat = arr.reshape(len(arr), -1)
  _, ui = np.unique(flat, axis=0, return_index=True)           # drop exact duplicates
  return flat[np.sort(ui)]


def main_nrxref() -> None:
  sel = np.concatenate([nrx_keep(B.SPEC_LEN)] * 2)
  refs = {"nrxmp_": _load_csv_set("megapress_csv/**/MP_EDIT_OFF.csv"),
          "nrxpr_": _load_csv_set("press_csv/**/EDIT_OFF.csv")}
  for k, v in refs.items():
    print(f"{k} reference rows {len(v)}", flush=True)
  self_cache = B.CACHE / "REF_SELF.json"
  met = json.loads(self_cache.read_text())
  if TAG_MP not in met:
    for pre, ref in refs.items():
      rng = np.random.default_rng(B.SEED)
      p = rng.permutation(len(ref)); h = len(ref) // 2
      met.update(_mmd_stats(ref[p[:h]], ref[p[h:2 * h]], sel, pre, h, rng))
    self_cache.write_text(json.dumps(met))
  dirs = sorted(d for d in B.RUNS.iterdir() if d.is_dir() and list(d.glob("*.joblib")))
  for d in dirs:
    cache = B.CACHE / f"{d.name}.json"
    if not cache.exists():
      continue
    met = json.loads(cache.read_text())
    if TAG_MP in met:
      continue
    try:
      fake = load_matrix(str(sorted(d.glob("*.joblib"))[0]), key="edit_off", max_n=2000, seed=B.SEED)
      if fake.shape[1] != 2 * B.SPEC_LEN:
        continue
      for pre, ref in refs.items():
        rng = np.random.default_rng(B.SEED)
        met.update(_mmd_stats(ref, fake, sel, pre, min(B.MAX_N, len(ref)), rng))
      cache.write_text(json.dumps(met))
      print(f"[nrxref {d.name}] mp {met['nrxmp_mmd2_s0.25']:.4f}/{met['nrxmp_mmd2_s4.0']:.4f} "
            f"pr {met['nrxpr_mmd2_s0.25']:.4f}/{met['nrxpr_mmd2_s4.0']:.4f}", flush=True)
    except Exception as e:  # noqa: BLE001
      print(f"[fail {d.name}] {e}", flush=True)
  B.main()


if __name__ == "__main__" and "--stage" in sys.argv and sys.argv[sys.argv.index("--stage") + 1] == "nrxref":
  main_nrxref()
  sys.exit(0)
