#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Backfill every realism metric over every surviving export on this host.

One wide CSV: one row per KFold run (different seeds = different rows), columns =
identity + per-metabolite downstream MAE + 4-met mean + the full metric battery of
`runs.md (run_metric_backfill_thismachine)`. Metric code is imported from two_sample_panel;
nothing is re-implemented there. Per-directory metric results are cached as JSON so
the run is resumable.

Stage 1: reference = BigGABA in-vivo only. Phantom reference and quantifier-feature
MMD are stage 2 (see the run record).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "realism"))

from two_sample_panel import (  # noqa: E402
    load_matrix, density_coverage, precision_recall, c2st,
    reference_bandwidths, mmd2_multiscale,
)
from realism_gap_decomposition import BANDS, band_mask  # noqa: E402

MD = (ROOT / "data/model/caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0/"
      "Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/"
      "fid-a-2d_2000_4096_siemens_123.23_2.0_Cr-GABA-Gln-Glu-NAA_megapress_"
      "sobol_1.0-adc_normal-0.0-0.03_10000-1")
RUNS = ROOT / "outputs/cycle_gan_run"
OUT = ROOT / "outputs/realism"
CACHE = OUT / "backfill_cache"
BIGGABA = f"biggaba:{Path(__file__).resolve().parents[1]}/data/data-biggaba/processed_big_gaba"
MET = ["Cr", "GABA", "Gln", "Glu"]
MAX_N = 400
SEED = 20260813
SCALES = (0.25, 1.0, 4.0, 16.0, 64.0)
BAND_SHORT = ["MM", "NAA", "Glx", "GABA", "CrCho", "mIGlx", "Cr39", "water"]
# The export ppm axis is 2048 points over -4.5..-1.0 (see two_sample_panel._load_native).
SPEC_LEN = 2048


def complete(k: str) -> bool:
  return all((MD / f"KFold_5-{k}/fold-{f}/benchmark_all_max_concentration_errors.json").exists()
             for f in range(5))


def downstream(k: str) -> dict:
  per = {m: [] for m in MET}
  for f in range(5):
    d = json.loads((MD / f"KFold_5-{k}/fold-{f}/benchmark_all_max_concentration_errors.json").read_text())
    for m in MET:
      per[m].append(d[m]["abserror"]["mean"])
  row = {f"ds_{m}": float(np.mean(v)) for m, v in per.items()}
  row["ds_4met"] = float(np.mean([row[f"ds_{m}"] for m in MET]))
  row["eval_date"] = __import__("datetime").datetime.fromtimestamp(
      (MD / f"KFold_5-{k}/fold-4/benchmark_all_max_concentration_errors.json").stat().st_mtime
  ).strftime("%Y-%m-%d")
  return row


def strict_ids(d: Path) -> list[str]:
  ids: set[str] = set()
  for pat in ("eval.log", "mrsnet_kfold*/benchmark*.log", "mrsnet_kfold*/kfold_dir*.txt"):
    for lg in d.glob(pat):
      try:
        ids |= set(re.findall(r"KFold_5-(\d+)", lg.read_text(errors="ignore")))
      except OSError:
        pass
  return sorted((k for k in ids if complete(k)), key=int)


def nn1_acc(real: np.ndarray, fake: np.ndarray) -> float:
  """Leave-one-out 1-NN two-sample accuracy (Xu et al. 2018). 0.5 = indistinguishable."""
  x = np.concatenate([real, fake], 0)
  y = np.concatenate([np.zeros(len(real)), np.ones(len(fake))])
  sq = (x * x).sum(1)
  d2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
  np.fill_diagonal(d2, np.inf)
  return float((y[np.argmin(d2, 1)] == y).mean())


def phys_axes(fake: np.ndarray, ref_mean: np.ndarray, ppm: np.ndarray) -> dict:
  """Reference-free physical scalars on the magnitude spectrum (positive-ppm convention)."""
  mag = np.abs(fake[:, :SPEC_LEN] + 1j * fake[:, SPEC_LEN:]) if fake.shape[1] == 2 * SPEC_LEN \
      else np.abs(fake)
  out = {}
  step = abs(ppm[1] - ppm[0])  # the ppm axis is descending; widths must use |step|

  def fwhm(lo, hi):
    m = (ppm >= lo) & (ppm <= hi)
    seg = mag[:, m]
    w = []
    for s in seg:
      pk = s.argmax()
      half = s[pk] / 2
      l_ = pk
      while l_ > 0 and s[l_] > half:
        l_ -= 1
      r_ = pk
      while r_ < len(s) - 1 and s[r_] > half:
        r_ += 1
      w.append((r_ - l_) * step)
    return float(np.mean(w))

  out["phys_fwhm_naa"] = fwhm(1.90, 2.10)
  out["phys_fwhm_cr"] = fwhm(2.90, 3.10)
  # The export window is 1.0-4.5 ppm; the quietest gap inside it sits between the
  # MM band (ends 1.7) and NAA (starts 1.9).
  quiet = (ppm >= 1.70) & (ppm <= 1.90)
  out["phys_baseline_rms"] = float(np.sqrt((mag[:, quiet] ** 2).mean()))
  hf = mag - np.apply_along_axis(lambda s: np.convolve(s, np.ones(9) / 9, "same"), 1, mag)
  out["phys_hf_rms"] = float(np.sqrt((hf ** 2).mean()))
  crowd = (ppm >= 2.0) & (ppm <= 3.3)
  out["phys_crowded_energy"] = float((mag[:, crowd] ** 2).sum() / (mag ** 2).sum())
  m = (ppm >= 1.8) & (ppm <= 3.3)
  lags = []
  r = ref_mean[m] - ref_mean[m].mean()
  for s in mag[:, m]:
    c = np.correlate(s - s.mean(), r, "full")
    lags.append(c.argmax() - (len(r) - 1))
  out["phys_freq_jitter_sd"] = float(np.std(lags) * step)
  return out


def phase_consistency(job: Path) -> float:
  import joblib as jl
  obj = jl.load(job)
  if not (isinstance(obj, dict) and "edit_off" in obj and "edit_on" in obj):
    return float("nan")
  def phi(a):
    a = np.asarray(a, np.float32).reshape(len(a), -1)
    c = a[:, :SPEC_LEN] + 1j * a[:, SPEC_LEN:]
    pk = np.abs(c).argmax(1)
    return np.angle(c[np.arange(len(c)), pk])
  n = min(len(obj["edit_off"]), len(obj["edit_on"]), MAX_N)
  d = phi(obj["edit_off"][:n]) - phi(obj["edit_on"][:n])
  return float(np.std(np.angle(np.exp(1j * d))))


def metric_block(real: np.ndarray, fake: np.ndarray, bw: np.ndarray, ppm: np.ndarray,
                 ref_mean: np.ndarray, prefix: str = "iv_", with_phys: bool = True) -> dict:
  out = {}
  for s, v in zip(SCALES, mmd2_multiscale(real, fake, bw)):
    out[f"{prefix}mmd2_s{s}"] = float(v)
  dc = density_coverage(real, fake)
  out[f"{prefix}density"], out[f"{prefix}coverage"] = float(dc["density"]), float(dc["coverage"])
  pr = precision_recall(real, fake)
  out[f"{prefix}precision"], out[f"{prefix}recall"] = float(pr["precision"]), float(pr["recall"])
  out[f"{prefix}c2st"] = float(c2st(real, fake, n_perm=0)["c2st_acc"])
  out[f"{prefix}nn1"] = nn1_acc(real, fake)
  for (name, lo, hi), short in zip(BANDS, BAND_SHORT):
    m = band_mask(lo, hi, SPEC_LEN)
    mm = np.concatenate([m, m])  # real+imag halves share the mask
    r, f = real[:, mm], fake[:, mm]
    bwb = reference_bandwidths(r, SCALES)
    for s, v in zip(SCALES, mmd2_multiscale(r, f, bwb)):
      out[f"{prefix}mmd2_s{s}_b{short}"] = float(v)
    dcb = density_coverage(r, f)
    out[f"{prefix}density_b{short}"], out[f"{prefix}coverage_b{short}"] = float(dcb["density"]), float(dcb["coverage"])
    out[f"{prefix}c2st_b{short}"] = float(c2st(r, f, n_perm=0)["c2st_acc"])
    out[f"{prefix}nn1_b{short}"] = nn1_acc(r, f)
  if with_phys:
    out.update(phys_axes(fake, ref_mean, ppm))
  return out


def main() -> None:
  OUT.mkdir(parents=True, exist_ok=True)
  CACHE.mkdir(parents=True, exist_ok=True)
  real = load_matrix(BIGGABA, max_n=MAX_N, seed=SEED)
  bw = reference_bandwidths(real, SCALES)
  ppm = np.linspace(4.5, 1.0, SPEC_LEN)  # positive-ppm view of the -4.5..-1.0 axis
  mag_real = np.abs(real[:, :SPEC_LEN] + 1j * real[:, SPEC_LEN:]) if real.shape[1] == 2 * SPEC_LEN else np.abs(real)
  ref_mean = mag_real.mean(0)

  # self-reference bar
  self_cache = CACHE / "REF_SELF.json"
  if not self_cache.exists():
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(real))
    h = len(real) // 2
    row = metric_block(real[idx[:h]], real[idx[h:2 * h]], bw, ppm, ref_mean)
    self_cache.write_text(json.dumps(row))
    print("[self-reference done]", flush=True)

  rows = []
  dirs = sorted(d for d in RUNS.iterdir() if d.is_dir() and list(d.glob("*.joblib")))
  print(f"{len(dirs)} candidate dirs", flush=True)
  for d in dirs:
    kids = strict_ids(d)
    if not kids:
      continue
    job = sorted(d.glob("*.joblib"))[0]
    cache = CACHE / f"{d.name}.json"
    if cache.exists():
      met = json.loads(cache.read_text())
    else:
      try:
        fake = load_matrix(str(job), key="edit_off", max_n=MAX_N, seed=SEED)
        if fake.shape[1] != real.shape[1]:
          print(f"[skip {d.name}] shape {fake.shape}", flush=True)
          continue
        met = metric_block(real, fake, bw, ppm, ref_mean)
        met["phys_phase_consist_sd"] = phase_consistency(job)
        cache.write_text(json.dumps(met))
      except Exception as e:  # noqa: BLE001 — record and continue, one bad export must not kill the sweep
        print(f"[fail {d.name}] {e}", flush=True)
        continue
      print(f"[done {d.name}] -> rows {','.join(kids)}", flush=True)
    for k in kids:
      rows.append({"arm_dir": d.name, "kfold": f"5-{k}", "joblib": str(job.relative_to(ROOT)),
                   **downstream(k), **met})

  import csv
  cols = ["arm_dir", "kfold", "joblib", "eval_date"] + [f"ds_{m}" for m in MET] + ["ds_4met"]
  metric_cols = sorted(set().union(*(set(r) for r in rows)) - set(cols))
  with open(OUT / "backfill_thismachine.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols + metric_cols)
    w.writeheader()
    for r in sorted(rows, key=lambda r: r["ds_4met"]):
      w.writerow(r)
  print(f"wrote {OUT/'backfill_thismachine.csv'} with {len(rows)} rows, "
        f"{len(metric_cols)} metric columns", flush=True)


if __name__ == "__main__":
  main()
