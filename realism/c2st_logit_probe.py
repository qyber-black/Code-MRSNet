#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pilot for the continuous C2ST variant (held-out logit gap) + logreg weight-over-ppm map.

Motivation (runs.md (run_metric_backfill_thismachine)): 37/40 c2st/nn1 accuracy columns in the
79-row backfill sit at min==max==1.0 — zero dynamic range. arXiv:2403.12636 recommends the
"average difference in logits" C2ST variant, which stays continuous past the accuracy
ceiling; Lopez-Paz & Oquab (ICLR 2017) recommend reading the classifier's weights to see
WHERE the distributions differ. This probe does both on a small representative arm set
before any full-corpus backfill is paid for.

Exploratory only (runs.md (metric_shortlist) discipline): historical arms, no ladder selection.

    python realism/c2st_logit_probe.py [--mask_cho_mi]

--mask_cho_mi drops the Cho (3.14-3.26) and mI (3.48-3.65) windows from the features —
the metabolites the 5-met SIM basis cannot contain (w·Δμ decomposition 2026-08-18 showed
they carry the largest separation share). What remains is the benchmark-relevant part of
the gap: linewidth/shape and dispersion. Cr 3.03 is deliberately kept.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "realism"))

from two_sample_panel import load_matrix, c2st  # noqa: E402
from realism_gap_decomposition import BANDS, band_mask  # noqa: E402

BIGGABA = f"biggaba:{Path(__file__).resolve().parents[1]}/data/data-biggaba/processed_big_gaba"
SIM = ("sim:data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/"
       "megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
RUNS = ROOT / "outputs/cycle_gan_run"
OUT = ROOT / "outputs/realism"
MAX_N = 400
SEED = 20260813  # same as backfill_metrics.py so subsampling matches the wide table
SPEC_LEN = 2048

# Representative arms spanning the known realism range (backfill ranks on iv_mmd2_s0.25_bGABA):
# most-real paste family, project-best 4-met, project-best GABA, poison control, clean SIM.
ARMS = [
    ("persample_aug1p0", "cyc_5met_4096sobol_persample_aug1p0_off"),          # 5-142, rank 1/79
    ("per_sample_paste", "cyc_5met_4096sobol_per_sample_baseline_off"),       # 5-135/136/137
    ("s1_inertD_best4met", "cyc_5met_4096sobol_snStrongD_off_seed123"),       # 5-148
    ("s2b_revoff_bestGABA", "cyc_5met_4096sobol_s2b_revoff_off_seed123"),     # 5-166
    ("NOroi_poison", "NOroi_ep030"),                                          # worst realism
]
GABA_BAND = next((lo, hi) for (name, lo, hi) in BANDS if "GABA" in name)
CHO_MI_WINDOWS = [(3.14, 3.26), (3.48, 3.65)]
# keep_roi_ppm_ranges of the production exports (per_sample_baseline summary.json): hi:lo pairs
ROI_WINDOWS = [(3.65, 3.95), (2.85, 3.35), (1.80, 2.55)]


def gaba_slice(x: np.ndarray) -> np.ndarray:
  m = band_mask(*GABA_BAND, SPEC_LEN)
  return x[:, np.concatenate([m, m])]


def occlude_main(keep: np.ndarray, sel: np.ndarray, tag: str) -> None:
  """--occlude: causal band attribution for the C2ST separation.

  For each band, the candidate's content in that band (both channels) is replaced with real
  donor content drawn from a held-out BigGABA pool DISJOINT from the reference, and the C2ST
  is re-run. Δgap = gap(full) − gap(occluded): a band with high |w| but Δgap ≈ 0 is a
  correlational false positive; only Δgap > 0 bands are causal exposure sources. A second,
  cumulative pass (descending Δgap) separates independent from joint exposure. Δgap < 0 can
  happen when the splice breaks cross-band covariance the held-out fit was using — read it
  as "covariance cue", not as the band helping realism.
  """
  rng = np.random.default_rng(SEED)
  real_all = load_matrix(BIGGABA, max_n=0, seed=SEED)
  perm = rng.permutation(len(real_all))
  ref, donors = real_all[perm[:MAX_N]], real_all[perm[MAX_N:]]
  print(f"reference {len(ref)}, disjoint donor pool {len(donors)}", flush=True)

  bands = []
  for name, lo, hi in BANDS:
    bm = band_mask(lo, hi, SPEC_LEN) & keep
    if bm.sum() >= 10:
      bands.append((name, np.concatenate([bm, bm])))

  fakes = [("clean_SIM", load_matrix(SIM, max_n=MAX_N, seed=SEED))]
  for label, dirname in ARMS:
    job = sorted((RUNS / dirname).glob("*.joblib"))[0]
    fakes.append((label, load_matrix(str(job), key="edit_off", max_n=MAX_N, seed=SEED)))

  def occlude(fake: np.ndarray, cols: np.ndarray) -> np.ndarray:
    out = fake.copy()
    di = rng.choice(len(donors), len(fake), replace=True)
    out[:, cols] = donors[di][:, cols]
    return out

  results = {}
  for label, fake in fakes:
    base = c2st(ref[:, sel], fake[:, sel], n_perm=0)
    gap0, acc0 = base["c2st_logit_gap"], base["c2st_acc"]
    print(f"\n=== {label}  base acc {acc0:.3f}  gap {gap0:.2f}", flush=True)
    per_band = []
    for name, cols in bands:
      r = c2st(ref[:, sel], occlude(fake, cols)[:, sel], n_perm=0)
      per_band.append({"band": name, "acc": r["c2st_acc"], "gap": r["c2st_logit_gap"],
                       "dgap": gap0 - r["c2st_logit_gap"]})
      print(f"  occlude {name:22s} acc {r['c2st_acc']:.3f}  gap {r['c2st_logit_gap']:8.2f}"
            f"  Δgap {gap0 - r['c2st_logit_gap']:+8.2f}", flush=True)
    cum, cols_so_far = [], np.zeros(2 * SPEC_LEN, bool)
    for b in sorted(per_band, key=lambda b: -b["dgap"]):
      cols_so_far |= dict(bands)[b["band"]]
      r = c2st(ref[:, sel], occlude(fake, cols_so_far)[:, sel], n_perm=0)
      cum.append({"upto": b["band"], "acc": r["c2st_acc"], "gap": r["c2st_logit_gap"]})
      print(f"  cumulative +{b['band']:21s} acc {r['c2st_acc']:.3f}"
            f"  gap {r['c2st_logit_gap']:8.2f}", flush=True)
    results[label] = {"base_acc": acc0, "base_gap": gap0,
                      "per_band": per_band, "cumulative": cum}

  with open(OUT / f"c2st_occlusion{tag}.json", "w") as fh:
    json.dump(results, fh, indent=1)
  print(f"\nwrote {OUT}/c2st_occlusion{tag}.json", flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--mask_cho_mi", action="store_true",
                  help="drop the Cho/mI windows (metabolites absent from the 5-met basis)")
  ap.add_argument("--channel", choices=["both", "ch0", "ch1"], default="both",
                  help="restrict features to one flat half: ch0 = absorption-like, "
                       "ch1 = dispersion-like (empirical check printed at startup)")
  ap.add_argument("--nonroi", action="store_true",
                  help="restrict features to the non-ROI (outside the production "
                       "keep_roi_ppm_ranges 3.95:3.65, 3.35:2.85, 2.55:1.80)")
  ap.add_argument("--occlude", action="store_true",
                  help="causal band attribution: re-run the C2ST with each band's content "
                       "replaced by held-out real donor content; see occlude_main")
  args = ap.parse_args()
  keep = np.ones(SPEC_LEN, bool)
  if args.nonroi:
    for lo, hi in ROI_WINDOWS:
      keep &= ~band_mask(lo, hi, SPEC_LEN)
  if args.mask_cho_mi:
    for lo, hi in CHO_MI_WINDOWS:
      keep &= ~band_mask(lo, hi, SPEC_LEN)
  none = np.zeros(SPEC_LEN, bool)
  sel = np.concatenate({"both": [keep, keep], "ch0": [keep, none],
                        "ch1": [none, keep]}[args.channel])
  tag = ("_nonroi" if args.nonroi else "") + \
        ("_maskChoMI" if args.mask_cho_mi else "") + \
        ("" if args.channel == "both" else f"_{args.channel}")

  OUT.mkdir(parents=True, exist_ok=True)
  if args.occlude:
    occlude_main(keep, sel, tag)
    return
  real = load_matrix(BIGGABA, max_n=MAX_N, seed=SEED)

  fakes = {}
  rng = np.random.default_rng(SEED)
  idx = rng.permutation(len(real))
  h = len(real) // 2
  fakes["REF_SELF"] = (real[idx[h:2 * h]], None)
  real_half = real[idx[:h]]
  fakes["clean_SIM"] = (load_matrix(SIM, max_n=MAX_N, seed=SEED), real)
  for label, dirname in ARMS:
    job = sorted((RUNS / dirname).glob("*.joblib"))[0]
    fakes[label] = (load_matrix(str(job), key="edit_off", max_n=MAX_N, seed=SEED), real)

  rows = []
  for label, (fake, ref) in fakes.items():
    ref = real_half if ref is None else ref
    whole = c2st(ref[:, sel], fake[:, sel], n_perm=0)
    band = c2st(gaba_slice(ref), gaba_slice(fake), n_perm=0)
    rows.append({"arm": label,
                 "c2st_acc": whole["c2st_acc"], "logit_gap": whole["c2st_logit_gap"],
                 "c2st_acc_bGABA": band["c2st_acc"], "logit_gap_bGABA": band["c2st_logit_gap"]})
    print(f"{label:22s} acc {whole['c2st_acc']:.3f}  gap {whole['c2st_logit_gap']:9.2f}  "
          f"| bGABA acc {band['c2st_acc']:.3f}  gap {band['c2st_logit_gap']:9.2f}", flush=True)

  with open(OUT / f"c2st_logit_pilot{tag}.json", "w") as fh:
    json.dump(rows, fh, indent=1)

  # ---- weight-over-ppm map: WHERE does the classifier separate real from candidate?
  from sklearn.linear_model import LogisticRegression
  from sklearn.preprocessing import StandardScaler
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  ppm = np.linspace(4.5, 1.0, SPEC_LEN)
  map_arms = ["clean_SIM", "per_sample_paste", "s2b_revoff_bestGABA", "NOroi_poison"]
  fig, axes = plt.subplots(len(map_arms), 1, figsize=(9, 2.1 * len(map_arms)),
                           sharex=True, constrained_layout=True)
  nkeep = int(keep.sum())
  for ax, label in zip(axes, map_arms):
    fake = fakes[label][0]
    x = StandardScaler().fit_transform(np.vstack([real[:, sel], fake[:, sel]]))
    y = np.concatenate([np.ones(len(real)), np.zeros(len(fake))])
    w = LogisticRegression(max_iter=2000, random_state=SEED).fit(x, y).coef_[0]
    w_ppm = np.full(SPEC_LEN, np.nan)
    w_ppm[keep] = np.sqrt(w[:nkeep] ** 2 + w[nkeep:] ** 2) if args.channel == "both" \
        else np.abs(w)
    ax.plot(ppm, w_ppm, lw=1.0, color="#2e5f8a")
    for name, lo, hi in BANDS:
      ax.axvspan(lo, hi, color="0.92", zorder=0)
    ax.set_ylabel("|w|", fontsize=8)
    ax.text(0.995, 0.92, label, transform=ax.transAxes, ha="right", va="top", fontsize=9)
    ax.grid(alpha=0.2, lw=0.5)
  axes[-1].set_xlabel("ppm")
  axes[-1].invert_xaxis()
  fig.suptitle("C2ST logreg weight magnitude over ppm (real+imag combined), vs BigGABA"
               + (" — Cho/mI masked" if args.mask_cho_mi else ""), fontsize=10)
  fig.savefig(OUT / f"c2st_weight_map{tag}.png", dpi=150)
  print(f"wrote {OUT}/c2st_logit_pilot{tag}.json and {OUT}/c2st_weight_map{tag}.png")


if __name__ == "__main__":
  main()
