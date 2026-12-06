#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Full-corpus pass of the C2ST logit gap (whole spectrum + bGABA band) vs BigGABA.

Follow-up to c2st_logit_probe.py: the 7-arm pilot showed the gap has dynamic range
(REF_SELF ~0, arms 58-82) but a suspicious ordering (poison arm smallest). This pass
computes the gap for every arm dir already in backfill_thismachine.csv and reports
arm-level Spearman vs ds_4met and ds_GABA, overall and in the competitive range,
so the column either earns a place in the wide table or is closed. Exploratory only.

    python realism/c2st_logit_corpus.py [--nonroi] [--mask_cho_mi]

--nonroi / --mask_cho_mi restrict the features exactly as in c2st_logit_probe.py
(blind to the ROI interior / the Cho+mI windows). Under --nonroi the accuracy itself
regains dynamic range (the paste family passes), so acc is stored alongside the gap
and the bGABA band column is skipped (that band lies inside the ROI).
"""
from __future__ import annotations

import argparse
import csv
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
OUT = ROOT / "outputs/realism"
MAX_N = 400
SEED = 20260813
SPEC_LEN = 2048
GABA_BAND = next((lo, hi) for (name, lo, hi) in BANDS if "GABA" in name)
from c2st_logit_probe import ROI_WINDOWS, CHO_MI_WINDOWS  # noqa: E402 — same windows


def gaba_slice(x: np.ndarray) -> np.ndarray:
  m = band_mask(*GABA_BAND, SPEC_LEN)
  return x[:, np.concatenate([m, m])]


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--nonroi", action="store_true")
  ap.add_argument("--mask_cho_mi", action="store_true")
  args = ap.parse_args()
  keep = np.ones(SPEC_LEN, bool)
  if args.nonroi:
    for lo, hi in ROI_WINDOWS:
      keep &= ~band_mask(lo, hi, SPEC_LEN)
  if args.mask_cho_mi:
    for lo, hi in CHO_MI_WINDOWS:
      keep &= ~band_mask(lo, hi, SPEC_LEN)
  sel = np.concatenate([keep, keep])
  tag = ("_nonroi" if args.nonroi else "") + ("_maskChoMI" if args.mask_cho_mi else "")
  with_band = not args.nonroi  # the GABA band lies inside the ROI

  cache_dir = OUT / f"c2st_logit_cache{tag}"
  cache_dir.mkdir(parents=True, exist_ok=True)
  real = load_matrix(BIGGABA, max_n=MAX_N, seed=SEED)
  real_g = gaba_slice(real)

  rows = list(csv.DictReader(open(OUT / "backfill_thismachine.csv")))
  by_dir = {}
  for r in rows:
    by_dir.setdefault(r["arm_dir"], []).append(r)

  gaps = {}
  for dirname, group in sorted(by_dir.items()):
    cache = cache_dir / f"{dirname}.json"
    if cache.exists():
      gaps[dirname] = json.loads(cache.read_text())
      continue
    job = ROOT / group[0]["joblib"]
    try:
      fake = load_matrix(str(job), key="edit_off", max_n=MAX_N, seed=SEED)
      whole = c2st(real[:, sel], fake[:, sel], n_perm=0)
      met = {f"iv_c2st_acc{tag}": whole["c2st_acc"],
             f"iv_c2st_logit_gap{tag}": whole["c2st_logit_gap"]}
      if with_band:
        band = c2st(real_g, gaba_slice(fake), n_perm=0)
        met[f"iv_c2st_logit_gap{tag}_bGABA"] = band["c2st_logit_gap"]
    except Exception as e:  # noqa: BLE001 — one bad export must not kill the sweep
      print(f"[fail {dirname}] {e}", flush=True)
      continue
    cache.write_text(json.dumps(met))
    gaps[dirname] = met
    print(f"[done {dirname}] acc {met[f'iv_c2st_acc{tag}']:.3f} "
          f"gap {met[f'iv_c2st_logit_gap{tag}']:.2f}", flush=True)

  from scipy.stats import spearmanr
  out_rows = []
  for r in rows:
    if r["arm_dir"] in gaps:
      out_rows.append({"arm_dir": r["arm_dir"], "kfold": r["kfold"],
                       "ds_4met": float(r["ds_4met"]), "ds_GABA": float(r["ds_GABA"]),
                       **gaps[r["arm_dir"]]})
  with open(OUT / f"c2st_logit_corpus{tag}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)

  metric_cols = [c for c in out_rows[0] if c.startswith("iv_")]

  def report(sub, label):
    for col in metric_cols:
      for tgt in ("ds_4met", "ds_GABA"):
        rho = spearmanr([x[col] for x in sub], [x[tgt] for x in sub]).statistic
        print(f"{label:12s} {col:32s} vs {tgt:8s} rho {rho:+.2f}")

  report(out_rows, f"all n={len(out_rows)}")
  comp = [x for x in out_rows if x["ds_4met"] <= 0.16]
  report(comp, f"comp n={len(comp)}")
  print(f"wrote {OUT}/c2st_logit_corpus{tag}.csv")


if __name__ == "__main__":
  main()
