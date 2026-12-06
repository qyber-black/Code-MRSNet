#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Aggregate 4-met max-norm 5-fold MAE for the cosine-taper ROI pilot arms.

Same protocol as aggregate_matched_noise_ablation.py: per fold average
abserror.mean over {Cr,GABA,Gln,Glu}, then mean+/-std over folds. Cr is called
out separately because the taper is a Cr-targeted intervention (it recovers the
clipped Cr CH2 tail above 3.95 ppm). Primary metric = 4-met max-norm.
"""
from __future__ import annotations
import json
import statistics as st
import sys
from pathlib import Path

FOUR = ["Cr", "GABA", "Gln", "Glu"]
ALL5 = FOUR + ["NAA"]


def fourmet_max(kfold_dir: Path):
  per_fold = []
  per_met = {m: [] for m in ALL5}
  for fold in range(5):
    f = kfold_dir / f"fold-{fold}" / "benchmark_all_max_concentration_errors.json"
    if not f.exists():
      continue
    d = json.loads(f.read_text())
    vals = {m: float(d[m]["abserror"]["mean"]) for m in ALL5}
    per_fold.append(sum(vals[m] for m in FOUR) / len(FOUR))
    for m in ALL5:
      per_met[m].append(vals[m])
  if not per_fold:
    return None
  mean = st.mean(per_fold)
  std = st.pstdev(per_fold) if len(per_fold) > 1 else 0.0
  pm = {m: (st.mean(v) if v else float("nan")) for m, v in per_met.items()}
  return mean, std, len(per_fold), pm


def main():
  argv = sys.argv[1:]
  root = Path(__file__).resolve().parent / "roi_taper_pilot"
  if argv and argv[0] == "--root":
    root = Path(argv[1]); argv = argv[2:]
  arms = argv or ["t000", "t002", "t004"]
  if len(argv) == 1 and Path(argv[0]).is_dir():
    print(argv[0], "->", fourmet_max(Path(argv[0])))
    return
  print(f"{'arm':8} {'4-met max':>18}  folds  |  Cr      GABA   Gln    Glu    NAA")
  print("-" * 78)
  for arm in arms:
    ptr = root / arm / "kfold_dir.txt"
    if not ptr.exists():
      print(f"{arm:8} {'(no kfold_dir yet)':>18}")
      continue
    kdir = Path(ptr.read_text().strip())
    r = fourmet_max(kdir)
    if r is None:
      print(f"{arm:8} {'(no benchmarks yet)':>18}  {kdir}")
      continue
    mean, std, n, pm = r
    pmstr = " ".join(f"{pm[m]:.3f}" for m in ALL5)
    print(f"{arm:8} {mean:.5f} ± {std:.5f}  ({n}/5) | {pmstr}")


if __name__ == "__main__":
  main()
