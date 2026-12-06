#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Aggregate 4-met max-norm 5-fold MAE for the matched-noise ablation arms.

For each KFold dir, read fold-N/benchmark_all_max_concentration_errors.json and
average abserror.mean over {Cr,GABA,Gln,Glu} per fold, then mean+/-std over folds.
Primary metric = 4-met max-norm (NAA excluded; see feedback_benchmark_norm).
"""
from __future__ import annotations
import json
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
  import statistics as st
  mean = st.mean(per_fold)
  std = st.pstdev(per_fold) if len(per_fold) > 1 else 0.0
  pm = {m: (st.mean(v) if v else float("nan")) for m, v in per_met.items()}
  return mean, std, len(per_fold), pm


def main():
  root = Path(__file__).resolve().parent / "matched_noise_ablation"
  arms = sys.argv[1:] or ["real", "gauss_psd", "gauss_white"]
  # allow a direct KFold dir as a single arg for validation
  if len(sys.argv) == 2 and Path(sys.argv[1]).is_dir():
    r = fourmet_max(Path(sys.argv[1]))
    print(sys.argv[1], "->", r)
    return
  print(f"{'arm':12} {'4-met max':>18}  folds  | per-met (Cr/GABA/Gln/Glu/NAA)")
  print("-" * 90)
  for arm in arms:
    ptr = root / arm / "kfold_dir.txt"
    if not ptr.exists():
      print(f"{arm:12} {'(no kfold_dir yet)':>18}")
      continue
    kdir = Path(ptr.read_text().strip())
    r = fourmet_max(kdir)
    if r is None:
      print(f"{arm:12} {'(no benchmarks yet)':>18}  {kdir}")
      continue
    mean, std, n, pm = r
    pmstr = " ".join(f"{pm[m]:.3f}" for m in ALL5)
    print(f"{arm:12} {mean:.5f} ± {std:.5f}  ({n}/5) | {pmstr}")


if __name__ == "__main__":
  main()
