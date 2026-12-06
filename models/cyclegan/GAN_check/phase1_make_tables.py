#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Emit the Phase-1 main + supplementary LaTeX tables with bootstrap 95% CIs.

Aggregate columns (144 / selection-35) stay as mean +/- SD over 3 seeds (unchanged).
Metabolite-wise columns become  mean [95% bootstrap CI]  (per-phantom bootstrap,
10k resamples, see phase1_bootstrap_ci.py). Point means are identical to those
previously reported. Supplementary table adds SD / median / IQR / min-max.
"""
import json, os
import numpy as np

MD = ("data/model/caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0/"
      "Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/"
      "fid-a-2d_2000_4096_siemens_123.23_2.0_Cr-GABA-Gln-Glu-NAA_megapress_"
      "sobol_1.0-adc_normal-0.0-0.03_10000-1")
MET = ["Cr", "GABA", "Gln", "Glu"]
MET_IDX = [0, 1, 2, 3]
N_BOOT = 10000
RNG = np.random.default_rng(20260705)
F144 = "benchmark_all_max_concentration_errors.json"
FSEL = "selection_benchmark_all_max_concentration_errors.json"

# (latex label, seeds, group-header-before-or-None)
ROWS = [
    (r"no-flow baseline",                 [93, 94, 95],  None),
    (r"ROI-noise-only (no $G$)",          [104,105,106], r"\emph{single structural mechanisms}"),
    (r"fixed-template-only (no $G$)",     [107,108,109], None),
    (r"G-non-ROI-only",                   [110,111,112], None),
    (r"ROI-noise $+$ fixed-template",     [87, 96, 97],  r"\emph{strongest hand-built alternative}"),
    (r"CycleGAN (real ROI texture)",      [84, 98, 99],  r"\emph{full generator, ROI content varied}"),
    (r"\quad ROI $\to$ white Gaussian",   [86,100,101],  None),
    (r"\quad ROI $\to$ PSD-matched",      [85,102,103],  None),
    (r"\quad ROI $\to$ smooth",           [119,120,121], None),
    (r"\quad ROI $\to$ narrow-atten",     [122,123,124], None),
    (r"smooth (standalone)",              [113,114,115], r"\emph{trivial SIM degradation (no $G$, no ROI)}"),
    (r"narrow-atten (standalone)",        [116,117,118], None),
]


def per_recipe_abserr(seeds, fname):
  stacks = []
  for s in seeds:
    for fold in range(5):
      p = f"{MD}/KFold_5-{s}/fold-{fold}/{fname}"
      err = np.asarray(json.load(open(p))["error"], dtype=float)
      stacks.append(np.abs(err[:, MET_IDX]))
  return np.stack(stacks, 0).mean(0)          # (n_recipe, 4)


def agg_4met(seeds, fname):
  """mean +/- SD across 3 seeds of the per-seed 4-met mean error."""
  per_seed = []
  for s in seeds:
    folds = []
    for fold in range(5):
      d = json.load(open(f"{MD}/KFold_5-{s}/fold-{fold}/{fname}"))
      folds.append(np.mean([d[m]["abserror"]["mean"] for m in MET]))
    per_seed.append(np.mean(folds))
  a = np.array(per_seed)
  return a.mean(), a.std()


def stats(vals):
  n = vals.shape[0]
  idx = RNG.integers(0, n, size=(N_BOOT, n))
  bm = vals[idx].mean(1)
  lo, hi = np.percentile(bm, [2.5, 97.5])
  q1, med, q3 = np.percentile(vals, [25, 50, 75])
  return dict(mean=float(vals.mean()), lo=float(lo), hi=float(hi),
              sd=float(vals.std(ddof=1)), median=float(med),
              q1=float(q1), q3=float(q3), min=float(vals.min()), max=float(vals.max()))


def cell(s):        # main-table metabolite cell: mean [lo, hi] (CI without leading zeros)
  return f"{s['mean']:.3f}\\,[{s['lo']:.3f}, {s['hi']:.3f}]".replace("[0.", "[.").replace(", 0.", ", .")


main_lines, supp_lines = [], []
for label, seeds, hdr in ROWS:
  if hdr:
    main_lines.append(r"\midrule")
    main_lines.append(r"\multicolumn{6}{@{}l}{" + hdr + r"}\\")
  m144, s144 = agg_4met(seeds, F144)
  msel, ssel = agg_4met(seeds, FSEL)
  pr = per_recipe_abserr(seeds, F144)
  st = {m: stats(pr[:, j]) for j, m in enumerate(MET)}
  bold = label in (r"G-non-ROI-only", r"CycleGAN (real ROI texture)")
  a144 = f"${m144:.4f}\\pm{s144:.4f}$"
  asel = f"${msel:.4f}\\pm{ssel:.4f}$"
  if bold:
    a144 = r"\best{" + a144 + "}"
  cells = " & ".join(cell(st[m]) for m in MET)
  main_lines.append(f"{label} & {a144} & {asel} & {cells} \\\\")
  # supplementary: one line per metabolite
  for j, m in enumerate(MET):
    s = st[m]
    supp_lines.append(
        f"{label} & {m} & {s['mean']:.3f} & {s['sd']:.3f} & {s['median']:.3f} & "
        f"[{s['q1']:.3f}, {s['q3']:.3f}] & [{s['lo']:.3f}, {s['hi']:.3f}] & "
        f"{s['min']:.3f}--{s['max']:.3f} \\\\")
  supp_lines.append(r"\addlinespace")

print("% ===== MAIN TABLE BODY =====")
print("\n".join(main_lines))
print("\n% ===== SUPPLEMENTARY TABLE BODY =====")
print("\n".join(supp_lines))
