#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Trend figures for the backfill table: per metric, x = the run's downstream 4-met mean
(numeric, ascending), y = metric value, points coloured by arm family.

Reads outputs/realism/backfill_thismachine.csv, writes outputs/realism/backfill_trends_*.png
(paged grids of subplots — one page per metric group so no single image is unreadable).
The user-requested view: does any realism metric move monotonically with downstream quality?
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "outputs/realism/backfill_thismachine.csv"
OUT = ROOT / "outputs/realism"

FAMILY_RULES = [
    (r"per_sample|persample|paste_repeat|bandswap_all", "paste/non-generative", "#1177B8"),
    (r"bandswap", "band-swap", "#7A4FA3"),
    (r"s2b|advFWD|advREV|advOFF", "adv-direction", "#2E7D4F"),
    (r"s3_", "curriculum", "#C2611B"),
    (r"StrongD|snKeepNorm|noNormOnly|symmetric_d", "D-regime", "#B03060"),
    (r"probe_t_200ep|probe_t_ep", "epoch-axis", "#8A8A8A"),
    (r"dnoise|artif|hyb_", "noise-composition", "#C9A227"),
    (r"NOroi|roi_|nonroi|prebaseline|ensemble|clean_sim", "ROI/structure", "#3A3A3A"),
]


def family(arm: str) -> tuple[str, str]:
  for pat, name, col in FAMILY_RULES:
    if re.search(pat, arm):
      return name, col
  return "other", "#666666"


def main() -> None:
  rows = list(csv.DictReader(open(CSV)))
  rows.sort(key=lambda r: float(r["ds_4met"]))
  x = np.array([float(r["ds_4met"]) for r in rows])
  fams = [family(r["arm_dir"]) for r in rows]
  id_cols = {"arm_dir", "kfold", "joblib", "eval_date"} | {c for c in rows[0] if c.startswith("ds_")}
  metric_cols = [c for c in rows[0] if c not in id_cols]

  groups: dict[str, list[str]] = {}
  for c in metric_cols:
    key = re.sub(r"_b[A-Za-z0-9]+$", "", c)
    groups.setdefault(key, []).append(c)

  pages = [(name, cols) for name, cols in groups.items()]
  per_page = 9
  legend_handles = {}
  for name, col in {f: c for f, c in fams}.items():
    legend_handles[name] = plt.Line2D([], [], marker="o", ls="", color=col, label=name)

  for name, cols in pages:
    n = len(cols)
    rows_fig = int(np.ceil(n / 3)) or 1
    fig, axes = plt.subplots(rows_fig, min(3, n), figsize=(15, 3.6 * rows_fig),
                             dpi=150, squeeze=False)
    for ax, c in zip(axes.flat, cols):
      y = np.array([float(r[c]) if r[c] not in ("", "nan") else np.nan for r in rows])
      for (fam, colr), xi, yi in zip(fams, x, y):
        ax.plot(xi, yi, "o", ms=5, color=colr, alpha=0.75)
      ok = ~np.isnan(y)
      if ok.sum() > 2:
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        ax.set_title(f"{c}   (Pearson r = {r:+.2f})", fontsize=9)
      else:
        ax.set_title(c, fontsize=9)
      ax.grid(color="#E3E3E3", lw=0.5)
      ax.tick_params(labelsize=8)
    for ax in axes.flat[n:]:
      ax.axis("off")
    fig.suptitle(f"{name} vs downstream 4-met mean (ascending -> better is left)",
                 fontsize=12, fontweight="bold")
    fig.legend(handles=list(legend_handles.values()), loc="lower center",
               ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    safe = re.sub(r"[^A-Za-z0-9_.]+", "_", name)
    fig.savefig(OUT / f"backfill_trends_{safe}.png", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"backfill_trends_{safe}.png")


if __name__ == "__main__" and "--focus" not in __import__("sys").argv:
  main()


# ----------------------------------------------------------------------------- focus figure
# `--focus`: one readable 2x2 figure for the finalised realism metric (nrxmp_, stage 2d/2f-b)
# against downstream: x = MMD² vs MEGA-PRESS-OFF at the fine (s0.25) and envelope (s4) scale
# (symlog, floor = real-vs-real ≈ 0), y = 4-met / GABA. Four groups, fixed hue order
# (validated with the dataviz palette script); hollow marker = spread guard > 2.5 (metric
# invalid, pre-unification exports); triangle = the 08-27 PRESS-donor arms.
FOCUS_GROUPS = [
    (r"per_sample|persample|paste_repeat|bandswap|nonroi_anchor|paste_press", "paste / band-swap (no G)", "#2a78d6"),
    (r"s2b|advFWD|advREV|advOFF|s3_|StrongD|snKeepNorm|noNormOnly|symmetric_d", "CycleGAN generator arms", "#eb6834"),
    (r"probe_t|probe_u", "pre-unification CycleGAN", "#eda100"),
    (r".*", "controls / ROI-structure", "#1baf7a"),
]


def focus_group(arm: str) -> tuple[str, str]:
  for pat, name, col in FOCUS_GROUPS:
    if re.search(pat, arm):
      return name, col
  return FOCUS_GROUPS[-1][1:]


def focus_figure(xcols=("nrxmp_mmd2_s0.25", "nrxmp_mmd2_s4.0"), ycols=("ds_4met", "ds_GABA"),
                 spread_col="nrx_spread_s0.25", out_name="focus_nrxmp_vs_downstream.png") -> Path:
  from scipy.stats import spearmanr
  rows = list(csv.DictReader(open(CSV)))
  f = lambda r, c: float(r[c]) if r.get(c) not in (None, "", "nan") else np.nan
  fig, axes = plt.subplots(len(ycols), len(xcols), figsize=(11, 7.5), dpi=150, squeeze=False)
  for i, yc in enumerate(ycols):
    for j, xc in enumerate(xcols):
      ax = axes[i][j]
      xs, ys, valid = [], [], []
      for r in rows:
        x, y, sp = f(r, xc), f(r, yc), f(r, spread_col)
        if np.isnan(x) or np.isnan(y):
          continue
        name, col = focus_group(r["arm_dir"])
        ok = not (sp > 2.5)
        new = r["arm_dir"].startswith("paste_press_")
        ax.plot(x, y, marker="^" if new else "o", ms=8 if new else 6, ls="",
                mfc=col if ok else "none", mec=col, mew=1.4, alpha=0.85, zorder=3)
        if ok:
          xs.append(x); ys.append(y); valid.append(True)
      rho = spearmanr(xs, ys).statistic if len(xs) > 3 else float("nan")
      ax.set_xscale("symlog", linthresh=0.01)
      ax.axvline(0.0, color="#B8B8B8", lw=1, ls="--", zorder=1)
      ax.set_xlabel(f"{xc}  (MMD² vs MEGA-PRESS OFF, symlog; dashed = real-vs-real floor)", fontsize=8)
      ax.set_ylabel(yc.replace("ds_", "downstream ") + " MAE (lower = better)", fontsize=8)
      ax.set_title(f"Spearman ρ = {rho:+.2f} over {len(xs)} guard-valid runs", fontsize=9)
      ax.grid(color="#E6E6E6", lw=0.5, zorder=0)
      ax.tick_params(labelsize=8)
  handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=n) for _, n, c in FOCUS_GROUPS]
  handles += [plt.Line2D([], [], marker="o", ls="", mfc="none", mec="#555", label="hollow = spread guard > 2.5 (metric invalid)"),
              plt.Line2D([], [], marker="^", ls="", color="#555", label="triangle = 08-27 PRESS-donor arms (KFold_5-186..194)")]
  fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
  fig.suptitle("Finalised realism metric (non-ROI nuisance region, MP-OFF reference) vs downstream benchmark — 79 + 9 runs",
               fontsize=11, fontweight="bold")
  fig.tight_layout(rect=(0, 0.09, 1, 0.95))
  out = OUT / out_name
  fig.savefig(out, facecolor="white")
  plt.close(fig)
  print("wrote", out)
  return out


if __name__ == "__main__" and "--focus" in __import__("sys").argv:
  focus_figure()
  raise SystemExit(0)
