#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""C2ST-vs-downstream trend figure: the saturated accuracy, the non-ROI variants, and the
logit gaps, each against the run's 4-met downstream MAE. Family colouring follows
plot_backfill_trends.py so the two figure sets read together.

    python realism/plot_c2st_trends.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "realism"))
from plot_backfill_trends import family  # noqa: E402 — same family palette

OUT = ROOT / "outputs/realism"


def main() -> None:
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from scipy.stats import spearmanr

  back = {r["kfold"]: r for r in csv.DictReader(open(OUT / "backfill_thismachine.csv"))}
  full = {r["kfold"]: r for r in csv.DictReader(open(OUT / "c2st_logit_corpus.csv"))}
  nonroi = {r["kfold"]: r for r in csv.DictReader(open(OUT / "c2st_logit_corpus_nonroi_maskChoMI.csv"))}

  panels = [
      ("iv_c2st", back, "C2ST accuracy (full spectrum)"),
      ("iv_c2st_acc_nonroi_maskChoMI", nonroi, "C2ST accuracy (non-ROI, Cho/mI masked)"),
      ("iv_c2st_logit_gap", full, "logit gap (full spectrum)"),
      ("iv_c2st_logit_gap_nonroi_maskChoMI", nonroi, "logit gap (non-ROI, Cho/mI masked)"),
  ]
  ref_self = {"iv_c2st": 0.485, "iv_c2st_acc_nonroi_maskChoMI": 0.510,
              "iv_c2st_logit_gap": -0.03, "iv_c2st_logit_gap_nonroi_maskChoMI": 0.10}

  fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
  handles = {}
  for ax, (col, src, title) in zip(axes.flat, panels):
    pts = [(float(back[k]["ds_4met"]), float(r[col]), *family(r["arm_dir"]))
           for k, r in src.items() if k in back and r.get(col) not in ("", None)]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    for x, y, name, colr in pts:
      h, = ax.plot(x, y, "o", ms=5, color=colr, alpha=0.75)
      handles.setdefault(name, plt.Line2D([], [], marker="o", ls="", color=colr, label=name))
    ax.axhline(ref_self[col], color="#B03060", lw=1, ls=":")
    ax.text(0.99, ref_self[col], "REF_SELF", color="#B03060", fontsize=7,
            ha="right", va="bottom", transform=ax.get_yaxis_transform())
    rho_all = spearmanr(xs, ys).statistic
    comp = [(x, y) for x, y in zip(xs, ys) if x <= 0.16]
    rho_c = spearmanr(*zip(*comp)).statistic
    ax.set_title(f"{title}\nSpearman ρ all {rho_all:+.2f} / competitive {rho_c:+.2f}",
                 fontsize=9)
    ax.set_xlabel("downstream 4-met MAE (lower = better)", fontsize=8)
    ax.grid(color="#E3E3E3", lw=0.5)
  fig.legend(handles=list(handles.values()), fontsize=7, loc="upper center",
             ncol=len(handles) // 2 + 1, bbox_to_anchor=(0.5, 1.05))
  fig.savefig(OUT / "c2st_trends.png", dpi=150, facecolor="white", bbox_inches="tight")
  print(f"wrote {OUT/'c2st_trends.png'} ({len(back)} runs)")


if __name__ == "__main__":
  main()
