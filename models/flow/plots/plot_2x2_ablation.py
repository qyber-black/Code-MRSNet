# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""2x2 ablation: ROI{physics,clean-lock} x non-ROI{synthetic,50/50 blend}, 5-fold (narrow prior, keep0.2).

Left  panel: 4-met bar chart with error bars; refs = no-flow (top) and CycleGAN (bottom) dashed lines.
Right panel: per-metabolite grouped bars (Cr/GABA/Gln/Glu) -> shows Cr is the driver in the
              no-lock + blend corner (Cr=0.194 vs ~0.170 elsewhere).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 5-fold results, narrow prior, keep0.2, same caeq_fc/200ep config:
CELLS = [
    # (label, 4met_mean, 4met_std, Cr, GABA, Gln, Glu, kfold)
    ("ROI physics\nnon-ROI synth\n(physics narrow)", 0.14755, 0.00545, 0.170, 0.114, 0.144, 0.163, "5-35"),
    ("ROI physics\nnon-ROI blend50\n(NEW no-lock)",  0.15357, 0.00397, 0.194, 0.108, 0.151, 0.161, "5-79"),
    ("ROI clean-lock\nnon-ROI synth\n(clean-lock)",  0.15055, 0.00640, 0.171, 0.106, 0.175, 0.150, "5-76"),
    ("ROI clean-lock\nnon-ROI blend50\n(blend-lock)", 0.14681, 0.00479, 0.171, 0.111, 0.163, 0.143, "5-78"),
]
NO_FLOW = 0.17362
CYCLEGAN = 0.14330
labels = [c[0] for c in CELLS]
fourmet = np.array([c[1] for c in CELLS])
err     = np.array([c[2] for c in CELLS])
colors = ["tab:blue", "tab:red", "tab:green", "tab:purple"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 1.4]})

# Left: 4-met
ax = axes[0]
x = np.arange(len(CELLS))
bars = ax.bar(x, fourmet, yerr=err, capsize=5, color=colors, alpha=0.85, edgecolor="black")
for i, (m, s, c) in enumerate(zip(fourmet, err, [c[7] for c in CELLS])):
  ax.text(i, m + s + 0.0015, f"{m:.4f}\n±{s:.4f}\n({c})", ha="center", va="bottom", fontsize=8)
ax.axhline(NO_FLOW, color="gray", lw=1, ls="--", alpha=0.7); ax.text(len(CELLS)-0.5, NO_FLOW+0.0005, f"no-flow {NO_FLOW}", fontsize=8, color="gray", ha="right")
ax.axhline(CYCLEGAN, color="darkorange", lw=1, ls="--", alpha=0.7); ax.text(len(CELLS)-0.5, CYCLEGAN-0.0015, f"CycleGAN {CYCLEGAN}", fontsize=8, color="darkorange", ha="right")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("4-met max MAE (5-fold)")
ax.set_title("2x2 ablation: 4-met aggregate", fontsize=10)
ax.set_ylim(0.135, 0.185)
ax.grid(axis="y", alpha=0.3)

# Right: per-metabolite
ax2 = axes[1]
mets = ["Cr", "GABA", "Gln", "Glu"]
permet = np.array([[c[3], c[4], c[5], c[6]] for c in CELLS])   # (4 cells, 4 mets)
w = 0.2; xm = np.arange(len(mets))
for i in range(4):
  ax2.bar(xm + (i - 1.5) * w, permet[i], width=w, color=colors[i], alpha=0.85,
          edgecolor="black", label=labels[i].replace("\n", " / "))
ax2.set_xticks(xm); ax2.set_xticklabels(mets, fontsize=10)
ax2.set_ylabel("per-met MAE (5-fold)")
ax2.set_title("Per-metabolite breakdown — Cr drives the no-lock+blend regression", fontsize=10)
ax2.legend(fontsize=7, loc="upper right")
ax2.grid(axis="y", alpha=0.3)
# annotate the Cr outlier
for i in range(4):
  ax2.text(xm[0] + (i - 1.5) * w, permet[i, 0] + 0.003, f"{permet[i,0]:.3f}", ha="center", fontsize=7,
           color=("red" if i == 1 else "black"), weight=("bold" if i == 1 else "normal"))

fig.suptitle("Non-ROI BigGABA in Flow: 2x2 ablation closes (5-fold, narrow prior, keep0.2)", fontsize=11)
fig.tight_layout()
out = "flow_run/4096sobol_physics_nonroi_blend_nolock_2026-05-31/ablation_2x2.png"
fig.savefig(out, dpi=130); print("wrote", out)
