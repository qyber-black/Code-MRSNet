# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

# models/cfm/analysis/plot_cfm_spectra.py - visual check of the CFM lambda-ladder exports
#
# For a few SIM sample indices, overlay clean SIM vs CFM candidates (lam 0 / 30),
# the envelope-only standing candidate, and one real BigGABA donor for reference.
# Real channel only (channel 0); ppm axis is the internal negative convention
# linspace(-4.5, -1.0, 2048). One figure per sample + one mean-spectrum figure.
#
#   python -m models.cfm.analysis.plot_cfm_spectra \
#       --out-dir outputs/cfm/figures [--indices 0 1234 5678] [--n 4]

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models.cfm.data import ROOT, load_candidate, load_real_donors, load_sim, renorm

PPM = np.linspace(-4.5, -1.0, 2048)
ROI_BANDS = [(-3.95, -3.65), (-3.35, -2.85), (-2.55, -1.80)]

ARMS = {
    "CFM lam=0 (pure transport)": ROOT / "outputs/cfm/cand_cfm_lam0_s1.joblib",
    "CFM lam=30 (max guidance)": ROOT / "outputs/cfm/cand_cfm_lam30_s1.joblib",
    "envelope-only s1 (standing cand.)": ROOT / "outputs/realism/cand_envonly_s1.joblib",
}


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out-dir", default="outputs/cfm/figures")
  ap.add_argument("--indices", type=int, nargs="*", default=None)
  ap.add_argument("--n", type=int, default=4, help="number of samples if --indices not given")
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()

  sim = renorm(load_sim())
  cands = {name: load_candidate(p) for name, p in ARMS.items() if p.exists()}
  donors = load_real_donors()

  idx = (np.array(args.indices) if args.indices
         else np.random.default_rng(args.seed).choice(len(sim), args.n, replace=False))
  out = Path(args.out_dir)
  out.mkdir(parents=True, exist_ok=True)

  colors = {"CFM lam=0 (pure transport)": "tab:red",
            "CFM lam=30 (max guidance)": "tab:orange",
            "envelope-only s1 (standing cand.)": "tab:green"}

  for i in idx:
    fig, axes = plt.subplots(len(cands) + 1, 1, figsize=(11, 2.6 * (len(cands) + 1)),
                             sharex=True)
    axes[0].plot(PPM, donors[i % len(donors)][0], color="0.4", lw=0.8)
    axes[0].set_title(f"real BigGABA donor #{i % len(donors)} (reference, unpaired)")
    for ax, (name, cand) in zip(axes[1:], cands.items()):
      ax.plot(PPM, sim[i][0], color="tab:blue", lw=0.8, label="clean SIM")
      ax.plot(PPM, cand[i][0], color=colors[name], lw=0.8, label=name)
      ax.set_title(f"sample {i}: {name}")
      ax.legend(loc="upper left", fontsize=8)
    for ax in axes:
      for lo, hi in ROI_BANDS:
        ax.axvspan(lo, hi, color="0.85", zorder=0)
      ax.set_xlim(-4.5, -1.0)
    axes[-1].set_xlabel("ppm (internal negative axis)")
    fig.tight_layout()
    f = out / f"cfm_sample_{i}.png"
    fig.savefig(f, dpi=130)
    plt.close(fig)
    print(f"wrote {f}")

  # mean spectra: where does the population land?
  fig, ax = plt.subplots(figsize=(11, 4))
  ax.plot(PPM, sim[:, 0].mean(0), color="tab:blue", lw=1.0, label="clean SIM mean")
  ax.plot(PPM, donors[:, 0].mean(0), color="0.3", lw=1.0, label="real donor mean")
  for name, cand in cands.items():
    ax.plot(PPM, cand[:, 0].mean(0), color=colors[name], lw=1.0, label=name + " mean")
  for lo, hi in ROI_BANDS:
    ax.axvspan(lo, hi, color="0.9", zorder=0)
  ax.set_xlim(-4.5, -1.0)
  ax.set_xlabel("ppm (internal negative axis)")
  ax.legend(fontsize=8)
  ax.set_title("population mean, real channel")
  fig.tight_layout()
  f = out / "cfm_mean_spectra.png"
  fig.savefig(f, dpi=130)
  plt.close(fig)
  print(f"wrote {f}")


if __name__ == "__main__":
  main()
