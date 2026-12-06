#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Visualise the per-sample real-baseline construction vs SIM / mean-template / Probe T.
Real (absorption) channel, ppm axis, ROI windows shaded."""
from __future__ import annotations
import sys
from pathlib import Path
import joblib, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from mrsnet import dataset  # noqa: E402

L = 2048
PPM = np.linspace(-4.5, -1.0, L)
PPMPOS = -PPM
ROI = [(3.65, 3.95), (2.85, 3.35), (1.80, 2.55)]
SIM_PATH = ("data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/"
            "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
PS  = ROOT / "outputs/cycle_gan_run/cyc_5met_4096sobol_per_sample_baseline_off/per_sample_baseline_off.joblib"
MEAN= ROOT / "models/cyclegan/GAN_check/phase1_wave3/template_only_off.joblib"
PT  = ROOT / "outputs/cycle_gan_run/cyc_5met_4096sobol_roi_noise_inject_off_seed123/cyc_5met_4096sobol_roi_noise_inject_off_seed123_off.joblib"


def load(p):
  d = joblib.load(p); return np.asarray(d[list(d.keys())[0]], dtype=np.float32)[:, 0]  # (N,2,L)


def shade(ax):
  for lo, hi in ROI:
    ax.axvspan(lo, hi, color="0.85", alpha=0.6, zorder=0)


def main():
  ds = dataset.Dataset.load(str(ROOT / SIM_PATH), force_clean=True)
  sim = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=["edit_off"],
                  datatype=["real", "imaginary"], normalise=True,
                  export_concentrations=False, verbose=0)[0][:, 0]  # (N,2,L)
  ps, mean, pt = load(PS), load(MEAN), load(PT)
  ch = 0  # real / absorption
  idxs = [0, 2000, 5000]

  fig, axes = plt.subplots(3, 2, figsize=(15, 11))

  # Row 1: three examples, SIM vs per-sample fake (shows different real baselines)
  for ax, i in zip(axes[0], idxs[:2]):
    shade(ax)
    ax.plot(PPMPOS, sim[i, ch], color="tab:blue", lw=0.8, label="SIM (clean)")
    ax.plot(PPMPOS, ps[i, ch], color="tab:red", lw=0.8, label="per-sample fake")
    ax.set_title(f"example #{i}: SIM vs per-sample  (shaded = ROI/metabolite windows)")
    ax.set_xlim(4.5, 1.0); ax.set_xlabel("ppm"); ax.legend(fontsize=8)

  # Row 2 left: non-ROI baseline diversity across per-sample draws
  ax = axes[1, 0]; shade(ax)
  for i, c in zip([0, 2000, 5000, 8000], ["tab:red", "tab:orange", "tab:green", "tab:purple"]):
    ax.plot(PPMPOS, ps[i, ch], lw=0.7, color=c, alpha=0.85, label=f"#{i}")
  ax.set_title("per-sample fakes (4 draws): non-ROI baseline VARIES per spectrum")
  ax.set_xlim(4.5, 1.0); ax.set_xlabel("ppm"); ax.legend(fontsize=8)

  # Row 2 right: mean-template fakes (fixed baseline)
  ax = axes[1, 1]; shade(ax)
  for i, c in zip([0, 2000, 5000, 8000], ["tab:red", "tab:orange", "tab:green", "tab:purple"]):
    ax.plot(PPMPOS, mean[i, ch], lw=0.7, color=c, alpha=0.85, label=f"#{i}")
  ax.set_title("mean-template fakes (4 draws): non-ROI baseline is the SAME fixed curve")
  ax.set_xlim(4.5, 1.0); ax.set_xlabel("ppm"); ax.legend(fontsize=8)

  # Row 3: one example, all four overlaid (real, then imag)
  i = idxs[0]
  for ax, cc, name in zip(axes[2], [0, 1], ["real (absorption)", "imag (dispersion)"]):
    shade(ax)
    ax.plot(PPMPOS, sim[i, cc], color="tab:blue", lw=0.9, label="SIM")
    ax.plot(PPMPOS, pt[i, cc], color="tab:green", lw=0.9, label="Probe T (learned G)")
    ax.plot(PPMPOS, mean[i, cc], color="0.4", lw=0.9, ls="--", label="mean-template")
    ax.plot(PPMPOS, ps[i, cc], color="tab:red", lw=0.9, label="per-sample")
    ax.set_title(f"example #{i}: {name} channel, all constructions")
    ax.set_xlim(4.5, 1.0); ax.set_xlabel("ppm"); ax.legend(fontsize=8)

  fig.suptitle("Per-sample real-baseline construction  (ROI = SIM peaks + texture;  non-ROI = each real spectrum's own baseline)",
               fontsize=13)
  fig.tight_layout(rect=[0, 0, 1, 0.98])
  out = ROOT / "models/cyclegan/GAN_check/phase2_prebaseline/per_sample_spectra.png"
  fig.savefig(out, dpi=110, bbox_inches="tight")
  print(f"saved {out}")


if __name__ == "__main__":
  main()
