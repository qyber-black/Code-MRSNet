# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare non-ROI texture: synthetic noise (clean-lock) vs real BigGABA, both with ROI clean-locked.

SIM(blue) + synthetic-non-ROI clean-lock(green, 5-76=0.1506) + BigGABA-non-ROI(red, 5-77=0.1747).
ROI shaded. ROI is identical (both clean-locked); the ONLY difference is the non-ROI baseline texture.
Regenerated for samples 5/50/500/5000 with the exact run configs.
"""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))  # repository root
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from models.flow.config import PhysicsPriorConfig
from models.flow.data import apply_synthetic_residual
from mrsnet.generative_data import load_route_data

SIM_PATH = (_REPO + "/data/sim-spectra/"
            "fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/"
            "megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
BG_ROOT = _REPO + "/data/data-biggaba/processed_big_gaba"
INDICES = [5, 50, 500, 5000]
L = 2048
ROI_RANGES = [(-3.95, -3.65), (-3.35, -2.85), (-2.55, -1.80)]  # CycleGAN ROI
NONROI_ALPHA = 0.015


def highpass_np(x, k=33):
  pad = k // 2; ker = np.ones(k, dtype=np.float32) / k
  f = x.reshape(-1, x.shape[-1]).astype(np.float32); sm = np.empty_like(f)
  for i in range(f.shape[0]):
    sm[i] = np.convolve(np.pad(f[i], (pad, pad), "reflect"), ker, "valid")
  return (x - sm.reshape(x.shape)).astype(np.float32)


print("loading SIM + BigGABA ...")
route = load_route_data(sim_path=SIM_PATH, mode="off", target_len=L, force_clean=True,
                        benchmark_root="", biggaba_root=BG_ROOT, want_basis=False,
                        want_benchmark=False, want_difference=False, want_paired_sim_on=False)
sim = route.sim_off; bg = route.biggaba_off

ppm = np.linspace(-4.5, -1.0, L); x = -ppm
roi = np.zeros(L, bool)
for lo, hi in ROI_RANGES:
  roi |= (ppm >= lo) & (ppm <= hi)
nonroi = ~roi
prior = PhysicsPriorConfig(phase0_limit=0.25, phase1_limit=0.12, shift_limit=4.0, gain_limit=0.10,
                           line_broadening_sigma_min=0.3, line_broadening_sigma_max=3.0, baseline_knots=17,
                           baseline_scale_min=0.005, baseline_scale_max=0.04,
                           colored_noise_scale_min=0.005, colored_noise_scale_max=0.03,
                           white_noise_scale_min=0.005, white_noise_scale_max=0.02)
rng = np.random.default_rng(0)

fig, axes = plt.subplots(2, 2, figsize=(15, 7), sharex=True)
for ax, idx in zip(axes.ravel(), INDICES):
  content = sim[idx]                                   # (2,L) clean (proxy for physics content)
  pf, _ = apply_synthetic_residual(content, prior.sample_synthetic_cfg(rng), rng)
  # synthetic clean-lock: ROI=clean content, non-ROI=physics fake (content+synthetic noise)
  syn = content.copy(); syn[:, nonroi] = pf[:, nonroi]
  # BigGABA non-ROI: ROI=clean content, non-ROI=content + dose-matched BigGABA highpass
  hp = highpass_np(bg[rng.integers(0, bg.shape[0])])
  seg = hp[:, nonroi]; seg = seg / (seg.std() + 1e-8) * NONROI_ALPHA
  bgf = content.copy(); bgf[:, nonroi] = content[:, nonroi] + seg
  ax.plot(x, content[0], color="tab:blue", lw=0.8, alpha=0.5, label="SIM clean")
  ax.plot(x, syn[0], color="tab:green", lw=0.8, alpha=0.8, label="synthetic non-ROI (5-76=0.151)")
  ax.plot(x, bgf[0], color="tab:red", lw=0.8, alpha=0.8, label="BigGABA non-ROI (5-77=0.175)")
  for lo, hi in ROI_RANGES:
    ax.axvspan(-hi, -lo, color="gray", alpha=0.12)
  ax.set_xlim(4.5, 1.0); ax.set_title(f"sample idx {idx}  (gray=ROI clean-locked; diff is in non-ROI baseline)", fontsize=9)
  ax.legend(fontsize=7, loc="upper right"); ax.set_ylabel("a.u.")
axes[1, 0].set_xlabel("ppm"); axes[1, 1].set_xlabel("ppm")
fig.suptitle("Non-ROI texture: synthetic noise (0.151) vs real BigGABA (0.175≈no-flow) — ROI identical, only non-ROI differs", fontsize=11)
fig.tight_layout()
out = "flow_run/4096sobol_physics_nonroi_biggaba_2026-05-29/nonroi_synthetic_vs_biggaba.png"
fig.savefig(out, dpi=120); print("wrote", out)
