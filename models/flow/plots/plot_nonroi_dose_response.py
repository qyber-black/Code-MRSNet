# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Non-ROI texture dose-response: SIM + synthetic-only + blend50/50 + BigGABA-only.

ROI clean-locked (gray shaded, identical across all three); only non-ROI noise composition varies:
  green  = 0%  BigGABA (synthetic only, 5-76 = 0.1506)
  orange = 50% BigGABA (equal-std blend, 5-78 = 0.1468) ← sweet spot, ties physics
  red    = 100% BigGABA (pure replace, 5-77 = 0.1747 ~ no-flow)
Regenerated for samples 5/50/500/5000 with the run configs (narrow prior, dose 0.015 / blend β=0.5).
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
ROI_RANGES = [(-3.95, -3.65), (-3.35, -2.85), (-2.55, -1.80)]
ALPHA_REPLACE = 0.015  # 100% BigGABA dose
BETA_BLEND = 0.5       # 50/50 blend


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
  content = sim[idx]
  pf, _ = apply_synthetic_residual(content, prior.sample_synthetic_cfg(rng), rng)
  hp = highpass_np(bg[rng.integers(0, bg.shape[0])])

  # 0% (synthetic only): ROI=clean, non-ROI=physics fake
  syn = content.copy(); syn[:, nonroi] = pf[:, nonroi]

  # 100% (pure BigGABA, replace at dose ALPHA): ROI=clean, non-ROI=content + α·norm(BigGABA)
  seg100 = hp[:, nonroi]; seg100 = seg100 / (seg100.std() + 1e-8) * ALPHA_REPLACE
  bg100 = content.copy(); bg100[:, nonroi] = content[:, nonroi] + seg100

  # 50/50 BLEND (equal-std): non-ROI = content + renorm[(1-β)·synth + β·bg_to_s], total std = synth std
  synth_noise = pf[:, nonroi] - content[:, nonroi]
  s = synth_noise.std() + 1e-8
  bg_s = hp[:, nonroi] / (hp[:, nonroi].std() + 1e-8) * s
  mix = (1 - BETA_BLEND) * synth_noise + BETA_BLEND * bg_s
  mix = mix / (mix.std() + 1e-8) * s
  bl = content.copy(); bl[:, nonroi] = content[:, nonroi] + mix

  ax.plot(x, content[0], color="tab:blue", lw=0.7, alpha=0.4, label="SIM clean")
  ax.plot(x, syn[0],  color="tab:green",  lw=0.8, alpha=0.8, label="0% BigGABA = synthetic (5-76=0.151)")
  ax.plot(x, bl[0],   color="tab:orange", lw=0.8, alpha=0.85, label="50% BigGABA blend (5-78=0.147, ties physics)")
  ax.plot(x, bg100[0], color="tab:red",   lw=0.8, alpha=0.85, label="100% BigGABA replace (5-77=0.175 = no-flow)")
  for lo, hi in ROI_RANGES:
    ax.axvspan(-hi, -lo, color="gray", alpha=0.12)
  ax.set_xlim(4.5, 1.0); ax.set_title(f"sample idx {idx}  (gray=ROI clean-locked; only non-ROI noise composition varies)", fontsize=9)
  ax.legend(fontsize=7, loc="upper right"); ax.set_ylabel("a.u.")
axes[1, 0].set_xlabel("ppm"); axes[1, 1].set_xlabel("ppm")
fig.suptitle("Non-ROI noise dose-response: 0% / 50% / 100% BigGABA (ROI clean-locked, total non-ROI noise constant)", fontsize=11)
fig.tight_layout()
out = "flow_run/4096sobol_physics_nonroi_blend_2026-05-29/nonroi_dose_response.png"
fig.savefig(out, dpi=120); print("wrote", out)
