# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""2x2 ablation spectra: per sample, overlay SIM + 4 config fakes.

Configs (color-matched to ablation bar chart):
  blue   = ROI physics + non-ROI synth   (physics narrow 5-35 = 0.1476)
  red    = ROI physics + non-ROI blend50 (NO-LOCK     5-79 = 0.1536) ← worst (Cr-driven)
  green  = ROI clean   + non-ROI synth   (clean-lock  5-76 = 0.1506)
  purple = ROI clean   + non-ROI blend50 (blend-lock  5-78 = 0.1468) ← best, ties physics
Same rng order for fair comparison; ROI shaded gray.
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
BETA = 0.5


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

fig, axes = plt.subplots(2, 2, figsize=(15, 7.5), sharex=True)
for ax, idx in zip(axes.ravel(), INDICES):
  content = sim[idx]                          # (2,L)
  pf, _ = apply_synthetic_residual(content, prior.sample_synthetic_cfg(rng), rng)
  hp = highpass_np(bg[rng.integers(0, bg.shape[0])])

  # 1) physics narrow: full physics fake
  f_phys = pf.copy()

  # 2) no-lock blend: ROI=physics, non-ROI replaced by content + equalstd((1-b)*synth + b*BigGABA)
  synth_n = pf[:, nonroi] - content[:, nonroi]
  s = synth_n.std() + 1e-8
  bg_s = hp[:, nonroi] / (hp[:, nonroi].std() + 1e-8) * s
  mix = (1 - BETA) * synth_n + BETA * bg_s; mix = mix / (mix.std() + 1e-8) * s
  f_nolock = pf.copy(); f_nolock[:, nonroi] = content[:, nonroi] + mix

  # 3) clean-lock: ROI=content (clean), non-ROI=physics fake (synth)
  f_lock = content.copy(); f_lock[:, nonroi] = pf[:, nonroi]

  # 4) blend-lock: ROI=content, non-ROI=content + equalstd blend
  f_blendlock = content.copy(); f_blendlock[:, nonroi] = content[:, nonroi] + mix

  ax.plot(x, content[0], color="black", lw=0.6, alpha=0.35, label="SIM clean")
  ax.plot(x, f_phys[0],      color="tab:blue",   lw=0.8, alpha=0.75, label="physics narrow (5-35=0.148)")
  ax.plot(x, f_nolock[0],    color="tab:red",    lw=0.8, alpha=0.75, label="no-lock+blend (5-79=0.154)")
  ax.plot(x, f_lock[0],      color="tab:green",  lw=0.8, alpha=0.75, label="clean-lock (5-76=0.151)")
  ax.plot(x, f_blendlock[0], color="tab:purple", lw=0.8, alpha=0.85, label="blend-lock (5-78=0.147)")
  for lo, hi in ROI_RANGES:
    ax.axvspan(-hi, -lo, color="gray", alpha=0.10)
  ax.set_xlim(4.5, 1.0); ax.set_title(f"sample idx {idx}  (gray=ROI)", fontsize=9)
  ax.legend(fontsize=7, loc="upper right"); ax.set_ylabel("a.u.")
axes[1, 0].set_xlabel("ppm"); axes[1, 1].set_xlabel("ppm")
fig.suptitle("2x2 ablation spectra: physics(blue) / no-lock+blend(red) / clean-lock(green) / blend-lock(purple) vs SIM(black)", fontsize=11)
fig.tight_layout()
out = "flow_run/4096sobol_physics_nonroi_blend_nolock_2026-05-31/ablation_2x2_spectra.png"
fig.savefig(out, dpi=130); print("wrote", out)
