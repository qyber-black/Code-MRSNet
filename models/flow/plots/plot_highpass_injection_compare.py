# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare additive vs clean-anchor highpass(BigGABA) ROI injection on physics-flow.

ROI zoom. Per sample:
  blue   = SIM clean
  red    = physics fake (faint reference)
  orange = ADDITIVE:      physics_fake + a*highpass(BigGABA)*roi        (KFold_5-47)
  green  = CLEAN-ANCHOR:  physics_fake*(1-roi) + (clean + a*hp)*roi     (KFold_5-49, ~CycleGAN ROI formula)
Both FALSIFIED (5-47=0.152, 5-49=0.168 vs physics 0.147).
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
from models.flow.data import apply_synthetic_residual, roi_mask
from mrsnet.generative_data import load_route_data

SIM_PATH = (_REPO + "/data/sim-spectra/"
            "fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/"
            "megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
BG_ROOT = _REPO + "/data/data-biggaba/processed_big_gaba"
INDICES = [5, 50, 500, 5000]
L = 2048; ALPHA = 0.5; KERNEL = 33


def highpass_np(x, k):
  k = max(3, int(k) | 1); pad = k // 2
  kern = np.ones(k, dtype=np.float32) / float(k)
  flat = x.reshape(-1, x.shape[-1]).astype(np.float32)
  sm = np.empty_like(flat)
  for i in range(flat.shape[0]):
    sm[i] = np.convolve(np.pad(flat[i], (pad, pad), mode="reflect"), kern, mode="valid")
  return (x - sm.reshape(x.shape)).astype(np.float32)


print("loading SIM + BigGABA ...")
route = load_route_data(sim_path=SIM_PATH, mode="off", target_len=L, force_clean=True,
                        benchmark_root="", biggaba_root=BG_ROOT, want_basis=False,
                        want_benchmark=False, want_difference=False, want_paired_sim_on=False)
sim = route.sim_off; bg = route.biggaba_off
print(f"sim={sim.shape}  biggaba={bg.shape}")

roi = roi_mask(L, invert=False).astype(np.float32)
prior = PhysicsPriorConfig(line_broadening_sigma_max=3.0, gain_limit=0.10, baseline_scale_max=0.04)
rng = np.random.default_rng(0)
ppm = np.linspace(-4.5, -1.0, L); x = -ppm

fig, axes = plt.subplots(2, 2, figsize=(15, 7))
for ax, idx in zip(axes.ravel(), INDICES):
  s = sim[idx]
  pf, _ = apply_synthetic_residual(s, prior.sample_synthetic_cfg(rng), rng)
  hp = highpass_np(bg[rng.integers(0, bg.shape[0])], KERNEL)
  additive = pf + ALPHA * hp * roi[None, :]
  clean_anchor = pf * (1 - roi[None, :]) + (s + ALPHA * hp) * roi[None, :]
  ax.plot(x, s[0], color="tab:blue", lw=1.0, label="SIM clean")
  ax.plot(x, pf[0], color="tab:red", lw=0.7, alpha=0.4, label="physics fake")
  ax.plot(x, additive[0], color="tab:orange", lw=0.8, alpha=0.7, label="additive (5-47)")
  ax.plot(x, clean_anchor[0], color="tab:green", lw=0.8, alpha=0.8, label="clean-anchor (5-49, ~CycleGAN)")
  ax.set_xlim(4.5, 1.0)
  ax.set_title(f"sample idx {idx}  (full spectrum 4.5-1.0 ppm; shaded = ROI injection windows)", fontsize=9)
  for lo, hi in [(2.8, 3.2), (3.6, 3.9), (1.8, 2.2), (2.1, 2.4)]:
    ax.axvspan(lo, hi, color="gray", alpha=0.12)
  ax.legend(fontsize=7, loc="upper right"); ax.set_ylabel("a.u.")
axes[1, 0].set_xlabel("ppm"); axes[1, 1].set_xlabel("ppm")
fig.suptitle("highpass(BigGABA) ROI injection: additive vs clean-anchor (a=0.5) — both FALSIFIED vs physics 0.147", fontsize=11)
fig.tight_layout()
out = "flow_run/highpass_injection_compare.png"
fig.savefig(out, dpi=120); print("wrote", out)
