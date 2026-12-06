# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Visualize static highpass(BigGABA) ROI injection on physics-flow (the falsified 5-46/47 lever).

SIM clean(blue) + physics-flow fake(red) + physics+alpha*highpass(BigGABA) in ROI(orange),
zoomed to the metabolite region so the injected real high-freq texture on the peaks is visible.
Additive mode, alpha=0.5, kernel=33 (= KFold_5-47 config).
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
L = 2048
ALPHA = 0.5
KERNEL = 33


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
                        benchmark_root="", biggaba_root=BG_ROOT,
                        want_basis=False, want_benchmark=False, want_difference=False,
                        want_paired_sim_on=False)
sim = route.sim_off            # (N,2,L) clean
bg = route.biggaba_off         # (M,2,L) real
print(f"sim={sim.shape}  biggaba={bg.shape}")

roi = roi_mask(L, invert=False).astype(np.float32)     # (L,) 1 on metabolite peaks
prior = PhysicsPriorConfig(line_broadening_sigma_max=3.0, gain_limit=0.10, baseline_scale_max=0.04)
rng = np.random.default_rng(0)
ppm = np.linspace(-4.5, -1.0, L); x = -ppm

fig, axes = plt.subplots(2, 2, figsize=(15, 7))
for ax, idx in zip(axes.ravel(), INDICES):
  s = sim[idx]                                            # (2,L)
  pf, _ = apply_synthetic_residual(s, prior.sample_synthetic_cfg(rng), rng)
  bsel = bg[rng.integers(0, bg.shape[0])]                 # a random BigGABA sample (2,L)
  hp = highpass_np(bsel, KERNEL)                          # (2,L) real high-freq texture
  inj = pf + ALPHA * hp * roi[None, :]                    # additive injection in ROI only
  ax.plot(x, s[0], color="tab:blue", lw=1.0, label="SIM clean")
  ax.plot(x, pf[0], color="tab:red", lw=0.8, alpha=0.65, label="physics fake")
  ax.plot(x, inj[0], color="tab:orange", lw=0.8, alpha=0.8, label=f"+{ALPHA}*highpass(BigGABA) in ROI")
  ax.set_xlim(3.4, 1.8)                                   # metabolite region zoom
  ax.set_title(f"sample idx {idx}  (ROI zoom 3.4-1.8 ppm)", fontsize=9)
  for p in (3.0, 2.35, 2.0):
    ax.axvline(p, color="gray", lw=0.5, alpha=0.4)
  ax.legend(fontsize=7, loc="upper right"); ax.set_ylabel("a.u.")
axes[1, 0].set_xlabel("ppm"); axes[1, 1].set_xlabel("ppm")
fig.suptitle("Static highpass(BigGABA) ROI injection (additive a=0.5, KFold_5-47, FALSIFIED) — real channel, ROI zoom", fontsize=11)
fig.tight_layout()
out = "flow_run/highpass_injection_roi.png"
fig.savefig(out, dpi=120)
print("wrote", out)
