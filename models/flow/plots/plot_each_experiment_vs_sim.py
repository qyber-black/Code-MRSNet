# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One clean figure per experiment: SIM(blue) + that experiment's fake (2 lines only).

Experiments:
  physics      = physics-flow fake (best Flow, narrow prior)
  bridge       = learned Flow (bridge_cond.joblib, conditional coupling)
  inj_additive = physics fake + 0.5*highpass(BigGABA) in ROI (KFold_5-47)
  inj_clean    = physics*(1-roi) + (clean + 0.5*hp)*roi  (KFold_5-49, ~CycleGAN ROI)
Samples 5/50/500/5000, full spectrum 4.5-1.0 ppm, real channel.
"""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))  # repository root
import sys
import numpy as np
import joblib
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
BRIDGE = "flow_run/bridge_pair_2026-05-24/export/bridge_cond.joblib"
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
bridge = np.asarray(joblib.load(BRIDGE)[list(joblib.load(BRIDGE).keys())[0]])  # (N,1,2,L)
roi = roi_mask(L, invert=False).astype(np.float32)
prior = PhysicsPriorConfig(  # EXACT narrow config from physics_v1_narrow.summary.json
    phase0_limit=0.25, phase1_limit=0.12, shift_limit=4.0, gain_limit=0.10,
    line_broadening_sigma_min=0.3, line_broadening_sigma_max=3.0, baseline_knots=17,
    baseline_scale_min=0.005, baseline_scale_max=0.04,
    colored_noise_scale_min=0.005, colored_noise_scale_max=0.03,
    white_noise_scale_min=0.005, white_noise_scale_max=0.02)
ppm = np.linspace(-4.5, -1.0, L); x = -ppm

# precompute fakes per index (fixed rng for reproducibility)
rng = np.random.default_rng(0)
fakes = {"physics": {}, "bridge": {}, "inj_additive": {}, "inj_clean": {}}
for idx in INDICES:
  s = sim[idx]
  pf, _ = apply_synthetic_residual(s, prior.sample_synthetic_cfg(rng), rng)
  hp = highpass_np(bg[rng.integers(0, bg.shape[0])], KERNEL)
  fakes["physics"][idx] = pf
  fakes["bridge"][idx] = bridge[idx, 0]
  fakes["inj_additive"][idx] = pf + ALPHA * hp * roi[None, :]
  fakes["inj_clean"][idx] = pf * (1 - roi[None, :]) + (s + ALPHA * hp) * roi[None, :]

titles = {"physics": "physics-flow fake (best Flow)",
          "bridge": "bridge (learned Flow, conditional)",
          "inj_additive": "highpass(BigGABA) additive injection (5-47)",
          "inj_clean": "highpass(BigGABA) clean-anchor injection (5-49)"}
colors = {"physics": "tab:red", "bridge": "tab:green",
          "inj_additive": "tab:orange", "inj_clean": "tab:purple"}

for exp in fakes:
  fig, axes = plt.subplots(2, 2, figsize=(14, 6.5), sharex=True)
  for ax, idx in zip(axes.ravel(), INDICES):
    s = sim[idx]; f = fakes[exp][idx]
    l1 = float(np.mean(np.abs(f - s)))
    ax.plot(x, s[0], color="tab:blue", lw=1.0, label="SIM clean")
    ax.plot(x, f[0], color=colors[exp], lw=0.9, alpha=0.85, label=titles[exp].split(" (")[0])
    ax.set_xlim(4.5, 1.0)
    ax.set_title(f"sample idx {idx}   |fake-SIM| L1={l1:.4f}", fontsize=9)
    ax.legend(fontsize=8, loc="upper right"); ax.set_ylabel("a.u.")
  axes[1, 0].set_xlabel("ppm"); axes[1, 1].set_xlabel("ppm")
  fig.suptitle(f"{titles[exp]}  vs  SIM clean", fontsize=12)
  fig.tight_layout()
  out = f"flow_run/exp_{exp}_vs_sim.png"
  fig.savefig(out, dpi=120); print("wrote", out)
