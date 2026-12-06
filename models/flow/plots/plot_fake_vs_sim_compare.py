# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare learned-Flow (bridge, conditional) vs physics-Flow fake against clean SIM.

SIM(blue) + physics-flow fake(red, regenerated narrow prior) + bridge fake(green,
shipped bridge_cond.joblib, conditional coupling KFold_5-61) for the same samples.
Bridge joblib is order-preserved & 1:1 aligned with SIM (no keep-ratio selection).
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
from models.flow.config import DataConfig, PhysicsPriorConfig
from models.flow.data import load_sim_data, apply_synthetic_residual

SIM_PATH = (_REPO + "/data/sim-spectra/"
            "fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/"
            "megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
BRIDGE_JOBLIB = "flow_run/bridge_pair_2026-05-24/export/bridge_cond.joblib"
INDICES = [5, 50, 500, 5000]
L = 2048

prior = PhysicsPriorConfig(
    phase0_limit=0.25, phase1_limit=0.12, shift_limit=4.0, gain_limit=0.10,
    line_broadening_sigma_min=0.3, line_broadening_sigma_max=3.0, baseline_knots=17,
    baseline_scale_min=0.005, baseline_scale_max=0.04,
    colored_noise_scale_min=0.005, colored_noise_scale_max=0.03,
    white_noise_scale_min=0.005, white_noise_scale_max=0.02,
)

cfg = DataConfig(sim_path=SIM_PATH, biggaba_root="/dev/null", benchmark_path="",
                 mode="off", target_spec_len=L, sim_data="clean", val_ratio=0.0, val_seed=0)
print("loading clean SIM ...")
sim_clean, conc, _ = load_sim_data(cfg, normalise=True, force_clean=True)

bd = joblib.load(BRIDGE_JOBLIB)
key = list(bd.keys())[0]
bridge = np.asarray(bd[key])           # (N,1,2,L)
print(f"bridge joblib key={key} shape={bridge.shape}  sim shape={sim_clean.shape}")

ppm = np.linspace(-4.5, -1.0, L)
x = -ppm
rng = np.random.default_rng(0)

fig, axes = plt.subplots(2, 2, figsize=(15, 7), sharex=True)
for ax, idx in zip(axes.ravel(), INDICES):
  sim = sim_clean[idx]                                  # (2,L)
  pf, _ = apply_synthetic_residual(sim, prior.sample_synthetic_cfg(rng), rng)
  bf = bridge[idx, 0]                                   # (2,L)
  ax.plot(x, sim[0], color="tab:blue", lw=0.9, label="SIM clean")
  ax.plot(x, pf[0], color="tab:red", lw=0.8, alpha=0.7, label="physics-flow fake")
  ax.plot(x, bf[0], color="tab:green", lw=0.8, alpha=0.7, label="bridge (learned) fake")
  l1p = float(np.mean(np.abs(pf - sim)))
  l1b = float(np.mean(np.abs(bf - sim)))
  ax.set_title(f"sample idx {idx}   |phys-SIM|={l1p:.4f}   |bridge-SIM|={l1b:.4f}", fontsize=9)
  ax.set_xlim(4.5, 1.0)
  for p in (3.0, 2.35, 2.0):
    ax.axvline(p, color="gray", lw=0.5, alpha=0.4)
  ax.legend(fontsize=8, loc="upper right")
  ax.set_ylabel("a.u.")
axes[1, 0].set_xlabel("ppm"); axes[1, 1].set_xlabel("ppm")
fig.suptitle("Learned Flow (bridge_cond, green) vs physics-Flow (red) vs clean SIM (blue) — real channel", fontsize=12)
fig.tight_layout()
out = "flow_run/fake_vs_sim_bridge_vs_physics.png"
fig.savefig(out, dpi=120)
print("wrote", out)
