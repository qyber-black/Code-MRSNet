# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Plot physics-flow (best Flow = physics_v1_narrow) fake vs clean SIM for chosen samples.

Faithful to the shipped export: same sim_path, same narrow PhysicsPriorConfig
(from physics_v1_narrow.summary.json), fake = apply_synthetic_residual(clean SIM).
Regenerated for the exact requested indices (the shipped joblib applies keep_ratio=0.2
selection, so most stored entries are clean pass-through; regenerating shows the
transformation on every requested sample).
"""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))  # repository root
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from models.flow.config import DataConfig, PhysicsPriorConfig
from models.flow.data import load_sim_data, apply_synthetic_residual

SIM_PATH = (_REPO + "/data/sim-spectra/"
            "fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/"
            "megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
INDICES = [5, 50, 500, 5000]
L = 2048

# narrow prior — exact values from physics_v1_narrow.summary.json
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
print(f"sim_clean shape={sim_clean.shape}")

ppm = np.linspace(-4.5, -1.0, L)          # data ppm axis
x = -ppm                                  # display as positive ppm (4.5 .. 1.0)
rng = np.random.default_rng(0)

fig, axes = plt.subplots(2, 2, figsize=(15, 7), sharex=True)
for ax, idx in zip(axes.ravel(), INDICES):
  sim = sim_clean[idx]                              # (2, L)
  synth_cfg = prior.sample_synthetic_cfg(rng)
  fake, resid = apply_synthetic_residual(sim, synth_cfg, rng)   # (2, L)
  # real channel (channel 0) = absorption-style spectrum
  ax.plot(x, sim[0], color="tab:blue", lw=0.9, label="SIM clean (ch0)")
  ax.plot(x, fake[0], color="tab:red", lw=0.9, alpha=0.8, label="physics-flow fake (ch0)")
  l1 = float(np.mean(np.abs(fake - sim)))
  ax.set_title(f"sample idx {idx}   |fake-SIM| L1={l1:.4f}   "
               f"(σ_lb={synth_cfg.line_broadening_sigma_max:.1f}, "
               f"white={synth_cfg.white_noise_scale:.3f}, col={synth_cfg.colored_noise_scale:.3f})",
               fontsize=9)
  ax.set_xlim(4.5, 1.0)
  for p, name in [(3.0, "Cr/GABA"), (2.0, "NAA"), (2.35, "Glu/Gln")]:
    ax.axvline(p, color="gray", lw=0.5, alpha=0.4)
  ax.legend(fontsize=8, loc="upper right")
  ax.set_ylabel("a.u.")
axes[1, 0].set_xlabel("ppm"); axes[1, 1].set_xlabel("ppm")
fig.suptitle("physics-flow (best Flow, physics_v1_narrow) fake vs clean SIM — real channel", fontsize=12)
fig.tight_layout()
out = "flow_run/fake_vs_sim_physics_narrow.png"
fig.savefig(out, dpi=120)
print("wrote", out)
