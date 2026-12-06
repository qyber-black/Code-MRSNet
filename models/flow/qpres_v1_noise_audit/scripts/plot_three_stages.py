# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""qpres_v1 OFF: SIM clean vs SIM noisy vs flow fake — with correct ppm resampling."""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/tmp/qpres_v1_demo")
OUT.mkdir(parents=True, exist_ok=True)

SIM_DIR = _REPO + "/data/sim-spectra/fid-a-2d_2000_2048/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/random/1.0-adc_normal-0.0-0.03/10000-1"
SIM_CLEAN = f"{SIM_DIR}/spectra_clean.joblib"
SIM_NOISY = f"{SIM_DIR}/spectra_noisy.joblib"
FAKE = _REPO + "/GAN_check/qpres_v1/qpres_v1_off_noisy.joblib"

LEN = 2048
HIGH_PPM = -4.5  # flow window (negative-ppm convention)
LOW_PPM = -1.0
GRID = np.linspace(HIGH_PPM, LOW_PPM, LEN, dtype=np.float32)
PPM_DISPLAY = -GRID  # 1.0 .. 4.5 for plotting


def per_sample_max_norm_2ch(arr_2ch):
  s = np.max(np.abs(arr_2ch))
  return arr_2ch / s if s > 1e-9 else arr_2ch


def load_sim_2ch_resampled(path):
  """Resample each Spectrum to the [-4.5, -1.0] window at LEN points and per-sample max-norm."""
  spectra = joblib.load(path)
  out = np.zeros((len(spectra), 2, LEN), dtype=np.float32)
  for i, d in enumerate(spectra):
    spec_complex, ppm = d["edit_off"].get_f()
    if ppm[0] > ppm[-1]:
      ppm = ppm[::-1]
      spec_complex = spec_complex[::-1]
    re = np.interp(GRID, ppm, spec_complex.real).astype(np.float32)
    im = np.interp(GRID, ppm, spec_complex.imag).astype(np.float32)
    two = np.stack([re, im], axis=0)
    out[i] = per_sample_max_norm_2ch(two)
  return out


print("loading SIM clean ...")
sim_clean = load_sim_2ch_resampled(SIM_CLEAN)
print("loading SIM noisy ...")
sim_noisy = load_sim_2ch_resampled(SIM_NOISY)

fake_obj = joblib.load(FAKE)
fake = np.asarray(fake_obj["edit_off"] if isinstance(fake_obj, dict) else fake_obj)
if fake.ndim == 4:
  fake = fake[:, 0]
# fake is already exported with per-sample max-norm convention (joblib_shape lined up)
print("clean:", sim_clean.shape, "noisy:", sim_noisy.shape, "fake:", fake.shape)

rng = np.random.default_rng(7)
n = 4
idx = rng.choice(fake.shape[0], size=n, replace=False)


def setup_ax(a):
  a.invert_xaxis(); a.set_xlim(4.2, 0.5); a.grid(alpha=0.3); a.set_yticks([])


# === Figure 1: 3-column grid ===
fig, axes = plt.subplots(n, 3, figsize=(13, 2.4 * n), sharex=True)
for r, i in enumerate(idx):
  axes[r, 0].plot(PPM_DISPLAY, sim_clean[i, 0], color="#4c72b0", lw=0.85)
  axes[r, 1].plot(PPM_DISPLAY, sim_noisy[i, 0], color="#1f77b4", lw=0.7)
  axes[r, 2].plot(PPM_DISPLAY, fake[i, 0], color="#d62728", lw=0.85)
  axes[r, 0].set_ylabel(f"idx {i}", fontsize=9)
  if r == 0:
    axes[r, 0].set_title("SIM clean (pristine)")
    axes[r, 1].set_title("SIM noisy (flow input)")
    axes[r, 2].set_title("qpres_v1 fake (flow output)")
  for a in axes[r]:
    setup_ax(a)
for a in axes[-1]:
  a.set_xlabel("ppm")
fig.suptitle("Same sample at three stages — clean → noisy → flow fake (real ch, resampled to [-4.5,-1.0])", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "qpres_v1_three_grid.png", dpi=140)
plt.close(fig)

# === Figure 2: overlay ===
i = idx[0]
fig, ax = plt.subplots(1, 1, figsize=(11, 4.2))
ax.plot(PPM_DISPLAY, sim_clean[i, 0], color="#4c72b0", lw=1.0, label="SIM clean", alpha=0.9)
ax.plot(PPM_DISPLAY, sim_noisy[i, 0], color="#1f77b4", lw=0.7, label="SIM noisy", alpha=0.55)
ax.plot(PPM_DISPLAY, fake[i, 0], color="#d62728", lw=0.95, label="qpres_v1 fake", alpha=0.85)
setup_ax(ax)
ax.set_xlabel("ppm")
ax.set_title(f"Overlay clean / noisy / fake — sample idx {i}")
for x, name in [(2.01, "NAA"), (3.03, "Cr/GABA"), (2.35, "Glu/Gln")]:
  ax.axvline(x, color="#555", alpha=0.25, lw=0.7)
  ax.text(x, ax.get_ylim()[1] * 0.95, name, fontsize=8, ha="center", color="#555")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "qpres_v1_three_overlay.png", dpi=140)
plt.close(fig)

# === Figure 3: two residuals ===
fig, axes = plt.subplots(n, 1, figsize=(11, 2.2 * n), sharex=True)
for r, i in enumerate(idx):
  a_clean = sim_clean[i, 0]
  a_noisy = sim_noisy[i, 0]
  a_fake = fake[i, 0]
  d_noise = a_noisy - a_clean
  d_flow = a_fake - a_noisy
  axes[r].plot(PPM_DISPLAY, a_clean, color="#4c72b0", lw=0.65, alpha=0.55, label="SIM clean")
  axes[r].fill_between(PPM_DISPLAY, 0, d_noise, color="#1f77b4", alpha=0.4, label="noisy − clean")
  axes[r].fill_between(PPM_DISPLAY, 0, d_flow, color="#d62728", alpha=0.45, label="fake − noisy")
  for x in (2.01, 3.03, 2.35):
    axes[r].axvspan(x - 0.08, x + 0.08, color="#fdd", alpha=0.35, zorder=0)
  setup_ax(axes[r])
  axes[r].set_ylabel(f"idx {i}", fontsize=9)
  if r == 0:
    axes[r].legend(loc="upper right", fontsize=8)
axes[-1].set_xlabel("ppm")
fig.suptitle("Two residual layers: physics noise (blue) vs flow-added residual (red); pink = peak ROI", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "qpres_v1_three_residuals.png", dpi=140)
plt.close(fig)

# === Figure 4: aggregate ===
sample = rng.choice(fake.shape[0], size=2000, replace=False)
clean_s = sim_clean[sample, 0]
noisy_s = sim_noisy[sample, 0]
fake_s = fake[sample, 0]
fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
for ax, arr, name, color in [
    (axes[0], clean_s, "SIM clean", "#4c72b0"),
    (axes[1], noisy_s, "SIM noisy", "#1f77b4"),
    (axes[2], fake_s, "qpres_v1 fake", "#d62728"),
]:
  m = arr.mean(0); s = arr.std(0)
  ax.plot(PPM_DISPLAY, m, color=color, lw=1.0, label=f"{name} mean")
  ax.fill_between(PPM_DISPLAY, m - s, m + s, color=color, alpha=0.25, label="±1 std")
  setup_ax(ax)
  ax.legend(loc="upper right", fontsize=8)
  ax.set_ylabel(name, fontsize=9)
axes[-1].set_xlabel("ppm")
fig.suptitle("Mean ± 1σ across 2000 random samples — three stages (correctly aligned)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "qpres_v1_three_aggregate.png", dpi=140)
plt.close(fig)

print("saved:", sorted(p.name for p in OUT.glob("qpres_v1_three*.png")))
