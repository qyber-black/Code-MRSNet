# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Full phantom audit: load every official benchmark sample and compare to flow fake."""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root
import json
import sys
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, _REPO)
from mrsnet.spectrum import Spectrum

OUT = Path("/tmp/phantom_vs_flow")
OUT.mkdir(parents=True, exist_ok=True)

LEN = 2048
GRID = np.linspace(-4.5, -1.0, LEN, dtype=np.float32)
PPM_DISPLAY = -GRID
NAA_MASK = (PPM_DISPLAY >= 1.85) & (PPM_DISPLAY <= 2.15)
ROI = {"NAA": (1.85, 2.15), "Glx": (2.20, 2.50), "Cr_GABA": (2.85, 3.15), "high": (3.80, 4.10)}
PEAK = np.zeros(LEN, dtype=bool)
for lo, hi in ROI.values():
  PEAK |= (PPM_DISPLAY >= lo) & (PPM_DISPLAY <= hi)
NOISE = ~PEAK

BENCH_ROOT = Path(_REPO + "/data/benchmark")
with open(BENCH_ROOT / "benchmark_sequences.json") as f:
  SEQS = json.load(f)


def resample(spec, ppm):
  if ppm[0] > ppm[-1]:
    ppm = ppm[::-1]; spec = spec[::-1]
  re = np.interp(GRID, ppm, spec.real).astype(np.float32)
  return re


def naa_norm(real_1d):
  p = float(np.max(real_1d[NAA_MASK]))
  if p <= 1e-9:
    return real_1d / (float(np.max(np.abs(real_1d))) or 1.0)
  return real_1d / p


# ----- load every official phantom sample -----
phantom = []
phantom_meta = []  # (experiment, condition_dirname)
for exp_id, variants in SEQS.items():
  for variant in variants:
    for path in sorted((BENCH_ROOT / exp_id / variant).glob("*/MP_EDIT_OFF.IMA")):
      try:
        spec_obj, _ = Spectrum.load_dicom(str(path), metabolites=[])
        spec, ppm = spec_obj.get_f()
        re = resample(spec, ppm)
        phantom.append(naa_norm(re))
        phantom_meta.append((exp_id, path.parent.name))
      except Exception:
        continue
phantom = np.stack(phantom)
print(f"phantom samples loaded: {phantom.shape[0]}  across {len({m[0] for m in phantom_meta})} experiments")

# ----- SIM + fake -----
SIM_NOISY = _REPO + "/data/sim-spectra/fid-a-2d_2000_2048/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/random/1.0-adc_normal-0.0-0.03/10000-1/spectra_noisy.joblib"
FAKE = _REPO + "/GAN_check/qpres_v1/qpres_v1_off_noisy.joblib"


def load_sim_real(path):
  spectra = joblib.load(path)
  out = np.zeros((len(spectra), LEN), dtype=np.float32)
  for i, d in enumerate(spectra):
    spec, ppm = d["edit_off"].get_f()
    if ppm[0] > ppm[-1]:
      ppm = ppm[::-1]; spec = spec[::-1]
    re = np.interp(GRID, ppm, spec.real).astype(np.float32)
    out[i] = naa_norm(re)
  return out


print("loading SIM noisy ...")
sim_noisy = load_sim_real(SIM_NOISY)
print("loading qpres fake ...")
fake_raw = np.asarray(joblib.load(FAKE)["edit_off"])
if fake_raw.ndim == 4:
  fake_raw = fake_raw[:, 0]
fake = np.zeros((fake_raw.shape[0], LEN), dtype=np.float32)
for i in range(fake_raw.shape[0]):
  fake[i] = naa_norm(fake_raw[i, 0])

rng = np.random.default_rng(0)
sub = rng.choice(sim_noisy.shape[0], size=2000, replace=False)


# ----- metrics -----
def hf(real_arr):
  return np.diff(real_arr, axis=-1)[..., NOISE[1:]].std(axis=-1)


def bl(real_arr):
  win = 64; k = np.ones(win) / win
  sm = np.apply_along_axis(lambda x: np.convolve(x, k, mode="same"), -1, real_arr)
  return np.sqrt((sm[..., NOISE] ** 2).mean(axis=-1))


def fwhm(real_arr):
  seg = real_arr[..., NAA_MASK]; seg_ppm = PPM_DISPLAY[NAA_MASK]
  out = []
  for s in seg:
    peak = s.max()
    if peak <= 0:
      out.append(np.nan); continue
    idx = np.where(s >= 0.5 * peak)[0]
    out.append(abs(seg_ppm[idx[-1]] - seg_ppm[idx[0]]) if idx.size >= 2 else np.nan)
  return np.array(out)


def summarize(name, arr):
  h, b, f = hf(arr), bl(arr), fwhm(arr)
  print(f"\n[{name}] N={arr.shape[0]}")
  print(f"  HF noise std    : mean={h.mean():.4f}  median={np.median(h):.4f}  iqr=[{np.percentile(h, 25):.4f}, {np.percentile(h, 75):.4f}]")
  print(f"  baseline RMS    : mean={b.mean():.4f}  median={np.median(b):.4f}  iqr=[{np.percentile(b, 25):.4f}, {np.percentile(b, 75):.4f}]")
  print(f"  NAA FWHM (ppm)  : mean={np.nanmean(f):.4f}  median={np.nanmedian(f):.4f}")
  return {"hf": h, "bl": b, "fw": f}


stats = {
    "phantom": summarize("phantom (ALL official)", phantom),
    "sim_noisy": summarize("SIM noisy", sim_noisy[sub]),
    "qpres_fake": summarize("qpres_v1 fake", fake[sub]),
}

# per-experiment phantom stats
print("\n--- phantom HF noise std median PER EXPERIMENT ---")
exps = sorted({m[0] for m in phantom_meta})
hf_phantom = stats["phantom"]["hf"]
bl_phantom = stats["phantom"]["bl"]
for e in exps:
  mask = np.array([m[0] == e for m in phantom_meta])
  if mask.sum() >= 1:
    print(f"  {e:5s}  N={mask.sum():2d}  HF_med={np.median(hf_phantom[mask]):.4f}  BL_med={np.median(bl_phantom[mask]):.4f}")


# ----- 6-by-3 grid: 6 different phantom samples vs SIM noisy vs fake -----
def setup(ax):
  ax.invert_xaxis(); ax.set_xlim(4.2, 0.5); ax.grid(alpha=0.3); ax.set_yticks([])

# pick 6 phantom samples spread across experiments
target_exps = ["E1", "E4a", "E6", "E8", "E11", "E14"]
phantom_picks = []
for e in target_exps:
  for i, m in enumerate(phantom_meta):
    if m[0] == e:
      phantom_picks.append(i); break
print("\nphantom picks:", [(phantom_meta[i][0], phantom_meta[i][1]) for i in phantom_picks])

sim_picks = rng.choice(sim_noisy.shape[0], size=len(phantom_picks), replace=False)
fake_picks = rng.choice(fake.shape[0], size=len(phantom_picks), replace=False)

n = len(phantom_picks)
fig, axes = plt.subplots(n, 3, figsize=(13, 1.9 * n), sharex=True)
for r in range(n):
  pi = phantom_picks[r]
  axes[r, 0].plot(PPM_DISPLAY, phantom[pi], color="#2ca02c", lw=0.7)
  axes[r, 1].plot(PPM_DISPLAY, sim_noisy[sim_picks[r]], color="#1f77b4", lw=0.7)
  axes[r, 2].plot(PPM_DISPLAY, fake[fake_picks[r]], color="#d62728", lw=0.7)
  label = f"{phantom_meta[pi][0]}/{phantom_meta[pi][1][:18]}"
  axes[r, 0].set_ylabel(label, fontsize=8)
  if r == 0:
    axes[r, 0].set_title("phantom (real)")
    axes[r, 1].set_title("SIM noisy")
    axes[r, 2].set_title("qpres_v1 fake")
  for a in axes[r]:
    setup(a); a.set_ylim(-0.3, 1.3)
    for x in (2.01, 3.03):
      a.axvspan(x - 0.08, x + 0.08, color="#fdd", alpha=0.3, zorder=0)
for a in axes[-1]:
  a.set_xlabel("ppm")
fig.suptitle(f"6 phantom samples (different experiments) vs SIM noisy vs qpres_v1 fake — N_phantom={phantom.shape[0]} total", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "phantom_grid_6.png", dpi=140)
plt.close(fig)

# ----- updated boxplots (full N) -----
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
labels = ["phantom", "sim_noisy", "qpres_fake"]
colors = ["#2ca02c", "#1f77b4", "#d62728"]
for ax, key, title in [
    (axes[0], "hf", "off-peak HF noise std"),
    (axes[1], "bl", "off-peak baseline RMS"),
    (axes[2], "fw", "NAA FWHM (ppm)"),
]:
  data = [stats[L][key] for L in labels]
  parts = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
  for patch, c in zip(parts["boxes"], colors):
    patch.set_facecolor(c); patch.set_alpha(0.5)
  ax.set_title(title, fontsize=10); ax.grid(alpha=0.3)
  ax.tick_params(axis="x", labelrotation=20)
fig.suptitle(f"Noise / linewidth metrics — full phantom set (N={phantom.shape[0]})", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "metric_boxplots_full.png", dpi=140)
plt.close(fig)

# ----- per-experiment phantom HF/BL means -----
fig, ax = plt.subplots(1, 1, figsize=(11, 4.5))
xs = np.arange(len(exps))
hf_meds = [np.median(hf_phantom[np.array([m[0] == e for m in phantom_meta])]) for e in exps]
bl_meds = [np.median(bl_phantom[np.array([m[0] == e for m in phantom_meta])]) for e in exps]
ax.bar(xs - 0.2, hf_meds, width=0.4, label="phantom HF median", color="#2ca02c", alpha=0.7)
ax.bar(xs + 0.2, bl_meds, width=0.4, label="phantom baseline median", color="#1f7044", alpha=0.7)
ax.axhline(np.median(stats["sim_noisy"]["hf"]), color="#1f77b4", lw=1.5, ls="--", label=f"SIM noisy HF median={np.median(stats['sim_noisy']['hf']):.4f}")
ax.axhline(np.median(stats["qpres_fake"]["hf"]), color="#d62728", lw=1.5, ls="--", label=f"qpres fake HF median={np.median(stats['qpres_fake']['hf']):.4f}")
ax.set_xticks(xs); ax.set_xticklabels(exps, rotation=30); ax.grid(alpha=0.3)
ax.set_ylabel("metric value (NAA-normalized)")
ax.set_title("Per-experiment phantom noise stability — is any experiment an outlier?")
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "phantom_per_experiment.png", dpi=140)
plt.close(fig)

print("\nsaved:", sorted(p.name for p in OUT.glob("*.png")))
