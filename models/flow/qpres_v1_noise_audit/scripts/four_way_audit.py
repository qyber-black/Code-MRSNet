# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Four-way noise audit: phantom vs BigGABA vs SIM noisy vs qpres_v1 fake."""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root
import csv
import json
import sys
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, _REPO)
from mrsnet.spectrum import Spectrum

OUT = Path(_REPO + "/models/flow/qpres_v1_noise_audit/figures")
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


def naa_norm(real_1d):
  p = float(np.max(real_1d[NAA_MASK]))
  if p <= 1e-9:
    p = float(np.max(np.abs(real_1d))) or 1.0
  return real_1d / p


def resample_real(spec, ppm):
  if ppm[0] > ppm[-1]:
    ppm = ppm[::-1]; spec = spec[::-1]
  return np.interp(GRID, ppm, spec.real).astype(np.float32)


# -------------- BigGABA loader (FID CSV → real channel @ [-4.5, -1.0]) --------------
def parse_fid(path):
  rows = list(csv.reader(open(path)))
  keys = {r[0]: i for i, r in enumerate(rows) if r}
  fs = float(rows[keys["Sampling_frequency"]][1])
  tx = float(rows[keys["Transmitter_frequency"]][1])
  cppm = float(rows[keys["Center_ppm"]][1])
  re = np.array([float(x) for x in rows[keys["FID_real"]][1:] if x != ""], dtype=np.float64)
  im = np.array([float(x) for x in rows[keys["FID_imag"]][1:] if x != ""], dtype=np.float64)
  n = min(re.size, im.size)
  return re[:n] + 1j * im[:n], fs, tx, cppm


def biggaba_to_real(fid, fs, tx, cppm, lb_hz=2.0):
  n = fid.size
  dt = 1.0 / fs
  if lb_hz > 0:
    t = np.arange(n) * dt
    fid = fid * np.exp(-np.pi * lb_hz * t)
  spec = np.fft.fftshift(np.fft.fft(fid))
  hz = np.fft.fftshift(np.fft.fftfreq(n, d=dt))
  ppm = -cppm - hz / (tx / 1e6)
  # Zero-order phase correction maximizing real over metabolite window
  metab = (ppm > -4.0) & (ppm < -1.5)
  if metab.any():
    best_phi, best_val = 0.0, -np.inf
    for phi in np.linspace(-np.pi, np.pi, 73):
      v = float(np.sum((spec * np.exp(1j * phi)).real[metab]))
      if v > best_val:
        best_val, best_phi = v, phi
    spec = spec * np.exp(1j * best_phi)
  return resample_real(spec, ppm)


print("loading BigGABA OFF ...")
biggaba_paths = sorted(Path(_REPO + "/data/data-biggaba/processed_big_gaba/megapress_csv").rglob("MP_EDIT_OFF.csv"))
print(f"  total CSV files: {len(biggaba_paths)}")
biggaba = []
biggaba_meta = []
for p in biggaba_paths:
  try:
    fid, fs, tx, cppm = parse_fid(str(p))
    re = biggaba_to_real(fid, fs, tx, cppm, lb_hz=2.0)
    biggaba.append(naa_norm(re))
    biggaba_meta.append(p.parent.name)
  except Exception:
    continue
biggaba = np.stack(biggaba)
print(f"  loaded: {biggaba.shape}")

# -------------- phantom (official benchmark variants) --------------
BENCH_ROOT = Path(_REPO + "/data/benchmark")
SEQS = json.load(open(BENCH_ROOT / "benchmark_sequences.json"))
print("loading phantom ...")
phantom = []
for exp_id, variants in SEQS.items():
  for variant in variants:
    for path in sorted((BENCH_ROOT / exp_id / variant).glob("*/MP_EDIT_OFF.IMA")):
      try:
        spec_obj, _ = Spectrum.load_dicom(str(path), metabolites=[])
        spec, ppm = spec_obj.get_f()
        phantom.append(naa_norm(resample_real(spec, ppm)))
      except Exception:
        continue
phantom = np.stack(phantom)
print(f"  loaded: {phantom.shape}")

# -------------- SIM noisy + qpres fake --------------
SIM_NOISY = _REPO + "/data/sim-spectra/fid-a-2d_2000_2048/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/random/1.0-adc_normal-0.0-0.03/10000-1/spectra_noisy.joblib"
FAKE = _REPO + "/GAN_check/qpres_v1/qpres_v1_off_noisy.joblib"

print("loading SIM noisy ...")
sim_list = joblib.load(SIM_NOISY)
sim_noisy = np.zeros((len(sim_list), LEN), dtype=np.float32)
for i, d in enumerate(sim_list):
  spec, ppm = d["edit_off"].get_f()
  sim_noisy[i] = naa_norm(resample_real(spec, ppm))

print("loading qpres fake ...")
fake_raw = np.asarray(joblib.load(FAKE)["edit_off"])
if fake_raw.ndim == 4:
  fake_raw = fake_raw[:, 0]
fake = np.zeros((fake_raw.shape[0], LEN), dtype=np.float32)
for i in range(fake_raw.shape[0]):
  fake[i] = naa_norm(fake_raw[i, 0])

rng = np.random.default_rng(0)
sub = rng.choice(sim_noisy.shape[0], size=2000, replace=False)


# -------------- metrics --------------
def hf(x):
  return np.diff(x, axis=-1)[..., NOISE[1:]].std(axis=-1)


def bl(x):
  win = 64; k = np.ones(win) / win
  sm = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), -1, x)
  return np.sqrt((sm[..., NOISE] ** 2).mean(axis=-1))


def fwhm(x):
  seg = x[..., NAA_MASK]; seg_ppm = PPM_DISPLAY[NAA_MASK]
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
  print(f"  HF noise std    : median={np.median(h):.4f}  iqr=[{np.percentile(h, 25):.4f}, {np.percentile(h, 75):.4f}]")
  print(f"  baseline RMS    : median={np.median(b):.4f}  iqr=[{np.percentile(b, 25):.4f}, {np.percentile(b, 75):.4f}]")
  print(f"  NAA FWHM (ppm)  : median={np.nanmedian(f):.4f}")
  return {"hf": h, "bl": b, "fw": f}


stats = {
    "phantom":    summarize("phantom", phantom),
    "biggaba":    summarize("BigGABA", biggaba),
    "sim_noisy":  summarize("SIM noisy", sim_noisy[sub]),
    "qpres_fake": summarize("qpres fake", fake[sub]),
}


# -------------- plots --------------
def setup(ax):
  ax.invert_xaxis(); ax.set_xlim(4.2, 0.5); ax.grid(alpha=0.3); ax.set_yticks([])

# F1 — 4-row sample grid
fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
samples = [
    ("phantom",   "#2ca02c", phantom,   0),
    ("BigGABA",   "#9467bd", biggaba,   0),
    ("SIM noisy", "#1f77b4", sim_noisy, 9446),
    ("qpres fake","#d62728", fake,      9446),
]
for ax, (name, color, src, idx) in zip(axes, samples):
  ax.plot(PPM_DISPLAY, src[idx], color=color, lw=0.85)
  setup(ax); ax.set_ylabel(name, fontsize=10); ax.set_ylim(-0.3, 1.3)
  for x in (2.01, 3.03):
    ax.axvspan(x - 0.08, x + 0.08, color="#fdd", alpha=0.3, zorder=0)
axes[-1].set_xlabel("ppm")
fig.suptitle("Single sample per source (NAA-normalized, real channel)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "11_four_way_single_sample.png", dpi=140)
plt.close(fig)

# F2 — mean ± 1σ for all four
fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
sources = [
    ("phantom",    "#2ca02c", phantom),
    ("BigGABA",    "#9467bd", biggaba),
    ("SIM noisy",  "#1f77b4", sim_noisy[sub]),
    ("qpres fake", "#d62728", fake[sub]),
]
for ax, (name, color, src) in zip(axes, sources):
  m = src.mean(0); s = src.std(0)
  ax.plot(PPM_DISPLAY, m, color=color, lw=1.0, label=f"{name} mean (N={src.shape[0]})")
  ax.fill_between(PPM_DISPLAY, m - s, m + s, color=color, alpha=0.25, label="±1σ")
  setup(ax); ax.set_ylabel(name, fontsize=10); ax.set_ylim(-0.3, 1.5)
  ax.legend(loc="upper right", fontsize=8)
axes[-1].set_xlabel("ppm")
fig.suptitle("Mean ± 1σ across full set per source", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "12_four_way_mean_band.png", dpi=140)
plt.close(fig)

# F3 — boxplots 4-way
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
labels = ["phantom", "biggaba", "sim_noisy", "qpres_fake"]
colors = ["#2ca02c", "#9467bd", "#1f77b4", "#d62728"]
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
fig.suptitle("Noise / linewidth — phantom vs BigGABA vs SIM vs qpres fake", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "13_four_way_boxplots.png", dpi=140)
plt.close(fig)

# F4 — off-peak PSD (4 lines)
fig, ax = plt.subplots(1, 1, figsize=(11, 4.5))
freqs = np.fft.rfftfreq(LEN, d=1.0)
for name, color, src in sources:
  seg = src * NOISE
  psd = np.mean(np.abs(np.fft.rfft(seg, axis=-1)) ** 2, axis=0)
  ax.semilogy(freqs[1:], psd[1:], color=color, lw=1.0, label=name, alpha=0.9)
ax.set_xlabel("normalized frequency (cycles / bin)")
ax.set_ylabel("PSD (off-peak only, log)")
ax.set_title("Off-peak power spectrum across sources")
ax.grid(alpha=0.3, which="both"); ax.legend()
fig.tight_layout()
fig.savefig(OUT / "14_four_way_offpeak_psd.png", dpi=140)
plt.close(fig)

print("\nsaved:", sorted(p.name for p in OUT.glob("1[1-4]_*.png")))
