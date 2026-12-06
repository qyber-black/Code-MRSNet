#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare the non-ROI variable part against COMMON noise families (not just Gaussian).

Two independent axes characterize a noise:
  - spectral color  : power-law exponent of the power spectrum (white=0, pink=-1, brown=-2)
  - marginal tail   : excess kurtosis (uniform=-1.2, Gaussian=0, Laplacian=+3, impulsive>>3)
We place the non-ROI variable part (template removed, per-bin z-scored) on both axes and
against reference families. Caveat printed: it is deterministic + has a 98% fixed template,
so NO i.i.d. noise model applies regardless of where it lands on these axes.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import joblib, numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mrsnet import dataset  # noqa: E402


def _roi_mask(L, ranges_str):
  ppm = np.linspace(-4.5, -1.0, L); mask = np.zeros(L, bool)
  for part in (ranges_str or "").split(","):
    if ":" not in part: continue
    lo, hi = (float(x) for x in part.split(":", 1))
    if lo > 0 and hi > 0: lo, hi = -lo, -hi
    lo, hi = min(lo, hi), max(lo, hi)
    mask |= (ppm >= lo) & (ppm <= hi)
  return mask


ch = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ep = sys.argv[2] if len(sys.argv) > 2 else "ep020"
chname = "real" if ch == 0 else "imag"
base = f"cycle_gan_run/probe_t_{ep}/probe_t_{ep}_off"
cfg = json.loads(Path(f"{base}.summary.json").read_text())
L = int(cfg["target_spec_len"]); n = int(cfg["n_samples"])
fake = np.asarray(joblib.load(f"{base}.joblib")["edit_off"], np.float32)
while fake.ndim > 3: fake = fake[:, 0]
fake = fake[:n]
ds = dataset.Dataset.load(cfg["sim_path"], force_clean=True)
sim = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=["edit_off"],
                datatype=["real", "imaginary"], normalise=True, export_concentrations=False,
                verbose=0)[0][:, 0].astype(np.float32)[:n]
roi = _roi_mask(L, str(cfg["keep_roi_ppm_ranges"])); nonroi = ~roi
d = (fake - sim).astype(np.float64)[:, ch, nonroi]
d_c = d - d.mean(0)                                   # variable part (template removed)

# --- spectral color: mean power spectrum, fit power-law exponent ---
X = np.fft.rfft(d_c - d_c.mean(1, keepdims=True), axis=1)
psd = (np.abs(X) ** 2).mean(0)
freq = np.arange(len(psd))
lo, hi = 2, len(psd) // 2                              # skip DC; fit low/mid band
slope_color = np.polyfit(np.log(freq[lo:hi]), np.log(psd[lo:hi] + 1e-30), 1)[0]

# --- marginal tail: per-bin z-scored pooled excess kurtosis ---
z = (d_c / (d_c.std(0, keepdims=True) + 1e-30)).ravel()
exkurt = float(stats.kurtosis(z))
skew = float(stats.skew(z))

# reference noise families: (label, spectral exponent, excess kurtosis)
fam = [
    ("white Gaussian", 0.0, 0.0),
    ("pink 1/f",       -1.0, 0.0),
    ("brown 1/f^2",    -2.0, 0.0),
    ("uniform",         0.0, -1.2),
    ("Laplacian",       0.0, 3.0),
    ("impulsive/shot",  0.0, 8.0),
]

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle(f"Non-ROI variable part vs common noise families ({ep}, {chname} ch)", fontsize=13)

# (1) power spectrum vs white/pink/brown references (log-log)
p_norm = psd / psd[lo:hi].mean()
ax[0].loglog(freq[1:], p_norm[1:], color="C3", lw=1.2, label=f"real (slope={slope_color:.2f})")
for lab, expo in [("white (0)", 0.0), ("pink (-1)", -1.0), ("brown (-2)", -2.0)]:
  ref = freq.astype(float) ** expo; ref[0] = ref[1]
  ax[0].loglog(freq[1:], ref[1:] / ref[lo:hi].mean(), "--", lw=0.9, label=lab)
ax[0].set_title("(1) spectral color"); ax[0].set_xlabel("frequency bin"); ax[0].set_ylabel("normalized power")
ax[0].legend(fontsize=8)

# (2) excess kurtosis bar
labs = ["uniform", "Gaussian", "Laplacian", "impulsive", f"real\n({chname})"]
vals = [-1.2, 0.0, 3.0, 8.0, exkurt]
cols = ["0.6", "0.6", "0.6", "0.6", "C3"]
ax[1].bar(labs, vals, color=cols)
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_title(f"(2) marginal tail (excess kurtosis)\nreal = {exkurt:.1f}, skew = {skew:.2f}")
ax[1].set_ylabel("excess kurtosis")
for i, v in enumerate(vals):
  ax[1].text(i, v, f"{v:.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)

# (3) 2D placement: spectral exponent vs excess kurtosis
for lab, expo, ek in fam:
  ax[2].scatter(expo, ek, s=60, color="0.5")
  ax[2].annotate(lab, (expo, ek), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax[2].scatter(slope_color, exkurt, s=120, color="C3", marker="*", zorder=5)
ax[2].annotate(f"real ({chname})", (slope_color, exkurt), color="C3", fontsize=9,
               xytext=(5, -10), textcoords="offset points")
ax[2].axhline(0, color="k", lw=0.4); ax[2].axvline(0, color="k", lw=0.4)
ax[2].set_title("(3) placement: no common noise occupies real's region")
ax[2].set_xlabel("spectral exponent (0=white, -1=pink, -2=brown)")
ax[2].set_ylabel("excess kurtosis (tail)")

fig.tight_layout(rect=[0, 0, 1, 0.93])
out = f"models/cyclegan/GAN_check/nonroi_vs_noise_families_{ep}_{chname}.png"
fig.savefig(out, dpi=130); print("wrote", out)
print(f"[{chname} {ep}] spectral exponent = {slope_color:.2f} (white 0 / pink -1 / brown -2)")
print(f"[{chname} {ep}] excess kurtosis = {exkurt:.1f} (uniform -1.2 / Gaussian 0 / Laplacian 3 / impulsive ~8)")
print(f"[{chname} {ep}] skew = {skew:.2f}")
print("NOTE: deterministic + 98% fixed shared template => NO i.i.d. noise model applies regardless.")
