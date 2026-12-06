#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Falsify "the non-ROI transform is just Gaussian noise on the baseline".

Builds a variance-matched i.i.d. Gaussian null (same per-bin std as the real non-ROI
delta) and contrasts four diagnostics that a true Gaussian-noise model predicts:
  (1) shared-template energy: real 98% fixed curve vs Gaussian ~0 (averages out)
  (2) PCA eigenvalue spectrum: real low-rank (PC1 dominant) vs Gaussian flat
  (3) spatial autocorrelation across bins: real wide (smooth/colored) vs Gaussian spike
  (4) power spectrum: real low-frequency vs Gaussian flat (white)
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import joblib, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mrsnet import dataset  # noqa: E402


def _roi_mask(L, ranges_str):
  # internal NEGATIVE-ppm convention (matches export high_ppm=-4.5); display uses POSITIVE 4.5->1.0.
  # ranges_str is positive and sign-flipped below; bin<->ppm mapping unchanged, only label sign differs.
  ppm = np.linspace(-4.5, -1.0, L); mask = np.zeros(L, bool)
  for part in (ranges_str or "").split(","):
    if ":" not in part: continue
    lo, hi = (float(x) for x in part.split(":", 1))
    if lo > 0 and hi > 0: lo, hi = -lo, -hi
    lo, hi = min(lo, hi), max(lo, hi)
    mask |= (ppm >= lo) & (ppm <= hi)
  return mask


ep = sys.argv[2] if len(sys.argv) > 2 else "ep020"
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
ch = int(sys.argv[1]) if len(sys.argv) > 1 else 0
chname = "real" if ch == 0 else "imag"
d = (fake - sim).astype(np.float64)[:, ch, nonroi]      # (N, Lnr) chosen-channel non-ROI delta
N, Lnr = d.shape

# variance-matched i.i.d. Gaussian null (zero mean, per-bin std = real centered std)
d_c = d - d.mean(0)
rng = np.random.default_rng(0)
g = rng.standard_normal((N, Lnr)) * d_c.std(0, keepdims=True)   # matched variable part
g_c = g - g.mean(0)

# (1) shared-template energy fraction (sample mean) : N*||mean||^2 / total
def template_frac(x):
  return N * float(np.sum(x.mean(0) ** 2)) / float(np.sum(x ** 2))
tf_real, tf_gauss = template_frac(d), template_frac(g)

# (2) PCA eigenvalue spectrum of the centered (variable) part
def eig_spectrum(x, k=30):
  s = np.linalg.svd(x - x.mean(0), compute_uv=False)
  v = s ** 2; return (v / v.sum())[:k]
ev_real, ev_gauss = eig_spectrum(d_c), eig_spectrum(g_c)

# (3) spatial autocorrelation across bins (averaged over samples), centered part
def mean_autocorr(x, lags=60):
  x = x - x.mean(1, keepdims=True)
  ac = np.zeros(lags)
  var = (x ** 2).mean()
  for l in range(lags):
    ac[l] = (x[:, :Lnr - l] * x[:, l:]).mean() / (var + 1e-30)
  return ac
ac_real, ac_gauss = mean_autocorr(d_c), mean_autocorr(g_c)

# (4) average power spectrum (FFT over bins, centered part)
def mean_power(x):
  X = np.fft.rfft(x - x.mean(1, keepdims=True), axis=1)
  p = (np.abs(X) ** 2).mean(0); return p / p.sum()
ps_real, ps_gauss = mean_power(d_c), mean_power(g_c)

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle(f"Non-ROI transform vs variance-matched Gaussian noise ({ep}, {chname} ch)", fontsize=13)

ax[0, 0].bar([0, 1], [tf_real * 100, tf_gauss * 100], color=["C3", "0.5"])
ax[0, 0].set_xticks([0, 1]); ax[0, 0].set_xticklabels(["real non-ROI", "Gaussian null"])
ax[0, 0].set_ylabel("% energy in shared template (sample mean)")
ax[0, 0].set_title(f"(1) shared fixed structure: {tf_real*100:.1f}% vs {tf_gauss*100:.2f}%")
for i, v in enumerate([tf_real, tf_gauss]):
  ax[0, 0].text(i, v * 100, f"{v*100:.1f}%", ha="center", va="bottom")

ax[0, 1].plot(np.arange(1, len(ev_real) + 1), ev_real * 100, "o-", color="C3", ms=4, label="real")
ax[0, 1].plot(np.arange(1, len(ev_gauss) + 1), ev_gauss * 100, "s-", color="0.5", ms=3, label="Gaussian")
ax[0, 1].set_title("(2) PCA eigenvalue spectrum (variable part)")
ax[0, 1].set_xlabel("PC"); ax[0, 1].set_ylabel("% variance"); ax[0, 1].legend()

ax[1, 0].plot(ac_real, color="C3", label="real")
ax[1, 0].plot(ac_gauss, color="0.5", label="Gaussian")
ax[1, 0].axhline(0, color="k", lw=0.5)
ax[1, 0].set_title("(3) spatial autocorrelation across bins")
ax[1, 0].set_xlabel("lag (bins)"); ax[1, 0].set_ylabel("normalized autocorr"); ax[1, 0].legend()

ax[1, 1].plot(ps_real * 100, color="C3", label="real")
ax[1, 1].plot(ps_gauss * 100, color="0.5", label="Gaussian")
ax[1, 1].set_title("(4) average power spectrum (variable part)")
ax[1, 1].set_xlabel("frequency bin (low -> high)"); ax[1, 1].set_ylabel("% power"); ax[1, 1].legend()

fig.tight_layout(rect=[0, 0, 1, 0.95])
out = f"models/cyclegan/GAN_check/nonroi_vs_gaussian_{ep}_{chname}.png"
fig.savefig(out, dpi=130); print("wrote", out)
print(f"(1) shared-template energy: real={tf_real*100:.2f}%  gauss={tf_gauss*100:.3f}%")
print(f"(2) PC1 variance share:     real={ev_real[0]*100:.1f}%  gauss={ev_gauss[0]*100:.2f}%")
print(f"(3) autocorr first zero-crossing lag: real~{np.argmax(ac_real<0)} bins  gauss~{np.argmax(ac_gauss<0)} bins")
print(f"(4) low-freq (first 5 bins) power: real={ps_real[:5].sum()*100:.1f}%  gauss={ps_gauss[:5].sum()*100:.2f}%")
