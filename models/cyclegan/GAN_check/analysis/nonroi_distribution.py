#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Amplitude DISTRIBUTION of the non-ROI delta vs Gaussian (complements the structure tests).

Two fair comparisons of the VARIABLE part d_c = d - template (template already shown to be 98%):
  - per-bin z-scored pooled marginal: standardize each bin by its own std, pool -> tests whether
    each bin's across-sample distribution is Gaussian (avoids the mixture-of-variances artifact).
  - per-bin skewness & kurtosis: a true Gaussian null gives skew~0, excess-kurtosis~0 at every bin.
Also shows the FULL delta value distribution is just the fixed template's values (deterministic),
not a random spread.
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
  # internal NEGATIVE-ppm convention (export high_ppm=-4.5); display POSITIVE 4.5->1.0.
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
base = f"cycle_gan_run/probe_t_{ep}/probe_t_{ep}_off"
cfg = json.loads(Path(f"{base}.summary.json").read_text())
L = int(cfg["target_spec_len"]); n = int(cfg["n_samples"])
chname = "real" if ch == 0 else "imag"
fake = np.asarray(joblib.load(f"{base}.joblib")["edit_off"], np.float32)
while fake.ndim > 3: fake = fake[:, 0]
fake = fake[:n]
ds = dataset.Dataset.load(cfg["sim_path"], force_clean=True)
sim = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=["edit_off"],
                datatype=["real", "imaginary"], normalise=True, export_concentrations=False,
                verbose=0)[0][:, 0].astype(np.float32)[:n]
roi = _roi_mask(L, str(cfg["keep_roi_ppm_ranges"])); nonroi = ~roi
d = (fake - sim).astype(np.float64)[:, ch, nonroi]      # (N, Lnr)
N, Lnr = d.shape
d_c = d - d.mean(0)                                      # variable part (template removed)

# per-bin z-score then pool
z = d_c / (d_c.std(0, keepdims=True) + 1e-30)
zp = z.ravel()
# Gaussian null standardized identically -> standard normal
rng = np.random.default_rng(0)
gz = rng.standard_normal(zp.shape)

# per-bin moments
sk = stats.skew(d_c, axis=0)
ku = stats.kurtosis(d_c, axis=0)                        # excess kurtosis (0 for Gaussian)

pooled_sk = float(stats.skew(zp)); pooled_ku = float(stats.kurtosis(zp))

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle(f"Amplitude distribution of non-ROI delta vs Gaussian ({ep}, {chname} ch, variable part)",
             fontsize=13)

# (a) per-bin z-scored pooled histogram, log-y for tails
bins = np.linspace(-6, 6, 120)
ax[0, 0].hist(zp, bins=bins, density=True, histtype="step", color="C3", label="real (per-bin z)")
ax[0, 0].hist(gz, bins=bins, density=True, histtype="step", color="0.5", label="Gaussian N(0,1)")
ax[0, 0].set_yscale("log"); ax[0, 0].set_title("(a) per-bin z-scored marginal (log-y: tails)")
ax[0, 0].set_xlabel("standardized delta"); ax[0, 0].set_ylabel("density"); ax[0, 0].legend()

# (b) QQ plot vs normal
qs = np.linspace(0.001, 0.999, 400)
ax[0, 1].plot(stats.norm.ppf(qs), np.quantile(zp, qs), color="C3", lw=1.4, label="real")
lim = [-5, 5]; ax[0, 1].plot(lim, lim, "k--", lw=0.8, label="Gaussian (y=x)")
ax[0, 1].set_title(f"(b) QQ vs normal  (pooled excess-kurt={pooled_ku:.2f})")
ax[0, 1].set_xlabel("normal theoretical quantile"); ax[0, 1].set_ylabel("real quantile"); ax[0, 1].legend()

# (c) per-bin skewness histogram
ax[1, 0].hist(sk, bins=60, color="C3", alpha=0.8)
ax[1, 0].axvline(0, color="k", lw=1, label="Gaussian = 0")
ax[1, 0].set_title(f"(c) per-bin skewness  (|skew|>0.5 in {np.mean(np.abs(sk)>0.5)*100:.0f}% of bins)")
ax[1, 0].set_xlabel("skewness at a bin"); ax[1, 0].set_ylabel("# bins"); ax[1, 0].legend()

# (d) per-bin excess kurtosis histogram
ax[1, 1].hist(ku, bins=60, color="C3", alpha=0.8, range=(np.percentile(ku, 1), np.percentile(ku, 99)))
ax[1, 1].axvline(0, color="k", lw=1, label="Gaussian = 0")
ax[1, 1].set_title(f"(d) per-bin excess kurtosis  (median={np.median(ku):.2f})")
ax[1, 1].set_xlabel("excess kurtosis at a bin"); ax[1, 1].set_ylabel("# bins"); ax[1, 1].legend()

fig.tight_layout(rect=[0, 0, 1, 0.95])
out = f"models/cyclegan/GAN_check/figures/nonroi_distribution_{ep}_{chname}.png"
fig.savefig(out, dpi=130); print("wrote", out)
print(f"pooled (per-bin z): skew={pooled_sk:.3f} excess-kurt={pooled_ku:.3f}  (Gaussian: 0, 0)")
print(f"per-bin skew: median={np.median(sk):.3f}  |skew|>0.5 in {np.mean(np.abs(sk)>0.5)*100:.1f}% bins")
print(f"per-bin excess-kurt: median={np.median(ku):.3f}  >0.5 in {np.mean(ku>0.5)*100:.1f}% bins  "
      f"<-0.5 in {np.mean(ku<-0.5)*100:.1f}% bins")
