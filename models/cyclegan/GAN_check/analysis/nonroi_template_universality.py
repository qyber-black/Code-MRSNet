#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Does the 98% fixed template m describe ALL 10000 samples, or just on average?

For each sample i, its non-ROI delta d_i = m + (small per-sample part). We measure
how close each individual d_i is to the SHARED template m:
  - cosine similarity cos_i = <d_i, m> / (||d_i|| ||m||)   (1.0 = identical shape)
  - fraction of that sample's energy explained by m: cos_i^2
This tells us whether "98%" is uniform across the dataset or driven by a few samples.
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


def _full_nan(v, nonroi):
  o = np.full(nonroi.shape[0], np.nan); o[nonroi] = v; return o


ch0 = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ep = sys.argv[2] if len(sys.argv) > 2 else "ep020"
base = f"cycle_gan_run/probe_t_{ep}/probe_t_{ep}_off"
cfg = json.loads(Path(f"{base}.summary.json").read_text())
L = int(cfg["target_spec_len"]); n = int(cfg["n_samples"]); ppm = np.linspace(4.5, 1.0, L)  # positive MRS convention
fake = np.asarray(joblib.load(f"{base}.joblib")["edit_off"], np.float32)
while fake.ndim > 3: fake = fake[:, 0]
fake = fake[:n]
ds = dataset.Dataset.load(cfg["sim_path"], force_clean=True)
sim = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=["edit_off"],
                datatype=["real", "imaginary"], normalise=True, export_concentrations=False,
                verbose=0)[0][:, 0].astype(np.float32)[:n]

roi = _roi_mask(L, str(cfg["keep_roi_ppm_ranges"])); nonroi = ~roi
ch = ch0
chname = "real" if ch == 0 else "imag"
d = (fake - sim).astype(np.float64)[:, ch, nonroi]      # (N, Lnr) chosen channel
m = d.mean(0)                                            # (Lnr,) the template
# per-sample similarity to template
dn = np.linalg.norm(d, axis=1); mn = np.linalg.norm(m)
cos = (d @ m) / (dn * mn + 1e-30)                        # (N,)
frac = cos ** 2

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
fig.suptitle(f"Is the 98% template m universal across all 10000 samples?  ({ep}, {chname} ch)", fontsize=12)

# (a) overlay 200 random raw deltas + template
rng = np.arange(0, n, max(1, n // 200))
for i in rng:
  ax[0].plot(ppm, _full_nan(d[i], nonroi), color="0.7", lw=0.3, alpha=0.4)
ax[0].plot(ppm, _full_nan(m, nonroi), color="C3", lw=1.6, label="template m")
ax[0].set_title("(a) 200 individual sample deltas (grey) vs m (red)")
ax[0].set_xlabel("ppm"); ax[0].set_ylabel("delta"); ax[0].legend(fontsize=8); ax[0].invert_xaxis()

# (b) histogram of cosine similarity over all 10000
ax[1].hist(cos, bins=80, color="0.4")
ax[1].axvline(cos.mean(), color="C3", lw=1.5, label=f"mean={cos.mean():.3f}")
ax[1].set_title("(b) per-sample cosine similarity to m  (1=identical shape)")
ax[1].set_xlabel("cos(d_i, m)"); ax[1].set_ylabel("# samples"); ax[1].legend(fontsize=8)

# (c) histogram of fraction of each sample's energy explained by m
ax[2].hist(frac * 100, bins=80, color="0.4")
ax[2].axvline(frac.mean() * 100, color="C3", lw=1.5, label=f"mean={frac.mean()*100:.1f}%")
ax[2].set_title("(c) % of each sample's non-ROI energy = m")
ax[2].set_xlabel("100 * cos^2"); ax[2].set_ylabel("# samples"); ax[2].legend(fontsize=8)

fig.tight_layout(rect=[0, 0, 1, 0.93])
out = f"models/cyclegan/GAN_check/nonroi_template_universality_{ep}_{chname}.png"
fig.savefig(out, dpi=130)
print("wrote", out)
print(f"cosine to template: mean={cos.mean():.4f} min={cos.min():.4f} "
      f"5th pct={np.percentile(cos,5):.4f} median={np.median(cos):.4f}")
print(f"energy-frac explained by m per sample: mean={frac.mean()*100:.2f}% "
      f"min={frac.min()*100:.2f}% 5th pct={np.percentile(frac,5)*100:.2f}%")
