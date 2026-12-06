#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Does the 98% non-ROI template m come from first-moment (mean) baseline matching?

Hypothesis: the generator's non-ROI action shifts each sim's baseline so the DATASET-MEAN
non-ROI baseline of the fakes equals the real (BigGABA) dataset-mean baseline. Since
  m = mean_i(G(sim_i) - sim_i) = mean(fake) - mean(sim)   (exact),
the hypothesis is  mean(fake) ~= mean(real)  in non-ROI, equivalently
  m ~= target_shift := mean(real_BigGABA) - mean(sim).
We measure how much of m the target_shift explains (cosine, slope, energy fraction, residual).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import joblib, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mrsnet import dataset            # noqa: E402
from mrsnet.generative_data import build_biggaba  # noqa: E402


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


def _full_nan(v, nonroi):
  o = np.full(nonroi.shape[0], np.nan); o[nonroi] = v; return o


ch = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ep = sys.argv[2] if len(sys.argv) > 2 else "ep020"      # ep010 / ep020 / ep050
base = f"cycle_gan_run/probe_t_{ep}/probe_t_{ep}_off"
cfg = json.loads(Path(f"{base}.summary.json").read_text())
L = int(cfg["target_spec_len"]); n = int(cfg["n_samples"]); ppm = np.linspace(4.5, 1.0, L)
chname = "real" if ch == 0 else "imag"

fake = np.asarray(joblib.load(f"{base}.joblib")["edit_off"], np.float32)
while fake.ndim > 3: fake = fake[:, 0]
fake = fake[:n]
ds = dataset.Dataset.load(cfg["sim_path"], force_clean=True)
sim = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=["edit_off"],
                datatype=["real", "imaginary"], normalise=True, export_concentrations=False,
                verbose=0)[0][:, 0].astype(np.float32)[:n]
_, bg_off = build_biggaba(cfg["biggaba_root"], mode="off", target_len=L, post_norm="max")
print(f"BigGABA off loaded: {bg_off.shape}")

roi = _roi_mask(L, str(cfg["keep_roi_ppm_ranges"])); nonroi = ~roi
mean_sim  = sim[:, ch].astype(np.float64).mean(0)        # (L,)
mean_fake = fake[:, ch].astype(np.float64).mean(0)
mean_real = bg_off[:, ch].astype(np.float64).mean(0)

m       = (mean_fake - mean_sim)[nonroi]                 # the 98% template (non-ROI)
target  = (mean_real - mean_sim)[nonroi]                 # first-moment match prediction
direct_gap = (mean_fake - mean_real)[nonroi]             # residual of fake vs real mean


def _cmp(a, b):
  a = a.astype(np.float64); b = b.astype(np.float64)
  cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
  slope = float(a @ b / (b @ b + 1e-30))               # regress a on b
  r2 = 1.0 - float(np.sum((a - slope * b) ** 2) / (np.sum(a ** 2) + 1e-30))
  return cos, slope, r2


cos, slope, r2 = _cmp(m, target)
frac_gap = float(np.sum(direct_gap ** 2) / (np.sum(m ** 2) + 1e-30))

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
fig.suptitle(f"Is the 98% template m = first-moment baseline matching?  ({ep}, {chname} ch)", fontsize=12)

ax[0].plot(ppm, _full_nan(mean_sim[nonroi],  nonroi), color="0.5", lw=1.1, label="mean SIM")
ax[0].plot(ppm, _full_nan(mean_fake[nonroi], nonroi), color="C0", lw=1.1, label="mean FAKE = G(sim)")
ax[0].plot(ppm, _full_nan(mean_real[nonroi], nonroi), color="C3", lw=1.1, ls="--", label="mean REAL (BigGABA)")
ax[0].set_title("(a) dataset-mean non-ROI baselines"); ax[0].set_xlabel("ppm"); ax[0].invert_xaxis()
ax[0].legend(fontsize=8); ax[0].axhline(0, color="k", lw=0.4)

ax[1].plot(ppm, _full_nan(m,      nonroi), color="C1", lw=1.3, label="template m = meanFake-meanSim")
ax[1].plot(ppm, _full_nan(target, nonroi), color="C2", lw=1.1, ls="--", label="target = meanReal-meanSim")
ax[1].set_title(f"(b) m vs first-moment target\ncos={cos:.3f} slope={slope:.2f} R^2={r2:.3f}")
ax[1].set_xlabel("ppm"); ax[1].invert_xaxis(); ax[1].legend(fontsize=8); ax[1].axhline(0, color="k", lw=0.4)

ax[2].scatter(target, m, s=4, alpha=0.3, color="C1")
lim = [min(target.min(), m.min()), max(target.max(), m.max())]
ax[2].plot(lim, lim, "k--", lw=0.8, label="y=x")
ax[2].set_title(f"(c) per-bin m vs target\nfake-vs-real residual = {frac_gap*100:.1f}% of ||m||^2")
ax[2].set_xlabel("target = meanReal-meanSim"); ax[2].set_ylabel("template m"); ax[2].legend(fontsize=8)

fig.tight_layout(rect=[0, 0, 1, 0.93])
out = f"models/cyclegan/GAN_check/nonroi_template_source_{ep}_{chname}.png"
fig.savefig(out, dpi=130); print("wrote", out)
print(f"[{chname}] m vs (meanReal-meanSim): cosine={cos:.4f}  slope={slope:.4f}  R^2={r2:.4f}")
print(f"[{chname}] ||meanFake-meanReal||^2 / ||m||^2 = {frac_gap*100:.2f}%   "
      f"(0% => fake mean lands exactly on real mean)")
print(f"[{chname}] energy: ||m||^2={np.sum(m**2):.4f}  ||target||^2={np.sum(target**2):.4f}  "
      f"||fake-real gap||^2={np.sum(direct_gap**2):.4f}")
