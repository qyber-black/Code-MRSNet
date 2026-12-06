#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Cross-epoch view of the non-ROI first-moment match: direction stable, magnitude wanders.

One panel per (channel, epoch). Each shows the three dataset-mean non-ROI baselines:
  mean SIM (grey), mean FAKE = G(sim) (blue), mean REAL BigGABA (red dashed).
Where FAKE lands relative to REAL reveals undershoot (between sim & real) vs overshoot
(past real). Title reports direction cosine and match slope. Real & SIM are epoch-invariant;
only FAKE changes with epoch.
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

EPOCHS = ["ep010", "ep020", "ep050"]


def _roi_mask(L, ranges_str):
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


cfg0 = json.loads(Path("cycle_gan_run/probe_t_ep020/probe_t_ep020_off.summary.json").read_text())
L = int(cfg0["target_spec_len"]); n = int(cfg0["n_samples"]); ppm = np.linspace(4.5, 1.0, L)
roi = _roi_mask(L, str(cfg0["keep_roi_ppm_ranges"])); nonroi = ~roi

ds = dataset.Dataset.load(cfg0["sim_path"], force_clean=True)
sim = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=["edit_off"],
                datatype=["real", "imaginary"], normalise=True, export_concentrations=False,
                verbose=0)[0][:, 0].astype(np.float32)[:n]
_, bg_off = build_biggaba(cfg0["biggaba_root"], mode="off", target_len=L, post_norm="max")

mean_sim_all  = sim.astype(np.float64).mean(0)             # (C, L)
mean_real_all = bg_off.astype(np.float64).mean(0)

fig, axes = plt.subplots(2, len(EPOCHS), figsize=(5 * len(EPOCHS), 8), sharex=True)
fig.suptitle("Non-ROI first-moment match across epochs: direction stable, magnitude wanders\n"
             "mean SIM (grey) -> mean FAKE (blue) vs mean REAL (red dashed)", fontsize=13)

for col, ep in enumerate(EPOCHS):
  fake = np.asarray(joblib.load(f"cycle_gan_run/probe_t_{ep}/probe_t_{ep}_off.joblib")["edit_off"], np.float32)
  while fake.ndim > 3: fake = fake[:, 0]
  mean_fake_all = fake[:n].astype(np.float64).mean(0)
  for ch in (0, 1):
    ax = axes[ch, col]
    ms, mf, mr = mean_sim_all[ch], mean_fake_all[ch], mean_real_all[ch]
    m = (mf - ms)[nonroi]; target = (mr - ms)[nonroi]
    cos = float(m @ target / (np.linalg.norm(m) * np.linalg.norm(target) + 1e-30))
    slope = float(m @ target / (target @ target + 1e-30))
    verdict = "undershoot" if slope < 0.9 else ("overshoot" if slope > 1.1 else "on-target")
    ax.plot(ppm, _full_nan(ms[nonroi], nonroi), color="0.6", lw=1.0, label="mean SIM")
    ax.plot(ppm, _full_nan(mf[nonroi], nonroi), color="C0", lw=1.2, label="mean FAKE")
    ax.plot(ppm, _full_nan(mr[nonroi], nonroi), color="C3", lw=1.1, ls="--", label="mean REAL")
    ax.axhline(0, color="k", lw=0.4); ax.set_xlim(4.5, 1.0)
    ax.set_title(f"{ep}  {'real' if ch==0 else 'imag'} ch\ncos={cos:.3f}  slope={slope:.2f} ({verdict})",
                 fontsize=10)
    if col == 0:
      ax.set_ylabel(f"{'real' if ch==0 else 'imag'}\ndelta")
    if ch == 1:
      ax.set_xlabel("ppm")
    if col == 0 and ch == 0:
      ax.legend(fontsize=8)

fig.tight_layout(rect=[0, 0, 1, 0.93])
out = "models/cyclegan/GAN_check/figures/nonroi_match_force_vs_epoch.png"
fig.savefig(out, dpi=130); print("wrote", out)
