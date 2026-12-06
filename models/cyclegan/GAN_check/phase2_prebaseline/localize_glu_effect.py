#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Localize where the pre-baseline intervention changed the generated fake.

Compares the pre-baseline fake (G trained on sim+m) against the Probe T fake
(G trained on sim). The two are bit-identical in the ROI by construction (m=0 in
ROI, same ROI injection), so any difference is the non-ROI footprint of the
intervention that produced Glu 0.188->0.170 and Cr 0.093->0.160. Summarises the
per-ppm RMS difference by non-ROI band and labels each band's neighbouring
metabolites, to inform a region-restricted decoupling retrain.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

L = 2048
PPM = np.linspace(-4.5, -1.0, L)          # export axis (negative-ppm convention)
ROI = [(-3.95, -3.65), (-3.35, -2.85), (-2.55, -1.80)]  # keep windows (axis units)

PROBE_T = ROOT / "outputs/cycle_gan_run/cyc_5met_4096sobol_roi_noise_inject_off_seed123/cyc_5met_4096sobol_roi_noise_inject_off_seed123_off.joblib"
PREBASE = ROOT / "outputs/cycle_gan_run/cyc_5met_4096sobol_prebaseline_off_seed123/cyc_5met_4096sobol_prebaseline_off_seed123_off.joblib"
M_NPY = ROOT / "models/cyclegan/GAN_check/phase2_prebaseline/m_template_off.npy"

# Approx metabolite resonance centres (actual ppm -> axis = negative).
METAB = {
    "Cr":  [-3.93, -3.03],
    "GABA":[-3.01, -2.30, -1.89],
    "Glu": [-3.75, -2.35, -2.12],
    "Gln": [-3.76, -2.45, -2.13],
    "NAA": [-2.01],
}


def load_fake(p: Path) -> np.ndarray:
  d = joblib.load(p)
  arr = np.asarray(d[list(d.keys())[0]], dtype=np.float32)   # (N,1,2,L)
  return arr[:, 0]                                            # (N,2,L)


def roi_mask() -> np.ndarray:
  m = np.zeros(L, dtype=bool)
  for lo, hi in ROI:
    m |= (PPM >= lo) & (PPM <= hi)
  return m


def main() -> None:
  ft = load_fake(PROBE_T)
  fb = load_fake(PREBASE)
  n = min(ft.shape[0], fb.shape[0])
  ft, fb = ft[:n], fb[:n]
  m = np.load(M_NPY).astype(np.float32)
  mask = roi_mask()

  # Per-bin mean |diff| over samples and channels.
  diff = np.abs(fb - ft).mean(axis=(0, 1))     # (L,)
  m_abs = np.abs(m).mean(axis=0)               # (L,)
  print(f"[localize] samples={n}")
  print(f"[check] mean |diff| INSIDE ROI = {diff[mask].mean():.3e}  "
        f"(should be ~0: ROI bit-identical)")
  print(f"[check] mean |diff| in non-ROI  = {diff[~mask].mean():.3e}")

  # Contiguous non-ROI bands.
  bands, i = [], 0
  while i < L:
    if not mask[i]:
      j = i
      while j < L and not mask[j]:
        j += 1
      bands.append((i, j))
      i = j
    else:
      i += 1

  print("\n non-ROI band (ppm)    |   RMS diff   |  frac of total diff-energy | m RMS  | neighbours (<=0.25 ppm)")
  print("-" * 108)
  total_e = float((diff[~mask] ** 2).sum())
  for a, b in bands:
    p_hi, p_lo = -PPM[a], -PPM[b - 1]        # back to positive ppm, hi=left
    seg = diff[a:b]
    rms = float(np.sqrt((seg ** 2).mean()))
    frac = float((seg ** 2).sum()) / (total_e + 1e-12)
    m_rms = float(np.sqrt((m_abs[a:b] ** 2).mean()))
    # metabolite resonances whose centre falls within 0.25 ppm of the band
    neigh = []
    for name, centres in METAB.items():
      for c in centres:
        if PPM[a] - 0.25 <= c <= PPM[b - 1] + 0.25:
          neigh.append(f"{name}@{-c:.2f}")
    band_txt = f"{p_lo:.2f}-{p_hi:.2f}"
    print(f"  {band_txt:>16s}   |  {rms:.5f}   |        {frac*100:5.1f}%             "
          f"| {m_rms:.4f} | {', '.join(neigh) if neigh else '-'}")


if __name__ == "__main__":
  main()
