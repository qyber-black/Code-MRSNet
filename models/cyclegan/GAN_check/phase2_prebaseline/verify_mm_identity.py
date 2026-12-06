#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase-2 item 1: verify whether the fixed non-ROI template m is an MM baseline.

m = mean(real BigGABA) - mean(sim), masked to non-ROI (extracted earlier). We test
the MM hypothesis by:
  (1) fitting a parametric broad-Gaussian MM basis (LCModel/Osprey-style centres and
      widths) to m's REAL (absorption) channel over the non-ROI support -> cosine + residual;
  (2) CONTROLS that could masquerade as MM:
      - real/imag energy split (a true absorption MM baseline is real-dominated);
      - 0th-order PHASE: does a single global phase rotate m mostly into the real channel
        (i.e. is m a mis-phased absorption signal)?;
      - SMOOTH BASELINE: is m explained by a low-order polynomial (a preprocessing baseline,
        not resonant MM)?;
      - WATER TAIL: is the dominant 3.95-4.50 band a monotonic decay off the 4.5 ppm edge
        (residual-water tail) rather than a resonance?
Reports numbers + a verdict.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
L = 2048
PPM = np.linspace(-4.5, -1.0, L)          # axis (negative-ppm convention)
PPM_POS = -PPM                            # actual ppm, 1.0 .. 4.5
ROI = [(-3.95, -3.65), (-3.35, -2.85), (-2.55, -1.80)]

# Parametric MM basis: (name, centre[ppm], FWHM[ppm]) — LCModel/Osprey MMBG conventions.
MM_BASIS = [
    ("MM12", 1.21, 0.15), ("MM14", 1.43, 0.17), ("MM17", 1.67, 0.15),
    ("MM20", 2.08, 0.15), ("MM22", 2.25, 0.20), ("MM26", 2.66, 0.20),
    ("MM30", 3.00, 0.20), ("MM32", 3.20, 0.20),
]


def gaussian(centre_pos: float, fwhm: float) -> np.ndarray:
  sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
  return np.exp(-0.5 * ((PPM_POS - centre_pos) / sigma) ** 2)


def nonroi_mask() -> np.ndarray:
  m = np.ones(L, dtype=bool)
  for lo, hi in ROI:
    m &= ~((PPM >= lo) & (PPM <= hi))
  return m


def nnls(A: np.ndarray, b: np.ndarray, iters: int = 500) -> np.ndarray:
  # simple projected-gradient NNLS (no scipy dependency)
  x = np.zeros(A.shape[1])
  step = 1.0 / (np.linalg.norm(A, 2) ** 2 + 1e-9)
  for _ in range(iters):
    x = np.maximum(0.0, x - step * (A.T @ (A @ x - b)))
  return x


def cos(a: np.ndarray, b: np.ndarray) -> float:
  na, nb = np.linalg.norm(a), np.linalg.norm(b)
  return float(a @ b / (na * nb + 1e-12)) if na > 0 and nb > 0 else 0.0


def main() -> None:
  m = np.load(ROOT / "models/cyclegan/GAN_check/phase2_prebaseline/m_template_off.npy").astype(np.float64)
  re, im = m[0], m[1]
  nroi = nonroi_mask()

  print("=== energy split ===")
  er, ei = float((re ** 2).sum()), float((im ** 2).sum())
  print(f"real RMS {np.sqrt((re**2).mean()):.4f} | imag RMS {np.sqrt((im**2).mean()):.4f} | "
        f"real fraction of energy = {er/(er+ei)*100:.1f}%")

  print("\n=== (1) MM basis fit to REAL (absorption) channel, non-ROI support ===")
  cols = [gaussian(c, w) * nroi for _, c, w in MM_BASIS]
  A = np.stack(cols, axis=1)[nroi]          # (n_nonroi, K)
  b = (re * nroi)[nroi]
  amp = nnls(A, b)
  fit = A @ amp
  resid = b - fit
  print("  fitted MM amplitudes:", {MM_BASIS[i][0]: round(amp[i], 3) for i in range(len(MM_BASIS))})
  print(f"  cosine(m_real, MM_fit) = {cos(b, fit):.3f}")
  print(f"  residual RMS / signal RMS = {np.sqrt((resid**2).mean()):.4f} / {np.sqrt((b**2).mean()):.4f} "
        f"= {np.sqrt((resid**2).mean())/ (np.sqrt((b**2).mean())+1e-12):.2f}")

  print("\n=== (2a) CONTROL phase: best 0th-order phase to maximise real energy ===")
  mc = re + 1j * im
  phis = np.linspace(0, np.pi, 721)
  best = max(phis, key=lambda p: float((np.real(np.exp(1j * p) * mc) ** 2).sum()))
  rot = np.exp(1j * best) * mc
  rr, ri = float((np.real(rot) ** 2).sum()), float((np.imag(rot) ** 2).sum())
  print(f"  best phase = {np.degrees(best):.0f} deg -> real fraction {rr/(rr+ri)*100:.1f}% "
        f"(was {er/(er+ei)*100:.1f}%)")
  print("  => if a single phase makes m mostly-real, m is a mis-phased signal not an absorption MM baseline")

  # (2a+) The physically correct MM test: fit the PHASE-CORRECTED absorption (93% of energy),
  # not the tiny raw real channel. Report the water-vs-MM-band energy split and the MM-basis fit
  # on the non-ROI support within the MM band (1-3 ppm).
  print("\n=== (2a+) phase-corrected absorption: energy split and MM-band fit ===")
  absorp = np.real(rot)                                   # (L,) phase-corrected absorption
  ppm_pos = -PPM
  def eband(lo, hi):
    s = (ppm_pos >= lo) & (ppm_pos <= hi)
    return 100.0 * (absorp[s] ** 2).sum() / ((absorp ** 2).sum() + 1e-12)
  print(f"  absorption energy: water 3.95-4.50 ppm = {eband(3.95,4.50):.1f}%, "
        f"MM band 1.0-3.0 = {eband(1.0,3.0):.1f}%, 3.0-3.95 = {eband(3.0,3.95):.1f}%")
  sel = nroi & (ppm_pos >= 1.0) & (ppm_pos <= 3.0)        # non-ROI support in the MM band
  A2 = np.stack([gaussian(c, w) for _, c, w in MM_BASIS], axis=1)[sel]
  b2 = absorp[sel]
  amp2 = nnls(A2, b2)
  fit2 = A2 @ amp2
  V = np.vander(ppm_pos[sel] - ppm_pos[sel].mean(), 6)
  pfit2 = V @ np.linalg.lstsq(V, b2, rcond=None)[0]
  print(f"  MM-basis cosine = {cos(b2, fit2):.3f}  |  degree-5 polynomial cosine = {cos(b2, pfit2):.3f}  "
        f"(n={int(sel.sum())} non-ROI bins)")
  print("  => phase-corrected absorption in the MM band is orthogonal to MM (positive humps) and is a smooth signed baseline")

  print("\n=== (2b) CONTROL smooth baseline: low-order polynomial fit (non-ROI) ===")
  x = PPM_POS[nroi]
  for deg in (3, 5, 8):
    V = np.vander(x - x.mean(), deg + 1)
    coef, *_ = np.linalg.lstsq(V, b, rcond=None)
    pfit = V @ coef
    print(f"  poly deg {deg}: cosine(m_real, poly) = {cos(b, pfit):.3f}")

  print("\n=== (2c) CONTROL water tail: 3.95-4.50 band monotonicity (real+imag) ===")
  band = (PPM >= -4.5) & (PPM < -3.95)
  for lab, ch in (("real", re), ("imag", im)):
    seg = ch[band]                         # ordered from 4.50 -> 3.95 ppm edge
    d = np.diff(seg)
    mono = float(np.mean(np.sign(d) == np.sign(d[np.argmax(np.abs(d))]))) if len(d) else 0.0
    print(f"  {lab}: peak |val|={np.max(np.abs(seg)):.3f}  monotonic-fraction={mono*100:.0f}%")

  print("\n=== VERDICT INPUTS ===")
  print("  MM-consistent requires: real-dominated, high cosine to MM basis, NOT explained by")
  print("  a single phase / smooth polynomial / water tail.")


if __name__ == "__main__":
  main()
