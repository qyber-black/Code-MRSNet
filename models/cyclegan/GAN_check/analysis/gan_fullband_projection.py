#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Full-band metabolite-span projection penalty for an OFF CycleGAN overlay generator.

The overlay generator (run_clean_core_overlay.py) works over the full band, without the reference
window lock, so nothing but this penalty keeps it from changing the metabolite content of its input.
The penalty is lambda * mean over rows of ||U^T vec(fake_exp - real_sim)|| / ||U^T vec(real_sim)||,
in the generator's own units (native [real, imaginary] OFF lanes, 2048 bins), U a fixed orthonormal
basis of the OFF metabolite span:

* the diagnostic's basis (basis_<block>.npy, OFF channel, bank complex convention), every metabolite at
  every whole-bin shift over the block's fitted shift range and at several extra widths (pure
  Lorentzian and pure Gaussian broadening, LORENTZ_WIDTHS and GAUSS_WIDTHS in Hz, so the span covers
  the 1-10 Hz lines of the broadened training rows), each with a free complex amplitude (real and
  quadrature columns);
* residualised against Legendre polynomials of degree <= POLY_DEGREE per lane over the full band, so
  smooth baselines are outside the span and pass freely (degree 12: features broader than about
  0.3 ppm are treated as baseline);
* columns normalised to unit norm (so broadened lines, which carry less energy, are not dropped), then
  truncated by SVD to PROJ_ENERGY of the span's energy.
Broad macromolecule-like lines (15-25 Hz) are only partly in the span; the self-test reports how much.

The term is added to the generator loss through gan_preservation_losses.installed (the recipe's
lowpass_keep_roi term, which the released recipe leaves at zero and that context manager checks).
"""

from __future__ import annotations

import numpy as np

PROJ_ENERGY = 0.999
POLY_DEGREE = 12
LORENTZ_WIDTHS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
GAUSS_WIDTHS = (2.0, 4.0, 6.0, 8.0, 10.0)
EPS = 1e-8
F = 2048
HZ_PER_BIN = 3.5 * 123.23 / (F - 1)


def broaden(z: np.ndarray, wl: float, wg: float) -> np.ndarray:
  """Broaden complex spectra [..., F] by a Lorentzian wl and Gaussian wg (Hz) in the time domain."""
  k = np.arange(z.shape[-1])
  t = np.minimum(k, z.shape[-1] - k) / (z.shape[-1] * HZ_PER_BIN)
  w = np.exp(-np.pi * wl * t) * np.exp(-((np.pi * wg * t) ** 2) / (4 * np.log(2)))
  return np.fft.fft(np.fft.ifft(z, axis=-1) * w, axis=-1)


def legendre_lanes(f: int, degree: int) -> np.ndarray:
  """Orthonormal basis [2F, 2(degree+1)] of Legendre polynomials per native lane over the full band."""
  x = np.linspace(-1, 1, f)
  cols = []
  for lane in range(2):
    for k in range(degree + 1):
      v = np.zeros((2, f))
      v[lane] = np.polynomial.legendre.Legendre.basis(k)(x)
      cols.append(v.reshape(-1))
  q, _ = np.linalg.qr(np.stack(cols, axis=1))
  return q


def build_projector(basis: np.ndarray, shifts: np.ndarray) -> tuple[np.ndarray, dict]:
  """Orthonormal U [2F, k] of the broadened OFF metabolite span over the shifts, polynomials removed."""
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  from models.cyclegan.GAN_check.analysis import gan_preservation_losses as gl
  f = basis.shape[-1]
  widths = [(w, 0.0) for w in LORENTZ_WIDTHS] + [(0.0, w) for w in GAUSS_WIDTHS]
  cols = []
  for wl, wg in widths:
    off = broaden(basis[:, 0, :], wl, wg)  # [5, F] bank complex
    for s in shifts:
      shifted = lp.shifted(off, float(s))
      for m in range(shifted.shape[0]):
        for amp in (1.0, 1j):
          cols.append(gl.native_lanes(amp * shifted[m]).reshape(-1))
  a = np.stack(cols, axis=1)
  q = legendre_lanes(f, POLY_DEGREE)
  a = a - q @ (q.T @ a)
  a = a / np.linalg.norm(a, axis=0, keepdims=True)  # unit columns: broad lines count as much as narrow ones
  u, s, _ = np.linalg.svd(a, full_matrices=False)
  energy = np.cumsum(s ** 2) / np.sum(s ** 2)
  k = int(np.searchsorted(energy, PROJ_ENERGY) + 1)
  info = {"columns": int(a.shape[1]), "rank_kept": k, "energy_kept": float(energy[k - 1]),
          "shifts": [float(x) for x in shifts], "widths_lorentz_hz": list(LORENTZ_WIDTHS),
          "widths_gauss_hz": list(GAUSS_WIDTHS), "poly_degree": POLY_DEGREE}
  return u[:, :k].astype(np.float32), info


class FullBandProjTerm:
  """Full-band projection penalty with a fixed projector, cached per device."""

  def __init__(self, projector: np.ndarray, weight: float):
    self.u = projector
    self.weight = float(weight)
    self.cache = {}

  def __call__(self, model, fake_exp, real_sim):
    import torch
    key = (fake_exp.device, fake_exp.dtype)
    if key not in self.cache:
      self.cache[key] = torch.from_numpy(self.u).to(fake_exp.device, fake_exp.dtype)
    u = self.cache[key]
    b = fake_exp.shape[0]
    num = torch.linalg.vector_norm((fake_exp - real_sim).reshape(b, -1) @ u, dim=1)
    den = torch.linalg.vector_norm(real_sim.reshape(b, -1) @ u, dim=1)
    return self.weight * torch.mean(num / (den + EPS))


def captured(u: np.ndarray, v: np.ndarray) -> float:
  """Share of the norm of a native-lane vector [2F] that lies in the span of u."""
  return float(np.linalg.norm(u.T @ v) / max(np.linalg.norm(v), 1e-30))


def self_test(projector: np.ndarray, basis: np.ndarray) -> dict:
  """Smooth baselines outside the span, metabolite shapes inside it, broad MM-like lines reported."""
  from models.cyclegan.GAN_check.analysis import gan_preservation_losses as gl
  u = projector.astype(np.float64)
  f = basis.shape[-1]
  rng = np.random.default_rng(0)
  q = legendre_lanes(f, POLY_DEGREE)
  baseline = [captured(u, q @ rng.standard_normal(q.shape[1])) for _ in range(5)]
  ppm = 4.5 - 3.5 * np.arange(f) / (f - 1)
  metabolite = {}
  for m, name in ((4, "NAA"), (1, "GABA"), (0, "Cr")):
    for w in (0.0, 4.0, 8.0):
      v = gl.native_lanes(broaden(basis[m, 0], w, 0.0)).reshape(-1)
      metabolite[f"{name}_+{w:g}Hz"] = captured(u, v)
  mm = {}
  for p0 in (0.91, 1.43, 2.05, 3.00):
    for width in (15.0, 25.0):
      x = (np.arange(f) - (4.5 - p0) / 3.5 * (f - 1)) * HZ_PER_BIN
      line = 1.0 / (width / 2 + 1j * x)
      mm[f"{p0:.2f}ppm_{width:g}Hz"] = captured(u, gl.native_lanes(line).reshape(-1))
  del ppm
  return {"smooth_baseline_captured_max": float(max(baseline)), "metabolite_captured": metabolite,
          "metabolite_captured_min": float(min(metabolite.values())), "mm_like_captured": mm}
