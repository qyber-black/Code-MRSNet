#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Concentration-preservation losses for the OFF CycleGAN generator, outside the reference windows.

The released recipe (cycle 10, identity 0.5, adversarial 1) has no preservation term, and the
label-preservation diagnostic finds the GAN_e label shift outside the W10 reference windows: the
generator output there drops the simulated metabolite tails. Inside the windows the generator output
is replaced (ROI lock with injected noise), so both losses act on the outside bins only, on the
constructed fake_exp minus real_sim, in the generator's own units (native [real, imaginary] OFF lanes
on the 2048-bin grid, divided by the row's OFF ROI peak magnitude; ppm axis -4.5..-1.0 as the model's
_roi_mask).

* keepout: lambda * L1(lowpass(fake_exp), lowpass(real_sim)) over the outside bins, the model's own
  low-pass (reflect pad, average pool, cfg.lowpass_keep_smooth_kernel) -- the existing low-pass keep
  loss with the complement of the W10 mask. The existing loss cannot be pointed at the complement:
  keep_roi_ppm_ranges also defines the ROI lock, so changing it would change the recipe itself.
* proj: lambda * mean over rows of ||U^T vec(d_out)|| / ||U^T vec(real_sim)||, d_out the outside part
  of fake_exp - real_sim and U a fixed orthonormal basis of the OFF metabolite span: the diagnostic's
  basis (basis_<block>.npy, OFF channel), every metabolite at every whole-bin shift over the range of
  the block's fitted row shifts, each with a free complex amplitude (real and quadrature columns),
  residualised against Legendre polynomials of degree <= 3 per lane over the full band (the
  diagnostic's nuisance), then truncated by SVD to PROJ_ENERGY of the span's energy. The ratio is the
  size of the metabolite-shaped change relative to the row's own metabolite content; it needs no
  labels and is zero exactly when d_out has no component in the span.

Both are added to the generator loss through CycleGANTorch._sim_to_exp_regularizers, into the
lowpass_keep_roi_sim_to_exp term, which the released recipe leaves at zero (checked), so the logged
history carries the new loss under that name. Nothing of the bound trainer or model code changes.
"""

from __future__ import annotations

import contextlib

import numpy as np

from models.cyclegan import matched_inputs as mi

PROJ_ENERGY = 0.999
POLY_DEGREE = 3
EPS = 1e-8


def outside_mask(length: int = 2048) -> np.ndarray:
  """Bins outside the W10 reference windows on the generator grid."""
  return ~mi.protected_mask(length)


def native_lanes(bank_complex: np.ndarray) -> np.ndarray:
  """Bank-convention complex spectra (imag lane + 1j real lane) -> native [real, imaginary] lanes."""
  return np.stack([bank_complex.imag, bank_complex.real], axis=-2)


def build_projector(basis: np.ndarray, shifts: np.ndarray) -> tuple[np.ndarray, dict]:
  """Orthonormal basis U [2 * F, k] of the OFF metabolite span over the given shifts, baseline removed."""
  from models.cyclegan.GAN_check.analysis import diagnose_label_preservation as lp
  f = basis.shape[-1]
  cols = []
  for s in shifts:
    shifted = lp.shifted(basis[:, 0, :], float(s))  # [5, F] bank complex, OFF channel
    for m in range(shifted.shape[0]):
      for amp in (1.0, 1j):  # free complex amplitude: real and quadrature columns
        cols.append(native_lanes(amp * shifted[m]).reshape(-1))
  a = np.stack(cols, axis=1)  # [2F, n]
  poly = lp.legendre(np.ones(f, dtype=bool), f)  # [deg+1, F]
  nuis = []
  for lane in range(2):
    for p in poly:
      v = np.zeros((2, f))
      v[lane] = p
      nuis.append(v.reshape(-1))
  q, _ = np.linalg.qr(np.stack(nuis, axis=1))
  a = a - q @ (q.T @ a)
  u, s, _ = np.linalg.svd(a, full_matrices=False)
  energy = np.cumsum(s ** 2) / np.sum(s ** 2)
  k = int(np.searchsorted(energy, PROJ_ENERGY) + 1)
  info = {"columns": int(a.shape[1]), "rank_kept": k, "energy_kept": float(energy[k - 1]),
          "shifts": [float(x) for x in shifts], "nuisance_columns": len(nuis), "singular_value_ratio_kept":
          float(s[k - 1] / s[0])}
  return u[:, :k].astype(np.float32), info


def keepout_term(model, fake_exp, real_sim, weight: float):
  """Low-pass keep loss over the outside bins (the model's low-pass and L1)."""
  import torch
  mask = torch.from_numpy(outside_mask(fake_exp.shape[-1])).to(fake_exp.device)
  kernel = int(model.cfg.lowpass_keep_smooth_kernel)
  fake_lp = model._lowpass(fake_exp, kernel)
  sim_lp = model._lowpass(real_sim, kernel)
  return float(weight) * model.l1(fake_lp[..., mask], sim_lp[..., mask])


class ProjTerm:
  """Projection penalty with a fixed projector, cached per device."""

  def __init__(self, projector: np.ndarray, weight: float):
    self.u = projector
    self.weight = float(weight)
    self.cache = {}

  def __call__(self, model, fake_exp, real_sim):
    import torch
    key = (fake_exp.device, fake_exp.dtype)
    if key not in self.cache:
      self.cache[key] = (torch.from_numpy(self.u).to(fake_exp.device, fake_exp.dtype),
                         torch.from_numpy(outside_mask(fake_exp.shape[-1])).to(fake_exp.device, fake_exp.dtype))
    u, out = self.cache[key]
    b = fake_exp.shape[0]
    d_out = ((fake_exp - real_sim) * out).reshape(b, -1)
    num = torch.linalg.vector_norm(d_out @ u, dim=1)
    den = torch.linalg.vector_norm(real_sim.reshape(b, -1) @ u, dim=1)
    return self.weight * torch.mean(num / (den + EPS))


def make_term(kind: str, weight: float, projector: np.ndarray | None = None):
  """The extra loss callable (model, fake_exp, real_sim) -> scalar tensor, or None for the recipe."""
  if kind == "none":
    return None
  if kind == "keepout":
    return lambda model, fake, sim: keepout_term(model, fake, sim, weight)
  if kind == "proj":
    if projector is None:
      raise ValueError("proj needs a projector")
    return ProjTerm(projector, weight)
  raise ValueError(kind)


@contextlib.contextmanager
def installed(term):
  """Add term to the generator's regularisers for the duration (no-op for None)."""
  if term is None:
    yield
    return
  from unittest.mock import patch

  from mrsnet.gan_torch.cyclegan_1d import CycleGANTorch
  original = CycleGANTorch._sim_to_exp_regularizers

  def wrapped(model, fake_exp, real_sim):
    if float(model.cfg.lambda_lowpass_keep_roi) != 0.0:
      raise RuntimeError("recipe uses lowpass_keep_roi; the variant loss would be mixed into it")
    out = original(model, fake_exp, real_sim)
    out["lowpass_keep_roi_sim_to_exp"] = out["lowpass_keep_roi_sim_to_exp"] + term(model, fake_exp, real_sim)
    return out

  with patch.object(CycleGANTorch, "_sim_to_exp_regularizers", wrapped):
    yield


def self_test(projector: np.ndarray, seed: int = 0) -> dict:
  """CPU check: zero for an increment orthogonal to the span, positive for a basis-shaped one."""
  import torch
  rng = np.random.default_rng(seed)
  f = projector.shape[0] // 2
  out = outside_mask(f)
  sim = torch.from_numpy(rng.standard_normal((4, 2, f)).astype(np.float32))
  u = projector.astype(np.float64)
  sel = np.tile(out, 2)
  u_out = u[sel]  # the span's rows on the outside bins
  # orthogonal: an outside-only increment with its least-squares component on u_out removed exactly,
  # so U^T v = u_out^T v = 0; basis-shaped: the outside part of a vector of the span
  w = rng.standard_normal((4, int(sel.sum())))
  w = w - (w @ u_out) @ np.linalg.solve(u_out.T @ u_out, u_out.T)
  v = np.zeros((4, 2 * f))
  v[:, sel] = w
  orth = torch.from_numpy(v.reshape(4, 2, f).astype(np.float32))
  s = np.zeros((4, 2 * f))
  s[:, sel] = rng.standard_normal((4, u.shape[1])) @ u_out.T
  shaped = torch.from_numpy(s.reshape(4, 2, f).astype(np.float32))

  class Stub:
    pass

  term = ProjTerm(projector, 1.0)
  zero = float(term(Stub(), sim + orth, sim))
  pos = float(term(Stub(), sim + shaped, sim))
  none = float(term(Stub(), sim, sim))
  return {"orthogonal_increment": zero, "basis_shaped_increment": pos, "no_increment": none,
          "orthogonal_relative_to_shaped": zero / pos if pos else float("nan")}
