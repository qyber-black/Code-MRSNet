# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

# models/nuisance/fit_nuisance.py - per-spectrum physics nuisance parameters of real donors
#
# Plan A phase 1. For each BigGABA donor spectrum, fit the matched FID-A basis over a
# (broadening sigma, zero-order phase, frequency-shift) grid with a bounded linear solve
# (batched-GPU pattern from realism/lcm_probe.py fit_batch), and record the per-spectrum
# nuisance vector:
#   sigma*, phase*, shift*, baseline poly coeffs (deg1 x 2 channels), residual RMS, conc coeffs.
# The default shift grid is zero, preserving v1; pass --shifts for upstream ROI design.
#
#   python -m models.nuisance.fit_nuisance --out outputs/nuisance/donor_params.npz

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "realism"))

from lcm_probe import gaussian_broaden_columns, load_basis_matrix  # noqa: E402

METS = ["Cr", "GABA", "Gln", "Glu", "NAA"]


def load_donors() -> np.ndarray:
  real = np.load(ROOT / "outputs/cache/two_sample_panel/biggaba_processed_big_gaba_off_2048.npy")
  perm = np.random.default_rng(12345).permutation(len(real))
  return real[perm[:318]].astype(np.float32)


def shift_columns(mat: np.ndarray, shift_bins: float) -> np.ndarray:
  """Shift complex basis columns by a possibly fractional number of FFT bins."""
  if shift_bins == 0:
    return mat
  grid = np.arange(mat.shape[0], dtype=np.float64)
  sample_at = np.clip(grid - float(shift_bins), 0.0, float(mat.shape[0] - 1))
  out = np.empty_like(mat)
  for j in range(mat.shape[1]):
    out[:, j] = (
        np.interp(sample_at, grid, np.real(mat[:, j]))
        + 1j * np.interp(sample_at, grid, np.imag(mat[:, j]))
    )
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", default="outputs/nuisance/donor_params.npz")
  ap.add_argument("--input", choices=["donors", "sim"], default="donors",
                  help="sim = clean SIM subset, the reference point for delta distributions")
  ap.add_argument("--n_sim", type=int, default=500)
  ap.add_argument("--sigmas", default="0,1,2,3,4,5,6,7,8,10,12,14,16,18,20,22,24,28")
  ap.add_argument("--shifts", default="0",
                  help="Comma-separated frequency shifts in FFT bins; default 0 preserves v1")
  ap.add_argument("--n_phase", type=int, default=24)
  ap.add_argument("--poly_deg", type=int, default=1)
  ap.add_argument("--iters", type=int, default=400)
  args = ap.parse_args()

  import torch

  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  if args.input == "donors":
    Y = load_donors()                                         # (N, 2, L)
  else:
    sim = np.load(ROOT / "outputs/cache/two_sample_panel/sim_10000-1_off_2048.npy")
    Y = sim[np.random.default_rng(0).permutation(len(sim))[: args.n_sim]].astype(np.float32)
  N, _, L = Y.shape
  sigmas = [float(s) for s in args.sigmas.split(",")]
  shifts = [float(s) for s in args.shifts.split(",")]
  phases = np.linspace(0, 360, args.n_phase, endpoint=False)

  basis_mat = load_basis_matrix(METS, L)                        # (L, 5) complex
  n_met = len(METS)
  ramp = np.linspace(-1.0, 1.0, L)
  poly = np.stack([ramp ** d for d in range(args.poly_deg + 1)], axis=1)
  zero = np.zeros_like(poly)
  base = np.concatenate([np.concatenate([poly, zero]), np.concatenate([zero, poly])], axis=1)
  n_base = base.shape[1]
  K = n_met + n_base

  designs, grid = [], []
  for sigma in sigmas:
    b = gaussian_broaden_columns(basis_mat, sigma)
    for shift in shifts:
      bs = shift_columns(b, shift)
      for ph in phases:
        bp = bs * np.exp(1j * np.deg2rad(ph))
        designs.append(np.concatenate(
            [np.concatenate([np.real(bp), np.imag(bp)]), base], axis=1))
        grid.append((sigma, ph, shift))
  A = torch.tensor(np.stack(designs), dtype=torch.float32, device=dev)   # (G, 2L, K)
  T = torch.tensor(np.concatenate([Y[:, 0], Y[:, 1]], axis=1).T,
                   dtype=torch.float32, device=dev)                      # (2L, N)

  G = A.transpose(1, 2) @ A
  B = A.transpose(1, 2) @ T
  step = 1.0 / torch.linalg.eigvalsh(G)[:, -1].clamp(min=1e-12)
  x = torch.linalg.solve(G + 1e-6 * torch.eye(K, device=dev), B)
  x[:, :n_met].clamp_(min=0)
  for _ in range(args.iters):
    x = x - step[:, None, None] * (G @ x - B)
    x[:, :n_met].clamp_(min=0)

  cost = 0.5 * (x * (G @ x)).sum(1) - (B * x).sum(1)                     # (G, N)
  best = cost.argmin(dim=0)                                              # (N,)
  ar = torch.arange(N, device=dev)
  xb = x[best, :, ar]                                                    # (N, K)
  resid = (A[best] @ xb[:, :, None])[:, :, 0] - T.T                      # (N, 2L)
  rms = torch.sqrt((resid ** 2).mean(1)).cpu().numpy()

  grid = np.array(grid)
  params = {
      "sigma": grid[best.cpu().numpy(), 0],
      "phase_deg": grid[best.cpu().numpy(), 1],
      "shift_bins": grid[best.cpu().numpy(), 2],
      "baseline": xb[:, n_met:].cpu().numpy(),                           # (N, 4)
      "resid_rms": rms,
      "conc": xb[:, :n_met].cpu().numpy(),
      "mets": np.array(METS),
      "sigma_grid": np.array(sigmas), "shift_grid": np.array(shifts),
      "n_phase": args.n_phase,
  }
  out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
  np.savez(out, **params)

  def pct(v):
    return np.round(np.percentile(v, [5, 25, 50, 75, 95]), 3)
  print(f"[fit] N={N} grid={len(designs)} designs")
  print(f"[fit] sigma  p5/25/50/75/95: {pct(params['sigma'])}")
  print(f"[fit] phase  p5/25/50/75/95: {pct(params['phase_deg'])}")
  print(f"[fit] shift  p5/25/50/75/95: {pct(params['shift_bins'])}")
  print(f"[fit] rms    p5/25/50/75/95: {pct(params['resid_rms'])}")
  for k in range(4):
    print(f"[fit] base{k} p5/25/50/75/95: {pct(params['baseline'][:, k])}")
  print(f"[fit] saved {out}")


if __name__ == "__main__":
  main()
