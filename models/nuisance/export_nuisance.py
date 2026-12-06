# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

# models/nuisance/export_nuisance.py - physics-nuisance augmentation export, arms H and L
#
# Ops applied to each clean SIM spectrum (construction-level label safety - no learned
# operator touches the spectrum, only parameterised physics ops):
#   x' = e^{i phi} * broaden_{dsigma}(x) + baseline_poly(deg1 per channel)
# dsigma_i = sqrt(max(sigma*_i^2 - sigma_ref^2, 0)) with sigma_ref = SIM median (Gaussian
# composition); phi centered by removing the 180-degree basis-convention offset.
#
# NOISE OP DELIBERATELY EXCLUDED in v1: (a) the training pipeline already augments with
# adc_normal 0-0.03 noise (dataset name), (b) donor residual RMS (~0.16) is structured
# MM/water content, and residual-RMS-as-white-noise is the category error the matched-noise
# and direct-construction ablations falsified.
#
# arm H: independent uniform over donor [p5, p95] per parameter (hand-tuned analog,
#        the group-paper SOTA control).
# arm L: full-covariance GMM over the joint 6-dim donor vector, k chosen by held-out
#        log-likelihood - the "learned joint distribution" arm.
#
#   python -m models.nuisance.export_nuisance --arm H --seed 1 \
#       --out outputs/nuisance/cand_nuis_H_s1.joblib

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

PHASE_CONVENTION_OFFSET = 180.0  # basis-vs-data sign convention, not a nuisance


def renorm(x: np.ndarray) -> np.ndarray:
  p = np.abs(x).reshape(len(x), -1).max(axis=1)[:, None, None] + 1e-12
  return (x / p).astype(np.float32)


def donor_matrix() -> tuple[np.ndarray, float]:
  d = np.load(ROOT / "outputs/nuisance/donor_params.npz")
  s = np.load(ROOT / "outputs/nuisance/sim_params.npz")
  P = np.column_stack([d["sigma"], d["phase_deg"] - PHASE_CONVENTION_OFFSET, d["baseline"]])
  sigma_ref = float(np.median(s["sigma"]))
  return P.astype(np.float64), sigma_ref


def sample_params(arm: str, n: int, seed: int) -> tuple[np.ndarray, float]:
  P, sigma_ref = donor_matrix()
  rng = np.random.default_rng(seed)
  if arm == "H":
    lo, hi = np.percentile(P, 5, axis=0), np.percentile(P, 95, axis=0)
    out = rng.uniform(lo, hi, size=(n, P.shape[1]))
  else:
    from sklearn.mixture import GaussianMixture
    idx = rng.permutation(len(P))
    half = len(P) // 2
    best = None
    for k in (1, 2, 3, 5):
      gm = GaussianMixture(k, covariance_type="full", random_state=seed,
                           n_init=3).fit(P[idx[:half]])
      ll = gm.score(P[idx[half:]])
      print(f"[armL] k={k} held-out loglik {ll:.3f}", flush=True)
      if best is None or ll > best[0]:
        best = (ll, k)
    k = best[1]
    print(f"[armL] selected k={k}", flush=True)
    gm = GaussianMixture(k, covariance_type="full", random_state=seed, n_init=3).fit(P)
    out = gm.sample(n)[0][rng.permutation(n)]
  return out, sigma_ref


def gaussian_kernel(sigma: float) -> np.ndarray:
  n = max(int(6 * sigma) | 1, 3)
  pos = np.arange(n) - n // 2
  k = np.exp(-0.5 * (pos / max(sigma, 1e-6)) ** 2)
  return k / k.sum()


def apply_ops(x: np.ndarray, p: np.ndarray, sigma_ref: float) -> np.ndarray:
  """x: (2, L) real/imag. p: (sigma_target, phi_deg, b0, b1, b2, b3)."""
  L = x.shape[1]
  z = x[0].astype(np.float64) + 1j * x[1].astype(np.float64)
  dsig = np.sqrt(max(p[0] ** 2 - sigma_ref ** 2, 0.0))
  if dsig > 0.3:
    k = gaussian_kernel(dsig)
    pad = len(k) // 2
    z = np.convolve(np.pad(z, (pad, pad), mode="reflect"), k, mode="valid")
  z = z * np.exp(1j * np.deg2rad(p[1]))
  ramp = np.linspace(-1.0, 1.0, L)
  z = z + (p[2] + p[3] * ramp) + 1j * (p[4] + p[5] * ramp)
  return np.stack([np.real(z), np.imag(z)])


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--arm", choices=["H", "L"], required=True)
  ap.add_argument("--seed", type=int, required=True)
  ap.add_argument("--out", required=True)
  args = ap.parse_args()

  sim = np.load(ROOT / "outputs/cache/two_sample_panel/sim_10000-1_off_2048.npy"
                ).astype(np.float32)
  params, sigma_ref = sample_params(args.arm, len(sim), args.seed)
  print(f"[export] arm {args.arm} seed {args.seed} sigma_ref {sigma_ref}", flush=True)
  print(f"[export] param means {np.round(params.mean(0), 3)}", flush=True)

  out = np.stack([apply_ops(sim[i], params[i], sigma_ref) for i in range(len(sim))])
  Xn = renorm(out)
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  joblib.dump({"edit_off": Xn[:, None, :, :]}, args.out)
  print(f"[export] wrote {args.out}", flush=True)


if __name__ == "__main__":
  main()
