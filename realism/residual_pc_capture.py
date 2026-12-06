#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Gate 0 of the CFM-residual design (experiments/2026-08-cfm-residual/design.md).

Residual definition, fixed here for the whole campaign: for a complex-as-2ch spectrum x,
    resid(x) = concat(re, im) - lowpass(concat(re, im), kernel=129)
i.e. the high-pass part of both channels, flattened to one 2L vector per spectrum.
PCA is computed on mean-centred residual sets. "Capture" of a real PC direction v by a set S
= squared norm of the projection of v onto span(top-10 PCs of S) — the same quantity the
runs.md (run_residual_subspace_phase) table reports (recomputed here; thresholds are relative to
THIS implementation's baseline, per the design page).

Outputs (gate 0):
  - baseline: capture of real PC1..6 by the envelope-only candidate residuals (=highpass(sim))
  - self-reference: capture by the real construction half (upper bar)
  - 0a: fraction of real PC3/PC6 energy surviving the smooth-basis orthogonal projection
  - 0b: fraction surviving a hard non-ROI mask (ROI 3.95:3.65, 3.35:2.85, 2.55:1.80) [doc only]
  - 0c: capture after the B construction (paste P-perp real residuals onto highpass(sim))

Usage: python realism/residual_pc_capture.py [--n_sim 2000] [--kernel 129]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from realism_gap_decomposition import lowpass  # noqa: E402


def renorm(x):
  p = np.abs(x).reshape(len(x), -1).max(axis=1)[:, None, None] + 1e-12
  return (x / p).astype(np.float32)


def resid(x, kernel):
  """(N, 2, L) -> (N, 2L) high-pass residual, per channel."""
  n, _, L = x.shape
  flat_re = x[:, 0] - lowpass(x[:, 0], kernel)
  flat_im = x[:, 1] - lowpass(x[:, 1], kernel)
  return np.concatenate([flat_re, flat_im], axis=1).astype(np.float32)


def top_pcs(R, k=10):
  Rc = R - R.mean(axis=0, keepdims=True)
  _, s, vt = np.linalg.svd(Rc, full_matrices=False)
  var = s ** 2 / (s ** 2).sum()
  return vt[:k], var[:k]


def capture(v, basis_rows):
  """||proj of unit vector v onto span(rows)||^2."""
  c = basis_rows @ v
  return float((c ** 2).sum())


def roi_mask_2ch(L):
  pos = -np.linspace(-4.5, -1.0, L)
  m = np.zeros(L, dtype=np.float32)
  for lo, hi in [(3.65, 3.95), (2.85, 3.35), (1.80, 2.55)]:
    m[(pos >= lo) & (pos <= hi)] = 1.0
  return np.concatenate([m, m])


def main():
  ap = argparse.ArgumentParser()
  cache = ROOT / "outputs" / "cache" / "two_sample_panel"
  ap.add_argument("--sim", default=str(cache / "sim_10000-1_off_2048.npy"))
  ap.add_argument("--real", default=str(cache / "biggaba_processed_big_gaba_off_2048.npy"))
  ap.add_argument("--kernel", type=int, default=129)
  ap.add_argument("--n_sim", type=int, default=2000)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()

  sim = renorm(np.load(args.sim).astype(np.float32))
  real = renorm(np.load(args.real).astype(np.float32))
  # Donor split identical to export_candidate.py --donor_half: construction = first 318 of
  # the rng(12345) permutation; scoring = the rest.
  perm = np.random.default_rng(12345).permutation(len(real))
  constr, score = real[perm[:318]], real[perm[318:]]
  rng = np.random.default_rng(args.seed)
  sim = sim[rng.permutation(len(sim))[: args.n_sim]]
  L = sim.shape[-1]
  print(f"[gate0] sim {sim.shape} constr {constr.shape} score {score.shape} kernel {args.kernel}")

  R_score = resid(score, args.kernel)
  R_constr = resid(constr, args.kernel)
  R_sim = resid(sim, args.kernel)          # envelope-only candidate residual == highpass(sim)

  pcs_real, var_real = top_pcs(R_score, k=10)
  pcs_sim, _ = top_pcs(R_sim, k=10)
  pcs_constr, _ = top_pcs(R_constr, k=10)

  print("\nreal(score) PC | var% | capture by env-only cand | by real constr half (self-ref)")
  base, selfref = {}, {}
  for k in range(6):
    v = pcs_real[k]
    base[k + 1] = capture(v, pcs_sim)
    selfref[k + 1] = capture(v, pcs_constr)
    print(f"  PC{k+1}  {var_real[k]*100:5.1f}%   {base[k+1]:.3f}   {selfref[k+1]:.3f}")

  # ---- 0a: smooth-basis orthogonal projection survival
  from lcm_probe import load_basis_matrix
  mets = ["Cr", "GABA", "Gln", "Glu", "NAA"]
  B = load_basis_matrix(mets, L)                       # (L, 5) complex
  Bs = np.stack([lowpass(B.real.T, args.kernel), lowpass(B.imag.T, args.kernel)])  # smooth
  B_sm = (Bs[0] + 1j * Bs[1]).T
  for name, Bc in (("raw", B), ("smooth", B_sm)):
    cols = np.concatenate([np.concatenate([Bc.real, -Bc.imag], axis=0),
                           np.concatenate([Bc.imag, Bc.real], axis=0)], axis=1)  # (2L, 10)
    Q, _ = np.linalg.qr(cols)
    for k in (3, 6):
      v = pcs_real[k - 1]
      surv = 1.0 - float(((Q.T @ v) ** 2).sum())
      print(f"[0a] PC{k} energy surviving P-perp({name} basis span): {surv:.3f}")

  # ---- 0b: hard non-ROI mask survival (documentation only)
  m = roi_mask_2ch(L)
  for k in (3, 6):
    v = pcs_real[k - 1]
    print(f"[0b] PC{k} energy OUTSIDE ROI windows: {float(((v*(1-m))**2).sum()):.3f} "
          f"(inside: {float(((v*m)**2).sum()):.3f})")

  # ---- 0c: B construction = highpass(sim) + P-perp(smooth) paste of a random constr residual
  cols = np.concatenate([np.concatenate([B_sm.real, -B_sm.imag], axis=0),
                         np.concatenate([B_sm.imag, B_sm.real], axis=0)], axis=1)
  Q, _ = np.linalg.qr(cols)
  paste = R_constr[rng.integers(0, len(R_constr), len(R_sim))]
  paste = paste - (paste @ Q) @ Q.T
  # RMS-match beta: scale paste to the score-half residual RMS (beta fixed, not tuned)
  beta = 1.0
  R_b = R_sim + beta * paste
  pcs_b, _ = top_pcs(R_b, k=10)
  print("\n[0c] capture after B construction (paste P-perp real residual):")
  for k in range(6):
    v = pcs_real[k]
    print(f"  PC{k+1}  {capture(v, pcs_b):.3f}  (baseline {base[k+1]:.3f}, "
          f"self-ref {selfref[k+1]:.3f})")


if __name__ == "__main__":
  main()
