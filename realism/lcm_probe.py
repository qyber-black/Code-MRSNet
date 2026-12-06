#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Concentration-preservation probe by linear-combination-model fit (protocol section 3.1).

Every realism number produced so far rests on a ridge-regression proxy. Protocol section 3 requires
recovered-vs-input concentrations from an INDEPENDENT linear-combination-model fit, and section 0
makes the pairing mandatory: a realism number is inadmissible without a passing concentration probe.

LCModel is proprietary and neither Osprey nor FSL-MRS nor MATLAB is installed on this host, so the
fit is done directly against the repo's own FID-A basis, which is what an LCM fit is: a linear
combination of metabolite model spectra with nuisance terms. The basis is loaded through
`mrsnet.basis.Basis` — the same object `mrsnet/basis_lls.py` uses for QNet's LLS module — so the
basis handling is the repo's, not a reimplementation.

## What a matched basis does and does not measure

The SIM spectra were generated from this same basis. The fit is therefore matched, which makes it
OPTIMISTIC about absolute accuracy and says nothing about quantification on real scanner data.
That is the right control for the question actually being asked here — *did the transform destroy
recoverable concentration information* — because any degradation is then attributable to the
transform alone and not to basis mismatch. Do not quote these numbers as quantification accuracy.

Nuisance terms fitted per spectrum, mirroring what `basis_lls.py` calls imperfection factors:
zero-order phase, a global Gaussian broadening, and a low-order polynomial baseline.

    python realism/lcm_probe.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SIM_DIR = ("data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/"
           "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")


def load_basis_matrix(metabolites, n_freqs: int, acquisition: str = "edit_off") -> np.ndarray:
  """(n_freqs, n_metabolites) complex basis, via the repo's own Basis object."""
  import mrsnet.basis as basis
  from mrsnet.cfg import Cfg

  # Cfg resolves data/basis from the location of the CLI entry point; without init,
  # Cfg.val["path_basis"] is None and Basis.setup() fails on a path join.
  if Cfg.val["path_basis"] is None:
    Cfg.init(str(ROOT / "mrsnet.py"))

  obj = basis.Basis(metabolites=metabolites, source="fid-a-2d", manufacturer="siemens",
                    omega=123.23, linewidth=2.0, pulse_sequence="megapress",
                    sample_rate=2000.0, samples=4096
                    ).setup(Cfg.val["path_basis"], search_basis=Cfg.val["search_basis"])
  out = np.zeros((n_freqs, len(metabolites)), dtype=complex)
  for i, met in enumerate(metabolites):
    spec = obj.spectra[met][acquisition]
    # Must use the SAME ppm window+resample the exported spectra went through
    # (Dataset.export -> Spectrum.rescale_fft). Truncating get_f() to n_freqs, as
    # basis_lls.py does, leaves the basis on a different frequency axis, and the fit then
    # fails even its own matched-basis control.
    f, _ = spec.rescale_fft(high_ppm=-4.5, low_ppm=-1.0, npts=n_freqs)
    out[:, i] = f
  return out


def gaussian_broaden_columns(mat: np.ndarray, sigma: float) -> np.ndarray:
  if sigma <= 0:
    return mat
  n = int(6 * sigma) | 1
  pos = np.arange(n) - n // 2
  k = np.exp(-0.5 * (pos / sigma) ** 2)
  k /= k.sum()
  pad = n // 2
  out = np.empty_like(mat)
  for j in range(mat.shape[1]):
    col = np.pad(mat[:, j], (pad, pad), mode="reflect")
    out[:, j] = np.convolve(col, k, mode="valid")
  return out


def fit_one(y: np.ndarray, basis_mat: np.ndarray, sigmas, poly_deg: int = 1):
  """Non-negative complex LCM fit over a broadening/phase grid.

  Three things this gets right that the first version did not, each verified as necessary by the
  diagnostic in FAILED_RUNS.md 2026-08-05:

  - **Complex.** Real and imaginary parts are stacked, so phase is a genuine fitted parameter
    rather than something the real part absorbs.
  - **Non-negative metabolite coefficients**, as LCModel constrains them. Concentrations cannot be
    negative, and without the constraint the solver trades large cancelling coefficients.
  - **Baseline restricted to degree 1 by default.** A free degree-4 polynomial over the full
    window absorbed the entire signal and drove every metabolite coefficient to ~0.004 regardless
    of the spectrum. The baseline is also given its own coefficients per channel and left
    free-sign, while the metabolites stay bounded below at zero.
  """
  from scipy.optimize import lsq_linear

  n = len(y)
  n_met = basis_mat.shape[1]
  ramp = np.linspace(-1.0, 1.0, n)
  poly = np.stack([ramp ** d for d in range(poly_deg + 1)], axis=1)
  zero = np.zeros_like(poly)
  # baseline acts independently on each channel
  base_cols = np.concatenate([np.concatenate([poly, zero]),
                              np.concatenate([zero, poly])], axis=1)
  target = np.concatenate([np.real(y), np.imag(y)])
  n_base = base_cols.shape[1]
  lo = np.concatenate([np.zeros(n_met), np.full(n_base, -np.inf)])
  hi = np.full(n_met + n_base, np.inf)

  best = (np.inf, np.zeros(n_met))
  for sigma in sigmas:
    b = gaussian_broaden_columns(basis_mat, sigma)
    for phase in np.arange(0, 360, 20):
      bp = b * np.exp(1j * np.deg2rad(phase))
      design = np.concatenate([np.concatenate([np.real(bp), np.imag(bp)]), base_cols], axis=1)
      sol = lsq_linear(design, target, bounds=(lo, hi), max_iter=60)
      if sol.cost < best[0]:
        best = (float(sol.cost), sol.x[:n_met])
  return best[1]


def fit_batch(Y: np.ndarray, basis_mat: np.ndarray, sigmas, poly_deg: int = 1,
              device: str = "cuda", n_phase: int = 18, iters: int = 300):
  """Batched GPU equivalent of `fit_one` over a whole set of spectra.

  `fit_one` re-derives and re-solves the design matrix for every spectrum, but the design depends
  only on (sigma, phase) — never on the data. For a 120-spectrum arm that is 10,800 constrained
  solves standing in for 90 distinct designs, which is why the reference implementation takes
  about 5 minutes per arm on CPU.

  Here each of the G = len(sigmas) * n_phase designs is built once and solved against ALL spectra
  at once. The bounded solve is projected gradient on the normal equations: with K ~ 9 unknowns
  the Gram matrix is tiny, so the whole grid is a few small batched matmuls.

  Y : (N, 2, L) real/imag spectra.  Returns (N, n_metabolites).
  """
  import torch

  dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
  L = basis_mat.shape[0]
  n_met = basis_mat.shape[1]
  ramp = np.linspace(-1.0, 1.0, L)
  poly = np.stack([ramp ** d for d in range(poly_deg + 1)], axis=1)
  zero = np.zeros_like(poly)
  base = np.concatenate([np.concatenate([poly, zero]), np.concatenate([zero, poly])], axis=1)
  n_base = base.shape[1]
  K = n_met + n_base

  designs = []
  for sigma in sigmas:
    b = gaussian_broaden_columns(basis_mat, sigma)
    for phase in np.linspace(0, 360, n_phase, endpoint=False):
      bp = b * np.exp(1j * np.deg2rad(phase))
      designs.append(np.concatenate(
          [np.concatenate([np.real(bp), np.imag(bp)]), base], axis=1))
  A = torch.tensor(np.stack(designs), dtype=torch.float32, device=dev)      # (G, 2L, K)
  T = torch.tensor(np.concatenate([Y[:, 0], Y[:, 1]], axis=1).T,
                   dtype=torch.float32, device=dev)                         # (2L, N)

  G = A.transpose(1, 2) @ A                                                 # (G, K, K)
  B = A.transpose(1, 2) @ T                                                 # (G, K, N)
  step = 1.0 / torch.linalg.eigvalsh(G)[:, -1].clamp(min=1e-12)             # (G,)
  x = torch.linalg.solve(G + 1e-6 * torch.eye(K, device=dev), B)            # warm start
  x[:, :n_met].clamp_(min=0)
  for _ in range(iters):
    x = x - step[:, None, None] * (G @ x - B)
    x[:, :n_met].clamp_(min=0)

  # 0.5 x'Gx - B'x, monotone in the true residual, so it ranks grid points correctly
  cost = 0.5 * (x * (G @ x)).sum(1) - (B * x).sum(1)                        # (G, N)
  best = cost.argmin(dim=0)                                                 # (N,)
  return x[best, :n_met, torch.arange(x.shape[2], device=dev)].cpu().numpy()


def agreement(recovered: np.ndarray, truth: np.ndarray) -> dict:
  """Bland-Altman and regression statistics, per protocol section 3.1."""
  r = np.corrcoef(recovered, truth)[0, 1]
  slope, intercept = np.polyfit(truth, recovered, 1)
  diff = recovered - truth
  return {"r": float(r), "slope": float(slope), "intercept": float(intercept),
          "bias": float(np.mean(diff)), "loa": float(1.96 * np.std(diff))}


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--n", type=int, default=150)
  ap.add_argument("--sim_dir", default=SIM_DIR)
  ap.add_argument("--seeds", type=int, default=3)
  ap.add_argument("--candidate", action="append", default=[], metavar="LABEL=PATH",
                  help="exported gan_path joblib to gate (repeatable). When given, the arms are "
                       "clean SIM + these artifacts and the synthetic broadened arm is skipped — "
                       "this gates the file that trains MRSNet, not an in-memory re-derivation.")
  ap.add_argument("--cpu", action="store_true",
                  help="use the fit_one CPU reference instead of the batched GPU fit")
  args = ap.parse_args()

  import joblib

  from build_candidate import broaden_persample, renorm

  info = joblib.load(str(ROOT / args.sim_dir / "info.joblib"))
  mets = info["metabolites"]
  truth = np.array([[float(d[m]) for m in mets] for d in info["concentrations"][: args.n]],
                   dtype=np.float64)
  sim = np.load(ROOT / "outputs/cache/two_sample_panel/sim_10000-1_off_2048.npy")[: args.n]
  L = sim.shape[-1]

  print(f"loading basis via mrsnet.basis ... (n_freqs={L}, metabolites={mets})")
  bmat = load_basis_matrix(mets, L)
  print(f"basis matrix {bmat.shape}, column norms "
        f"{np.round(np.abs(bmat).sum(axis=0) / np.abs(bmat).sum(axis=0).max(), 3)}\n")

  sigmas = (0.5, 2.0, 5.0, 9.0, 14.0, 20.0)
  arms = {"clean SIM": [renorm(sim.copy())]}
  if args.candidate:
    for spec in args.candidate:
      label, _, path = spec.partition("=")
      p = Path(path)
      M = joblib.load(str(p if p.is_absolute() else ROOT / p))
      arms[label] = [M["edit_off"][: args.n, 0].astype(np.float32)]
  else:
    for lo, hi in ((2, 22),):
      arms[f"broadened U({lo},{hi})"] = [
          renorm(broaden_persample(sim, lo, hi, np.random.default_rng(s)))
          for s in range(args.seeds)]

  # Exported spectra are max-normalised, so raw coefficients carry an arbitrary per-sample
  # scale — only r is interpretable on them. Sum-normalising BOTH sides to concentration
  # FRACTIONS puts recovered and truth on one scale, which is what makes slope/bias/LoA
  # (the Bland-Altman half of protocol section 3.1) quotable.
  print(f"{'arm':<22}{'metabolite':<8}{'r':>8}   |  fractions: "
        f"{'r':>6}{'slope':>8}{'bias':>9}{'LoA':>9}")
  print("-" * 84)
  for arm, reps in arms.items():
    stats = {m: [] for m in mets}
    fstats = {m: [] for m in mets}
    for M in reps:
      if args.cpu:
        y = M[:, 0] + 1j * M[:, 1]
        rec = np.stack([fit_one(y[i], bmat, sigmas) for i in range(len(M))])
      else:
        rec = fit_batch(M, bmat, sigmas)
      rf = rec / (rec.sum(axis=1, keepdims=True) + 1e-12)
      tf = truth / truth.sum(axis=1, keepdims=True)
      for j, m in enumerate(mets):
        stats[m].append(agreement(rec[:, j], truth[:, j]))
        fstats[m].append(agreement(rf[:, j], tf[:, j]))
    for j, m in enumerate(mets):
      s, fs = stats[m], fstats[m]
      f = lambda seq, k: np.mean([x[k] for x in seq])  # noqa: E731
      sd = np.std([x["r"] for x in s])
      tag = f"{f(s, 'r'):.3f}" + (f"+-{sd:.3f}" if len(s) > 1 else "")
      print(f"{arm if j == 0 else '':<22}{m:<8}{tag:>8}   |  "
            f"{f(fs, 'r'):>12.3f}{f(fs, 'slope'):>8.3f}"
            f"{f(fs, 'bias'):>9.4f}{f(fs, 'loa'):>9.4f}")
    m4 = np.mean([np.mean([x["r"] for x in stats[m]]) for m in mets if m != "NAA"])
    print(f"{'':<22}{'mean4':<8}{m4:>8.3f}")
    print()

  print("Matched basis: this measures whether the transform destroyed recoverable information,\n"
        "NOT absolute quantification accuracy. Realism claims stay inadmissible without it.")


if __name__ == "__main__":
  main()
