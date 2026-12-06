#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Upstream feasibility gate for a construction-level ROI peak generator.

This diagnostic reuses the donor-fitted nuisance distribution as an oracle.  It
does not train a generator and never reads phantom/downstream results.  For each
labelled clean SIM spectrum it:

1. samples donor-like physical nuisance parameters, optionally conditioned on
   the immutable SIM concentration fractions;
2. renders the original SIM concentrations through the fixed FID-A basis;
3. adds the resulting continuous physical-peak delta to a frozen CycleGAN
   candidate while retaining its learned residual.

The delta is deliberately *not* cropped to the manual ROI.  A metabolite peak
has tails outside any hard window; cropping the delta was already shown to break
matched-basis concentration recovery.  The frozen candidate's learned residual
is unchanged, while the labelled peak component remains globally consistent.

The output is gated with the independent matched-basis LCM probe and held-out
BigGABA Cr/NAA FWHM.  Q is not optimised: prior work showed that a free-form
generator can satisfy a frozen Q adversarially without preserving information.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "realism"))

from models.nuisance.export_nuisance import (  # noqa: E402
    PHASE_CONVENTION_OFFSET,
    gaussian_kernel,
    renorm,
    sample_params,
)
from models.nuisance.fit_nuisance import shift_columns  # noqa: E402
from realism.lcm_probe import agreement, fit_batch, load_basis_matrix  # noqa: E402
from realism.two_sample_panel import (  # noqa: E402
    apply_view,
    frechet_pca,
    mmd2_multiscale,
    reference_bandwidths,
    spread_ratio,
)
from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import (  # noqa: E402
    magnitude,
    measure_fwhm_ppm,
    split_biggaba,
)
from models.cyclegan.GAN_check.analysis.probe_roi_mean_structure import (  # noqa: E402
    edge_taper,
)


SIM_DIR = (
    "data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/"
    "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
)
SIM_CACHE = "outputs/cache/two_sample_panel/sim_10000-1_off_2048.npy"
BASE_CANDIDATE = "outputs/roi_design/s2b_gauss_white_seed123_off.joblib"
HELDOUT_BIGGABA = "outputs/roi_design/biggaba_off_heldout_seed143.npy"
DONOR_PARAMS = "outputs/roi_design/donor_params_shift_train_seed143.npz"
EXTRA_SIM_DIR = (
    "data/sim-spectra/fid-a-2d_2000_2048/siemens/123.23/2.0/"
    "Cr-GABA-GPC-Gln-Glu-MyI-NAA-NAAG-PCh-PCr-Tau-gsh/megapress/"
    "biggaba_like_independent_naa1/1.0-adc_normal-0.0-0.03/10000-1"
)
TRUTH_MIX_DIR = (
    "data/sim-spectra/fid-a-2d_2000_2048/siemens/123.23/2.0/"
    "Cr-GABA-Gln-Glu-NAA/megapress/biggaba_like/"
    "1.0-adc_normal-0.0-0.03/10000-1"
)
ROI_RANGES = ((3.95, 3.65), (3.35, 2.85), (2.55, 1.80))
MMD_SCALES = (0.25, 1.0, 4.0, 16.0, 64.0)
PEAKSHAPE_SMOOTH_DOSES = (0.0, 0.25, 0.5, 0.75)
EXTRA_COMPONENT_SETS = {
    "none": (),
    "cho": ("GPC", "PCh"),
    "cho_myi": ("GPC", "PCh", "MyI"),
    "all7": ("GPC", "PCh", "MyI", "NAAG", "PCr", "Tau", "gsh"),
}


def broaden_to_target_sigma(
    spectra: np.ndarray,
    target_sigma: np.ndarray,
    sigma_ref: float,
) -> np.ndarray:
  """Apply per-spectrum Gaussian linewidth deltas to complex 2-channel spectra."""
  if len(spectra) != len(target_sigma):
    raise ValueError("spectra and target_sigma must have the same length")
  out = np.empty_like(spectra, dtype=np.float32)
  for idx, (spectrum, sigma_target) in enumerate(zip(spectra, target_sigma, strict=True)):
    z = spectrum[0].astype(np.float64) + 1j * spectrum[1].astype(np.float64)
    sigma_delta = np.sqrt(max(float(sigma_target) ** 2 - float(sigma_ref) ** 2, 0.0))
    if sigma_delta > 0.3:
      kernel = gaussian_kernel(sigma_delta)
      pad = len(kernel) // 2
      z = np.convolve(np.pad(z, (pad, pad), mode="reflect"), kernel, mode="valid")
    out[idx, 0] = np.real(z)
    out[idx, 1] = np.imag(z)
  return renorm(out)

def _composition_features(concentrations: np.ndarray) -> np.ndarray:
  """Hellinger-space composition features; finite when donor fits contain zeros."""
  values = np.maximum(np.asarray(concentrations, dtype=np.float64), 0.0)
  fractions = values / (values.sum(axis=1, keepdims=True) + 1e-12)
  return np.sqrt(fractions)


def sample_empirical_params(
    donor_params_path: Path,
    truth: np.ndarray,
    metabolites: list[str],
    sampler: str,
    seed: int,
    condition_k: int,
    stratified_block_size: int,
    copula_spearman: float,
) -> tuple[np.ndarray, float, dict]:
  """Sample complete donor rows, preserving their joint nuisance structure."""
  from sklearn.neighbors import NearestNeighbors

  donor = np.load(donor_params_path)
  donor_metabolites = donor["mets"].tolist()
  if donor_metabolites != metabolites:
    raise ValueError(
        f"donor metabolite order {donor_metabolites} != SIM order {metabolites}"
    )
  donor_concentrations = np.asarray(donor["conc"], dtype=np.float64)
  donor_features = _composition_features(donor_concentrations)
  target_features = _composition_features(truth)
  rng = np.random.default_rng(seed)

  nearest = NearestNeighbors(n_neighbors=min(2, len(donor_features))).fit(donor_features)
  donor_nn = nearest.kneighbors(donor_features, return_distance=True)[0][:, -1]
  target_nn = nearest.kneighbors(target_features, n_neighbors=1, return_distance=True)[0][:, 0]
  support_threshold = float(np.percentile(donor_nn, 95))
  copula_diagnostics = None

  if sampler == "empirical":
    selected = rng.integers(0, len(donor_features), size=len(target_features))
  elif sampler in ("stratified", "copula"):
    if stratified_block_size <= 0:
      raise ValueError("stratified_block_size must be positive")
    sigma_values = np.asarray(donor["sigma"], dtype=np.float64)
    sigma_order = np.argsort(sigma_values)
    copula_scores = None
    copula_gaussian_r = None
    if sampler == "copula":
      if not 0.0 <= copula_spearman < 1.0:
        raise ValueError("copula_spearman must be in [0, 1)")
      from scipy.stats import norm, rankdata, spearmanr
      from sklearn.linear_model import Ridge
      from sklearn.pipeline import make_pipeline
      from sklearn.preprocessing import StandardScaler

      fractions = donor_concentrations / (
          donor_concentrations.sum(axis=1, keepdims=True) + 1e-12
      )
      target_fractions = truth / (truth.sum(axis=1, keepdims=True) + 1e-12)
      feature_indices = [metabolites.index("Glu"), metabolites.index("NAA")]
      n_donor = len(donor_concentrations)
      donor_rank_features = np.column_stack(
          [
              rankdata(fractions[:, idx], method="average") / (n_donor + 1)
              for idx in feature_indices
          ]
      )
      target_rank_features = np.column_stack(
          [
              np.searchsorted(
                  np.sort(fractions[:, idx]), target_fractions[:, idx], side="right"
              )
              / (n_donor + 1)
              for idx in feature_indices
          ]
      )
      sigma_rank = rankdata(sigma_values, method="average") / (n_donor + 1)
      rank_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
      rank_model.fit(donor_rank_features, sigma_rank)
      copula_scores = rank_model.predict(target_rank_features)
      copula_gaussian_r = 2.0 * np.sin(np.pi * copula_spearman / 6.0)
      copula_diagnostics = {
          "features": ["Glu_fraction_rank", "NAA_fraction_rank"],
          "target_spearman": float(copula_spearman),
          "gaussian_correlation": float(copula_gaussian_r),
          "ridge_alpha": 1.0,
      }

    chunks: list[np.ndarray] = []
    for start in range(0, len(target_features), stratified_block_size):
      block_n = min(stratified_block_size, len(target_features) - start)
      edges = np.linspace(0, len(sigma_order), block_n + 1, dtype=np.int64)
      block = np.empty(block_n, dtype=np.int64)
      for stratum_idx, (lo, hi) in enumerate(
          zip(edges[:-1], edges[1:], strict=True)
      ):
        hi = max(hi, lo + 1)
        block[stratum_idx] = sigma_order[rng.integers(lo, hi)]
      if sampler == "copula":
        score_rank = rankdata(
            copula_scores[start : start + block_n], method="average"
        ) / (block_n + 1)
        score_z = norm.ppf(score_rank)
        latent = copula_gaussian_r * score_z + np.sqrt(
            1.0 - copula_gaussian_r**2
        ) * rng.normal(size=block_n)
        sorted_rows = block[np.argsort(sigma_values[block])]
        assigned = np.empty_like(block)
        assigned[np.argsort(latent)] = sorted_rows
        block = assigned
      else:
        rng.shuffle(block)
      chunks.append(block)
    selected = np.concatenate(chunks)
    if sampler == "copula":
      copula_diagnostics["actual_spearman"] = float(
          spearmanr(copula_scores, sigma_values[selected]).statistic
      )
  elif sampler == "conditional":
    k = min(max(1, condition_k), len(donor_features))
    distances, neighbors = nearest.kneighbors(target_features, n_neighbors=k)
    local_scale = np.maximum(distances[:, max(0, k // 4 - 1)], 1e-6)
    weights = np.exp(-0.5 * np.square(distances / local_scale[:, None]))
    weights /= weights.sum(axis=1, keepdims=True)
    selected = np.asarray(
        [neighbors[i, rng.choice(k, p=weights[i])] for i in range(len(neighbors))],
        dtype=np.int64,
    )
  else:
    raise ValueError(f"unsupported empirical sampler {sampler!r}")

  shift_center = float(np.median(donor["shift_bins"]))
  params = np.column_stack(
      [
          donor["sigma"][selected],
          donor["phase_deg"][selected] - PHASE_CONVENTION_OFFSET,
          donor["shift_bins"][selected] - shift_center,
          donor["baseline"][selected],
      ]
  ).astype(np.float64)
  sim_params = np.load(ROOT / "outputs/nuisance/sim_params.npz")
  sigma_ref = float(np.median(sim_params["sigma"]))
  diagnostics = {
      "donor_params": str(donor_params_path.relative_to(ROOT)),
      "n_donors": int(len(donor_features)),
      "condition_feature": "sqrt(concentration_fraction) (Hellinger geometry)",
      "condition_k": int(condition_k) if sampler == "conditional" else None,
      "stratified_block_size": (
          int(stratified_block_size)
          if sampler in ("stratified", "copula")
          else None
      ),
      "copula": copula_diagnostics,
      "donor_nn_p95": support_threshold,
      "target_nn_percentiles": np.percentile(target_nn, [5, 25, 50, 75, 95]).tolist(),
      "target_outside_donor_nn_p95_fraction": float(np.mean(target_nn > support_threshold)),
      "selected_unique_donors": int(len(np.unique(selected))),
      "selected_index_sha1": hashlib.sha1(selected.tobytes()).hexdigest(),
      "shift_center_bins": shift_center,
  }
  return params, sigma_ref, diagnostics


def render_fixed_basis_peaks(
    truth: np.ndarray,
    basis: np.ndarray,
    params: np.ndarray | None,
    sigma_ref: float,
    renderer: str,
    extra_signal: np.ndarray | None = None,
) -> np.ndarray:
  """Render immutable concentrations with global physical nuisance parameters."""
  spectra = truth @ basis.T
  if extra_signal is not None:
    if extra_signal.shape != spectra.shape:
      raise ValueError(
          f"extra signal shape {extra_signal.shape} != target signal shape {spectra.shape}"
      )
    spectra = spectra + extra_signal
  reference = renorm(np.stack([np.real(spectra), np.imag(spectra)], axis=1))
  if params is None:
    return reference

  out = np.empty_like(reference)
  ramp = np.linspace(-1.0, 1.0, reference.shape[-1])
  for idx, (spectrum, row) in enumerate(zip(reference, params, strict=True)):
    z = spectrum[0].astype(np.float64) + 1j * spectrum[1].astype(np.float64)
    sigma_delta = np.sqrt(max(float(row[0]) ** 2 - sigma_ref**2, 0.0))
    if sigma_delta > 0.3:
      kernel = gaussian_kernel(sigma_delta)
      pad = len(kernel) // 2
      z = np.convolve(np.pad(z, (pad, pad), mode="reflect"), kernel, mode="valid")
    if renderer in ("basis_peak", "basis_full"):
      z = shift_columns(z[:, None], float(row[2]))[:, 0]
      z *= np.exp(1j * np.deg2rad(float(row[1])))
    if renderer == "basis_full":
      z += (row[3] + row[4] * ramp) + 1j * (row[5] + row[6] * ramp)
    out[idx, 0] = np.real(z)
    out[idx, 1] = np.imag(z)
  return renorm(out)


def render_componentwise_basis_peaks(
    truth: np.ndarray,
    basis: np.ndarray,
    params: np.ndarray,
    sigma_ref: float,
    sigma_scales: np.ndarray,
) -> np.ndarray:
  """Broaden each metabolite basis component independently before summation."""
  if truth.shape[1] != basis.shape[1] or len(sigma_scales) != truth.shape[1]:
    raise ValueError(
        f"component mismatch: truth={truth.shape}, basis={basis.shape}, "
        f"sigma_scales={sigma_scales.shape}"
    )
  out = np.empty((len(truth), 2, basis.shape[0]), dtype=np.float32)
  for sample_idx, (concentrations, row) in enumerate(zip(truth, params, strict=True)):
    combined = np.zeros(basis.shape[0], dtype=np.complex128)
    for metabolite_idx, scale in enumerate(sigma_scales):
      component = concentrations[metabolite_idx] * basis[:, metabolite_idx]
      sigma_target = float(row[0]) * float(scale)
      sigma_delta = np.sqrt(max(sigma_target**2 - sigma_ref**2, 0.0))
      if sigma_delta > 0.3:
        kernel = gaussian_kernel(sigma_delta)
        pad = len(kernel) // 2
        component = np.convolve(
            np.pad(component, (pad, pad), mode="reflect"), kernel, mode="valid"
        )
      combined += component
    out[sample_idx, 0] = np.real(combined)
    out[sample_idx, 1] = np.imag(combined)
  return renorm(out)


def roi_realism_gate(
    heldout: np.ndarray,
    arms: dict[str, np.ndarray],
    seed: int,
) -> dict:
  """Reference-fixed ROI MMD/FD on one shared candidate subset."""
  real = apply_view(heldout.reshape(len(heldout), -1), "roi", heldout.shape[-1])
  rng = np.random.default_rng(seed)
  n = min(len(real), *(len(value) for value in arms.values()))
  indices = rng.choice(min(len(value) for value in arms.values()), n, replace=False)
  real = real[:n]
  bandwidths = reference_bandwidths(real, MMD_SCALES)
  rows: dict[str, dict] = {}
  for label, spectra in arms.items():
    fake = apply_view(spectra[indices].reshape(n, -1), "roi", spectra.shape[-1])
    rows[label] = {
        "mmd2": mmd2_multiscale(real, fake, bandwidths).tolist(),
        "spread_ratio": spread_ratio(real, fake, bandwidths).tolist(),
        **frechet_pca(real, fake),
    }
  return {
      "n": int(n),
      "candidate_subset_seed": int(seed),
      "scales": list(MMD_SCALES),
      "bandwidths": bandwidths.tolist(),
      "rows": rows,
  }



def fit_batch_componentwise(
    spectra: np.ndarray,
    basis: np.ndarray,
    base_sigmas: np.ndarray,
    sigma_ref: float,
    sigma_scales: np.ndarray,
    device: str = "cuda",
    n_phase: int = 18,
    poly_deg: int = 1,
    iters: int = 300,
) -> np.ndarray:
  """LCM grid with frozen per-metabolite linewidth multipliers."""
  import torch

  if basis.shape[1] != len(sigma_scales):
    raise ValueError(
        f"basis columns {basis.shape[1]} != sigma scales {len(sigma_scales)}"
    )
  dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
  length, n_metabolites = basis.shape
  ramp = np.linspace(-1.0, 1.0, length)
  poly = np.stack([ramp**degree for degree in range(poly_deg + 1)], axis=1)
  zero = np.zeros_like(poly)
  baseline = np.concatenate(
      [np.concatenate([poly, zero]), np.concatenate([zero, poly])], axis=1
  )
  n_parameters = n_metabolites + baseline.shape[1]

  designs = []
  for base_sigma in np.asarray(base_sigmas, dtype=np.float64):
    broadened = np.empty_like(basis)
    for metabolite_idx, scale in enumerate(sigma_scales):
      target_sigma = float(base_sigma) * float(scale)
      delta_sigma = np.sqrt(max(target_sigma**2 - sigma_ref**2, 0.0))
      column = basis[:, metabolite_idx]
      if delta_sigma > 0.3:
        kernel = gaussian_kernel(delta_sigma)
        pad = len(kernel) // 2
        column = np.convolve(
            np.pad(column, (pad, pad), mode="reflect"), kernel, mode="valid"
        )
      broadened[:, metabolite_idx] = column
    for phase in np.linspace(0, 360, n_phase, endpoint=False):
      phased = broadened * np.exp(1j * np.deg2rad(phase))
      designs.append(
          np.concatenate(
              [
                  np.concatenate([np.real(phased), np.imag(phased)]),
                  baseline,
              ],
              axis=1,
          )
      )

  design_tensor = torch.tensor(
      np.stack(designs), dtype=torch.float32, device=dev
  )
  targets = torch.tensor(
      np.concatenate([spectra[:, 0], spectra[:, 1]], axis=1).T,
      dtype=torch.float32,
      device=dev,
  )
  gram = design_tensor.transpose(1, 2) @ design_tensor
  rhs = design_tensor.transpose(1, 2) @ targets
  step = 1.0 / torch.linalg.eigvalsh(gram)[:, -1].clamp(min=1e-12)
  coefficients = torch.linalg.solve(
      gram + 1e-6 * torch.eye(n_parameters, device=dev), rhs
  )
  coefficients[:, :n_metabolites].clamp_(min=0)
  for _ in range(iters):
    coefficients = coefficients - step[:, None, None] * (
        gram @ coefficients - rhs
    )
    coefficients[:, :n_metabolites].clamp_(min=0)
  cost = 0.5 * (coefficients * (gram @ coefficients)).sum(1) - (
      rhs * coefficients
  ).sum(1)
  best = cost.argmin(dim=0)
  return coefficients[
      best, :n_metabolites, torch.arange(coefficients.shape[2], device=dev)
  ].cpu().numpy()


def concentration_gate_componentwise(
    arms: dict[str, np.ndarray],
    truth: np.ndarray,
    metabolites: list[str],
    n: int,
    device: str,
    base_sigmas: np.ndarray,
    sigma_ref: float,
    sigma_scales: np.ndarray,
) -> dict:
  basis = load_basis_matrix(metabolites, next(iter(arms.values())).shape[-1])
  truth = truth[:n]
  truth_fraction = truth / (truth.sum(axis=1, keepdims=True) + 1e-12)
  results: dict[str, dict] = {}
  for label, arm_spectra in arms.items():
    recovered = fit_batch_componentwise(
        arm_spectra[:n],
        basis,
        base_sigmas,
        sigma_ref,
        sigma_scales,
        device=device,
    )
    recovered_fraction = recovered / (recovered.sum(axis=1, keepdims=True) + 1e-12)
    raw = {
        metabolite: agreement(recovered[:, idx], truth[:, idx])
        for idx, metabolite in enumerate(metabolites)
    }
    fractions = {
        metabolite: agreement(recovered_fraction[:, idx], truth_fraction[:, idx])
        for idx, metabolite in enumerate(metabolites)
    }
    four = [metabolite for metabolite in metabolites if metabolite != "NAA"]
    results[label] = {
        "n": int(n),
        "raw": raw,
        "fractions": fractions,
        "mean4_r": float(np.mean([raw[m]["r"] for m in four])),
        "fraction_mean4_r": float(np.mean([fractions[m]["r"] for m in four])),
    }
  return results


def concentration_gate(
    arms: dict[str, np.ndarray],
    truth: np.ndarray,
    metabolites: list[str],
    n: int,
    device: str,
) -> dict:
  basis = load_basis_matrix(metabolites, next(iter(arms.values())).shape[-1])
  sigmas = (0.5, 2.0, 5.0, 9.0, 14.0, 20.0)
  truth = truth[:n]
  truth_fraction = truth / (truth.sum(axis=1, keepdims=True) + 1e-12)
  results: dict[str, dict] = {}
  for label, spectra in arms.items():
    recovered = fit_batch(spectra[:n], basis, sigmas, device=device)
    recovered_fraction = recovered / (recovered.sum(axis=1, keepdims=True) + 1e-12)
    raw = {
        metabolite: agreement(recovered[:, idx], truth[:, idx])
        for idx, metabolite in enumerate(metabolites)
    }
    fractions = {
        metabolite: agreement(recovered_fraction[:, idx], truth_fraction[:, idx])
        for idx, metabolite in enumerate(metabolites)
    }
    four = [metabolite for metabolite in metabolites if metabolite != "NAA"]
    results[label] = {
        "n": int(n),
        "raw": raw,
        "fractions": fractions,
        "mean4_r": float(np.mean([raw[m]["r"] for m in four])),
        "fraction_mean4_r": float(np.mean([fractions[m]["r"] for m in four])),
    }
  return results


def fwhm_gate(arms: dict[str, np.ndarray], n: int) -> dict:
  length = next(iter(arms.values())).shape[-1]
  ppm = np.linspace(-4.5, -1.0, length)
  peaks = {"Cr": 3.03, "NAA": 2.01}
  results: dict[str, dict] = {}
  for label, spectra in arms.items():
    mag = magnitude(spectra[:n])
    row: dict[str, dict] = {}
    for metabolite, peak_ppm in peaks.items():
      widths = np.asarray(
          [measure_fwhm_ppm(spec, ppm, peak_ppm, 0.12) for spec in mag],
          dtype=np.float64,
      )
      row[metabolite] = {
          "n": int(np.isfinite(widths).sum()),
          "median_ppm": float(np.nanmedian(widths)),
          "mean_ppm": float(np.nanmean(widths)),
      }
    results[label] = row
  return results


def project_template_concentration_null(
    template: np.ndarray,
    basis: np.ndarray,
    base_sigmas: np.ndarray,
    sigma_ref: float,
    sigma_scales: np.ndarray,
    roi_edge_bins: int,
    svd_relative_tolerance: float = 1e-6,
) -> tuple[np.ndarray, dict]:
  """Remove the frozen component-LCM-sensitive ROI subspace from a template."""
  length, n_metabolites = basis.shape
  if template.shape != (2, length):
    raise ValueError(f"template shape {template.shape} != {(2, length)}")
  if len(sigma_scales) != n_metabolites:
    raise ValueError("component sigma scale count does not match basis columns")

  taper = roi_taper_mask(length, roi_edge_bins)
  roi = taper > 0
  ramp = np.linspace(-1.0, 1.0, length)[roi]
  poly = np.stack([np.ones_like(ramp), ramp], axis=1)
  zero = np.zeros_like(poly)
  baseline = np.concatenate(
      [np.concatenate([poly, zero]), np.concatenate([zero, poly])], axis=1
  )
  baseline_q, _ = np.linalg.qr(baseline, mode="reduced")

  directions: list[np.ndarray] = []
  for base_sigma in np.asarray(base_sigmas, dtype=np.float64):
    for metabolite_idx, scale in enumerate(sigma_scales):
      column = basis[:, metabolite_idx]
      target_sigma = float(base_sigma) * float(scale)
      delta_sigma = np.sqrt(max(target_sigma**2 - sigma_ref**2, 0.0))
      if delta_sigma > 0.3:
        kernel = gaussian_kernel(delta_sigma)
        pad = len(kernel) // 2
        column = np.convolve(
            np.pad(column, (pad, pad), mode="reflect"),
            kernel,
            mode="valid",
        )
      column = column * taper
      for phased in (column, 1j * column):
        vector = np.concatenate(
            [np.real(phased[roi]), np.imag(phased[roi])]
        )
        vector = vector - baseline_q @ (baseline_q.T @ vector)
        norm = np.linalg.norm(vector)
        if norm > 1e-12:
          directions.append(vector / norm)

  direction_matrix = np.column_stack(directions)
  u, singular_values, _ = np.linalg.svd(direction_matrix, full_matrices=False)
  threshold = float(singular_values[0]) * float(svd_relative_tolerance)
  rank = int(np.sum(singular_values > threshold))
  sensitive_basis = u[:, :rank]

  template_vector = np.concatenate([template[0, roi], template[1, roi]]).astype(
      np.float64
  )
  removed_vector = sensitive_basis @ (sensitive_basis.T @ template_vector)
  projected_vector = template_vector - removed_vector
  projected = np.zeros_like(template, dtype=np.float32)
  n_roi = int(roi.sum())
  projected[0, roi] = projected_vector[:n_roi]
  projected[1, roi] = projected_vector[n_roi:]
  projected_norm = np.linalg.norm(projected_vector)
  max_normalized_overlap = float(
      np.max(np.abs(sensitive_basis.T @ projected_vector))
      / (projected_norm + 1e-12)
  )
  return projected, {
      "method": (
          "ROI-tapered component-basis span, phase quadratures, "
          "degree-1 baseline residualization"
      ),
      "base_sigmas": np.asarray(base_sigmas, dtype=np.float64).tolist(),
      "sigma_ref": float(sigma_ref),
      "sigma_scales": np.asarray(sigma_scales, dtype=np.float64).tolist(),
      "roi_edge_bins": int(roi_edge_bins),
      "n_roi_bins": n_roi,
      "n_input_directions": int(len(directions)),
      "svd_relative_tolerance": float(svd_relative_tolerance),
      "subspace_rank": rank,
      "template_energy_removed_fraction": float(
          np.dot(removed_vector, removed_vector)
          / (np.dot(template_vector, template_vector) + 1e-12)
      ),
      "template_retained_norm_fraction": float(
          projected_norm / (np.linalg.norm(template_vector) + 1e-12)
      ),
      "max_normalized_sensitive_overlap": max_normalized_overlap,
      "nonroi_max_abs": float(np.max(np.abs(projected[:, ~roi]))),
  }


def _robust_polynomial_baseline(
    values: np.ndarray,
    offsets: np.ndarray,
    sideband: np.ndarray,
    degree: int,
) -> np.ndarray:
  """Huber-IRLS polynomial fit on fixed peak sidebands."""
  design = np.column_stack([offsets**power for power in range(degree + 1)])
  x = design[sideband]
  y = values[sideband]
  weights = np.ones(len(y), dtype=np.float64)
  coef = np.zeros(degree + 1, dtype=np.float64)
  for _ in range(5):
    root_weights = np.sqrt(weights)
    coef = np.linalg.lstsq(
        x * root_weights[:, None], y * root_weights, rcond=None
    )[0]
    residual = y - x @ coef
    scale = (
        1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-12
    )
    cutoff = 1.345 * scale
    weights = np.minimum(1.0, cutoff / (np.abs(residual) + 1e-12))
  return design @ coef


def measure_baseline_robust_fwhm_ppm(
    spectrum: np.ndarray,
    ppm_grid: np.ndarray,
    peak_real_ppm: float,
    half_window_ppm: float = 0.12,
    sideband_inner_ppm: float = 0.07,
    baseline_degree: int = 2,
) -> float:
  """FWHM after a robust complex polynomial baseline fit on fixed sidebands."""
  center = -float(peak_real_ppm)
  in_window = np.abs(ppm_grid - center) <= half_window_ppm
  indices = np.flatnonzero(in_window)
  if indices.size < 12:
    return np.nan
  lo, hi = int(indices[0]), int(indices[-1])
  local_ppm = ppm_grid[lo : hi + 1]
  offsets = (local_ppm - center) / half_window_ppm
  sideband = np.abs(local_ppm - center) >= sideband_inner_ppm
  if int(sideband.sum()) <= baseline_degree + 2:
    return np.nan
  residual = np.empty((2, hi - lo + 1), dtype=np.float64)
  for channel in range(2):
    values = np.asarray(spectrum[channel, lo : hi + 1], dtype=np.float64)
    baseline = _robust_polynomial_baseline(
        values, offsets, sideband, baseline_degree
    )
    residual[channel] = values - baseline
  residual_magnitude = np.sqrt(np.square(residual).sum(axis=0))
  return measure_fwhm_ppm(
      residual_magnitude,
      local_ppm,
      peak_real_ppm,
      half_window_ppm,
  )


def baseline_robust_fwhm_gate(arms: dict[str, np.ndarray], n: int) -> dict:
  length = next(iter(arms.values())).shape[-1]
  ppm = np.linspace(-4.5, -1.0, length)
  peaks = {"Cr": 3.03, "NAA": 2.01}
  results: dict[str, dict] = {}
  for label, spectra in arms.items():
    row: dict[str, dict] = {}
    for metabolite, peak_ppm in peaks.items():
      widths = np.asarray(
          [
              measure_baseline_robust_fwhm_ppm(spec, ppm, peak_ppm)
              for spec in spectra[:n]
          ],
          dtype=np.float64,
      )
      row[metabolite] = {
          "n": int(np.isfinite(widths).sum()),
          "valid_fraction": float(np.isfinite(widths).mean()),
          "median_ppm": float(np.nanmedian(widths)),
          "mean_ppm": float(np.nanmean(widths)),
      }
    results[label] = row
  return results


def synthetic_quadratic_baseline_control() -> dict:
  """Deterministic fixed-width peak control for the baseline estimator."""
  rng = np.random.default_rng(20260926)
  ppm = np.linspace(-4.5, -1.0, 2048)
  center = -3.03
  true_fwhm = 0.08
  sigma = true_fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
  robust_shifts: list[float] = []
  legacy_shifts: list[float] = []
  for _ in range(128):
    amplitude = rng.uniform(0.5, 1.5)
    phase = rng.uniform(-0.5, 0.5)
    peak = (
        amplitude
        * np.exp(-0.5 * np.square((ppm - center) / sigma))
        * np.exp(1j * phase)
    )
    offset = (ppm - center) / 0.12
    baseline = (
        0.12
        + 0.05 * offset
        + 0.04 * np.square(offset)
        + 1j * (-0.08 + 0.03 * offset - 0.02 * np.square(offset))
    )
    clean = np.stack((peak.real, peak.imag))
    added = np.stack(((peak + baseline).real, (peak + baseline).imag))
    robust_clean = measure_baseline_robust_fwhm_ppm(clean, ppm, 3.03)
    robust_added = measure_baseline_robust_fwhm_ppm(added, ppm, 3.03)
    legacy_clean = measure_fwhm_ppm(np.abs(peak), ppm, 3.03, 0.12)
    legacy_added = measure_fwhm_ppm(np.abs(peak + baseline), ppm, 3.03, 0.12)
    robust_shifts.append(abs(robust_added - robust_clean))
    legacy_shifts.append(abs(legacy_added - legacy_clean))
  return {
      "seed": 20260926,
      "n": 128,
      "true_fwhm_ppm": true_fwhm,
      "max_allowed_robust_shift_ppm": 0.005,
      "robust_median_shift_ppm": float(np.nanmedian(robust_shifts)),
      "robust_max_shift_ppm": float(np.nanmax(robust_shifts)),
      "legacy_median_shift_ppm": float(np.nanmedian(legacy_shifts)),
      "passes": bool(np.nanmax(robust_shifts) <= 0.005),
  }


def baseline_robust_peakshape_audit(
    train_real: np.ndarray,
    base: np.ndarray,
    physical_only_delta: np.ndarray,
    physical_peaks: np.ndarray,
    smooth_template: np.ndarray,
    n: int,
) -> dict:
  """Validate and apply the frozen baseline-robust width diagnostic."""
  grid_arms: dict[str, np.ndarray] = {
      "BigGABA_train": train_real,
      "base": base,
  }
  control_arms: dict[str, np.ndarray] = {"physical_peaks": physical_peaks}
  for dose in PEAKSHAPE_SMOOTH_DOSES:
    label = f"dose_{dose:.2f}"
    grid_arms[label] = (
        base + physical_only_delta + dose * smooth_template[None]
    ).astype(np.float32)
    control_arms[label] = (
        physical_peaks + dose * smooth_template[None]
    ).astype(np.float32)

  legacy_grid = fwhm_gate(grid_arms, n)
  robust_grid = baseline_robust_fwhm_gate(grid_arms, n)
  legacy_control = fwhm_gate(control_arms, n)
  robust_control = baseline_robust_fwhm_gate(control_arms, n)

  control_rows: list[dict] = []
  control_pass = True
  for dose in PEAKSHAPE_SMOOTH_DOSES[1:]:
    label = f"dose_{dose:.2f}"
    for metabolite in ("Cr", "NAA"):
      reference = robust_control["physical_peaks"][metabolite]
      candidate = robust_control[label][metabolite]
      robust_shift = abs(candidate["median_ppm"] - reference["median_ppm"])
      legacy_shift = abs(
          legacy_control[label][metabolite]["median_ppm"]
          - legacy_control["physical_peaks"][metabolite]["median_ppm"]
      )
      passes = (
          robust_shift <= 0.005
          and reference["valid_fraction"] >= 0.80
          and candidate["valid_fraction"] >= 0.80
      )
      control_pass = control_pass and passes
      control_rows.append(
          {
              "smooth_dose": dose,
              "metabolite": metabolite,
              "legacy_median_shift_ppm": legacy_shift,
              "robust_median_shift_ppm": robust_shift,
              "reference_valid_fraction": reference["valid_fraction"],
              "candidate_valid_fraction": candidate["valid_fraction"],
              "passes": passes,
          }
      )

  grid_rows: list[dict] = []
  for dose in PEAKSHAPE_SMOOTH_DOSES:
    label = f"dose_{dose:.2f}"
    row = {"smooth_dose": dose, "legacy": {}, "robust": {}}
    for method, results in (("legacy", legacy_grid), ("robust", robust_grid)):
      for metabolite in ("Cr", "NAA"):
        real_width = results["BigGABA_train"][metabolite]["median_ppm"]
        base_width = results["base"][metabolite]["median_ppm"]
        candidate_width = results[label][metabolite]["median_ppm"]
        base_gap = abs(base_width - real_width)
        gap_reduction = 1.0 - abs(candidate_width - real_width) / (base_gap + 1e-12)
        row[method][metabolite] = {
            "real_median_ppm": real_width,
            "base_median_ppm": base_width,
            "candidate_median_ppm": candidate_width,
            "gap_reduction": gap_reduction,
            "candidate_valid_fraction": results[label][metabolite].get(
                "valid_fraction"
            ),
        }
    grid_rows.append(row)

  return {
      "status": "training_only_diagnostic",
      "synthetic_quadratic_baseline_control": (
          synthetic_quadratic_baseline_control()
      ),
      "uses_heldout": False,
      "uses_downstream": False,
      "frozen_estimator": {
          "domain": "complex real/imag channels",
          "peak_half_window_ppm": 0.12,
          "sideband_inner_ppm": 0.07,
          "baseline_degree": 2,
          "fit": "five-iteration Huber IRLS per channel",
          "width": "magnitude residual half-height crossing",
      },
      "validation_rule": {
          "max_abs_median_shift_ppm": 0.005,
          "min_valid_fraction": 0.80,
          "required": "both metabolites at every nonzero frozen dose",
      },
      "control_pass": control_pass,
      "control_rows": control_rows,
      "grid_rows": grid_rows,
      "interpretation_boundary": (
          "Diagnostic only; it does not retroactively replace the frozen legacy-FWHM "
          "joint gate or authorize held-out/downstream evaluation."
      ),
  }


def roi_taper_mask(length: int, edge_bins: int) -> np.ndarray:
  ppm = np.linspace(-4.5, -1.0, length)
  inside = np.zeros(length, dtype=bool)
  for high, low in ROI_RANGES:
    lo, hi = sorted((-high, -low))
    inside |= (ppm >= lo) & (ppm <= hi)
  weights = np.zeros(length, dtype=np.float64)
  indices = np.flatnonzero(inside)
  segments = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
  for segment in segments:
    weights[segment] = edge_taper(len(segment), edge_bins)
  return weights


def roi_diagnostics(delta: np.ndarray) -> dict:
  length = delta.shape[-1]
  ppm = np.linspace(-4.5, -1.0, length)
  roi = np.zeros(length, dtype=bool)
  for high, low in ROI_RANGES:
    lo, hi = sorted((-high, -low))
    roi |= (ppm >= lo) & (ppm <= hi)
  energy = np.square(delta.astype(np.float64)).sum(axis=(0, 1))
  return {
      "roi_energy_fraction": float(energy[roi].sum() / (energy.sum() + 1e-12)),
      "roi_rms": float(np.sqrt(np.mean(np.square(delta[:, :, roi], dtype=np.float64)))),
      "nonroi_rms": float(np.sqrt(np.mean(np.square(delta[:, :, ~roi], dtype=np.float64)))),
      "nonroi_max_abs": float(np.max(np.abs(delta[:, :, ~roi]))),
  }


def load_truth(sim_dir: Path, metabolites: list[str]) -> np.ndarray:
  info = joblib.load(sim_dir / "info.joblib")
  if list(info["metabolites"]) != metabolites:
    raise ValueError("SIM metadata metabolite order does not match the loaded dataset")
  return np.asarray(
      [[float(row[m]) for m in metabolites] for row in info["concentrations"]],
      dtype=np.float64,
  )

def mix_truth_compositions(
    source_truth: np.ndarray,
    core_truth: np.ndarray,
    metabolites: list[str],
    alpha: float,
    seed: int,
) -> tuple[np.ndarray, dict]:
  """Mix source and bounded-core compositions in centred-log-ratio space."""
  if not 0.0 <= alpha <= 1.0:
    raise ValueError(f"truth_mix_alpha must be in [0, 1], got {alpha}")
  if source_truth.shape[1] != core_truth.shape[1]:
    raise ValueError("source and core truth must have the same metabolite dimension")
  rng = np.random.default_rng(seed)
  if len(source_truth) <= len(core_truth):
    selected = rng.permutation(len(core_truth))[: len(source_truth)]
  else:
    selected = rng.integers(0, len(core_truth), size=len(source_truth))
  core_truth = core_truth[selected]

  def fractions(values: np.ndarray) -> np.ndarray:
    values = np.maximum(np.asarray(values, dtype=np.float64), 1e-12)
    return values / values.sum(axis=1, keepdims=True)

  source_fraction = fractions(source_truth)
  core_fraction = fractions(core_truth)
  source_clr = np.log(source_fraction)
  source_clr -= source_clr.mean(axis=1, keepdims=True)
  core_clr = np.log(core_fraction)
  core_clr -= core_clr.mean(axis=1, keepdims=True)
  mixed_clr = (1.0 - alpha) * source_clr + alpha * core_clr
  mixed_fraction = np.exp(mixed_clr - mixed_clr.max(axis=1, keepdims=True))
  mixed_fraction /= mixed_fraction.sum(axis=1, keepdims=True)
  source_total = source_truth.sum(axis=1, keepdims=True)
  mixed = mixed_fraction * source_total

  def summary(values: np.ndarray) -> dict:
    return {
        metabolite: {
            "p5": float(np.percentile(values[:, idx], 5)),
            "p50": float(np.percentile(values[:, idx], 50)),
            "p95": float(np.percentile(values[:, idx], 95)),
            "p5_p95_span": float(
                np.percentile(values[:, idx], 95)
                - np.percentile(values[:, idx], 5)
            ),
        }
        for idx, metabolite in enumerate(metabolites)
    }

  diagnostics = {
      "alpha": float(alpha),
      "seed": int(seed),
      "rule": (
          "source_row_sum * softmax((1-alpha)*clr(source) "
          "+ alpha*clr(permuted bounded core))"
      ),
      "selected_index_sha1": hashlib.sha1(selected.tobytes()).hexdigest(),
      "mixed_truth_sha1": hashlib.sha1(mixed.tobytes()).hexdigest(),
      "source_fraction": summary(source_fraction),
      "core_fraction": summary(core_fraction),
      "mixed_fraction": summary(mixed_fraction),
      "alpha_zero_max_abs_error": (
          float(np.max(np.abs(mixed - source_truth))) if alpha == 0 else None
      ),
  }
  return mixed, diagnostics


def load_extra_component_signal(
    extra_sim_dir: Path,
    target_basis: np.ndarray,
    target_truth: np.ndarray,
    target_metabolites: list[str],
    component_set: str,
    seed: int,
) -> tuple[np.ndarray | None, dict | None]:
  """Render fixed-prior missing metabolites without changing target labels.

  The cached 2048-point 12-metabolite basis has a different global
  normalisation from the current 4096-to-2048 target basis. A single robust
  complex bridge is estimated only from the five common basis columns. This
  is a construction-time basis alignment, not a held-out-data fit.
  """
  selected_metabolites = list(EXTRA_COMPONENT_SETS[component_set])
  if not selected_metabolites:
    return None, None

  import mrsnet.basis as basis_module
  from mrsnet.cfg import Cfg

  info = joblib.load(extra_sim_dir / "info.joblib")
  all_metabolites = list(info["metabolites"])
  missing = [m for m in selected_metabolites if m not in all_metabolites]
  if missing:
    raise ValueError(f"extra SIM prior lacks requested metabolites: {missing}")
  if "NAA" not in all_metabolites:
    raise ValueError("extra SIM prior must contain NAA as its concentration anchor")

  if Cfg.val["path_basis"] is None:
    Cfg.init(str(ROOT / "mrsnet.py"))
  basis_obj = basis_module.Basis(
      metabolites=all_metabolites,
      source="fid-a-2d",
      manufacturer="siemens",
      omega=123.23,
      linewidth=2.0,
      pulse_sequence="megapress",
      sample_rate=2000.0,
      samples=2048,
  ).setup(Cfg.val["path_basis"], search_basis=Cfg.val["search_basis"])
  native_basis = np.column_stack(
      [
          basis_obj.spectra[m]["edit_off"].rescale_fft(
              high_ppm=-4.5,
              low_ppm=-1.0,
              npts=target_basis.shape[0],
          )[0]
          for m in all_metabolites
      ]
  )

  bridge_values = []
  for target_idx, metabolite in enumerate(target_metabolites):
    native = native_basis[:, all_metabolites.index(metabolite)]
    bridge_values.append(
        np.vdot(native, target_basis[:, target_idx]) / np.vdot(native, native)
    )
  bridge_values = np.asarray(bridge_values)
  bridge = complex(
      np.median(np.real(bridge_values)),
      np.median(np.imag(bridge_values)),
  )

  prior = np.asarray(
      [
          [float(row[m]) for m in all_metabolites]
          for row in info["concentrations"]
      ],
      dtype=np.float64,
  )
  rng = np.random.default_rng(seed)
  if len(target_truth) <= len(prior):
    selected = rng.permutation(len(prior))[: len(target_truth)]
  else:
    selected = rng.integers(0, len(prior), size=len(target_truth))
  selected_prior = prior[selected]
  naa_prior = selected_prior[:, all_metabolites.index("NAA")]
  if not np.allclose(naa_prior, 1.0):
    raise ValueError("expected biggaba_like_independent_naa1 prior with NAA fixed to 1")
  target_naa = target_truth[:, target_metabolites.index("NAA")]
  extra_concentrations = np.column_stack(
      [
          selected_prior[:, all_metabolites.index(m)] * target_naa
          for m in selected_metabolites
      ]
  )
  extra_basis = native_basis[
      :, [all_metabolites.index(m) for m in selected_metabolites]
  ] * bridge
  extra_signal = extra_concentrations @ extra_basis.T
  diagnostics = {
      "component_set": component_set,
      "metabolites": selected_metabolites,
      "prior": str(extra_sim_dir.relative_to(ROOT)),
      "scaling_rule": "sampled biggaba_like_independent_naa1 ratios times immutable target NAA",
      "sample_seed": int(seed),
      "target_truth_sha1": hashlib.sha1(target_truth.tobytes()).hexdigest(),
      "selected_index_sha1": hashlib.sha1(selected.tobytes()).hexdigest(),
      "basis_bridge_rule": "componentwise median complex least-squares scale over five shared metabolites",
      "basis_bridge_real": float(np.real(bridge)),
      "basis_bridge_imag": float(np.imag(bridge)),
      "basis_bridge_abs": float(np.abs(bridge)),
      "shared_bridge_abs": {
          metabolite: float(np.abs(value))
          for metabolite, value in zip(target_metabolites, bridge_values, strict=True)
      },
      "shared_bridge_abs_cv": float(
          np.std(np.abs(bridge_values)) / np.mean(np.abs(bridge_values))
      ),
      "concentration_percentiles": {
          metabolite: np.percentile(
              extra_concentrations[:, idx], [5, 25, 50, 75, 95]
          ).tolist()
          for idx, metabolite in enumerate(selected_metabolites)
      },
  }
  return extra_signal, diagnostics


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sim_dir", default=SIM_DIR)
  parser.add_argument("--sim_cache", default=SIM_CACHE)
  parser.add_argument("--base_candidate", default=BASE_CANDIDATE)
  parser.add_argument("--biggaba_heldout", default=HELDOUT_BIGGABA)
  parser.add_argument("--joblib_key", default="edit_off")
  parser.add_argument(
      "--sampler",
      choices=("legacy_gmm", "empirical", "stratified", "copula", "conditional"),
      default="legacy_gmm",
      help="legacy reproduces the original line-only probe; empirical/conditional use donor rows",
  )
  parser.add_argument(
      "--renderer",
      choices=("clean_line", "basis_line", "basis_peak", "basis_full"),
      default="clean_line",
  )
  parser.add_argument("--donor_params", default=DONOR_PARAMS)
  parser.add_argument("--extra_sim_dir", default=EXTRA_SIM_DIR)
  parser.add_argument(
      "--extra_components",
      choices=tuple(EXTRA_COMPONENT_SETS),
      default="none",
      help="fixed-prior missing-metabolite arm; target five concentrations stay immutable",
  )
  parser.add_argument("--extra_seed", type=int, default=2718)
  parser.add_argument("--truth_mix_dir", default=TRUTH_MIX_DIR)
  parser.add_argument("--truth_mix_alpha", type=float, default=None)
  parser.add_argument("--truth_mix_seed", type=int, default=2026)
  parser.add_argument(
      "--label_only",
      action="store_true",
      help="skip loading held-out BigGABA and omit every held-out realism metric",
  )
  parser.add_argument("--condition_k", type=int, default=32)
  parser.add_argument("--stratified_block_size", type=int, default=150)
  parser.add_argument("--copula_spearman", type=float, default=0.357473843547298)
  parser.add_argument(
      "--sigma_scale",
      type=float,
      default=1.0,
      help="multiply sampled target Gaussian sigma before rendering",
  )
  parser.add_argument(
      "--component_sigma_scales",
      default="",
      help="comma-separated per-metabolite sigma multipliers in SIM truth order",
  )
  parser.add_argument(
      "--training_fwhm_gate",
      action="store_true",
      help="compare FWHM against the leak-free BigGABA training split",
  )
  parser.add_argument(
      "--component_lcm_gate",
      action="store_true",
      help="also fit a frozen component-aware linewidth LCM grid",
  )
  parser.add_argument(
      "--physical_delta_roi_only",
      action="store_true",
      help="apply the physical replacement delta only inside the tapered ROI",
  )
  parser.add_argument("--roi_taper_bins", type=int, default=16)
  parser.add_argument(
      "--add_frozen_smooth_template",
      action="store_true",
      help="add the stored selected-dose smooth template after the physical delta",
  )
  parser.add_argument(
      "--smooth_template_npz",
      default="outputs/roi_design/roi_smooth_template_train_seed143.npz",
  )
  parser.add_argument(
      "--smooth_template_dose_override",
      type=float,
      default=None,
      help="training-only joint-grid dose; omit to use the stored selected dose",
  )
  parser.add_argument(
      "--project_smooth_template_concentration_null",
      action="store_true",
      help=(
          "at frozen dose 0.75, remove the ROI-tapered component-LCM-sensitive "
          "subspace from the smooth template before addition"
      ),
  )
  parser.add_argument(
      "--training_roi_realism_gate",
      action="store_true",
      help="compute ROI MMD/FD against the exact BigGABA training split",
  )
  parser.add_argument(
      "--baseline_robust_peakshape_audit",
      action="store_true",
      help=(
          "validate a frozen complex-sideband baseline estimator and apply it "
          "to the original smooth-dose grid using training data only"
      ),
  )
  parser.add_argument(
      "--train_biggaba_cache",
      default="outputs/cache/two_sample_panel/biggaba_processed_big_gaba_off_2048.npy",
  )
  parser.add_argument("--train_split_seed", type=int, default=143)
  parser.add_argument("--realism_seed", type=int, default=0)
  parser.add_argument("--arm", choices=("H", "L"), default="L")
  parser.add_argument("--seed", type=int, default=1)
  parser.add_argument("--n_lcm", type=int, default=150)
  parser.add_argument("--n_fwhm", type=int, default=600)
  parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
  parser.add_argument("--export_joblib", default="")
  parser.add_argument("--out_json", default="")
  args = parser.parse_args()

  if args.sigma_scale <= 0:
    raise ValueError("--sigma_scale must be positive")

  sim_cache = ROOT / args.sim_cache
  sim_dir = ROOT / args.sim_dir
  base_path = ROOT / args.base_candidate
  heldout_path = ROOT / args.biggaba_heldout
  clean = np.load(sim_cache, mmap_mode="r")
  base_obj = joblib.load(base_path, mmap_mode="r")
  base = np.asarray(base_obj[args.joblib_key][:, 0], dtype=np.float32)
  heldout = None
  if not args.label_only:
    heldout = np.asarray(np.load(heldout_path), dtype=np.float32)
  train_real = None
  if (
      args.training_fwhm_gate
      or args.training_roi_realism_gate
      or args.baseline_robust_peakshape_audit
  ):
    train_raw = np.asarray(np.load(ROOT / args.train_biggaba_cache), dtype=np.float32)
    train_real = split_biggaba(train_raw, "train", seed=args.train_split_seed)
  if clean.shape != base.shape or clean.ndim != 3 or clean.shape[1] != 2:
    raise ValueError(f"expected aligned (N,2,L) arrays, got clean={clean.shape}, base={base.shape}")

  metabolites = ["Cr", "GABA", "Gln", "Glu", "NAA"]
  component_sigma_scales = None
  if args.component_sigma_scales:
    component_sigma_scales = np.asarray(
        [float(value) for value in args.component_sigma_scales.split(",")],
        dtype=np.float64,
    )
    if len(component_sigma_scales) != len(metabolites):
      raise ValueError(
          "--component_sigma_scales must provide one value for each of "
          + ",".join(metabolites)
      )
    if np.any(component_sigma_scales <= 0):
      raise ValueError("all component sigma scales must be positive")
  source_truth = load_truth(sim_dir, metabolites)
  truth = source_truth
  truth_mix_diagnostics = None
  if args.truth_mix_alpha is not None:
    if args.sampler == "legacy_gmm":
      raise ValueError("truth mixing requires empirical or conditional sampling")
    core_truth = load_truth(ROOT / args.truth_mix_dir, metabolites)
    truth, truth_mix_diagnostics = mix_truth_compositions(
        source_truth,
        core_truth,
        metabolites,
        args.truth_mix_alpha,
        args.truth_mix_seed,
    )
    truth_mix_diagnostics["core_dir"] = args.truth_mix_dir
  if len(truth) != len(clean):
    raise ValueError(f"truth/SIM length mismatch: truth={len(truth)} clean={len(clean)}")

  sampler_diagnostics = None
  smooth_template_diagnostics = None
  if args.sampler == "legacy_gmm":
    if args.renderer != "clean_line":
      raise ValueError("legacy_gmm requires --renderer clean_line")
    params, sigma_ref = sample_params(args.arm, len(clean), args.seed)
    physical_peaks = broaden_to_target_sigma(clean, params[:, 0], sigma_ref)
    physical_delta = physical_peaks - clean
    replacement_delta = physical_delta
    candidate = (base + replacement_delta).astype(np.float32)
    concentration_arms = {
        "base": base,
        "physical_peaks": physical_peaks,
        "candidate": candidate,
    }
    realism_arms = {"base": base, "candidate": candidate}
  else:
    if args.renderer == "clean_line":
      raise ValueError("empirical/conditional sampling requires a basis_* renderer")
    params, sigma_ref, sampler_diagnostics = sample_empirical_params(
        ROOT / args.donor_params,
        truth,
        metabolites,
        args.sampler,
        args.seed,
        args.condition_k,
        args.stratified_block_size,
        args.copula_spearman,
    )
    params = params.copy()
    params[:, 0] *= args.sigma_scale
    sampler_diagnostics["sigma_scale"] = float(args.sigma_scale)
    basis = load_basis_matrix(metabolites, clean.shape[-1])
    target_reference_peaks = render_fixed_basis_peaks(
        truth, basis, None, sigma_ref, args.renderer
    )
    if component_sigma_scales is None:
      target_physical_peaks = render_fixed_basis_peaks(
          truth, basis, params, sigma_ref, args.renderer
      )
    else:
      if args.renderer != "basis_line":
        raise ValueError("component sigma scales currently require --renderer basis_line")
      target_physical_peaks = render_componentwise_basis_peaks(
          truth, basis, params, sigma_ref, component_sigma_scales
      )
    extra_signal, extra_diagnostics = load_extra_component_signal(
        ROOT / args.extra_sim_dir,
        basis,
        truth,
        metabolites,
        args.extra_components,
        args.extra_seed,
    )
    reference_peaks = render_fixed_basis_peaks(
        truth, basis, None, sigma_ref, args.renderer, extra_signal=extra_signal
    )
    if component_sigma_scales is None:
      physical_peaks = render_fixed_basis_peaks(
          truth, basis, params, sigma_ref, args.renderer, extra_signal=extra_signal
      )
    else:
      if extra_signal is not None:
        raise ValueError("component sigma scales require --extra_components none")
      physical_peaks = target_physical_peaks
    reconstruction_control = (base + reference_peaks - clean).astype(np.float32)
    physical_delta = physical_peaks - reference_peaks
    replacement_delta = physical_peaks - clean
    if args.physical_delta_roi_only:
      taper = roi_taper_mask(clean.shape[-1], args.roi_taper_bins)
      replacement_delta = replacement_delta * taper[None, None, :]
    physical_only_replacement_delta = replacement_delta.copy()
    smooth_template_diagnostics = None
    unprojected_smooth_candidate = None
    if args.project_smooth_template_concentration_null and not args.add_frozen_smooth_template:
      raise ValueError(
          "concentration-null projection requires --add_frozen_smooth_template"
      )
    if args.add_frozen_smooth_template:
      smooth_payload = np.load(ROOT / args.smooth_template_npz)
      template_full = np.asarray(smooth_payload["template_full"], dtype=np.float32)
      stored_dose = float(smooth_payload["selected_dose"])
      selected_dose = (
          stored_dose
          if args.smooth_template_dose_override is None
          else float(args.smooth_template_dose_override)
      )
      if not 0.0 <= selected_dose <= stored_dose:
        raise ValueError(
            "smooth template dose override must be between zero and the stored dose"
        )
      if template_full.shape != clean.shape[1:]:
        raise ValueError(
            f"smooth template shape {template_full.shape} != {clean.shape[1:]}"
        )
      projection_diagnostics = None
      if args.project_smooth_template_concentration_null:
        if component_sigma_scales is None:
          raise ValueError(
              "concentration-null projection requires component sigma scales"
          )
        if not args.physical_delta_roi_only:
          raise ValueError(
              "concentration-null projection requires ROI-only physical delta"
          )
        if not args.component_lcm_gate:
          raise ValueError(
              "concentration-null projection requires --component_lcm_gate"
          )
        if not np.isclose(selected_dose, 0.75):
          raise ValueError(
              "concentration-null projection is frozen at smooth dose 0.75"
          )
        unprojected_smooth_candidate = (
            base
            + physical_only_replacement_delta
            + selected_dose * template_full[None]
        ).astype(np.float32)
        donor_grid = np.load(ROOT / args.donor_params)
        template_full, projection_diagnostics = (
            project_template_concentration_null(
                template_full,
                basis,
                np.asarray(donor_grid["sigma_grid"], dtype=np.float64),
                sigma_ref,
                component_sigma_scales,
                args.roi_taper_bins,
            )
        )
      replacement_delta = (
          replacement_delta + selected_dose * template_full[None]
      )
      smooth_template_diagnostics = {
          "path": args.smooth_template_npz,
          "stored_selected_dose": stored_dose,
          "applied_dose": selected_dose,
          "real_train_array_sha1": str(smooth_payload["real_train_array_sha1"]),
          "concentration_null_projection": projection_diagnostics,
      }
    candidate = (base + replacement_delta).astype(np.float32)
    target_only_candidate = (base + target_physical_peaks - clean).astype(np.float32)
    concentration_arms = {
        "reference_peaks": reference_peaks,
        "basis_reconstruction_control": reconstruction_control,
        "physical_peaks": physical_peaks,
        "candidate": candidate,
    }
    if truth_mix_diagnostics is None:
      concentration_arms = {"base": base, **concentration_arms}
    realism_arms = {
        "base": base,
        "reference_peaks": reference_peaks,
        "physical_peaks": physical_peaks,
        "basis_reconstruction_control": reconstruction_control,
        "candidate": candidate,
    }
    if extra_signal is not None:
      concentration_arms["target_only_candidate"] = target_only_candidate
      realism_arms["target_only_candidate"] = target_only_candidate
    if unprojected_smooth_candidate is not None:
      concentration_arms["unprojected_smooth_candidate"] = (
          unprojected_smooth_candidate
      )
      realism_arms["unprojected_smooth_candidate"] = (
          unprojected_smooth_candidate
      )

  target_sigma = params[:, 0]
  n_lcm = min(args.n_lcm, len(clean), len(truth))
  n_fwhm = min(args.n_fwhm, len(clean))
  if args.sampler != "legacy_gmm" and extra_diagnostics is not None:
    extra_diagnostics["reference_effect_diagnostics"] = roi_diagnostics(
        (reference_peaks - target_reference_peaks)[:n_fwhm]
    )
    extra_diagnostics["physical_effect_diagnostics"] = roi_diagnostics(
        (physical_peaks - target_physical_peaks)[:n_fwhm]
    )
  concentration = concentration_gate(
      concentration_arms,
      truth,
      metabolites,
      n_lcm,
      args.device,
  )
  component_concentration = None
  component_lcm_sigmas = None
  if args.component_lcm_gate:
    if component_sigma_scales is None:
      raise ValueError("--component_lcm_gate requires --component_sigma_scales")
    donor_grid = np.load(ROOT / args.donor_params)
    component_lcm_sigmas = np.asarray(donor_grid["sigma_grid"], dtype=np.float64)
    component_concentration = concentration_gate_componentwise(
        concentration_arms,
        truth,
        metabolites,
        n_lcm,
        args.device,
        component_lcm_sigmas,
        sigma_ref,
        component_sigma_scales,
    )
  fwhm_arms = dict(concentration_arms)
  if train_real is not None:
    fwhm_arms = {"BigGABA_train": train_real, **fwhm_arms}
  if heldout is not None:
    fwhm_arms = {"BigGABA_heldout": heldout, **fwhm_arms}
  fwhm = fwhm_gate(fwhm_arms, n_fwhm)
  peakshape_audit = None
  if args.baseline_robust_peakshape_audit:
    if args.sampler == "legacy_gmm":
      raise ValueError(
          "baseline-robust peakshape audit requires a basis renderer"
      )
    if train_real is None:
      raise RuntimeError(
          "baseline-robust peakshape audit requires the training BigGABA split"
      )
    smooth_payload = np.load(ROOT / args.smooth_template_npz)
    audit_template = np.asarray(
        smooth_payload["template_full"], dtype=np.float32
    )
    stored_dose = float(smooth_payload["selected_dose"])
    if max(PEAKSHAPE_SMOOTH_DOSES) > stored_dose + 1e-12:
      raise ValueError(
          "frozen peakshape dose grid exceeds the stored selected dose"
      )
    peakshape_audit = baseline_robust_peakshape_audit(
        train_real,
        base,
        physical_only_replacement_delta,
        physical_peaks,
        audit_template,
        n_fwhm,
    )
    peakshape_audit["smooth_template_path"] = args.smooth_template_npz
    peakshape_audit["smooth_template_selected_dose"] = stored_dose
  realism = None
  if heldout is not None:
    realism = roi_realism_gate(heldout, realism_arms, args.realism_seed)
  training_realism = None
  if args.training_roi_realism_gate:
    if train_real is None:
      raise RuntimeError("training ROI realism requires the training BigGABA split")
    training_realism = roi_realism_gate(
        train_real, realism_arms, args.realism_seed
    )
  sigma_delta = np.sqrt(np.maximum(np.square(target_sigma) - sigma_ref**2, 0.0))
  payload = {
      "status": "upstream_diagnostic_only",
      "uses_downstream": False,
      "uses_heldout": heldout is not None,
      "uses_training_real": train_real is not None,
      "args": vars(args),
      "construction": "candidate = frozen_base + physical_peaks - clean_sim",
      "residual_invariant": "frozen_base - clean_sim",
      "n_samples": int(len(clean)),
      "sigma_ref": float(sigma_ref),
      "target_sigma_percentiles": np.percentile(target_sigma, [5, 25, 50, 75, 95]).tolist(),
      "lcm_target_sigma_percentiles": np.percentile(
          target_sigma[:n_lcm], [5, 25, 50, 75, 95]
      ).tolist(),
      "delta_sigma_percentiles": np.percentile(sigma_delta, [5, 25, 50, 75, 95]).tolist(),
      "sampler_diagnostics": sampler_diagnostics,
      "component_sigma_scales": (
          None
          if component_sigma_scales is None
          else dict(zip(metabolites, component_sigma_scales.tolist(), strict=True))
      ),
      "truth_mix_diagnostics": truth_mix_diagnostics,
      "smooth_template_diagnostics": smooth_template_diagnostics,
      "extra_component_diagnostics": (
          extra_diagnostics if args.sampler != "legacy_gmm" else None
      ),
      "concentration_gate": concentration,
      "component_lcm_gate": component_concentration,
      "component_lcm_base_sigmas": (
          None if component_lcm_sigmas is None else component_lcm_sigmas.tolist()
      ),
      "fwhm_gate": fwhm,
      "baseline_robust_peakshape_audit": peakshape_audit,
      "roi_realism_gate": realism,
      "training_roi_realism_gate": training_realism,
      "peak_delta_diagnostics": {
          "physical_change_from_fixed_basis": roi_diagnostics(physical_delta[:n_fwhm]),
          "replacement_relative_to_clean_sim": roi_diagnostics(replacement_delta[:n_fwhm]),
      },
  }

  for label, result in concentration.items():
    print(
        f"[LCM] {label}: mean4_r={result['mean4_r']:.4f} "
        f"fraction_mean4_r={result['fraction_mean4_r']:.4f}"
    )
  if component_concentration is not None:
    for label, result in component_concentration.items():
      print(
          f"[LCM-component] {label}: mean4_r={result['mean4_r']:.4f} "
          f"fraction_mean4_r={result['fraction_mean4_r']:.4f}"
      )
  for label, result in fwhm.items():
    print(
        f"[FWHM] {label}: Cr={result['Cr']['median_ppm']:.5f} ppm "
        f"NAA={result['NAA']['median_ppm']:.5f} ppm"
    )
  if peakshape_audit is not None:
    print(
        "[peakshape-audit] control_pass="
        f"{peakshape_audit['control_pass']}"
    )
    for row in peakshape_audit["grid_rows"]:
      cr = row["robust"]["Cr"]["gap_reduction"]
      naa = row["robust"]["NAA"]["gap_reduction"]
      print(
          f"[peakshape-audit] dose={row['smooth_dose']:.2f} "
          f"robust gap reduction Cr={cr:.1%} NAA={naa:.1%}"
      )
  if training_realism is not None:
    base_row = training_realism["rows"]["base"]
    candidate_row = training_realism["rows"]["candidate"]
    print(
        f"[train-realism] FD base={base_row['fd_pca']:.4f} "
        f"candidate={candidate_row['fd_pca']:.4f}"
    )
  print(f"[delta] {payload['peak_delta_diagnostics']}")

  if args.export_joblib:
    export_path = ROOT / args.export_joblib
    if ROOT / "outputs" not in export_path.parents:
      raise ValueError("generated exports must be written under outputs/")
    export_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({args.joblib_key: candidate[:, None]}, export_path)
    print(f"[write] {export_path}")
  if args.out_json:
    json_path = ROOT / args.out_json
    if ROOT / "outputs" not in json_path.parents:
      raise ValueError("generated metrics must be written under outputs/")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2))
    print(f"[write] {json_path}")


if __name__ == "__main__":
  main()
