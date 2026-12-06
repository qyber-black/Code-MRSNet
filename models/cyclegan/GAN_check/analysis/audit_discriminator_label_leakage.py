#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Disqualify discriminator views that retain linearly decodable SIM labels.

This is an upstream-only diagnostic. It uses only labelled training SIM spectra
and basis-derived masks; it never reads phantom data or downstream scores.
A positive result is a lower-bound leakage finding. A null result is not proof
that a nonlinear discriminator cannot recover concentration information.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from audit_nonroi_residual_components import (
    DEFAULT_ROI,
    _build_roi_mask,
    _highpass,
    _load_sim_and_conc,
    _ridge_leakage_r2,
)
from models.nuisance.fit_nuisance import load_donors, shift_columns
from realism.lcm_probe import gaussian_broaden_columns, load_basis_matrix

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "realism"))
from two_sample_panel import c2st, mmd2_multiscale, reference_bandwidths, spread_ratio  # noqa: E402

DEFAULT_SIM = str(
    REPO_ROOT / "data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/"
    "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
)


def _basis_residual_view(
    spectra: np.ndarray,
    metabolites: list[str],
    sigmas: np.ndarray,
    shifts: np.ndarray,
) -> tuple[np.ndarray, dict[str, object], np.ndarray]:
  """Remove the fixed nuisance-augmented metabolite/baseline subspace."""
  length = spectra.shape[-1]
  basis = load_basis_matrix(metabolites, length)
  transformed = []
  for sigma in sigmas:
    broadened = gaussian_broaden_columns(basis, float(sigma))
    for shift in shifts:
      transformed.append(shift_columns(broadened, float(shift)))
  bank = np.concatenate(transformed, axis=1)
  columns = np.block([[bank.real, -bank.imag], [bank.imag, bank.real]])
  ramp = np.linspace(-1.0, 1.0, length)
  poly = np.stack([np.ones(length), ramp], axis=1)
  zero = np.zeros_like(poly)
  baseline = np.block([[poly, zero], [zero, poly]])
  design = np.concatenate([columns, baseline], axis=1)
  u, singular, _ = np.linalg.svd(design, full_matrices=False)
  tolerance = max(design.shape) * np.finfo(singular.dtype).eps * singular[0]
  rank = int(np.sum(singular > tolerance))
  span = u[:, :rank].astype(np.float32)
  flat = np.concatenate([spectra[:, 0], spectra[:, 1]], axis=1)
  residual = flat - (flat @ span) @ span.T
  view = np.stack([residual[:, :length], residual[:, length:]], axis=1).astype(np.float32)
  energy = float(np.mean(flat ** 2))
  residual_energy = float(np.mean(residual ** 2))
  metadata = {
      "rank": rank,
      "candidate_columns": int(design.shape[1]),
      "sigmas": [float(v) for v in sigmas],
      "shifts": [float(v) for v in shifts],
      "removed_energy_fraction": 1.0 - residual_energy / max(energy, 1e-12),
  }
  return view, metadata, span


def _patch_normalized_noise_view(
    spectra: np.ndarray,
    nonroi: np.ndarray,
    kernel: int,
    patch_len: int,
    seed: int,
) -> np.ndarray:
  """Match the deterministic K=1 patch-normalized D_noise input."""
  if patch_len < 1 or patch_len > spectra.shape[-1]:
    raise ValueError("patch length must be between 1 and the spectrum length")
  valid = np.convolve(nonroi.astype(np.int32), np.ones(patch_len, dtype=np.int32), mode="valid")
  valid = np.flatnonzero(valid == patch_len)
  if len(valid) == 0:
    raise ValueError("no fully non-ROI patch exists at the requested length")
  starts = np.random.default_rng(seed).choice(valid, size=len(spectra), replace=True)
  indices = starts[:, None] + np.arange(patch_len)[None, :]
  highpass = _highpass(spectra, kernel) * nonroi[None, None, :]
  view = np.take_along_axis(highpass, indices[:, None, :], axis=2)
  mean = view.mean(axis=-1, keepdims=True)
  std = view.std(axis=-1, keepdims=True)
  return (view - mean) / np.maximum(std, 1e-6)


def _apply_fixed_residual_span(spectra: np.ndarray, span: np.ndarray) -> np.ndarray:
  """Apply an already-fitted complex two-channel residual projection."""
  length = spectra.shape[-1]
  flat = np.concatenate([spectra[:, 0], spectra[:, 1]], axis=1)
  if span.shape[0] != flat.shape[1]:
    raise ValueError(f"span rows {span.shape[0]} do not match input width {flat.shape[1]}")
  residual = flat - (flat @ span) @ span.T
  return np.stack([residual[:, :length], residual[:, length:]], axis=1).astype(np.float32)


def _domain_feasibility_metrics(
    real_view: np.ndarray,
    sim_view: np.ndarray,
    seed: int,
) -> dict[str, object]:
  """Measure real-vs-SIM separability with a donor-only self-reference."""
  real = np.ascontiguousarray(real_view.reshape(len(real_view), -1), dtype=np.float32)
  sim = np.ascontiguousarray(sim_view.reshape(len(sim_view), -1), dtype=np.float32)
  n = min(len(real), len(sim))
  real = real[:n]
  sim = sim[:n]
  observed = c2st(real, sim, n_perm=0, seed=seed)
  order = np.random.default_rng(seed).permutation(n)
  half = n // 2
  real_a, real_b = real[order[:half]], real[order[half:2 * half]]
  self_reference = c2st(real_a, real_b, n_perm=0, seed=seed)
  bandwidth = reference_bandwidths(real, scales=(1.0,))
  observed_mmd = float(mmd2_multiscale(real, sim, bandwidth)[0])
  self_mmd = float(mmd2_multiscale(real_a, real_b, bandwidth)[0])
  observed_spread = float(spread_ratio(real, sim, bandwidth)[0])
  self_spread = float(spread_ratio(real_a, real_b, bandwidth)[0])
  return {
      "n_real": n,
      "n_sim": n,
      "n_features": int(real.shape[1]),
      "c2st_accuracy": float(observed["c2st_acc"]),
      "c2st_logit_gap": float(observed["c2st_logit_gap"]),
      "real_self_c2st_accuracy": float(self_reference["c2st_acc"]),
      "real_self_c2st_logit_gap": float(self_reference["c2st_logit_gap"]),
      "mmd2_reference_scale_1": observed_mmd,
      "real_self_mmd2_reference_scale_1": self_mmd,
      "spread_ratio_reference_scale_1": observed_spread,
      "real_self_spread_ratio_reference_scale_1": self_spread,
  }


def _probe_repeats(
    view: np.ndarray,
    concentrations: np.ndarray,
    seeds: list[int],
    permute_labels: bool,
) -> tuple[dict[str, float], dict[str, float]]:
  mask = np.ones(view.shape[-1], dtype=bool)
  rows = []
  for seed in seeds:
    labels = concentrations
    if permute_labels:
      labels = concentrations[np.random.default_rng(seed + 10_000).permutation(len(concentrations))]
    scores = _ridge_leakage_r2(view, labels, mask, seed)
    rows.append(np.asarray(list(scores.values()), dtype=np.float64))
  values = np.stack(rows)
  mean = values.mean(axis=0)
  sd = values.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean)
  return (
      {f"met_{i}": float(v) for i, v in enumerate(mean)},
      {f"met_{i}": float(v) for i, v in enumerate(sd)},
  )


def _cnn_leakage_r2(
    view: np.ndarray,
    concentrations: np.ndarray,
    seed: int,
    permute_labels: bool,
    max_epochs: int = 120,
    patience: int = 15,
) -> dict[str, object]:
  """Compact nonlinear lower-bound probe with a held-out test split."""
  import copy

  import torch
  from torch import nn

  rng = np.random.default_rng(seed)
  order = rng.permutation(len(view))
  n_train = int(0.70 * len(order))
  n_val = int(0.15 * len(order))
  train_idx = order[:n_train]
  val_idx = order[n_train:n_train + n_val]
  test_idx = order[n_train + n_val:]
  labels = concentrations
  if permute_labels:
    labels = concentrations[np.random.default_rng(seed + 20_000).permutation(len(view))]

  y_mean = labels[train_idx].mean(axis=0, keepdims=True)
  y_sd = labels[train_idx].std(axis=0, keepdims=True) + 1e-8
  y = ((labels - y_mean) / y_sd).astype(np.float32)
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
  model = nn.Sequential(
      nn.Conv1d(2, 16, 7, stride=2, padding=3), nn.LeakyReLU(0.2),
      nn.Conv1d(16, 32, 7, stride=2, padding=3), nn.LeakyReLU(0.2),
      nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.LeakyReLU(0.2),
      nn.AdaptiveAvgPool1d(16), nn.Flatten(), nn.Linear(64 * 16, y.shape[1]),
  ).to(device)
  x_t = torch.from_numpy(view.astype(np.float32)).to(device)
  y_t = torch.from_numpy(y).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
  best_loss = float("inf")
  best_epoch = -1
  best_state = None
  stale = 0
  for epoch in range(max_epochs):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = nn.functional.mse_loss(model(x_t[train_idx]), y_t[train_idx])
    loss.backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
      val_loss = float(nn.functional.mse_loss(model(x_t[val_idx]), y_t[val_idx]))
    if val_loss < best_loss - 1e-5:
      best_loss = val_loss
      best_epoch = epoch
      best_state = copy.deepcopy(model.state_dict())
      stale = 0
    else:
      stale += 1
      if stale >= patience:
        break
  if best_state is None:
    raise RuntimeError("nonlinear leakage probe failed to produce a checkpoint")
  model.load_state_dict(best_state)
  model.eval()
  with torch.no_grad():
    pred = model(x_t[test_idx]).cpu().numpy()
  truth = y[test_idx]
  ss_res = ((truth - pred) ** 2).sum(axis=0)
  ss_tot = ((truth - truth.mean(axis=0, keepdims=True)) ** 2).sum(axis=0) + 1e-12
  return {
      "r2": (1.0 - ss_res / ss_tot).astype(float).tolist(),
      "best_epoch": best_epoch,
      "best_val_mse": best_loss,
      "n_train": len(train_idx),
      "n_val": len(val_idx),
      "n_test": len(test_idx),
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--sim_path", default=DEFAULT_SIM)
  parser.add_argument("--mode", choices=["off", "on"], default="off")
  parser.add_argument("--target_spec_len", type=int, default=2048)
  parser.add_argument("--n", type=int, default=2000)
  parser.add_argument("--roi_ppm", default=DEFAULT_ROI)
  parser.add_argument("--highpass_kernel", type=int, default=33)
  parser.add_argument("--noise_patch_len", type=int, default=128)
  parser.add_argument(
      "--auto_mask_npz", default="outputs/roi_design/robust_energy_masks.npz"
  )
  parser.add_argument("--seeds", default="0,1,2,3,4")
  parser.add_argument("--run_nonlinear_residual_probe", action="store_true")
  parser.add_argument("--run_domain_feasibility", action="store_true")
  parser.add_argument("--domain_n", type=int, default=318)
  parser.add_argument("--domain_seed", type=int, default=20260924)
  parser.add_argument("--nonlinear_seeds", default="0,1,2")
  parser.add_argument("--nonlinear_epochs", type=int, default=120)
  parser.add_argument(
      "--nuisance_params", default="outputs/nuisance/donor_params_shift.npz"
  )
  parser.add_argument(
      "--out_json", default="outputs/roi_design/discriminator_label_leakage.json"
  )
  parser.add_argument(
      "--residual_projection_npz", default="outputs/roi_design/residual_discriminator_projection.npz"
  )
  args = parser.parse_args()

  seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
  if not seeds:
    raise ValueError("--seeds must contain at least one integer")

  sim, concentrations, metabolites = _load_sim_and_conc(args, args.n)
  if concentrations is None:
    raise ValueError("SIM dataset did not export concentration labels")
  n = min(len(sim), len(concentrations), args.n)
  sim = sim[:n]
  concentrations = concentrations[:n]

  manual_roi = _build_roi_mask(args.target_spec_len, args.roi_ppm)
  auto = np.load(args.auto_mask_npz)
  raw_sensitivity = np.asarray(auto["raw_sensitivity_weight"], dtype=np.float32)
  protection = np.asarray(auto["protection_weight"], dtype=np.float32)
  if raw_sensitivity.shape != (args.target_spec_len,):
    raise ValueError(
        f"raw sensitivity shape {raw_sensitivity.shape} does not match "
        f"target length {args.target_spec_len}"
    )
  nuisance = np.load(args.nuisance_params)
  quantiles = np.asarray([5.0, 50.0, 95.0])
  sigmas = np.unique(np.percentile(nuisance["sigma"], quantiles))
  shift_center = float(np.median(nuisance["shift_bins"]))
  shifts = np.unique(np.percentile(nuisance["shift_bins"] - shift_center, quantiles))
  raw_residual, raw_residual_meta, raw_span = _basis_residual_view(
      sim, metabolites, np.asarray([0.0]), np.asarray([0.0])
  )
  nuisance_residual, nuisance_residual_meta, nuisance_span = _basis_residual_view(
      sim, metabolites, sigmas, shifts
  )
  residual_metadata = {
      "raw_basis_plus_linear_baseline": raw_residual_meta,
      "nuisance_bank_plus_linear_baseline": nuisance_residual_meta,
      "shift_center_bins": shift_center,
      "nuisance_quantiles": quantiles.tolist(),
  }

  projection_path = Path(args.residual_projection_npz)
  projection_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
      projection_path,
      span=nuisance_span,
      sigmas=sigmas,
      shifts=shifts,
      shift_center_bins=np.asarray(shift_center),
      metabolites=np.asarray(metabolites),
      highpass_kernel=np.asarray(args.highpass_kernel),
      patch_len=np.asarray(args.noise_patch_len),
  )

  views = {
      "full": sim,
      "highpass_k33": _highpass(sim, args.highpass_kernel),
      "basis_residual_raw": raw_residual,
      "basis_residual_nuisance_bank": nuisance_residual,
      "basis_residual_nuisance_roi": nuisance_residual * manual_roi[None, None, :],
      "basis_residual_nuisance_roi_highpass_k33": (
          _highpass(nuisance_residual, args.highpass_kernel) * manual_roi[None, None, :]
      ),
      "manual_hard_nonroi": sim * (~manual_roi)[None, None, :],
      "manual_nonroi_highpass_k33": (
          _highpass(sim, args.highpass_kernel) * (~manual_roi)[None, None, :]
      ),
      "auto_raw_sensitivity_allowed": sim * (1.0 - raw_sensitivity)[None, None, :],
      "auto_saturated_protection_allowed": sim * (1.0 - protection)[None, None, :],
  }
  for patch_seed in seeds:
    views[f"patch128zn_nonroi_highpass_k33_draw{patch_seed}"] = (
        _patch_normalized_noise_view(
            sim, ~manual_roi, args.highpass_kernel, args.noise_patch_len, seed=patch_seed
        )
    )
    views[f"basis_residual_raw_patch128zn_draw{patch_seed}"] = (
        _patch_normalized_noise_view(
            raw_residual, ~manual_roi, args.highpass_kernel, args.noise_patch_len, patch_seed
        )
    )
    views[f"basis_residual_nuisance_patch128zn_draw{patch_seed}"] = (
        _patch_normalized_noise_view(
            nuisance_residual, ~manual_roi, args.highpass_kernel, args.noise_patch_len, patch_seed
        )
    )

  results: dict[str, object] = {}
  for name, view in views.items():
    observed_mean, observed_sd = _probe_repeats(view, concentrations, seeds, False)
    null_mean, null_sd = _probe_repeats(view, concentrations, seeds, True)
    observed = np.asarray(list(observed_mean.values()))
    null = np.asarray(list(null_mean.values()))
    results[name] = {
        "observed_r2_mean_by_metabolite": {
            met: observed_mean[f"met_{i}"] for i, met in enumerate(metabolites)
        },
        "observed_r2_sd_by_metabolite": {
            met: observed_sd[f"met_{i}"] for i, met in enumerate(metabolites)
        },
        "permuted_r2_mean_by_metabolite": {
            met: null_mean[f"met_{i}"] for i, met in enumerate(metabolites)
        },
        "permuted_r2_sd_by_metabolite": {
            met: null_sd[f"met_{i}"] for i, met in enumerate(metabolites)
        },
        "observed_r2_mean_over_metabolites": float(observed.mean()),
        "permuted_r2_mean_over_metabolites": float(null.mean()),
        "observed_minus_permuted_mean_r2": float((observed - null).mean()),
        "view_rms": float(np.sqrt(np.mean(view ** 2))),
    }
  nonlinear_results = None
  if args.run_nonlinear_residual_probe:
    nonlinear_seeds = [int(v) for v in args.nonlinear_seeds.split(",") if v.strip()]
    candidate_names = sorted(
        name for name in views if name.startswith("basis_residual_nuisance_patch128zn_draw")
    )
    nonlinear_runs = []
    for name in candidate_names:
      for seed in nonlinear_seeds:
        observed = _cnn_leakage_r2(
            views[name], concentrations, seed, False, max_epochs=args.nonlinear_epochs
        )
        permuted = _cnn_leakage_r2(
            views[name], concentrations, seed, True, max_epochs=args.nonlinear_epochs
        )
        nonlinear_runs.append({
            "view": name,
            "seed": seed,
            "observed": observed,
            "permuted": permuted,
        })
    observed = np.asarray([r["observed"]["r2"] for r in nonlinear_runs])
    permuted = np.asarray([r["permuted"]["r2"] for r in nonlinear_runs])
    gaps = observed - permuted
    control_runs = []
    for seed in nonlinear_seeds:
      observed_control = _cnn_leakage_r2(
          views["full"], concentrations, seed, False, max_epochs=args.nonlinear_epochs
      )
      permuted_control = _cnn_leakage_r2(
          views["full"], concentrations, seed, True, max_epochs=args.nonlinear_epochs
      )
      control_runs.append({"seed": seed, "observed": observed_control, "permuted": permuted_control})
    control_observed = np.asarray([r["observed"]["r2"] for r in control_runs])
    control_permuted = np.asarray([r["permuted"]["r2"] for r in control_runs])
    control_gaps = control_observed - control_permuted
    nonlinear_results = {
        "architecture": "conv16-32-64_adaptive_pool16_position_preserving",
        "probe_seeds": nonlinear_seeds,
        "patch_draws": candidate_names,
        "max_epochs": args.nonlinear_epochs,
        "observed_r2_mean_by_metabolite": dict(zip(metabolites, observed.mean(0).tolist())),
        "permuted_r2_mean_by_metabolite": dict(zip(metabolites, permuted.mean(0).tolist())),
        "gap_mean_by_metabolite": dict(zip(metabolites, gaps.mean(0).tolist())),
        "gap_sd_by_metabolite": dict(zip(metabolites, gaps.std(0, ddof=1).tolist())),
        "mean_gap_over_metabolites": float(gaps.mean()),
        "positive_control_full": {
            "observed_r2_mean_by_metabolite": dict(zip(metabolites, control_observed.mean(0).tolist())),
            "permuted_r2_mean_by_metabolite": dict(zip(metabolites, control_permuted.mean(0).tolist())),
            "gap_mean_by_metabolite": dict(zip(metabolites, control_gaps.mean(0).tolist())),
            "mean_gap_over_metabolites": float(control_gaps.mean()),
            "runs": control_runs,
        },
        "runs": nonlinear_runs,
    }

  domain_results = None
  if args.run_domain_feasibility:
    donors = load_donors()
    domain_n = min(args.domain_n, len(donors), len(sim))
    if domain_n < 20:
      raise ValueError("domain feasibility probe requires at least 20 samples per domain")
    donor = donors[:domain_n]
    sim_idx = np.random.default_rng(args.domain_seed).permutation(len(sim))[:domain_n]
    sim_domain = sim[sim_idx]
    donor_raw_residual = _apply_fixed_residual_span(donor, raw_span)
    donor_nuisance_residual = _apply_fixed_residual_span(donor, nuisance_span)
    sim_raw_residual = raw_residual[sim_idx]
    sim_nuisance_residual = nuisance_residual[sim_idx]
    domain_pairs = {
        "full": (donor, sim_domain),
        "highpass_k33": (
            _highpass(donor, args.highpass_kernel),
            _highpass(sim_domain, args.highpass_kernel),
        ),
        "basis_residual_raw": (donor_raw_residual, sim_raw_residual),
        "basis_residual_nuisance_bank": (
            donor_nuisance_residual,
            sim_nuisance_residual,
        ),
        "basis_residual_nuisance_roi": (
            donor_nuisance_residual * manual_roi[None, None, :],
            sim_nuisance_residual * manual_roi[None, None, :],
        ),
        "basis_residual_nuisance_roi_highpass_k33": (
            _highpass(donor_nuisance_residual, args.highpass_kernel)
            * manual_roi[None, None, :],
            _highpass(sim_nuisance_residual, args.highpass_kernel)
            * manual_roi[None, None, :],
        ),
        "manual_hard_nonroi": (
            donor * (~manual_roi)[None, None, :],
            sim_domain * (~manual_roi)[None, None, :],
        ),
        "manual_nonroi_highpass_k33": (
            _highpass(donor, args.highpass_kernel) * (~manual_roi)[None, None, :],
            _highpass(sim_domain, args.highpass_kernel) * (~manual_roi)[None, None, :],
        ),
        "auto_raw_sensitivity_allowed": (
            donor * (1.0 - raw_sensitivity)[None, None, :],
            sim_domain * (1.0 - raw_sensitivity)[None, None, :],
        ),
        "auto_saturated_protection_allowed": (
            donor * (1.0 - protection)[None, None, :],
            sim_domain * (1.0 - protection)[None, None, :],
        ),
    }
    for patch_seed in seeds:
      domain_pairs[f"patch128zn_nonroi_highpass_k33_draw{patch_seed}"] = (
          _patch_normalized_noise_view(
              donor, ~manual_roi, args.highpass_kernel, args.noise_patch_len, patch_seed
          ),
          _patch_normalized_noise_view(
              sim_domain, ~manual_roi, args.highpass_kernel, args.noise_patch_len, patch_seed
          ),
      )
      domain_pairs[f"basis_residual_nuisance_patch128zn_draw{patch_seed}"] = (
          _patch_normalized_noise_view(
              donor_nuisance_residual, ~manual_roi, args.highpass_kernel,
              args.noise_patch_len, patch_seed
          ),
          _patch_normalized_noise_view(
              sim_nuisance_residual, ~manual_roi, args.highpass_kernel,
              args.noise_patch_len, patch_seed
          ),
      )
    domain_results = {
        "interpretation": (
            "High real-vs-SIM C2ST or MMD relative to the donor self-reference indicates "
            "an easy, potentially overpowering discriminator view. This is an upstream "
            "feasibility diagnostic, not a downstream performance predictor."
        ),
        "real_source": "load_donors training half",
        "sim_subset_seed": args.domain_seed,
        "n_per_domain": domain_n,
        "views": {
            name: _domain_feasibility_metrics(real_view, sim_view, args.domain_seed)
            for name, (real_view, sim_view) in domain_pairs.items()
        },
    }

  payload = {
      "method": "linear_lower_bound_label_leakage_probe",
      "uses_downstream_data": False,
      "interpretation": (
          "Observed R2 above the permuted-label baseline disqualifies a view as label-blind; "
          "a null result does not establish safety against nonlinear discriminators."
      ),
      "sim_path": args.sim_path,
      "auto_mask_npz": args.auto_mask_npz,
      "nuisance_params": args.nuisance_params,
      "residual_views": residual_metadata,
      "residual_projection_npz": str(projection_path),
      "n_samples": n,
      "seeds": seeds,
      "metabolites": metabolites,
      "manual_roi_fraction": float(manual_roi.mean()),
      "raw_sensitivity_quantiles": {
          str(q): float(np.percentile(raw_sensitivity, q))
          for q in (0, 25, 50, 75, 90, 95, 99, 100)
      },
      "saturated_protection_quantiles": {
          str(q): float(np.percentile(protection, q))
          for q in (0, 25, 50, 75, 90, 95, 99, 100)
      },
      "views": results,
      "nonlinear_residual_probe": nonlinear_results,
      "domain_feasibility": domain_results,
  }
  output = Path(args.out_json)
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(payload, indent=2) + "\n")

  print(f"N={n}, seeds={seeds}, metabolites={metabolites}")
  for name, result in results.items():
    assert isinstance(result, dict)
    print(
        f"{name:36s} observed={result['observed_r2_mean_over_metabolites']:+.3f} "
        f"permuted={result['permuted_r2_mean_over_metabolites']:+.3f} "
        f"gap={result['observed_minus_permuted_mean_r2']:+.3f}"
    )
  print(f"wrote {output}")
  if nonlinear_results is not None:
    print("nonlinear nuisance-residual patch probe:")
    for met in metabolites:
      gap = nonlinear_results["gap_mean_by_metabolite"][met]
      sd = nonlinear_results["gap_sd_by_metabolite"][met]
      print(f"  {met:5s} gap={gap:+.3f} +/- {sd:.3f}")
    print(f"  mean5 gap={nonlinear_results['mean_gap_over_metabolites']:+.3f}")
    control_gap = nonlinear_results["positive_control_full"]["mean_gap_over_metabolites"]
    print(f"  positive-control full mean5 gap={control_gap:+.3f}")
  if domain_results is not None:
    print("real-vs-SIM upstream feasibility:")
    for name, result in domain_results["views"].items():
      print(
          f"  {name:48s} C2ST={result['c2st_accuracy']:.3f} "
          f"self={result['real_self_c2st_accuracy']:.3f} "
          f"MMD2={result['mmd2_reference_scale_1']:+.4f} "
          f"self={result['real_self_mmd2_reference_scale_1']:+.4f} "
          f"spread={result['spread_ratio_reference_scale_1']:.3f}"
      )



if __name__ == "__main__":
  main()
