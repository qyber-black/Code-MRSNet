#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Train a CycleGAN-local differentiable surrogate for component-aware LCM.

This is an upstream-only feasibility gate.  It distils the frozen component-aware
LCM on labelled SIM-derived ROI constructions and never reads BigGABA held-out,
phantom, MRSNet, or downstream metrics.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from realism.lcm_probe import load_basis_matrix  # noqa: E402
from models.cyclegan.GAN_check.analysis.probe_roi_physics_peak_delta import (  # noqa: E402
    BASE_CANDIDATE,
    DONOR_PARAMS,
    SIM_CACHE,
    SIM_DIR,
    fit_batch_componentwise,
    load_truth,
    project_template_concentration_null,
    render_componentwise_basis_peaks,
    render_fixed_basis_peaks,
    roi_taper_mask,
    sample_empirical_params,
)
from models.nuisance.export_nuisance import gaussian_kernel, renorm  # noqa: E402


METABOLITES = ["Cr", "GABA", "Gln", "Glu", "NAA"]
COMPONENT_SCALES = np.asarray([1.75, 1.0, 1.0, 1.0, 1.25])
SMOOTH_DOSES = (0.0, 0.25, 0.5, 0.75)


def sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
  x = np.asarray(x, dtype=np.float64)
  y = np.asarray(y, dtype=np.float64)
  if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
    return float("nan")
  return float(np.corrcoef(x, y)[0, 1])


def agreement_summary(pred: np.ndarray, truth: np.ndarray) -> dict:
  per_met = {
      metabolite: pearson_r(pred[:, idx], truth[:, idx])
      for idx, metabolite in enumerate(METABOLITES)
  }
  four = [metabolite for metabolite in METABOLITES if metabolite != "NAA"]
  return {
      "per_metabolite_r": per_met,
      "mean4_r": float(np.mean([per_met[m] for m in four])),
      "gaba_r": per_met["GABA"],
  }


def build_arms(args: argparse.Namespace) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
  clean = np.load(ROOT / args.sim_cache, mmap_mode="r")
  base_obj = joblib.load(ROOT / args.base_candidate, mmap_mode="r")
  base = np.asarray(base_obj[args.joblib_key][:, 0], dtype=np.float32)
  truth = load_truth(ROOT / args.sim_dir, METABOLITES)
  if len(clean) != len(base) or len(clean) != len(truth):
    raise ValueError("clean/base/truth length mismatch")

  rng = np.random.default_rng(args.identity_seed)
  order = rng.permutation(len(clean))
  stop = args.identity_offset + args.n_identities
  if args.identity_offset < 0 or stop > len(order):
    raise ValueError(
        f"identity slice [{args.identity_offset}:{stop}] exceeds {len(order)} spectra"
    )
  selected = order[args.identity_offset : stop]
  params, sigma_ref, sampler_diagnostics = sample_empirical_params(
      ROOT / args.donor_params,
      truth,
      METABOLITES,
      "stratified",
      args.assignment_seed,
      32,
      150,
      0.357473843547298,
  )
  basis = load_basis_matrix(METABOLITES, clean.shape[-1])
  selected_truth = truth[selected]
  selected_clean = np.asarray(clean[selected], dtype=np.float32)
  selected_base = np.asarray(base[selected], dtype=np.float32)
  reference = render_fixed_basis_peaks(
      selected_truth, basis, None, sigma_ref, "basis_line"
  )
  physical = render_componentwise_basis_peaks(
      selected_truth,
      basis,
      params[selected],
      sigma_ref,
      COMPONENT_SCALES,
  )
  taper = roi_taper_mask(clean.shape[-1], 16)
  physical_delta = (physical - selected_clean) * taper[None, None, :]
  dose_zero = (selected_base + physical_delta).astype(np.float32)

  smooth_payload = np.load(ROOT / args.smooth_template_npz)
  template = np.asarray(smooth_payload["template_full"], dtype=np.float32)
  donor_grid = np.load(ROOT / args.donor_params)
  projected, projection_diagnostics = project_template_concentration_null(
      template,
      basis,
      np.asarray(donor_grid["sigma_grid"], dtype=np.float64),
      sigma_ref,
      COMPONENT_SCALES,
      16,
  )
  arms = {
      "base": selected_base,
      "physical_peaks": physical,
      "dose_0.00": dose_zero,
      "dose_0.25": (dose_zero + 0.25 * template[None]).astype(np.float32),
      "dose_0.50": (dose_zero + 0.50 * template[None]).astype(np.float32),
      "dose_0.75": (dose_zero + 0.75 * template[None]).astype(np.float32),
      "dose_0.75_full_null": (dose_zero + 0.75 * projected[None]).astype(np.float32),
  }
  metadata = {
      "selected_identity_sha1": hashlib.sha1(selected.tobytes()).hexdigest(),
      "selected_identity_count": int(len(selected)),
      "assignment_seed": args.assignment_seed,
      "identity_seed": args.identity_seed,
      "identity_offset": args.identity_offset,
      "sigma_ref": float(sigma_ref),
      "sampler_diagnostics": sampler_diagnostics,
      "projection_diagnostics": projection_diagnostics,
  }
  return arms, selected_truth, metadata


def fit_lcm_targets(
    arms: dict[str, np.ndarray], args: argparse.Namespace
) -> tuple[dict[str, np.ndarray], np.ndarray]:
  basis = load_basis_matrix(METABOLITES, next(iter(arms.values())).shape[-1])
  donor_grid = np.load(ROOT / args.donor_params)
  sigmas = np.asarray(donor_grid["sigma_grid"], dtype=np.float64)
  targets = {}
  for label, spectra in arms.items():
    recovered = fit_batch_componentwise(
        spectra,
        basis,
        sigmas,
        4.0,
        COMPONENT_SCALES,
        device=args.device,
    )
    targets[label] = recovered / (recovered.sum(axis=1, keepdims=True) + 1e-12)
    print(f"[LCM targets] {label}: {targets[label].shape}", flush=True)
  return targets, sigmas


def build_component_design_array(
    basis: np.ndarray,
    base_sigmas: np.ndarray,
    sigma_ref: float,
    sigma_scales: np.ndarray,
    n_phase: int = 18,
    poly_deg: int = 1,
) -> np.ndarray:
  """Build the exact frozen design bank used by component-aware LCM."""
  length, n_metabolites = basis.shape
  ramp = np.linspace(-1.0, 1.0, length)
  poly = np.stack([ramp**degree for degree in range(poly_deg + 1)], axis=1)
  zero = np.zeros_like(poly)
  baseline = np.concatenate(
      [np.concatenate([poly, zero]), np.concatenate([zero, poly])], axis=1
  )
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
  return np.asarray(designs, dtype=np.float32)


def build_structured_quantifier(
    basis: np.ndarray,
    base_sigmas: np.ndarray,
    sigma_ref: float,
    sigma_scales: np.ndarray,
    device: str,
    iters: int = 300,
    ridge: float = 1e-6,
    active_tolerance: float = 1e-7,
):
  """Exact-forward, piecewise-differentiable component-aware LCM.

  The design and non-negative active set are selected with the frozen exact
  projected-gradient fit.  A local active-set solve supplies the derivative;
  the straight-through expression keeps the forward fractions exactly equal
  to the frozen fit rather than approximating them with a learned network.
  """
  import torch
  from torch import nn

  design_array = build_component_design_array(
      basis, base_sigmas, sigma_ref, sigma_scales
  )
  dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")

  class StructuredComponentLCM(nn.Module):
    def __init__(self) -> None:
      super().__init__()
      design = torch.tensor(
          design_array, dtype=torch.float32, device=dev
      )
      gram = design.transpose(1, 2) @ design
      self.register_buffer("design", design)
      self.register_buffer("gram", gram)
      self.register_buffer(
          "step", 1.0 / torch.linalg.eigvalsh(gram)[:, -1].clamp(min=1e-12)
      )
      self.n_metabolites = basis.shape[1]
      self.iters = iters
      self.ridge = ridge
      self.active_tolerance = active_tolerance

    def forward(self, spectra):
      if spectra.ndim != 3 or spectra.shape[1] != 2:
        raise ValueError(f"expected (N,2,L), got {tuple(spectra.shape)}")
      targets = torch.cat([spectra[:, 0], spectra[:, 1]], dim=1)
      n_samples = len(spectra)
      n_parameters = self.gram.shape[-1]
      with torch.no_grad():
        detached_targets = targets.detach().T.contiguous()
        rhs = self.design.transpose(1, 2) @ detached_targets
        eye = torch.eye(n_parameters, device=spectra.device)
        coefficients = torch.linalg.solve(
            self.gram + self.ridge * eye, rhs
        )
        coefficients[:, : self.n_metabolites].clamp_(min=0)
        for _ in range(self.iters):
          coefficients = coefficients - self.step[:, None, None] * (
              self.gram @ coefficients - rhs
          )
          coefficients[:, : self.n_metabolites].clamp_(min=0)
        cost = 0.5 * (coefficients * (self.gram @ coefficients)).sum(1) - (
            rhs * coefficients
        ).sum(1)
        best = cost.argmin(dim=0)
        exact = coefficients[
            best,
            : self.n_metabolites,
            torch.arange(n_samples, device=spectra.device),
        ]
        active = exact > self.active_tolerance
        exact_fraction = exact / (exact.sum(dim=1, keepdim=True) + 1e-12)

      baseline_indices = torch.arange(
          self.n_metabolites, n_parameters, device=spectra.device
      )
      local_concentrations = []
      for sample_idx in range(n_samples):
        active_indices = torch.nonzero(active[sample_idx], as_tuple=False).flatten()
        if len(active_indices) == 0:
          active_indices = exact[sample_idx].argmax().reshape(1)
        columns = torch.cat([active_indices, baseline_indices])
        local_design = self.design[best[sample_idx]][:, columns]
        local_gram = local_design.T @ local_design
        local_rhs = local_design.T @ targets[sample_idx]
        local_solution = torch.linalg.solve(
            local_gram
            + self.ridge
            * torch.eye(len(columns), device=spectra.device),
            local_rhs,
        )
        local_concentrations.append(
            torch.zeros(
                self.n_metabolites,
                dtype=spectra.dtype,
                device=spectra.device,
            ).scatter(0, active_indices, local_solution[: len(active_indices)])
        )
      local = torch.stack(local_concentrations)
      local_fraction = local / (local.sum(dim=1, keepdim=True) + 1e-12)
      return exact_fraction.detach() + (
          local_fraction - local_fraction.detach()
      )

  return StructuredComponentLCM().to(dev), dev


def evaluate_structured_quantifier(
    arms: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    truth: np.ndarray,
    base_sigmas: np.ndarray,
    args: argparse.Namespace,
) -> dict:
  """Gate exact forward fidelity, usable gradients, and batch cost."""
  import time

  import torch

  basis = load_basis_matrix(METABOLITES, next(iter(arms.values())).shape[-1])
  model, device = build_structured_quantifier(
      basis, base_sigmas, 4.0, COMPONENT_SCALES, args.device
  )
  forward_rows = {}
  max_forward_error = 0.0
  with torch.no_grad():
    for label, spectra in arms.items():
      batch = torch.from_numpy(
          np.asarray(spectra, dtype=np.float32)
      ).to(device)
      predicted = model(batch).cpu().numpy()
      error = float(np.max(np.abs(predicted - targets[label])))
      forward_rows[label] = {"max_abs_fraction_error": error}
      max_forward_error = max(max_forward_error, error)

  n_gradient = min(args.gradient_n, len(truth))
  truth_fraction = truth[:n_gradient] / (
      truth[:n_gradient].sum(axis=1, keepdims=True) + 1e-12
  )
  target_tensor = torch.from_numpy(truth_fraction.astype(np.float32)).to(device)
  gradient_rows = {}
  for label, spectra in arms.items():
    batch = torch.tensor(
        np.asarray(spectra[:n_gradient], dtype=np.float32),
        device=device,
        requires_grad=True,
    )
    predicted = model(batch)
    loss_per_sample = ((predicted - target_tensor) ** 2).mean(dim=1)
    gradient = torch.autograd.grad(loss_per_sample.sum(), batch)[0]
    flat_gradient = gradient.flatten(1)
    finite = torch.isfinite(flat_gradient).all(dim=1)
    gradient_rms = torch.sqrt(torch.mean(flat_gradient**2, dim=1))
    nonzero = gradient_rms > 1e-12
    signal_rms = torch.sqrt(torch.mean(batch.detach().flatten(1) ** 2, dim=1))
    max_step_rms = args.grad_step_rms_fraction * signal_rms
    step_scale = torch.minimum(
        torch.ones_like(gradient_rms),
        max_step_rms / (gradient_rms + 1e-12),
    )
    stepped = batch.detach() - step_scale[:, None, None] * gradient
    actual_step_fraction = (
        gradient_rms * step_scale / (signal_rms + 1e-12)
    )
    stepped_np = renorm(stepped.cpu().numpy())
    after = fit_batch_componentwise(
        stepped_np,
        basis,
        base_sigmas,
        4.0,
        COMPONENT_SCALES,
        device=args.device,
    )
    after_fraction = after / (after.sum(axis=1, keepdims=True) + 1e-12)
    before_loss = np.mean((targets[label][:n_gradient] - truth_fraction) ** 2, axis=1)
    after_loss = np.mean((after_fraction - truth_fraction) ** 2, axis=1)
    gradient_rows[label] = {
        "finite_fraction": float(finite.float().mean().item()),
        "nonzero_fraction": float(nonzero.float().mean().item()),
        "mean_exact_mse_before": float(before_loss.mean()),
        "mean_exact_mse_after": float(after_loss.mean()),
        "median_step_rms_fraction": float(actual_step_fraction.median().item()),
        "max_step_rms_fraction": float(actual_step_fraction.max().item()),
        "sample_nonincrease_fraction": float(
            np.mean(after_loss <= before_loss + 1e-10)
        ),
    }

  benchmark_batch = torch.tensor(
      np.asarray(next(iter(arms.values()))[:16], dtype=np.float32),
      device=device,
  )
  for _ in range(2):
    sample = benchmark_batch.detach().clone().requires_grad_(True)
    value = model(sample)
    torch.autograd.grad((value**2).mean(), sample)
  if device.type == "cuda":
    torch.cuda.synchronize(device)
  timings = []
  for _ in range(args.benchmark_repeats):
    sample = benchmark_batch.detach().clone().requires_grad_(True)
    start = time.perf_counter()
    value = model(sample)
    torch.autograd.grad((value**2).mean(), sample)
    if device.type == "cuda":
      torch.cuda.synchronize(device)
    timings.append(time.perf_counter() - start)
  median_seconds = float(np.median(timings))

  checks = {
      "max_forward_fraction_error_le_1e_7": max_forward_error <= 1e-7,
      "all_gradients_finite": min(
          row["finite_fraction"] for row in gradient_rows.values()
      ) == 1.0,
      "min_nonzero_gradient_fraction_ge_0p99": min(
          row["nonzero_fraction"] for row in gradient_rows.values()
      ) >= 0.99,
      "all_arm_mean_exact_mse_nonincreasing": all(
          row["mean_exact_mse_after"] <= row["mean_exact_mse_before"] + 1e-10
          for row in gradient_rows.values()
      ),
      "min_sample_nonincrease_fraction_ge_0p90": min(
          row["sample_nonincrease_fraction"] for row in gradient_rows.values()
      ) >= 0.90,
      "batch16_forward_backward_median_le_0p5s": median_seconds <= 0.5,
  }
  return {
      "forward_rows": forward_rows,
      "max_forward_abs_fraction_error": max_forward_error,
      "gradient_n_per_arm": n_gradient,
      "gradient_step_rms_fraction": args.grad_step_rms_fraction,
      "gradient_rows": gradient_rows,
      "benchmark_batch_size": int(len(benchmark_batch)),
      "benchmark_repeats": args.benchmark_repeats,
      "forward_backward_seconds": timings,
      "forward_backward_median_seconds": median_seconds,
      "acceptance_checks": checks,
      "passes": all(checks.values()),
  }


def split_identities(n: int, seed: int) -> dict[str, np.ndarray]:
  order = np.random.default_rng(seed).permutation(n)
  n_train = int(0.70 * n)
  n_val = int(0.15 * n)
  return {
      "train": order[:n_train],
      "val": order[n_train : n_train + n_val],
      "test": order[n_train + n_val :],
  }


def flatten_split(
    arms: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  return (
      np.concatenate([value[indices] for value in arms.values()], axis=0),
      np.concatenate([targets[label][indices] for label in arms], axis=0),
  )


def build_model(n_metabolites: int):
  import torch
  from torch import nn

  class FractionSurrogate(nn.Module):
    def __init__(self) -> None:
      super().__init__()
      self.features = nn.Sequential(
          nn.Conv1d(2, 16, 7, stride=2, padding=3),
          nn.LeakyReLU(0.2),
          nn.Conv1d(16, 32, 7, stride=2, padding=3),
          nn.LeakyReLU(0.2),
          nn.Conv1d(32, 64, 5, stride=2, padding=2),
          nn.LeakyReLU(0.2),
          nn.AdaptiveAvgPool1d(16),
      )
      self.head = nn.Linear(64 * 16, n_metabolites)

    def forward(self, x):
      logits = self.head(self.features(x).flatten(1))
      return torch.softmax(logits, dim=1)

  return FractionSurrogate()


def train_surrogate(
    arms: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    splits: dict[str, np.ndarray],
    args: argparse.Namespace,
):
  import torch
  from torch import nn
  from torch.utils.data import DataLoader, TensorDataset

  torch.manual_seed(args.train_seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.train_seed)
  device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
  x_train, y_train = flatten_split(arms, targets, splits["train"])
  x_val, y_val = flatten_split(arms, targets, splits["val"])
  channel_mean = x_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
  channel_sd = x_train.std(axis=(0, 2), keepdims=True).astype(np.float32) + 1e-6

  def normalized(x: np.ndarray) -> np.ndarray:
    return ((x - channel_mean) / channel_sd).astype(np.float32)

  train_loader = DataLoader(
      TensorDataset(torch.from_numpy(normalized(x_train)), torch.from_numpy(y_train.astype(np.float32))),
      batch_size=args.batch_size,
      shuffle=True,
      generator=torch.Generator().manual_seed(args.train_seed),
  )
  val_x = torch.from_numpy(normalized(x_val)).to(device)
  val_y = torch.from_numpy(y_val.astype(np.float32)).to(device)
  model = build_model(len(METABOLITES)).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
  best_loss = float("inf")
  best_epoch = -1
  best_state = None
  stale = 0
  history = []
  for epoch in range(args.epochs):
    model.train()
    total = 0.0
    count = 0
    for batch_x, batch_y in train_loader:
      batch_x = batch_x.to(device)
      batch_y = batch_y.to(device)
      optimizer.zero_grad(set_to_none=True)
      loss = nn.functional.mse_loss(model(batch_x), batch_y)
      loss.backward()
      optimizer.step()
      total += float(loss.detach()) * len(batch_x)
      count += len(batch_x)
    model.eval()
    with torch.no_grad():
      val_loss = float(nn.functional.mse_loss(model(val_x), val_y))
    train_loss = total / max(count, 1)
    history.append({"epoch": epoch + 1, "train_mse": train_loss, "val_mse": val_loss})
    if (epoch + 1) % 10 == 0 or epoch == 0:
      print(f"[epoch {epoch + 1}] train={train_loss:.6g} val={val_loss:.6g}", flush=True)
    if val_loss < best_loss - 1e-7:
      best_loss = val_loss
      best_epoch = epoch + 1
      best_state = copy.deepcopy(model.state_dict())
      stale = 0
    else:
      stale += 1
      if stale >= args.patience:
        break
  if best_state is None:
    raise RuntimeError("surrogate training produced no checkpoint")
  model.load_state_dict(best_state)
  return model, channel_mean, channel_sd, history, best_epoch, best_loss, device


def evaluate(
    model,
    arms: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    truth: np.ndarray,
    test_indices: np.ndarray,
    channel_mean: np.ndarray,
    channel_sd: np.ndarray,
    device,
) -> dict:
  import torch
  from scipy.stats import spearmanr

  truth_fraction = truth / (truth.sum(axis=1, keepdims=True) + 1e-12)
  all_pred = []
  all_lcm = []
  rows = {}
  model.eval()
  with torch.no_grad():
    for label, spectra in arms.items():
      x = ((spectra[test_indices] - channel_mean) / channel_sd).astype(np.float32)
      pred = model(torch.from_numpy(x).to(device)).cpu().numpy()
      lcm = targets[label][test_indices]
      all_pred.append(pred)
      all_lcm.append(lcm)
      rows[label] = {
          "surrogate_vs_truth": agreement_summary(pred, truth_fraction[test_indices]),
          "lcm_vs_truth": agreement_summary(lcm, truth_fraction[test_indices]),
          "surrogate_vs_lcm": agreement_summary(pred, lcm),
          "fraction_mae_vs_lcm": float(np.mean(np.abs(pred - lcm))),
      }
  all_pred = np.concatenate(all_pred)
  all_lcm = np.concatenate(all_lcm)
  per_met_lcm_r = {
      metabolite: pearson_r(all_pred[:, idx], all_lcm[:, idx])
      for idx, metabolite in enumerate(METABOLITES)
  }
  max_mean4_error = max(
      abs(row["surrogate_vs_truth"]["mean4_r"] - row["lcm_vs_truth"]["mean4_r"])
      for row in rows.values()
  )
  max_gaba_error = max(
      abs(row["surrogate_vs_truth"]["gaba_r"] - row["lcm_vs_truth"]["gaba_r"])
      for row in rows.values()
  )
  dose_labels = [f"dose_{dose:.2f}" for dose in SMOOTH_DOSES]
  exact_order_values = [rows[label]["lcm_vs_truth"]["mean4_r"] for label in dose_labels]
  surrogate_order_values = [rows[label]["surrogate_vs_truth"]["mean4_r"] for label in dose_labels]
  dose_order_rho = float(spearmanr(exact_order_values, surrogate_order_values).statistic)
  physical_truth_min_r = min(
      rows["physical_peaks"]["surrogate_vs_truth"]["per_metabolite_r"].values()
  )
  checks = {
      "all_metabolite_surrogate_vs_lcm_r_ge_0p98": min(per_met_lcm_r.values()) >= 0.98,
      "physical_truth_all_metabolite_r_ge_0p98": physical_truth_min_r >= 0.98,
      "max_arm_mean4_abs_error_le_0p01": max_mean4_error <= 0.01,
      "max_arm_gaba_abs_error_le_0p015": max_gaba_error <= 0.015,
      "smooth_dose_order_spearman_ge_0p99": dose_order_rho >= 0.99,
  }
  return {
      "per_metabolite_surrogate_vs_lcm_r": per_met_lcm_r,
      "max_arm_mean4_abs_error": float(max_mean4_error),
      "max_arm_gaba_abs_error": float(max_gaba_error),
      "physical_truth_min_metabolite_r": float(physical_truth_min_r),
      "smooth_dose_order_spearman": dose_order_rho,
      "rows": rows,
      "acceptance_checks": checks,
      "passes": all(checks.values()),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--quantifier_mode",
      choices=("cnn", "structured_hard"),
      default="cnn",
  )
  parser.add_argument("--sim_dir", default=SIM_DIR)
  parser.add_argument("--sim_cache", default=SIM_CACHE)
  parser.add_argument("--base_candidate", default=BASE_CANDIDATE)
  parser.add_argument("--donor_params", default=DONOR_PARAMS)
  parser.add_argument("--smooth_template_npz", default="outputs/roi_design/roi_smooth_template_train_seed143.npz")
  parser.add_argument("--joblib_key", default="edit_off")
  parser.add_argument("--n_identities", type=int, default=900)
  parser.add_argument("--identity_seed", type=int, default=20260927)
  parser.add_argument("--identity_offset", type=int, default=0)
  parser.add_argument("--split_seed", type=int, default=20260927)
  parser.add_argument("--assignment_seed", type=int, default=1)
  parser.add_argument("--train_seed", type=int, default=20260927)
  parser.add_argument("--epochs", type=int, default=200)
  parser.add_argument("--patience", type=int, default=20)
  parser.add_argument("--batch_size", type=int, default=64)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--gradient_n", type=int, default=64)
  parser.add_argument("--grad_step_rms_fraction", type=float, default=1e-3)
  parser.add_argument("--benchmark_repeats", type=int, default=5)
  parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  parser.add_argument("--out_json", default="outputs/roi_design/roi_quantifier_surrogate_seed20260927.json")
  parser.add_argument("--out_checkpoint", default="outputs/roi_design/roi_quantifier_surrogate_seed20260927.pt")
  args = parser.parse_args()

  arms, truth, construction = build_arms(args)
  targets, sigma_grid = fit_lcm_targets(arms, args)
  checkpoint_path = ROOT / args.out_checkpoint
  json_path = ROOT / args.out_json
  paths_to_write = [json_path]
  if args.quantifier_mode == "cnn":
    paths_to_write.append(checkpoint_path)
  for path in paths_to_write:
    if ROOT / "outputs" not in path.parents:
      raise ValueError("surrogate artifacts must be written under outputs/")
    path.parent.mkdir(parents=True, exist_ok=True)

  if args.quantifier_mode == "cnn":
    import torch

    splits = split_identities(len(truth), args.split_seed)
    model, mean, sd, history, best_epoch, best_loss, device = train_surrogate(
        arms, targets, splits, args
    )
    metrics = evaluate(
        model, arms, targets, truth, splits["test"], mean, sd, device
    )
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "metabolites": METABOLITES,
            "channel_mean": mean,
            "channel_sd": sd,
            "architecture": "Conv1d(2-16-32-64)+AdaptiveAvgPool1d(16)+Linear(1024,5)+softmax",
            "component_scales": COMPONENT_SCALES,
        },
        checkpoint_path,
    )
    mode_payload = {
        "status": "training_only_quantifier_surrogate_gate",
        "split_identity_counts": {
            key: int(len(value)) for key, value in splits.items()
        },
        "split_identity_sha1": {
            key: hashlib.sha1(value.tobytes()).hexdigest()
            for key, value in splits.items()
        },
        "best_epoch": best_epoch,
        "best_val_mse": best_loss,
        "epochs_run": len(history),
        "history": history,
        "checkpoint_path": args.out_checkpoint,
        "checkpoint_sha256": sha256(checkpoint_path),
    }
  else:
    metrics = evaluate_structured_quantifier(
        arms, targets, truth, sigma_grid, args
    )
    previous_stop = 900 if args.identity_seed == 20260927 else 0
    overlap = max(
        0,
        min(args.identity_offset + args.n_identities, previous_stop)
        - args.identity_offset,
    )
    mode_payload = {
        "status": "training_only_structured_quantifier_gate",
        "identity_role": "fresh_test_after_cnn_v1",
        "cnn_v1_identity_span": [0, previous_stop],
        "cnn_v1_identity_overlap_count": int(overlap),
        "best_epoch": None,
        "best_val_mse": None,
        "epochs_run": 0,
        "history": [],
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "structured_method": (
            "exact projected-gradient design/active-set selection; "
            "straight-through local active-set linear solve"
        ),
    }

  payload = {
      "uses_heldout": False,
      "uses_downstream": False,
      "args": vars(args),
      "metabolites": METABOLITES,
      "component_scales": COMPONENT_SCALES.tolist(),
      "component_lcm_sigma_grid": sigma_grid.tolist(),
      "implementation_sha256": sha256(Path(__file__)),
      "construction": construction,
      "arm_names": list(arms),
      "evaluation": metrics,
      "input_sha256": {
          "sim_cache": sha256(ROOT / args.sim_cache),
          "base_candidate": sha256(ROOT / args.base_candidate),
          "donor_params": sha256(ROOT / args.donor_params),
          "smooth_template": sha256(ROOT / args.smooth_template_npz),
      },
      **mode_payload,
  }
  json_path.write_text(json.dumps(payload, indent=2) + "\n")
  print(f"[gate] passes={metrics['passes']} checks={metrics['acceptance_checks']}")
  if args.quantifier_mode == "cnn":
    print(f"[write] {checkpoint_path}")
  print(f"[write] {json_path}")


if __name__ == "__main__":
  main()
