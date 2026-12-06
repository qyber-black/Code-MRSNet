#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Training-only gate for stochastic component-wise peak-shape SIM.

The experiment compares a frozen base candidate with two predeclared upstream
peak renderers: a hierarchical single-Voigt arm and an area-preserving
double-Voigt arm.  It uses only the exact seed-143 BigGABA training split and
fresh SIM identities.  Official heldout, phantom, MRSNet, and downstream
results are never loaded.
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

from models.cyclegan.peakshape_sim import (  # noqa: E402
    identity_peakshape_parameters,
    load_fida_basis_time_domain,
    render_megapress_batch,
    sample_peakshape_parameters,
)
from models.cyclegan.peakshape_source_io import load_peakshape_source  # noqa: E402
from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import (  # noqa: E402
    split_biggaba,
)
from models.cyclegan.GAN_check.analysis.probe_roi_physics_peak_delta import (  # noqa: E402
    BASE_CANDIDATE,
    DONOR_PARAMS,
    SIM_CACHE,
    SIM_DIR,
    concentration_gate_componentwise,
    fwhm_gate,
    load_truth,
    roi_realism_gate,
    sample_empirical_params,
)
from realism.lcm_probe import agreement  # noqa: E402
from realism.two_sample_panel import roi_mask  # noqa: E402


TRAIN_REAL_CACHE = "outputs/cache/two_sample_panel/biggaba_processed_big_gaba_off_2048.npy"
METABOLITES = ["Cr", "GABA", "Gln", "Glu", "NAA"]
COMPONENT_SCALES = np.asarray([1.75, 1.0, 1.0, 1.0, 1.25], dtype=np.float64)


def sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def normalise_complex(spectra: np.ndarray) -> np.ndarray:
  magnitude = np.sqrt(np.square(spectra[:, 0]) + np.square(spectra[:, 1]))
  scale = magnitude.max(axis=1)[:, None, None] + 1e-12
  return (spectra / scale).astype(np.float32)


def scale_rendered_to_reference(
    rendered: dict[str, np.ndarray], reference: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
  ref_magnitude = np.sqrt(
      np.square(reference["edit_off"][:, 0])
      + np.square(reference["edit_off"][:, 1])
  )
  scale = ref_magnitude.max(axis=1)[:, None, None] + 1e-12
  return {
      key: (value / scale).astype(np.float32)
      for key, value in rendered.items()
  }


def nonroi_change(base: np.ndarray, candidate: np.ndarray) -> dict:
  nonroi = ~roi_mask(base.shape[-1])
  delta = (candidate - base)[:, :, nonroi]
  reference = base[:, :, nonroi]
  rms = float(np.sqrt(np.mean(np.square(delta))))
  reference_rms = float(np.sqrt(np.mean(np.square(reference))))
  return {
      "rms": rms,
      "relative_rms": rms / (reference_rms + 1e-12),
      "max_abs": float(np.max(np.abs(delta))),
  }


def build_peakshape_basis_bank(
    basis,
    parameters: dict[str, np.ndarray],
) -> np.ndarray:
  """Render one concentration-independent LCM basis per peak-shape row."""

  n_shapes, n_metabolites = parameters["target_fwhm_hz"].shape
  identity = np.eye(n_metabolites, dtype=np.float64)
  rows = []
  for shape_idx in range(n_shapes):
    repeated = {
        key: np.repeat(value[shape_idx : shape_idx + 1], n_metabolites, axis=0)
        for key, value in parameters.items()
        if np.asarray(value).ndim == 2
    }
    repeated["global_phase_deg"] = np.repeat(
        parameters["global_phase_deg"][shape_idx], n_metabolites
    )
    repeated["global_shift_hz"] = np.repeat(
        parameters["global_shift_hz"][shape_idx], n_metabolites
    )
    rendered = render_megapress_batch(
        identity, basis, repeated, normalise=False
    )["edit_off"]
    complex_columns = rendered[:, 0] + 1j * rendered[:, 1]
    rows.append(complex_columns.T)
  return np.asarray(rows, dtype=np.complex64)


def fit_batch_peakshape_bank(
    spectra: np.ndarray,
    basis_bank: np.ndarray,
    *,
    device: str,
    n_phase: int,
    poly_deg: int = 1,
    iters: int = 300,
) -> np.ndarray:
  """Fit a fixed bank of component-wise peak shapes plus complex baseline."""

  import torch

  dev = torch.device(
      device if torch.cuda.is_available() or device == "cpu" else "cpu"
  )
  n_shapes, length, n_metabolites = basis_bank.shape
  ramp = np.linspace(-1.0, 1.0, length, dtype=np.float32)
  poly = np.stack([ramp**degree for degree in range(poly_deg + 1)], axis=1)
  zero = np.zeros_like(poly)
  baseline = np.concatenate(
      [np.concatenate([poly, zero]), np.concatenate([zero, poly])], axis=1
  )
  n_parameters = n_metabolites + baseline.shape[1]
  designs = np.empty(
      (n_shapes * n_phase, 2 * length, n_parameters), dtype=np.float32
  )
  design_idx = 0
  for shape_basis in basis_bank:
    for phase in np.linspace(0, 360, n_phase, endpoint=False):
      phased = shape_basis * np.exp(1j * np.deg2rad(phase))
      designs[design_idx] = np.concatenate(
          [
              np.concatenate([np.real(phased), np.imag(phased)]),
              baseline,
          ],
          axis=1,
      )
      design_idx += 1

  design_tensor = torch.tensor(designs, dtype=torch.float32, device=dev)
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
      best,
      :n_metabolites,
      torch.arange(coefficients.shape[2], device=dev),
  ].cpu().numpy()


def quantification_summary(
    recovered: np.ndarray,
    truth: np.ndarray,
    metabolites: list[str],
) -> dict:
  truth_fraction = truth / (truth.sum(axis=1, keepdims=True) + 1e-12)
  recovered_fraction = recovered / (
      recovered.sum(axis=1, keepdims=True) + 1e-12
  )
  raw = {
      metabolite: agreement(recovered[:, idx], truth[:, idx])
      for idx, metabolite in enumerate(metabolites)
  }
  fractions = {
      metabolite: agreement(recovered_fraction[:, idx], truth_fraction[:, idx])
      for idx, metabolite in enumerate(metabolites)
  }
  four = [metabolite for metabolite in metabolites if metabolite != "NAA"]
  return {
      "raw": raw,
      "fractions": fractions,
      "mean4_r": float(np.mean([raw[m]["r"] for m in four])),
      "fraction_mean4_r": float(np.mean([fractions[m]["r"] for m in four])),
      "fraction_rmse": float(
          np.sqrt(np.mean(np.square(recovered_fraction - truth_fraction)))
      ),
  }


def matched_peakshape_concentration_gate(
    base: np.ndarray,
    candidates: dict[str, np.ndarray],
    truth: np.ndarray,
    basis_banks: dict[str, np.ndarray],
    metabolites: list[str],
    n: int,
    device: str,
    n_phase: int,
) -> dict:
  truth = truth[:n]
  results = {}
  for label, candidate in candidates.items():
    bank = basis_banks[label]
    joined = np.concatenate([base[:n], candidate[:n]], axis=0)
    recovered = fit_batch_peakshape_bank(
        joined, bank, device=device, n_phase=n_phase
    )
    recovered_base, recovered_candidate = np.split(recovered, 2)
    base_summary = quantification_summary(
        recovered_base, truth, metabolites
    )
    candidate_summary = quantification_summary(
        recovered_candidate, truth, metabolites
    )

    n_control = min(16, len(bank), n)
    rng = np.random.default_rng(5101)
    control_truth = rng.dirichlet(np.ones(len(metabolites)), size=n_control)
    control_complex = np.einsum(
        "nlm,nm->nl", bank[:n_control], control_truth
    )
    control_spectra = np.stack(
        [control_complex.real, control_complex.imag], axis=1
    ).astype(np.float32)
    control_recovered = fit_batch_peakshape_bank(
        control_spectra, bank, device=device, n_phase=n_phase
    )
    control_summary = quantification_summary(
        control_recovered, control_truth, metabolites
    )
    base_fraction = recovered_base / (
        recovered_base.sum(axis=1, keepdims=True) + 1e-12
    )
    candidate_fraction = recovered_candidate / (
        recovered_candidate.sum(axis=1, keepdims=True) + 1e-12
    )
    results[label] = {
        "n": int(n),
        "n_bank_shapes": int(len(bank)),
        "n_phase": int(n_phase),
        "base": base_summary,
        "candidate": candidate_summary,
        "candidate_minus_base_fraction_rmse": (
            candidate_summary["fraction_rmse"]
            - base_summary["fraction_rmse"]
        ),
        "base_to_candidate_fraction_change_rmse": float(
            np.sqrt(np.mean(np.square(candidate_fraction - base_fraction)))
        ),
        "matched_synthetic_control": control_summary,
    }
  return results


def closer_spread(base: list[float], candidate: list[float]) -> list[bool]:
  return [
      abs(float(candidate_value) - 1.0) < abs(float(base_value) - 1.0)
      for base_value, candidate_value in zip(base, candidate, strict=True)
  ]


def arm_acceptance(
    label: str,
    concentration: dict,
    fwhm: dict,
    realism: dict,
    residual_invariant: dict,
) -> dict:
  comparison = concentration[label]
  base_q = comparison["base"]
  arm_q = comparison["candidate"]
  base_realism = realism["rows"]["A0_base"]
  arm_realism = realism["rows"][label]
  real_widths = fwhm["BigGABA_train"]
  base_widths = fwhm["A0_base"]
  arm_widths = fwhm[label]

  gap_reduction = {}
  for metabolite in ("Cr", "NAA"):
    real_width = real_widths[metabolite]["median_ppm"]
    base_gap = abs(base_widths[metabolite]["median_ppm"] - real_width)
    arm_gap = abs(arm_widths[metabolite]["median_ppm"] - real_width)
    gap_reduction[metabolite] = 1.0 - arm_gap / (base_gap + 1e-12)

  mmd_improved = [
      float(candidate) < float(base)
      for base, candidate in zip(
          base_realism["mmd2"], arm_realism["mmd2"], strict=True
      )
  ]
  spread_improved = closer_spread(
      base_realism["spread_ratio"], arm_realism["spread_ratio"]
  )
  checks = {
      "fraction_mean4_loss_le_0p02": (
          base_q["fraction_mean4_r"] - arm_q["fraction_mean4_r"] <= 0.02
      ),
      "gaba_fraction_r_loss_le_0p03": (
          base_q["fractions"]["GABA"]["r"]
          - arm_q["fractions"]["GABA"]["r"]
          <= 0.03
      ),
      "fraction_rmse_increase_le_0p005": (
          comparison["candidate_minus_base_fraction_rmse"] <= 0.005
      ),
      "matched_control_fraction_rmse_le_0p005": (
          comparison["matched_synthetic_control"]["fraction_rmse"] <= 0.005
      ),
      "cr_fwhm_gap_reduction_ge_0p25": gap_reduction["Cr"] >= 0.25,
      "naa_fwhm_gap_reduction_ge_0p25": gap_reduction["NAA"] >= 0.25,
      "coarse_mmd_x16_x64_improve": all(mmd_improved[-2:]),
      "fd_total_improves": arm_realism["fd_pca"] < base_realism["fd_pca"],
      "coarse_spread_ratio_le_1p08": (
          max(arm_realism["spread_ratio"][-2:]) <= 1.08
      ),
      "frozen_residual_max_le_1e-6": (
          residual_invariant[label]["max_abs"] <= 1e-6
      ),
  }
  return {
      "checks": checks,
      "all_pass": all(checks.values()),
      "mmd_improved": mmd_improved,
      "spread_improved": spread_improved,
      "fwhm_gap_reduction": gap_reduction,
      "fraction_mean4_loss": (
          base_q["fraction_mean4_r"] - arm_q["fraction_mean4_r"]
      ),
      "gaba_fraction_r_loss": (
          base_q["fractions"]["GABA"]["r"]
          - arm_q["fractions"]["GABA"]["r"]
      ),
      "fraction_rmse_increase": (
          comparison["candidate_minus_base_fraction_rmse"]
      ),
      "base_to_candidate_fraction_change_rmse": (
          comparison["base_to_candidate_fraction_change_rmse"]
      ),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sim_dir", default=SIM_DIR)
  parser.add_argument("--sim_cache", default=SIM_CACHE)
  parser.add_argument("--base_candidate", default=BASE_CANDIDATE)
  parser.add_argument("--donor_params", default=DONOR_PARAMS)
  parser.add_argument("--train_real_cache", default=TRAIN_REAL_CACHE)
  parser.add_argument("--joblib_key", default="edit_off")
  parser.add_argument(
      "--a1_source_joblib",
      default="",
      help="Audit an already exported A1 source instead of re-rendering A1.",
  )
  parser.add_argument("--identity_seed", type=int, default=20260927)
  parser.add_argument("--identity_offset", type=int, default=7132)
  parser.add_argument("--n_eval", type=int, default=512)
  parser.add_argument("--assignment_seed", type=int, default=1)
  parser.add_argument("--peakshape_seed", type=int, default=3101)
  parser.add_argument("--train_split_seed", type=int, default=143)
  parser.add_argument("--realism_seed", type=int, default=3101)
  parser.add_argument("--component_log_sd", type=float, default=0.08)
  parser.add_argument("--gaussian_share_lo", type=float, default=0.55)
  parser.add_argument("--gaussian_share_hi", type=float, default=0.75)
  parser.add_argument("--tail_weight_lo", type=float, default=0.10)
  parser.add_argument("--tail_weight_hi", type=float, default=0.25)
  parser.add_argument("--tail_ratio_lo", type=float, default=1.6)
  parser.add_argument("--tail_ratio_hi", type=float, default=2.0)
  parser.add_argument("--n_lcm", type=int, default=150)
  parser.add_argument("--n_bank_shapes", type=int, default=24)
  parser.add_argument("--n_lcm_phase", type=int, default=12)
  parser.add_argument("--bank_seed", type=int, default=4101)
  parser.add_argument(
      "--include_global_phase_shift",
      action="store_true",
      help="Diagnostic only: add donor-fitted shared phase/frequency shifts.",
  )
  parser.add_argument("--n_fwhm", type=int, default=512)
  parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
  parser.add_argument(
      "--out_json",
      default="outputs/roi_design/roi_peakshape_sim_seed3101.json",
  )
  parser.add_argument(
      "--out_npz",
      default="outputs/roi_design/roi_peakshape_sim_seed3101_params.npz",
  )
  args = parser.parse_args()

  if args.identity_offset < 7132:
    raise ValueError("identity_offset must preserve the predeclared fresh cohort")
  if args.n_eval <= 0 or args.identity_offset + args.n_eval > 10000:
    raise ValueError("invalid SIM identity slice")
  if args.n_bank_shapes <= 0 or args.n_lcm_phase <= 0:
    raise ValueError("LCM bank dimensions must be positive")

  clean_all = np.asarray(np.load(ROOT / args.sim_cache, mmap_mode="r"), dtype=np.float32)
  base_obj = joblib.load(ROOT / args.base_candidate, mmap_mode="r")
  base_all = np.asarray(base_obj[args.joblib_key][:, 0], dtype=np.float32)
  truth_all = load_truth(ROOT / args.sim_dir, METABOLITES)
  if len(clean_all) != len(base_all) or len(clean_all) != len(truth_all):
    raise ValueError("clean/base/truth length mismatch")

  order = np.random.default_rng(args.identity_seed).permutation(len(clean_all))
  selected = order[args.identity_offset : args.identity_offset + args.n_eval]
  clean = clean_all[selected]
  base = base_all[selected]
  truth = truth_all[selected]

  nuisance, sigma_ref, sampler_diagnostics = sample_empirical_params(
      ROOT / args.donor_params,
      truth_all,
      METABOLITES,
      "stratified",
      args.assignment_seed,
      32,
      150,
      0.357473843547298,
  )
  global_sigma = nuisance[selected, 0]
  bin_hz = (4.5 - 1.0) * 123.23 / clean.shape[-1]
  single_params = sample_peakshape_parameters(
      global_sigma,
      COMPONENT_SCALES,
      seed=args.peakshape_seed,
      bin_hz=bin_hz,
      component_log_sd=args.component_log_sd,
      gaussian_share_range=(args.gaussian_share_lo, args.gaussian_share_hi),
      double_voigt=False,
  )
  double_params = sample_peakshape_parameters(
      global_sigma,
      COMPONENT_SCALES,
      seed=args.peakshape_seed,
      bin_hz=bin_hz,
      component_log_sd=args.component_log_sd,
      gaussian_share_range=(args.gaussian_share_lo, args.gaussian_share_hi),
      tail_weight_range=(args.tail_weight_lo, args.tail_weight_hi),
      tail_ratio_range=(args.tail_ratio_lo, args.tail_ratio_hi),
      double_voigt=True,
  )
  if args.include_global_phase_shift:
    for parameters in (single_params, double_params):
      parameters["global_phase_deg"] = nuisance[selected, 1].copy()
      parameters["global_shift_hz"] = nuisance[selected, 2] * bin_hz

  basis = load_fida_basis_time_domain(METABOLITES)
  reference_raw = render_megapress_batch(
      truth,
      basis,
      identity_peakshape_parameters(len(truth), len(METABOLITES)),
      normalise=False,
  )
  single_raw = render_megapress_batch(
      truth, basis, single_params, normalise=False
  )
  double_raw = render_megapress_batch(
      truth, basis, double_params, normalise=False
  )
  single = scale_rendered_to_reference(single_raw, reference_raw)
  double = scale_rendered_to_reference(double_raw, reference_raw)

  sim_single = single["edit_off"]
  sim_double = double["edit_off"]
  a1_source_summary = None
  if args.a1_source_joblib:
    source, a1_source_summary = load_peakshape_source(
        ROOT / args.a1_source_joblib,
        target_len=clean.shape[-1],
        expected_count=len(clean_all),
    )
    sim_single = np.asarray(source["edit_off"][selected], dtype=np.float32)
  single_delta = sim_single - clean
  double_delta = sim_double - clean
  candidate_single = (base + single_delta).astype(np.float32)
  candidate_double = (base + double_delta).astype(np.float32)
  arms = {
      "A0_base": base,
      "A1_single_voigt": candidate_single,
      "A2_double_voigt": candidate_double,
  }
  source_arms = {
      "A0_base": clean,
      "A1_single_voigt": sim_single,
      "A2_double_voigt": sim_double,
  }

  donor_grid = np.load(ROOT / args.donor_params)
  sigma_grid = np.asarray(donor_grid["sigma_grid"], dtype=np.float64)
  legacy_concentration = concentration_gate_componentwise(
      source_arms,
      truth,
      METABOLITES,
      min(args.n_lcm, len(truth)),
      args.device,
      sigma_grid,
      sigma_ref,
      COMPONENT_SCALES,
  )
  bank_quantiles = np.linspace(0.02, 0.98, args.n_bank_shapes)
  donor_sigma = np.asarray(donor_grid["sigma"], dtype=np.float64)
  donor_order = np.argsort(donor_sigma)
  bank_positions = np.round(
      bank_quantiles * (len(donor_order) - 1)
  ).astype(np.int64)
  bank_indices = donor_order[bank_positions]
  bank_sigma = donor_sigma[bank_indices]
  shift_center = float(np.median(donor_grid["shift_bins"]))
  bank_shift_hz = (
      np.asarray(donor_grid["shift_bins"], dtype=np.float64)[bank_indices]
      - shift_center
  ) * bin_hz
  bank_single_params = sample_peakshape_parameters(
      bank_sigma,
      COMPONENT_SCALES,
      seed=args.bank_seed,
      bin_hz=bin_hz,
      component_log_sd=args.component_log_sd,
      gaussian_share_range=(args.gaussian_share_lo, args.gaussian_share_hi),
      double_voigt=False,
  )
  bank_double_params = sample_peakshape_parameters(
      bank_sigma,
      COMPONENT_SCALES,
      seed=args.bank_seed,
      bin_hz=bin_hz,
      component_log_sd=args.component_log_sd,
      gaussian_share_range=(args.gaussian_share_lo, args.gaussian_share_hi),
      tail_weight_range=(args.tail_weight_lo, args.tail_weight_hi),
      tail_ratio_range=(args.tail_ratio_lo, args.tail_ratio_hi),
      double_voigt=True,
  )
  if args.include_global_phase_shift:
    for parameters in (bank_single_params, bank_double_params):
      parameters["global_shift_hz"] = bank_shift_hz.copy()
  basis_banks = {
      "A1_single_voigt": build_peakshape_basis_bank(
          basis, bank_single_params
      ),
      "A2_double_voigt": build_peakshape_basis_bank(
          basis, bank_double_params
      ),
  }
  concentration = matched_peakshape_concentration_gate(
      clean,
      {
          "A1_single_voigt": sim_single,
          "A2_double_voigt": sim_double,
      },
      truth,
      basis_banks,
      METABOLITES,
      min(args.n_lcm, len(truth)),
      args.device,
      args.n_lcm_phase,
  )
  counterfactual_concentration = matched_peakshape_concentration_gate(
      base,
      {
          "A1_single_voigt": candidate_single,
          "A2_double_voigt": candidate_double,
      },
      truth,
      basis_banks,
      METABOLITES,
      min(args.n_lcm, len(truth)),
      args.device,
      args.n_lcm_phase,
  )
  train_raw = np.asarray(np.load(ROOT / args.train_real_cache), dtype=np.float32)
  train_real = split_biggaba(train_raw, "train", seed=args.train_split_seed)
  fwhm = fwhm_gate(
      {"BigGABA_train": train_real, **source_arms},
      min(args.n_fwhm, len(truth)),
  )
  realism = roi_realism_gate(train_real, source_arms, args.realism_seed)
  counterfactual_fwhm = fwhm_gate(
      {"BigGABA_train": train_real, **arms}, min(args.n_fwhm, len(truth))
  )
  counterfactual_realism = roi_realism_gate(
      train_real, arms, args.realism_seed
  )
  nonroi = {
      "A1_single_voigt": nonroi_change(base, candidate_single),
      "A2_double_voigt": nonroi_change(base, candidate_double),
  }
  frozen_residual = base - clean
  residual_invariant = {
      "A1_single_voigt": {"max_abs": float(np.max(np.abs((candidate_single - sim_single) - frozen_residual)))},
      "A2_double_voigt": {"max_abs": float(np.max(np.abs((candidate_double - sim_double) - frozen_residual)))},
  }
  acceptance = {
      label: arm_acceptance(label, concentration, fwhm, realism, residual_invariant)
      for label in ("A1_single_voigt", "A2_double_voigt")
  }

  out_npz = ROOT / args.out_npz
  out_npz.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
      out_npz,
      selected_indices=selected,
      component_scales=COMPONENT_SCALES,
      **{f"single_{key}": value for key, value in single_params.items()},
      **{f"double_{key}": value for key, value in double_params.items()},
  )
  payload = {
      "status": "training_only_stochastic_peakshape_sim_gate",
      "uses_official_heldout": False,
      "uses_phantom": False,
      "uses_mrsnet_or_downstream": False,
      "selection_rule": (
          "A0/A1/A2 fixed before one inspection; no parameter or arm retuning "
          "from this result"
      ),
      "args": vars(args),
      "a1_source_summary": a1_source_summary,
      "metabolites": METABOLITES,
      "component_scales": dict(zip(METABOLITES, COMPONENT_SCALES.tolist(), strict=True)),
      "identity_span": {
          "permutation_seed": args.identity_seed,
          "offset": args.identity_offset,
          "n": args.n_eval,
          "selected_sha1": hashlib.sha1(selected.tobytes()).hexdigest(),
      },
      "sampler_diagnostics": sampler_diagnostics,
      "parameter_percentiles": {
          "single_target_fwhm_hz": np.percentile(
              single_params["target_fwhm_hz"], [5, 25, 50, 75, 95], axis=0
          ).tolist(),
          "double_target_fwhm_hz": np.percentile(
              double_params["target_fwhm_hz"], [5, 25, 50, 75, 95], axis=0
          ).tolist(),
          "double_tail_weight": np.percentile(
              double_params["tail_weight"], [5, 25, 50, 75, 95]
          ).tolist(),
          "double_tail_ratio": np.percentile(
              double_params["tail_ratio"], [5, 25, 50, 75, 95]
          ).tolist(),
          "global_phase_deg": np.percentile(
              single_params["global_phase_deg"], [5, 25, 50, 75, 95]
          ).tolist(),
          "global_shift_hz": np.percentile(
              single_params["global_shift_hz"], [5, 25, 50, 75, 95]
          ).tolist(),
      },
      "matched_peakshape_concentration_gate": concentration,
      "old_residual_counterfactual_concentration_diagnostic": (
          counterfactual_concentration
      ),
      "legacy_gaussian_concentration_diagnostic": legacy_concentration,
      "peakshape_bank": {
          "seed": args.bank_seed,
          "n_shapes": args.n_bank_shapes,
          "n_phase": args.n_lcm_phase,
          "sigma_quantiles": bank_quantiles.tolist(),
          "sigma_bins": bank_sigma.tolist(),
          "donor_indices": bank_indices.tolist(),
          "global_shift_hz": bank_shift_hz.tolist(),
      },
      "fwhm_gate": fwhm,
      "training_roi_realism_gate": realism,
      "old_residual_counterfactual_fwhm_diagnostic": counterfactual_fwhm,
      "old_residual_counterfactual_realism_diagnostic": (
          counterfactual_realism
      ),
      "nonroi_change": nonroi,
      "frozen_residual_invariant": residual_invariant,
      "acceptance": acceptance,
      "eligible_for_seed_replication": any(
          value["all_pass"] for value in acceptance.values()
      ),
      "sim_arm_diagnostics": {
          "single_nonfinite": int(np.size(sim_single) - np.isfinite(sim_single).sum()),
          "double_nonfinite": int(np.size(sim_double) - np.isfinite(sim_double).sum()),
      },
      "parameter_npz": args.out_npz,
      "input_sha256": {
          "sim_cache": sha256(ROOT / args.sim_cache),
          "base_candidate": sha256(ROOT / args.base_candidate),
          "donor_params": sha256(ROOT / args.donor_params),
          "train_real_cache": sha256(ROOT / args.train_real_cache),
          **(
              {"a1_source_joblib": a1_source_summary["sha256"]}
              if a1_source_summary is not None
              else {}
          ),
      },
      "implementation_sha256": {
          "renderer": sha256(ROOT / "models/cyclegan/peakshape_sim.py"),
          "probe": sha256(Path(__file__)),
      },
  }
  out_json = ROOT / args.out_json
  out_json.parent.mkdir(parents=True, exist_ok=True)
  out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

  for label in ("A1_single_voigt", "A2_double_voigt"):
    print(f"[{label}] all_pass={acceptance[label]['all_pass']}")
    print(json.dumps(acceptance[label]["checks"], sort_keys=True))
  print(f"saved {out_json}")
  print(f"saved {out_npz}")


if __name__ == "__main__":
  main()
