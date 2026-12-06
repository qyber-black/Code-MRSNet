#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Quantify FID-A-basis alignment in the actual matched Empirical Paste residuals.

The analysis reconstructs each block's production Non-ROI residual from the
frozen donor pool and TRAIN-only SIM mean.  Repeated donor assignments are not
treated as independent measurements: headline summaries first collapse across
blocks to one row per donor and bootstrap the filename-derived source group.

This is an OFF-only diagnostic.  It does not train a model, read the 144-case
benchmark, modify the Paste construction, search ROIs, or make downstream
quantification claims.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from realism.lcm_probe import load_basis_matrix


METABOLITES = tuple(mi.METABOLITES)
NPTS = 2048
PPM = -np.linspace(-4.5, -1.0, NPTS)
ROI_MASK = mi.protected_mask(NPTS)
NONROI_MASK = ~ROI_MASK
BASELINE_SPACINGS = (0.20, 0.30, 0.45)
DEFAULT_SPACING = 0.30
BLOCKS = ("block01", "block02", "block03")
PREP = ROOT / "outputs/analysis/matched_protocol_20261006/execution_preparation_v1"
INVENTORY = ROOT / "outputs/analysis/matched_protocol_20261003/data_roles_v2/donor_source_inventory.csv"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/empirical_paste_nonroi_20261017/v1"
BOOTSTRAP_REPS = 2000
NULL_REPS = 32
RNG_SEED = 2026101701


def sha256(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
  if not rows:
    raise ValueError(f"refusing to write empty table: {path}")
  with path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def load_style() -> None:
  kernel = Path(__file__).resolve().with_name("figure_style.py")
  spec = importlib.util.spec_from_file_location("figure_style", kernel)
  if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load figure style: {kernel}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  module.apply_figure_style(frame="open", sizes=(8, 7, 6), grid=False)


def contiguous_runs(mask: np.ndarray) -> list[np.ndarray]:
  indices = np.flatnonzero(mask)
  cuts = np.flatnonzero(np.diff(indices) > 1) + 1
  return [part for part in np.split(indices, cuts) if len(part)]


NONROI_RUNS = contiguous_runs(NONROI_MASK)


def smooth_baseline_matrix(spacing_ppm: float) -> np.ndarray:
  """Piecewise cosine basis over the four disconnected Non-ROI segments."""
  if spacing_ppm <= 0:
    raise ValueError("baseline spacing must be positive")
  nonroi_positions = {full: j for j, full in enumerate(np.flatnonzero(NONROI_MASK))}
  columns = []
  for run in NONROI_RUNS:
    width = float(abs(PPM[run[0]] - PPM[run[-1]]))
    max_mode = max(0, int(math.floor(width / spacing_ppm)))
    t = np.linspace(0.0, 1.0, len(run))
    row_indices = np.array([nonroi_positions[int(i)] for i in run])
    for mode in range(max_mode + 1):
      col = np.zeros(int(NONROI_MASK.sum()), dtype=np.float64)
      col[row_indices] = np.cos(np.pi * mode * t)
      columns.append(col)
  matrix = np.stack(columns, axis=1)
  q, r = np.linalg.qr(matrix, mode="reduced")
  keep = np.abs(np.diag(r)) > 1e-10
  return q[:, keep]


class ComplexProjectionModel:
  """Complex least squares with a piecewise-smooth nuisance subspace."""

  def __init__(self, basis: np.ndarray, spacing_ppm: float):
    if basis.shape != (int(NONROI_MASK.sum()), len(METABOLITES)):
      raise ValueError(f"unexpected basis shape {basis.shape}")
    norms = np.linalg.norm(basis, axis=0)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
      raise ValueError("invalid Non-ROI basis norm")
    self.basis = basis / norms
    self.original_basis_norm = norms
    self.nuisance = smooth_baseline_matrix(spacing_ppm)
    self.spacing_ppm = float(spacing_ppm)
    self.residualised_basis = self.residualise(self.basis)
    self.pinv = np.linalg.pinv(self.residualised_basis, rcond=1e-12)
    scaled = self.residualised_basis / np.linalg.norm(self.residualised_basis, axis=0)
    self.gram_abs = np.abs(scaled.conj().T @ scaled)
    singular = np.linalg.svd(scaled, compute_uv=False)
    self.condition_number = float(singular[0] / singular[-1])
    self.rank = int(np.linalg.matrix_rank(self.residualised_basis))
    self.raw_q, _ = np.linalg.qr(self.basis, mode="reduced")

  def residualise(self, values: np.ndarray) -> np.ndarray:
    if values.ndim == 1:
      return values - self.nuisance @ (self.nuisance.T @ values)
    return values - self.nuisance @ (self.nuisance.T @ values)

  def fit_batch(self, spectra: np.ndarray) -> dict[str, np.ndarray]:
    spectra = np.asarray(spectra, dtype=np.complex128)
    if spectra.ndim != 2 or spectra.shape[1] != self.basis.shape[0]:
      raise ValueError(f"unexpected spectra shape {spectra.shape}")
    base_coef = spectra @ self.nuisance
    z = spectra - base_coef @ self.nuisance.T
    coefficients = z @ self.pinv.T
    fitted_residualised = coefficients @ self.residualised_basis.T
    residual = z - fitted_residualised
    baseline_sse = np.sum(np.abs(z) ** 2, axis=1)
    full_sse = np.sum(np.abs(residual) ** 2, axis=1)
    adjusted_r2 = np.clip(1.0 - full_sse / np.maximum(baseline_sse, 1e-30), 0.0, 1.0)
    raw_coordinates = spectra @ self.raw_q.conj()
    raw_r2 = np.clip(
        np.sum(np.abs(raw_coordinates) ** 2, axis=1)
        / np.maximum(np.sum(np.abs(spectra) ** 2, axis=1), 1e-30),
        0.0,
        1.0,
    )
    unique_r2 = np.empty((len(spectra), len(METABOLITES)), dtype=np.float64)
    for m in range(len(METABOLITES)):
      reduced = np.delete(self.residualised_basis, m, axis=1)
      reduced_fit = z @ np.linalg.pinv(reduced, rcond=1e-12).T @ reduced.T
      reduced_sse = np.sum(np.abs(z - reduced_fit) ** 2, axis=1)
      unique_r2[:, m] = np.clip(
          (reduced_sse - full_sse) / np.maximum(reduced_sse, 1e-30), 0.0, 1.0
      )
    basis_component = coefficients @ self.basis.T
    remaining = spectra - basis_component
    # Refit nuisance after removing the metabolite component for the displayed decomposition.
    baseline_component = (remaining @ self.nuisance) @ self.nuisance.T
    unexplained = remaining - baseline_component
    return {
        "coefficients": coefficients,
        "coefficient_magnitude": np.abs(coefficients),
        "coefficient_over_baseline_residual_norm": np.abs(coefficients)
        / np.maximum(np.sqrt(baseline_sse)[:, None], 1e-30),
        "adjusted_r2": adjusted_r2,
        "raw_r2": raw_r2,
        "unique_r2": unique_r2,
        "basis_component": basis_component,
        "baseline_component": baseline_component,
        "remaining": remaining,
        "unexplained": unexplained,
        "baseline_residual_norm": np.sqrt(baseline_sse),
        "basis_aligned_norm": np.sqrt(np.sum(np.abs(fitted_residualised) ** 2, axis=1)),
        "unexplained_norm": np.sqrt(full_sse),
    }


def load_inputs() -> tuple[np.ndarray, list[dict], dict[str, dict], np.ndarray, list[Path]]:
  pool_path = PREP / "donor_pool_engineering.npz"
  with np.load(pool_path) as data:
    donors = np.asarray(data["scaled_off"], dtype=np.float64)
    donor_scales = np.asarray(data["input_scale"], dtype=np.float64)
  rows = list(csv.DictReader(INVENTORY.open(newline="")))
  if donors.shape != (636, 2, NPTS) or len(rows) != 636:
    raise ValueError("frozen donor inventory/pool is incomplete")
  block_data = {}
  sources = [pool_path, INVENTORY]
  all_used = set()
  for block in BLOCKS:
    path = PREP / block / "construction.npz"
    with np.load(path) as data:
      mean = np.asarray(data["mean_sim_off"], dtype=np.float64)
      assignment = np.asarray(data["donor_assignment"], dtype=np.int64)
      train = np.asarray(data["donor_train_indices"], dtype=np.int64)
      validation = np.asarray(data["donor_validation_indices"], dtype=np.int64)
    if mean.shape != (2, NPTS) or len(assignment) != 10000:
      raise ValueError(f"invalid construction in {block}")
    if not np.isin(assignment, train).all() or set(train) & set(validation):
      raise ValueError(f"invalid donor roles in {block}")
    counts = np.bincount(assignment, minlength=len(rows))
    used = np.flatnonzero(counts)
    if not np.array_equal(np.sort(used), np.sort(train)):
      raise ValueError(f"not every eligible donor was actually used in {block}")
    all_used.update(used.tolist())
    block_data[block] = {
        "mean": mean,
        "assignment": assignment,
        "train": train,
        "validation": validation,
        "counts": counts,
    }
    sources.append(path)
  return donors, rows, block_data, donor_scales, sources


def load_basis() -> tuple[np.ndarray, list[Path], dict]:
  basis_full = np.asarray(load_basis_matrix(list(METABOLITES), NPTS), dtype=np.complex128)
  if basis_full.shape != (NPTS, len(METABOLITES)):
    raise ValueError("basis shape changed")
  previous = ROOT / "outputs/analysis/roi_basis_physics_20261016/v2/off_basis_complex.npz"
  if previous.is_file():
    with np.load(previous) as data:
      prior = np.asarray(data["basis"], dtype=np.complex128).T
    np.testing.assert_array_equal(basis_full, prior)
  from mrsnet.basis import Basis
  from mrsnet.cfg import Cfg
  if Cfg.val["path_basis"] is None:
    Cfg.init(str(ROOT / "mrsnet.py"))
  obj = Basis(
      metabolites=list(METABOLITES), source="fid-a-2d", manufacturer="siemens",
      omega=123.23, linewidth=2.0, pulse_sequence="megapress",
      sample_rate=2000.0, samples=4096,
  ).setup(Cfg.val["path_basis"], search_basis=Cfg.val["search_basis"])
  basis_root = Path(obj.path)
  if not basis_root.is_absolute():
    basis_root = ROOT / basis_root
  files = []
  for met in METABOLITES:
    files.append((basis_root / "basis_files" / f"{obj.spectra[met]['edit_off'].id}.mat").resolve())
  metadata = {
      "source": obj.source, "manufacturer": obj.manufacturer, "omega_MHz": obj.omega,
      "linewidth_Hz": obj.linewidth, "pulse_sequence": obj.pulse_sequence,
      "sample_rate_Hz": obj.sample_rate, "native_samples": obj.samples,
      "resampled_points": NPTS, "analysis_band_ppm": [4.5, 1.0],
      "acquisition": "edit_off",
  }
  return basis_full, files, metadata


def source_name(path: str) -> str:
  if "/megapress_csv/" in path:
    return "MEGA-PRESS"
  if "/press_csv/" in path:
    return "PRESS"
  raise ValueError(f"unknown donor source: {path}")


def reconstruct_independent_donors(
    donors: np.ndarray, inventory: list[dict], blocks: dict[str, dict]
) -> tuple[np.ndarray, np.ndarray, list[dict], list[dict]]:
  residuals, donor_only, donor_rows, donor_block_rows = [], [], [], []
  for donor_i, row in enumerate(inventory):
    eligible = [b for b in BLOCKS if blocks[b]["counts"][donor_i] > 0]
    if not eligible:
      continue
    actual = []
    usage = 0
    for block in eligible:
      value = donors[donor_i] - blocks[block]["mean"]
      actual.append(value)
      usage += int(blocks[block]["counts"][donor_i])
      donor_block_rows.append({
          "donor_inventory_index": donor_i,
          "block": block,
          "source": source_name(row["source_path"]),
          "group_candidate": row["named_site_subject_group_candidate"],
          "assignment_count": int(blocks[block]["counts"][donor_i]),
      })
    averaged = np.mean(actual, axis=0)
    residuals.append(averaged[:, NONROI_MASK][0] + 1j * averaged[:, NONROI_MASK][1])
    d = donors[donor_i]
    donor_only.append(d[:, NONROI_MASK][0] + 1j * d[:, NONROI_MASK][1])
    donor_rows.append({
        "donor_inventory_index": donor_i,
        "source": source_name(row["source_path"]),
        "group_candidate": row["named_site_subject_group_candidate"],
        "sample_name": row["sample_name"],
        "source_path": row["source_path"],
        "OFF_file_sha256": row["OFF_file_sha256"],
        "n_actual_blocks": len(eligible),
        "actual_assignment_count_across_blocks": usage,
        "actual_blocks": "+".join(eligible),
    })
  return np.asarray(residuals), np.asarray(donor_only), donor_rows, donor_block_rows


def cluster_bootstrap_ci(values: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
  unique = np.unique(groups)
  by_group = {g: np.flatnonzero(groups == g) for g in unique}
  estimates = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
  for b in range(BOOTSTRAP_REPS):
    sampled = rng.choice(unique, size=len(unique), replace=True)
    index = np.concatenate([by_group[g] for g in sampled])
    estimates[b] = np.median(values[index])
  return tuple(np.quantile(estimates, [0.025, 0.975]).tolist())


def summarise_coefficients(
    donor_rows: list[dict], fits: dict[str, np.ndarray], rng: np.random.Generator,
    component: str, baseline_spacing_ppm: float,
) -> list[dict]:
  sources = np.array([r["source"] for r in donor_rows])
  groups = np.array([r["group_candidate"] for r in donor_rows])
  rows = []
  for source in ("ALL", "MEGA-PRESS", "PRESS"):
    keep = np.ones(len(donor_rows), dtype=bool) if source == "ALL" else sources == source
    for m, met in enumerate(METABOLITES):
      coefficient = fits["coefficient_magnitude"][keep, m]
      relative = 100.0 * fits["coefficient_over_baseline_residual_norm"][keep, m]
      unique = 100.0 * fits["unique_r2"][keep, m]
      lo, hi = cluster_bootstrap_ci(coefficient, groups[keep], rng)
      rows.append({
          "component": component,
          "baseline_spacing_ppm": baseline_spacing_ppm,
          "source": source,
          "metabolite": met,
          "n_donor_spectra": int(keep.sum()),
          "n_group_candidates": int(len(np.unique(groups[keep]))),
          "coefficient_definition": "magnitude; complex Non-ROI basis column has unit L2 norm",
          "coefficient_median": float(np.median(coefficient)),
          "coefficient_q25": float(np.quantile(coefficient, 0.25)),
          "coefficient_q75": float(np.quantile(coefficient, 0.75)),
          "coefficient_median_cluster_bootstrap_ci95_low": lo,
          "coefficient_median_cluster_bootstrap_ci95_high": hi,
          "coefficient_over_baseline_residual_norm_median_pct": float(np.median(relative)),
          "drop_one_unique_partial_r2_median_pct": float(np.median(unique)),
          "drop_one_unique_partial_r2_q75_pct": float(np.quantile(unique, 0.75)),
      })
  return rows


def summarise_energy(
    donor_rows: list[dict], fits: dict[str, np.ndarray], rng: np.random.Generator,
    component: str, baseline_spacing_ppm: float,
) -> list[dict]:
  sources = np.array([r["source"] for r in donor_rows])
  groups = np.array([r["group_candidate"] for r in donor_rows])
  rows = []
  for source in ("ALL", "MEGA-PRESS", "PRESS"):
    keep = np.ones(len(donor_rows), dtype=bool) if source == "ALL" else sources == source
    adjusted = 100.0 * fits["adjusted_r2"][keep]
    raw = 100.0 * fits["raw_r2"][keep]
    lo, hi = cluster_bootstrap_ci(adjusted, groups[keep], rng)
    rows.append({
        "component": component,
        "baseline_spacing_ppm": baseline_spacing_ppm,
        "source": source,
        "n_donor_spectra": int(keep.sum()),
        "n_group_candidates": int(len(np.unique(groups[keep]))),
        "baseline_adjusted_projection_pct_median": float(np.median(adjusted)),
        "baseline_adjusted_projection_pct_q25": float(np.quantile(adjusted, 0.25)),
        "baseline_adjusted_projection_pct_q75": float(np.quantile(adjusted, 0.75)),
        "baseline_adjusted_projection_pct_median_cluster_bootstrap_ci95_low": lo,
        "baseline_adjusted_projection_pct_median_cluster_bootstrap_ci95_high": hi,
        "raw_projection_pct_median": float(np.median(raw)),
        "raw_projection_pct_q25": float(np.quantile(raw, 0.25)),
        "raw_projection_pct_q75": float(np.quantile(raw, 0.75)),
        "basis_aligned_l2_norm_median": float(np.median(fits["basis_aligned_norm"][keep])),
        "unexplained_l2_norm_median": float(np.median(fits["unexplained_norm"][keep])),
    })
  return rows


def add_fit_columns(rows: list[dict], fits: dict[str, np.ndarray]) -> None:
  for i, row in enumerate(rows):
    row["baseline_adjusted_projection_pct"] = float(100.0 * fits["adjusted_r2"][i])
    row["raw_projection_pct"] = float(100.0 * fits["raw_r2"][i])
    row["basis_aligned_l2_norm"] = float(fits["basis_aligned_norm"][i])
    row["unexplained_l2_norm"] = float(fits["unexplained_norm"][i])
    for m, met in enumerate(METABOLITES):
      row[f"{met}_coefficient_real"] = float(fits["coefficients"][i, m].real)
      row[f"{met}_coefficient_imag"] = float(fits["coefficients"][i, m].imag)
      row[f"{met}_coefficient_magnitude"] = float(fits["coefficient_magnitude"][i, m])
      row[f"{met}_unique_partial_r2_pct"] = float(100.0 * fits["unique_r2"][i, m])


def identifiability_rows(models: dict[float, ComplexProjectionModel], basis_full: np.ndarray) -> list[dict]:
  total_energy = np.sum(np.abs(basis_full) ** 2, axis=0)
  nonroi_energy = np.sum(np.abs(basis_full[NONROI_MASK]) ** 2, axis=0)
  rows = []
  for spacing, model in models.items():
    for i, met_i in enumerate(METABOLITES):
      for j, met_j in enumerate(METABOLITES):
        if j <= i:
          continue
        rows.append({
            "baseline_spacing_ppm": spacing,
            "baseline_columns": int(model.nuisance.shape[1]),
            "basis_rank": model.rank,
            "basis_condition_number_after_baseline": model.condition_number,
            "metabolite_1": met_i,
            "metabolite_2": met_j,
            "absolute_complex_correlation_after_baseline": float(model.gram_abs[i, j]),
            "metabolite_1_nonroi_basis_energy_pct": float(100.0 * nonroi_energy[i] / total_energy[i]),
            "metabolite_2_nonroi_basis_energy_pct": float(100.0 * nonroi_energy[j] / total_energy[j]),
        })
  return rows


def stability_rows(
    donor_rows: list[dict], fits_by_spacing: dict[float, dict[str, np.ndarray]]
) -> list[dict]:
  sources = np.array([r["source"] for r in donor_rows])
  default = fits_by_spacing[DEFAULT_SPACING]
  rows = []
  for source in ("ALL", "MEGA-PRESS", "PRESS"):
    keep = np.ones(len(donor_rows), dtype=bool) if source == "ALL" else sources == source
    for spacing, fit in fits_by_spacing.items():
      if spacing == DEFAULT_SPACING:
        continue
      for m, met in enumerate(METABOLITES):
        x = default["coefficient_magnitude"][keep, m]
        y = fit["coefficient_magnitude"][keep, m]
        rho = float(spearmanr(x, y).statistic)
        scale = max(float(np.median(x)), 1e-12)
        rows.append({
            "source": source,
            "metabolite": met,
            "default_baseline_spacing_ppm": DEFAULT_SPACING,
            "comparison_baseline_spacing_ppm": spacing,
            "coefficient_magnitude_spearman_rho": rho,
            "median_absolute_coefficient_change_over_default_median_pct": float(
                100.0 * np.median(np.abs(y - x)) / scale
            ),
            "median_adjusted_projection_change_percentage_points": float(
                100.0 * np.median(fit["adjusted_r2"][keep] - default["adjusted_r2"][keep])
            ),
        })
  return rows


def injection_validation(
    residuals: np.ndarray,
    donor_rows: list[dict],
    models: dict[float, ComplexProjectionModel],
    fits_by_spacing: dict[float, dict[str, np.ndarray]],
) -> list[dict]:
  sources = np.array([r["source"] for r in donor_rows])
  rows = []
  for source in ("MEGA-PRESS", "PRESS"):
    keep = sources == source
    for spacing, model in models.items():
      background = fits_by_spacing[spacing]["coefficients"][keep]
      background_norm = fits_by_spacing[spacing]["baseline_residual_norm"][keep]
      reference = float(np.median(background_norm))
      for m, met in enumerate(METABOLITES):
        for level in (0.25, 0.50, 1.00):
          known = level * reference
          injected = residuals[keep] + known * model.basis[:, m][None, :]
          recovered = model.fit_batch(injected)["coefficients"] - background
          target = np.zeros_like(recovered)
          target[:, m] = known
          primary_error = np.abs(recovered[:, m] - known) / max(known, 1e-30)
          off_target = np.delete(recovered, m, axis=1)
          rows.append({
              "source": source,
              "baseline_spacing_ppm": spacing,
              "metabolite": met,
              "n_donor_backgrounds": int(keep.sum()),
              "known_increment_level_times_source_median_baseline_residual_norm": level,
              "known_increment": known,
              "recovered_increment_real_median": float(np.median(recovered[:, m].real)),
              "recovered_increment_imag_median": float(np.median(recovered[:, m].imag)),
              "absolute_relative_recovery_error_median_pct": float(100.0 * np.median(primary_error)),
              "absolute_relative_recovery_error_max_pct": float(100.0 * np.max(primary_error)),
              "off_target_crosstalk_over_known_max_pct": float(
                  100.0 * np.max(np.abs(off_target)) / max(known, 1e-30)
              ),
          })
  return rows


def shift_nonroi(spectra: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  shifted = np.empty_like(spectra)
  nonroi_full = np.flatnonzero(NONROI_MASK)
  position = {full: j for j, full in enumerate(nonroi_full)}
  for run in NONROI_RUNS:
    local = np.array([position[int(i)] for i in run])
    if len(local) < 4:
      shifted[:, local] = spectra[:, local]
      continue
    low = max(1, len(local) // 10)
    high = max(low + 1, len(local) - low)
    draws = rng.integers(low, high, size=len(spectra))
    for i, shift in enumerate(draws):
      shifted[i, local] = np.roll(spectra[i, local], int(shift))
  return shifted


def negative_controls(
    residuals: np.ndarray,
    donor_only: np.ndarray,
    donor_rows: list[dict],
    model: ComplexProjectionModel,
    observed_residual: dict[str, np.ndarray],
    observed_donor: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> tuple[list[dict], list[dict]]:
  sources = np.array([r["source"] for r in donor_rows])
  null_rows = []
  replicate_summary = []
  for component, spectra, observed in (
      ("actual_residual", residuals, observed_residual),
      ("donor_only", donor_only, observed_donor),
  ):
    medians = {(s, "overall"): [] for s in ("ALL", "MEGA-PRESS", "PRESS")}
    for source in ("ALL", "MEGA-PRESS", "PRESS"):
      for met in METABOLITES:
        medians[(source, met)] = []
    for rep in range(NULL_REPS):
      shifted = shift_nonroi(spectra, rng)
      fit = model.fit_batch(shifted)
      for source in ("ALL", "MEGA-PRESS", "PRESS"):
        keep = np.ones(len(spectra), dtype=bool) if source == "ALL" else sources == source
        medians[(source, "overall")].append(float(100.0 * np.median(fit["adjusted_r2"][keep])))
        for m, met in enumerate(METABOLITES):
          medians[(source, met)].append(float(np.median(fit["coefficient_magnitude"][keep, m])))
    for source in ("ALL", "MEGA-PRESS", "PRESS"):
      keep = np.ones(len(spectra), dtype=bool) if source == "ALL" else sources == source
      observed_overall = float(100.0 * np.median(observed["adjusted_r2"][keep]))
      null = np.array(medians[(source, "overall")])
      null_rows.append({
          "component": component,
          "source": source,
          "metric": "baseline_adjusted_projection_pct_median",
          "observed": observed_overall,
          "shift_null_median": float(np.median(null)),
          "shift_null_q25": float(np.quantile(null, 0.25)),
          "shift_null_q75": float(np.quantile(null, 0.75)),
          "empirical_p_one_sided": float((1 + np.sum(null >= observed_overall)) / (NULL_REPS + 1)),
          "null_replicates": NULL_REPS,
      })
      for m, met in enumerate(METABOLITES):
        obs = float(np.median(observed["coefficient_magnitude"][keep, m]))
        null = np.array(medians[(source, met)])
        null_rows.append({
            "component": component,
            "source": source,
            "metric": f"{met}_coefficient_magnitude_median",
            "observed": obs,
            "shift_null_median": float(np.median(null)),
            "shift_null_q25": float(np.quantile(null, 0.25)),
            "shift_null_q75": float(np.quantile(null, 0.75)),
            "empirical_p_one_sided": float((1 + np.sum(null >= obs)) / (NULL_REPS + 1)),
            "null_replicates": NULL_REPS,
        })
      replicate_summary.extend(
          {"component": component, "source": source, "null_replicate": i + 1,
           "median_baseline_adjusted_projection_pct": value}
          for i, value in enumerate(medians[(source, "overall")])
      )
  return null_rows, replicate_summary


def make_decomposition_figure(
    output: Path,
    residuals: np.ndarray,
    donor_rows: list[dict],
    fit: dict[str, np.ndarray],
) -> list[dict]:
  load_style()
  sources = np.array([r["source"] for r in donor_rows])
  selected = []
  for source in ("MEGA-PRESS", "PRESS"):
    idx = np.flatnonzero(sources == source)
    target = np.median(fit["adjusted_r2"][idx])
    chosen = int(idx[np.argmin(np.abs(fit["adjusted_r2"][idx] - target))])
    selected.append(chosen)
  fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.6), sharex=True)
  titles = ("Actual Non-ROI residual", "Fitted basis-aligned component", "Remaining after basis removal")
  colors = ("#2166AC", "#D6604D")
  for row_i, donor_i in enumerate(selected):
    values = (residuals[donor_i], fit["basis_component"][donor_i], fit["remaining"][donor_i])
    common = max(float(np.max(np.abs(x))) for x in values)
    for col_i, (ax, y, title) in enumerate(zip(axes[row_i], values, titles)):
      full_real = np.full(NPTS, np.nan); full_imag = np.full(NPTS, np.nan)
      full_real[NONROI_MASK] = y.real; full_imag[NONROI_MASK] = y.imag
      ax.plot(PPM, full_real, color=colors[0], label="Real" if row_i == col_i == 0 else None)
      ax.plot(PPM, full_imag, color=colors[1], ls="--", label="Imaginary" if row_i == col_i == 0 else None)
      ax.axhline(0, color="#AAAAAA", lw=0.55)
      ax.set_ylim(-1.05 * common, 1.05 * common)
      ax.set_title(title if row_i == 0 else "")
      ax.margins(x=0)
      if col_i == 0:
        ax.set_ylabel(f"{donor_rows[donor_i]['source']}\nROI-scaled amplitude")
    axes[row_i, 2].text(
        0.98, 0.92, f"aligned {100*fit['adjusted_r2'][donor_i]:.1f}%",
        transform=axes[row_i, 2].transAxes, ha="right", va="top", fontsize=7,
    )
  axes[0, 0].legend(loc="upper left", frameon=False)
  for ax in axes[-1]:
    ax.set_xlim(4.5, 1.0); ax.set_xlabel("Chemical shift (ppm)")
  fig.suptitle("Representative donor residuals retain basis-aligned and non-basis structure", x=0.07, ha="left")
  fig.subplots_adjust(left=0.13, right=0.985, bottom=0.11, top=0.89, wspace=0.24, hspace=0.18)
  for suffix in ("png", "pdf"):
    fig.savefig(output / f"paste_nonroi_decomposition.{suffix}", dpi=300)
  plt.close(fig)
  return [{"source": donor_rows[i]["source"], "donor_inventory_index": i,
           "selection_rule": "closest donor to source-specific median adjusted projection",
           "adjusted_projection_pct": float(100 * fit["adjusted_r2"][i])} for i in selected]


def make_validation_figure(
    output: Path, injection: list[dict], null_replicates: list[dict], energy_rows: list[dict]
) -> None:
  load_style()
  fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9))
  default = [r for r in injection if r["baseline_spacing_ppm"] == DEFAULT_SPACING]
  source_style = {"MEGA-PRESS": ("o", -0.10, "#0072B2"), "PRESS": ("^", 0.10, "#D55E00")}
  for source, (marker, offset, color) in source_style.items():
    rows = [r for r in default if r["source"] == source]
    x = [METABOLITES.index(r["metabolite"]) + offset
         + 0.04 * (float(r["known_increment_level_times_source_median_baseline_residual_norm"]) - 0.5)
         for r in rows]
    ratio = [float(r["recovered_increment_real_median"]) / float(r["known_increment"])
             for r in rows]
    axes[0].scatter(x, ratio, s=18, color=color, marker=marker, label=source, alpha=0.75)
  axes[0].axhline(1.0, color="#333333", lw=0.8, ls="--")
  axes[0].set_xticks(range(len(METABOLITES)), METABOLITES)
  axes[0].set_ylim(0.995, 1.005)
  axes[0].set_xlabel("Injected metabolite basis")
  axes[0].set_ylabel("Recovered / known increment")
  axes[0].set_title("Known basis increments are recovered")
  axes[0].legend(ncol=2, loc="upper left")
  obs = {(r["component"], r["source"]): r["baseline_adjusted_projection_pct_median"]
         for r in energy_rows if r["source"] != "ALL"
         and float(r["baseline_spacing_ppm"]) == DEFAULT_SPACING}
  positions = {("actual_residual", "MEGA-PRESS"): 0, ("actual_residual", "PRESS"): 1,
               ("donor_only", "MEGA-PRESS"): 3, ("donor_only", "PRESS"): 4}
  for key, pos in positions.items():
    vals = [r["median_baseline_adjusted_projection_pct"] for r in null_replicates
            if (r["component"], r["source"]) == key]
    axes[1].scatter(np.full(len(vals), pos) + np.linspace(-0.08, 0.08, len(vals)), vals,
                    s=8, color="#999999", alpha=0.7)
    axes[1].plot([pos - 0.18, pos + 0.18], [obs[key], obs[key]], color="#0072B2", lw=2)
  axes[1].set_xticks([0, 1, 3, 4], ["MP\nresidual", "PRESS\nresidual", "MP\ndonor", "PRESS\ndonor"])
  axes[1].set_ylabel("Median basis-aligned projection (%)")
  axes[1].set_title("Observed alignment versus shifted controls")
  axes[1].plot([], [], color="#0072B2", lw=2, label="Observed")
  axes[1].scatter([], [], color="#999999", s=8, label="Shift control")
  axes[1].legend(loc="upper right")
  fig.subplots_adjust(left=0.10, right=0.985, bottom=0.20, top=0.86, wspace=0.34)
  for suffix in ("png", "pdf"):
    fig.savefig(output / f"paste_nonroi_validation.{suffix}", dpi=300)
  plt.close(fig)


def build_summary(
    energy: list[dict], coefficients: list[dict], identifiability: list[dict],
    stability: list[dict], injection: list[dict], negative: list[dict],
    donors: list[dict], selected: list[dict], output: Path,
) -> None:
  def energy_row(component: str, source: str) -> dict:
    return next(r for r in energy if r["component"] == component and r["source"] == source
                and float(r["baseline_spacing_ppm"]) == DEFAULT_SPACING)
  actual_all = energy_row("actual_residual", "ALL")
  donor_all = energy_row("donor_only", "ALL")
  max_corr = max(r["absolute_complex_correlation_after_baseline"] for r in identifiability
                 if r["baseline_spacing_ppm"] == DEFAULT_SPACING)
  cond = next(r["basis_condition_number_after_baseline"] for r in identifiability
              if r["baseline_spacing_ppm"] == DEFAULT_SPACING)
  max_inj = max(r["absolute_relative_recovery_error_max_pct"] for r in injection)
  max_cross = max(r["off_target_crosstalk_over_known_max_pct"] for r in injection)
  actual_null = next(r for r in negative if r["component"] == "actual_residual"
                     and r["source"] == "ALL" and r["metric"].startswith("baseline_adjusted"))
  donor_null = next(r for r in negative if r["component"] == "donor_only"
                    and r["source"] == "ALL" and r["metric"].startswith("baseline_adjusted"))
  unstable = []
  for met in METABOLITES:
    rows = [r for r in stability if r["source"] == "ALL" and r["metabolite"] == met]
    if (min(r["coefficient_magnitude_spearman_rho"] for r in rows) < 0.8
            or max(r["median_absolute_coefficient_change_over_default_median_pct"] for r in rows) > 25.0):
      unstable.append(met)
  coeff_all = [r for r in coefficients if r["source"] == "ALL"
               and r["component"] == "actual_residual"
               and float(r["baseline_spacing_ppm"]) == DEFAULT_SPACING]
  baseline_sensitivity = [r["baseline_adjusted_projection_pct_median"] for r in energy
                          if r["component"] == "actual_residual" and r["source"] == "ALL"]
  group_count = len({r["group_candidate"] for r in donors})
  lines = [
      "# Empirical Paste Non-ROI basis-alignment analysis",
      "",
      "## Production reconstruction",
      "",
      "The frozen pool contains 636 OFF donor spectra, but five were never assigned in any "
      "of the three main blocks. The actual-residual analysis therefore uses the 631 donors "
      "that entered Paste (417 MEGA-PRESS and 214 PRESS), "
      "the production 2048-point 4.5–1.0 ppm axis, the fixed three-ROI mask, each block's "
      "TRAIN-only noisy-SIM mean, and the adopted single donor scale: maximum complex OFF "
      "magnitude inside the protected ROI. For a donor used in a block, the analysed quantity "
      "is exactly the Non-ROI part of `donor_scaled - mean_SIM_block`. The separate ROI term "
      "`0.5 × HP33(donor_scaled)` is excluded.",
      "",
      "Each source spectrum is counted once in headline statistics after averaging its actual "
      "residual across the blocks in which it was eligible. The 30,000 training-row assignments "
      f"are retained only as usage metadata. Confidence intervals resample {group_count} filename-derived "
      "group candidates; these groups are not certified person/session identities.",
      "",
      "## Main estimates",
      "",
      "| Quantity | All donors | MEGA-PRESS | PRESS |",
      "|---|---:|---:|---:|",
  ]
  for component, label in (("actual_residual", "Actual Paste residual"),
                           ("donor_only", "Donor-only spectrum"),
                           ("subtracted_sim_mean", "Subtracted SIM mean")):
    values = [energy_row(component, s) for s in ("ALL", "MEGA-PRESS", "PRESS")]
    lines.append("| " + label + " baseline-adjusted projection | " + " | ".join(
        f"{r['baseline_adjusted_projection_pct_median']:.3f}% "
        f"[{r['baseline_adjusted_projection_pct_q25']:.3f}, {r['baseline_adjusted_projection_pct_q75']:.3f}]"
        for r in values) + " |")
  lines.extend(["", "Per-metabolite coefficients use unit-L2 complex Non-ROI basis columns. "
                "They are basis-alignment amplitudes in donor-ROI-scaled spectrum units, not mM.", "",
                "| Metabolite | Median coefficient | IQR | Cluster-bootstrap 95% CI for median | "
                "Median unique partial R² |", "|---|---:|---:|---:|---:|"])
  for r in coeff_all:
    lines.append(f"| {r['metabolite']} | {r['coefficient_median']:.5g} | "
                 f"{r['coefficient_q25']:.5g}–{r['coefficient_q75']:.5g} | "
                 f"{r['coefficient_median_cluster_bootstrap_ci95_low']:.5g}–"
                 f"{r['coefficient_median_cluster_bootstrap_ci95_high']:.5g} | "
                 f"{r['drop_one_unique_partial_r2_median_pct']:.4f}% |")
  lines.extend([
      "", "## Validation and limits", "",
      f"Exact known-basis increments were recovered on the real donor backgrounds with maximum "
      f"relative coefficient error {max_inj:.3g}% and maximum off-target cross-talk {max_cross:.3g}%. "
      "This confirms the numerical estimator and its linear increment scale; it does not establish "
      "that an unlabelled donor coefficient is biological metabolite concentration.", "",
      f"For the actual residual, the observed all-donor median adjusted projection was "
      f"{actual_all['baseline_adjusted_projection_pct_median']:.3f}%, versus "
      f"{actual_null['shift_null_median']:.3f}% after within-segment circular shifts "
      f"(one-sided empirical p={actual_null['empirical_p_one_sided']:.4f}). For donor-only spectra, "
      f"the corresponding values were {donor_all['baseline_adjusted_projection_pct_median']:.3f}% "
      f"and {donor_null['shift_null_median']:.3f}% (p={donor_null['empirical_p_one_sided']:.4f}).", "",
      f"Across the three prespecified baseline spacings, the all-donor actual-residual median "
      f"projection ranges from {min(baseline_sensitivity):.3f}% to {max(baseline_sensitivity):.3f}%. "
      "This range is part of the estimate; the default value alone is not baseline-invariant.", "",
      f"After baseline residualisation the five-column basis condition number is {cond:.2f}; the "
      f"largest absolute pairwise complex correlation is {max_corr:.3f}. "
      + ("Baseline-setting rank stability is weak for " + ", ".join(unstable) + ". " if unstable else
         "All coefficient-magnitude rankings retain Spearman rho ≥0.8 across the tested baseline settings. ")
      + "The identifiability table and drop-one fractions should govern metabolite-specific interpretation.", "",
      "The residual equals a measured donor spectrum minus a simulated-population mean. Therefore "
      "alignment in the residual is not evidence that the same amount originates in the donor. The "
      "donor-only decomposition is reported to expose this distinction. PRESS rows are retained and "
      "reported separately, but the fitting basis is MEGA-PRESS OFF; PRESS coefficients are geometric "
      "alignment diagnostics, not equivalent PRESS concentration responses.", "",
      "Smooth baselines are piecewise cosine subspaces over the four disconnected Non-ROI segments. "
      "The default minimum half-wave spacing is 0.30 ppm; 0.20 and 0.45 ppm settings form the stability "
      "check. Overall percentages are orthogonal partial-R² projections in [0,100]. Individual "
      "component energies are not summed because correlated complex basis components can cancel.", "",
      "No ON/DIFF data, 144-acquisition benchmark, GAN/Flow/CAEQ training, ROI search, Paste removal, "
      "downstream experiment, or manuscript edit was performed.", "",
      "## Representative rows", "",
  ])
  for row in selected:
    lines.append(f"- {row['source']} donor {row['donor_inventory_index']}: "
                 f"{row['adjusted_projection_pct']:.3f}% adjusted projection; "
                 f"selected as the closest donor to its source-specific median.")
  (output / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  args = parser.parse_args()
  output = args.output if args.output.is_absolute() else ROOT / args.output
  if output.exists():
    raise FileExistsError(f"choose a new output directory: {output}")
  if not Path("/media/jiayuxu/data").is_mount():
    raise RuntimeError("artifact disk is not mounted")
  output.mkdir(parents=True)

  rng = np.random.default_rng(RNG_SEED)
  donors, inventory, blocks, donor_scales, source_files = load_inputs()
  residuals, donor_only, donor_rows, donor_block_rows = reconstruct_independent_donors(
      donors, inventory, blocks
  )
  basis_full, basis_files, basis_metadata = load_basis()
  basis_nonroi = basis_full[NONROI_MASK]
  models = {spacing: ComplexProjectionModel(basis_nonroi, spacing) for spacing in BASELINE_SPACINGS}
  fits_by_spacing = {spacing: model.fit_batch(residuals) for spacing, model in models.items()}
  donor_fits_by_spacing = {spacing: model.fit_batch(donor_only) for spacing, model in models.items()}
  sim_mean = donor_only - residuals
  mean_fits_by_spacing = {spacing: model.fit_batch(sim_mean) for spacing, model in models.items()}
  default_fit = fits_by_spacing[DEFAULT_SPACING]
  default_donor_fit = donor_fits_by_spacing[DEFAULT_SPACING]
  default_mean_fit = mean_fits_by_spacing[DEFAULT_SPACING]
  add_fit_columns(donor_rows, default_fit)

  # Actual donor-block fits are retained for audit; headline rows stay donor-independent.
  block_spectra = []
  for row in donor_block_rows:
    i = int(row["donor_inventory_index"])
    block = row["block"]
    value = donors[i] - blocks[block]["mean"]
    block_spectra.append(value[0, NONROI_MASK] + 1j * value[1, NONROI_MASK])
  block_fit = models[DEFAULT_SPACING].fit_batch(np.asarray(block_spectra))
  add_fit_columns(donor_block_rows, block_fit)

  coefficient_rows = []
  for spacing in BASELINE_SPACINGS:
    coefficient_rows += summarise_coefficients(
        donor_rows, fits_by_spacing[spacing], rng, "actual_residual", spacing)
    coefficient_rows += summarise_coefficients(
        donor_rows, donor_fits_by_spacing[spacing], rng, "donor_only", spacing)
    coefficient_rows += summarise_coefficients(
        donor_rows, mean_fits_by_spacing[spacing], rng, "subtracted_sim_mean", spacing)
  energy_rows = []
  for spacing in BASELINE_SPACINGS:
    energy_rows += summarise_energy(
        donor_rows, fits_by_spacing[spacing], rng, "actual_residual", spacing)
    energy_rows += summarise_energy(
        donor_rows, donor_fits_by_spacing[spacing], rng, "donor_only", spacing)
    energy_rows += summarise_energy(
        donor_rows, mean_fits_by_spacing[spacing], rng, "subtracted_sim_mean", spacing)
  identifiability = identifiability_rows(models, basis_full)
  stability = stability_rows(donor_rows, fits_by_spacing)
  injection = injection_validation(residuals, donor_rows, models, fits_by_spacing)
  negative, null_replicates = negative_controls(
      residuals, donor_only, donor_rows, models[DEFAULT_SPACING],
      default_fit, default_donor_fit, rng,
  )

  write_csv(output / "metabolite_coefficient_summary.csv", coefficient_rows)
  write_csv(output / "basis_aligned_energy_summary.csv", energy_rows)
  write_csv(output / "per_donor_estimates.csv", donor_rows)
  write_csv(output / "per_donor_block_estimates.csv", donor_block_rows)
  write_csv(output / "basis_identifiability.csv", identifiability)
  write_csv(output / "baseline_stability.csv", stability)
  write_csv(output / "known_injection_validation.csv", injection)
  write_csv(output / "shift_negative_controls.csv", negative)
  write_csv(output / "shift_negative_control_replicates.csv", null_replicates)
  selected = make_decomposition_figure(output, residuals, donor_rows, default_fit)
  make_validation_figure(output, injection, null_replicates, energy_rows)

  np.savez_compressed(
      output / "analysis_arrays.npz",
      ppm=PPM,
      roi_mask=ROI_MASK,
      basis_full=basis_full,
      basis_nonroi_unit=models[DEFAULT_SPACING].basis,
      actual_residuals=residuals,
      donor_only=donor_only,
      subtracted_sim_mean=sim_mean,
      actual_basis_component=default_fit["basis_component"],
      actual_remaining=default_fit["remaining"],
      actual_coefficients=default_fit["coefficients"],
  )
  build_summary(energy_rows, coefficient_rows, identifiability, stability, injection,
                negative, donor_rows, selected, output)

  source_files.extend(basis_files)
  source_files.extend([ROOT / "models/cyclegan/matched_inputs.py",
                       ROOT / "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
                       ROOT / "mrsnet/generative_data.py", ROOT / "realism/lcm_probe.py"])
  source_hashes = {str(path.resolve()): sha256(path) for path in source_files}
  output_files = [p for p in output.iterdir() if p.is_file()]
  receipt = {
      "status": "PASS",
      "scope": "actual matched Empirical Paste OFF Non-ROI residual; no downstream model",
      "production_formula": "(1-P) * (scaled_donor_OFF - block_TRAIN_mean_noisy_SIM_OFF)",
      "excluded_roi_texture": "P * 0.5 * HP33(scaled_donor_OFF)",
      "donor_preprocessing": {
          "frozen_pool_files": 636,
          "actual_used_files": len(donor_rows),
          "actual_used_MEGA-PRESS": sum(r["source"] == "MEGA-PRESS" for r in donor_rows),
          "actual_used_PRESS": sum(r["source"] == "PRESS" for r in donor_rows),
          "never_assigned_inventory_indices": sorted(set(range(636)) -
              {int(r["donor_inventory_index"]) for r in donor_rows}),
          "complex_channels": ["real", "imaginary"], "points": NPTS,
          "ppm_band": [4.5, 1.0], "water_suppression": False,
          "scale": "one scalar = maximum complex OFF magnitude inside protected ROI",
          "scale_range": [float(donor_scales.min()), float(donor_scales.max())],
      },
      "statistical_unit": {
          "headline": "one row per unique donor spectrum after averaging its actual eligible blocks",
          "donor_spectra": len(donor_rows), "group_candidates": len({r['group_candidate'] for r in donor_rows}),
          "cluster_bootstrap_reps": BOOTSTRAP_REPS,
          "group_limit": "filename-derived candidate; not certified person/session identity",
          "training_assignment_rows_not_independent": int(sum(r['actual_assignment_count_across_blocks'] for r in donor_rows)),
      },
      "fit": {
          "basis": basis_metadata, "coefficient": "complex; unit-L2 Non-ROI basis columns",
          "baseline": "piecewise cosine nuisance over four Non-ROI segments",
          "baseline_spacings_ppm": list(BASELINE_SPACINGS),
          "default_spacing_ppm": DEFAULT_SPACING,
          "overall_energy_metric": "orthogonal partial R2: 100*(SSE_baseline-SSE_joint)/SSE_baseline",
          "overall_energy_range_pct": [0, 100],
          "individual_metric": "drop-one unique partial R2; component energy sums are not used",
      },
      "validation": {
          "known_injection": "exact FID-A basis increments on each real donor residual background",
          "negative_control": f"{NULL_REPS} within-segment circular-shift replicates",
          "baseline_stability": list(BASELINE_SPACINGS),
      },
      "limits": [
          "basis alignment does not establish donor metabolite concentration",
          "residual includes donor minus simulated mean",
          "coefficients are not mM",
          "PRESS is fitted with a MEGA-PRESS basis and is interpreted only geometrically",
          "filename groups are not certified biological subjects or sessions",
      ],
      "neural_training_performed": False,
      "benchmark_144_read": False,
      "manuscript_modified": False,
      "source_sha256": source_hashes,
      "output_sha256": {p.name: sha256(p) for p in output_files},
      "rng_seed": RNG_SEED,
  }
  (output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
  shutil.copy2(Path(__file__), output / Path(__file__).name)
  # Refresh hashes after adding receipt and script snapshot; receipt itself is excluded to avoid recursion.
  receipt["output_sha256"] = {p.name: sha256(p) for p in output.iterdir()
                              if p.is_file() and p.name != "receipt.json"}
  (output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
  print(json.dumps({
      "status": receipt["status"],
      "output": str(output),
      "actual_all_adjusted_projection_pct": next(r["baseline_adjusted_projection_pct_median"]
          for r in energy_rows if r["component"] == "actual_residual" and r["source"] == "ALL"
          and float(r["baseline_spacing_ppm"]) == DEFAULT_SPACING),
      "donor_only_all_adjusted_projection_pct": next(r["baseline_adjusted_projection_pct_median"]
          for r in energy_rows if r["component"] == "donor_only" and r["source"] == "ALL"
          and float(r["baseline_spacing_ppm"]) == DEFAULT_SPACING),
      "condition_number": models[DEFAULT_SPACING].condition_number,
  }, indent=2))


if __name__ == "__main__":
  main()
