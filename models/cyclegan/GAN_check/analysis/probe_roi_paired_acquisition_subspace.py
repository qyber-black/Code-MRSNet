#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Training-only feasibility probe for a paired ROI acquisition subspace.

This is deliberately not another residual-generator training run.  It asks a
smaller question: after explicitly protecting concentration-linked and
Cr/NAA-linewidth directions, is the remaining paired ON/OFF ROI discrepancy a
cross-split-stable, low-rank acquisition component?

The probe uses only the seed-143 BigGABA MEGA-PRESS training pool and fresh SIM
identities.  It never loads the official held-out BigGABA split, phantom data,
MRSNet, or downstream metrics.  A rank-fixed affine covariance transport is
fit in one real-training half and evaluated against the other half, then the
halves are swapped.  The same candidate is audited by the frozen structured
component quantifier and Cr/NAA FWHM measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "realism"))

from mrsnet.generative_data import build_biggaba  # noqa: E402
from models.cyclegan.GAN_check.analysis.probe_roi_physics_peak_delta import (  # noqa: E402
    MMD_SCALES,
    SIM_DIR,
    fwhm_gate,
    load_truth,
    roi_taper_mask,
)
from models.cyclegan.GAN_check.analysis.probe_roi_quantifier_surrogate import (  # noqa: E402
    COMPONENT_SCALES,
    METABOLITES,
    agreement_summary,
    build_structured_quantifier,
)
from models.cyclegan.peakshape_source_io import load_peakshape_source, sha256  # noqa: E402
from realism.lcm_probe import load_basis_matrix  # noqa: E402
from realism.two_sample_panel import (  # noqa: E402
    frechet_pca,
    mmd2_multiscale,
    reference_bandwidths,
    roi_mask,
    spread_ratio,
)


DEFAULT_SOURCE = "outputs/roi_design/peakshape_sim_a1_seed3101.joblib"
DEFAULT_BIGGABA_ROOT = str(Path(__file__).resolve().parents[4] / "data/data-biggaba/processed_big_gaba")
DEFAULT_DONOR_PARAMS = "outputs/roi_design/donor_params_shift_train_seed143.npz"
DEFAULT_OUTPUT = "outputs/roi_design/roi_paired_acquisition_subspace_seed20261002.json"
ANCHOR_CHART_EPS = 1e-6


def paired_train_split(
    edit_on: np.ndarray,
    edit_off: np.ndarray,
    *,
    seed: int,
    heldout_fraction: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
  """Reproduce the seed split while keeping ON/OFF rows paired.

  Duplicate identity is defined by the OFF row, matching the existing
  CycleGAN BigGABA split.  The held-out indices are discarded and never
  returned to the caller.
  """

  if edit_on.shape != edit_off.shape:
    raise ValueError(f"paired BigGABA shape mismatch: {edit_on.shape} vs {edit_off.shape}")
  seen: set[str] = set()
  keep: list[int] = []
  for idx, row in enumerate(np.ascontiguousarray(edit_off, dtype=np.float32)):
    key = hashlib.sha1(row.tobytes()).hexdigest()
    if key not in seen:
      seen.add(key)
      keep.append(idx)
  unique_on = edit_on[keep]
  unique_off = edit_off[keep]
  heldout_n = max(
      1,
      min(int(round(len(keep) * heldout_fraction)), len(keep) - 1),
  )
  order = np.random.default_rng(seed).permutation(len(keep))
  train_indices = order[heldout_n:]
  return (
      unique_on[train_indices],
      unique_off[train_indices],
      {
          "raw_pairs": int(len(edit_off)),
          "unique_pairs_by_off": int(len(keep)),
          "discarded_heldout_pairs": int(heldout_n),
          "training_pairs": int(len(train_indices)),
          "split_seed": int(seed),
          "heldout_fraction": float(heldout_fraction),
      },
  )


def jointly_normalise(edit_on: np.ndarray, edit_off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Use the MRSNet convention: one max-|OFF| denominator per pair."""

  off_magnitude = np.sqrt(np.square(edit_off, dtype=np.float64).sum(axis=1))
  denominator = off_magnitude.max(axis=1)
  if np.any(~np.isfinite(denominator)) or np.any(denominator <= 0):
    raise ValueError("invalid paired BigGABA OFF normalisation denominator")
  denominator = denominator[:, None, None]
  return (
      (edit_on / denominator).astype(np.float32),
      (edit_off / denominator).astype(np.float32),
  )


def normalisation_attribution_arms(
    source_on: np.ndarray,
    source_off: np.ndarray,
    raw_on: np.ndarray,
    raw_off: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
  """Decompose shared OFF normalisation and build its tangent-space candidate.

  For raw candidate ``x + delta`` and denominator ``s=max|OFF|``:

    N(x + delta) - x = delta / s + x * (1 / s - 1).

  The first two attribution arms isolate these exact terms.  The tangent arm
  removes the first-order radial change at the source OFF maximum before the
  exact shared normalisation is applied.
  """

  delta_on = np.asarray(raw_on - source_on, dtype=np.float64)
  delta_off = np.asarray(raw_off - source_off, dtype=np.float64)
  raw_magnitude = np.sqrt(np.square(raw_off, dtype=np.float64).sum(axis=1))
  denominator = raw_magnitude.max(axis=1)[:, None, None]

  scaled_roi_on = source_on + delta_on / denominator
  scaled_roi_off = source_off + delta_off / denominator
  scale_only_on = source_on / denominator
  scale_only_off = source_off / denominator
  full_on = raw_on / denominator
  full_off = raw_off / denominator

  source_complex = source_off[:, 0].astype(np.float64) + 1j * source_off[:, 1].astype(np.float64)
  delta_complex = delta_off[:, 0] + 1j * delta_off[:, 1]
  max_indices = np.argmax(np.abs(source_complex), axis=1)
  rows = np.arange(len(source_off))
  peak = source_complex[rows, max_indices]
  peak_delta = delta_complex[rows, max_indices]
  radial = np.real(np.conj(peak) * peak_delta) / (np.square(np.abs(peak)) + 1e-12)
  tangent_on = source_on.astype(np.float64) + delta_on - radial[:, None, None] * source_on
  tangent_off = source_off.astype(np.float64) + delta_off - radial[:, None, None] * source_off
  tangent_on, tangent_off = jointly_normalise(tangent_on, tangent_off)

  return {
      "raw_corrected": (
          np.asarray(raw_on, dtype=np.float32),
          np.asarray(raw_off, dtype=np.float32),
      ),
      "scaled_roi_only": (
          np.asarray(scaled_roi_on, dtype=np.float32),
          np.asarray(scaled_roi_off, dtype=np.float32),
      ),
      "scale_only": (
          np.asarray(scale_only_on, dtype=np.float32),
          np.asarray(scale_only_off, dtype=np.float32),
      ),
      "full_normalized": (
          np.asarray(full_on, dtype=np.float32),
          np.asarray(full_off, dtype=np.float32),
      ),
      "normalization_tangent": (tangent_on, tangent_off),
  }


def projective_anchor_retraction(
    source_off: np.ndarray,
    raw_on: np.ndarray,
    raw_off: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
  """Project candidate OFF onto the unit complex L-infinity ball.

  This constructs directly in max-normalised coordinates: the correction is
  not followed by a global rescaling. Every OFF coordinate whose complex
  magnitude exceeds one is radially retracted to the unit circle. This is the
  closed-form coordinate projection for ``max |OFF| <= 1``; at least one
  active coordinate is kept on the boundary so ``max |OFF| == 1``.
  """

  source_complex = source_off[:, 0].astype(np.float64) + 1j * source_off[:, 1].astype(np.float64)
  candidate_complex = raw_off[:, 0].astype(np.float64) + 1j * raw_off[:, 1].astype(np.float64)
  source_anchor_indices = np.argmax(np.abs(source_complex), axis=1)
  anchor_indices = np.argmax(np.abs(candidate_complex), axis=1)
  rows = np.arange(len(source_off))
  raw_candidate_magnitude = np.abs(candidate_complex)
  clipped = raw_candidate_magnitude > 1.0
  candidate_complex[clipped] /= raw_candidate_magnitude[clipped]
  anchor = candidate_complex[rows, anchor_indices]
  candidate_complex[rows, anchor_indices] = anchor / (np.abs(anchor) + 1e-12)
  candidate_off = np.stack(
      [candidate_complex.real, candidate_complex.imag], axis=1
  ).astype(np.float32)
  maxima = np.max(np.abs(candidate_complex), axis=1)
  winning_indices = np.argmax(np.abs(candidate_complex), axis=1)
  diagnostics = {
      "source_anchor_matches_candidate_anchor_fraction": float(
          np.mean(source_anchor_indices == anchor_indices)
      ),
      "candidate_anchor_remains_global_max_fraction": float(
          np.mean(winning_indices == anchor_indices)
      ),
      "mean_clipped_bins_per_sample": float(np.mean(clipped.sum(axis=1))),
      "max_clipped_bins_per_sample": int(np.max(clipped.sum(axis=1))),
      "fraction_samples_with_clipping": float(np.mean(clipped.any(axis=1))),
      "max_abs_from_one": float(np.max(np.abs(maxima - 1.0))),
      "fraction_above_one_plus_2e_5": float(np.mean(maxima > 1.0 + 2e-5)),
  }
  return np.asarray(raw_on, dtype=np.float32), candidate_off, diagnostics


def paired_roi_features(
    edit_on: np.ndarray,
    edit_off: np.ndarray,
    keep: np.ndarray,
    taper: np.ndarray,
) -> np.ndarray:
  """Concatenate shared-complex and edit-specific-complex ROI features."""

  shared = 0.5 * (edit_on + edit_off)
  difference = edit_on - edit_off
  weight = taper[keep][None, None, :]
  values = np.concatenate(
      [shared[:, :, keep] * weight, difference[:, :, keep] * weight],
      axis=1,
  )
  return np.ascontiguousarray(values.reshape(len(values), -1), dtype=np.float64)


def anchor_chart_features(
    edit_on: np.ndarray,
    edit_off: np.ndarray,
    keep: np.ndarray,
    taper: np.ndarray,
    anchor_indices: np.ndarray | None = None,
    phase_aware: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
  """Represent paired magnitudes in a max-normalised anchor chart.

  The OFF anchor is removed from the continuous coordinates because its
  magnitude is fixed at one.  Every other OFF magnitude uses a logit chart
  on the open unit interval.  ON uses log magnitude because it is not
  individually bounded by the shared OFF denominator.  Complex phase is
  deliberately preserved by the inverse map in this first chart probe.
  """

  on_complex = edit_on[:, 0].astype(np.float64) + 1j * edit_on[:, 1].astype(np.float64)
  off_complex = edit_off[:, 0].astype(np.float64) + 1j * edit_off[:, 1].astype(np.float64)
  on_magnitude = np.abs(on_complex)
  off_magnitude = np.abs(off_complex)
  if anchor_indices is None:
    anchor_indices = np.argmax(off_magnitude, axis=1)
  anchor_indices = np.asarray(anchor_indices, dtype=np.int64)
  if anchor_indices.shape != (len(edit_off),):
    raise ValueError("anchor_indices must have one entry per spectrum")

  clipped_off = np.clip(off_magnitude, ANCHOR_CHART_EPS, 1.0 - ANCHOR_CHART_EPS)
  off_coordinate = np.log(clipped_off) - np.log1p(-clipped_off)
  off_coordinate[np.arange(len(edit_off)), anchor_indices] = 0.0
  on_coordinate = np.log(on_magnitude + ANCHOR_CHART_EPS)
  weight = taper[keep][None, :]
  channels = [off_coordinate[:, keep] * weight, on_coordinate[:, keep] * weight]
  if phase_aware:
    channels.extend(
        [
            off_complex.real[:, keep] * weight,
            off_complex.imag[:, keep] * weight,
            on_complex.real[:, keep] * weight,
            on_complex.imag[:, keep] * weight,
        ]
    )
  values = np.stack(channels, axis=1)
  return (
      np.ascontiguousarray(values.reshape(len(values), -1), dtype=np.float64),
      anchor_indices,
  )


def scatter_anchor_chart_delta(
    source_on: np.ndarray,
    source_off: np.ndarray,
    delta_features: np.ndarray,
    keep: np.ndarray,
    taper: np.ndarray,
    anchor_indices: np.ndarray,
    phase_aware: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
  """Invert a radial chart update without renormalisation or peak clipping."""

  n_roi = int(keep.sum())
  n_channels = 6 if phase_aware else 2
  delta = np.asarray(delta_features, dtype=np.float64).reshape(
      len(source_off), n_channels, n_roi
  )
  source_on_complex = source_on[:, 0].astype(np.float64) + 1j * source_on[:, 1].astype(np.float64)
  source_off_complex = source_off[:, 0].astype(np.float64) + 1j * source_off[:, 1].astype(np.float64)
  source_on_magnitude = np.abs(source_on_complex)
  source_off_magnitude = np.abs(source_off_complex)
  checked_anchors = np.asarray(anchor_indices, dtype=np.int64)
  source_on_phase = np.angle(source_on_complex)
  source_off_phase = np.angle(source_off_complex)
  candidate_on_phase = np.array(source_on_phase, copy=True)
  candidate_off_phase = np.array(source_off_phase, copy=True)
  if phase_aware:
    weight = taper[keep][None, :]
    candidate_off_chord = (
        source_off_complex[:, keep] * weight
        + delta[:, 2]
        + 1j * delta[:, 3]
    )
    candidate_on_chord = (
        source_on_complex[:, keep] * weight
        + delta[:, 4]
        + 1j * delta[:, 5]
    )
    active = weight > 0
    valid_off = active & (np.abs(candidate_off_chord) > 1e-12)
    valid_on = active & (np.abs(candidate_on_chord) > 1e-12)
    candidate_off_phase[:, keep] = np.where(
        valid_off,
        np.angle(candidate_off_chord),
        source_off_phase[:, keep],
    )
    candidate_on_phase[:, keep] = np.where(
        valid_on,
        np.angle(candidate_on_chord),
        source_on_phase[:, keep],
    )

  candidate_on_magnitude = np.array(source_on_magnitude, copy=True)
  candidate_off_magnitude = np.array(source_off_magnitude, copy=True)
  candidate_on_magnitude[:, keep] = source_on_magnitude[:, keep] * np.exp(delta[:, 1])
  bounded_source_off = np.clip(source_off_magnitude[:, keep], 0.0, 1.0)
  candidate_off_magnitude[:, keep] = expit(
      logit(bounded_source_off) + delta[:, 0]
  )
  rows = np.arange(len(source_off))
  candidate_off_magnitude[rows, checked_anchors] = 1.0

  if phase_aware:
    candidate_on_complex = candidate_on_magnitude * np.exp(1j * candidate_on_phase)
    candidate_off_complex = candidate_off_magnitude * np.exp(1j * candidate_off_phase)
  else:
    on_unit = source_on_complex / (source_on_magnitude + 1e-12)
    off_unit = source_off_complex / (source_off_magnitude + 1e-12)
    candidate_on_complex = candidate_on_magnitude * on_unit
    candidate_off_complex = candidate_off_magnitude * off_unit
  candidate_on = np.stack(
      [candidate_on_complex.real, candidate_on_complex.imag], axis=1
  ).astype(np.float32)
  candidate_off = np.stack(
      [candidate_off_complex.real, candidate_off_complex.imag], axis=1
  ).astype(np.float32)
  maxima = candidate_off_magnitude.max(axis=1)
  diagnostics = {
      "max_abs_from_one": float(np.max(np.abs(maxima - 1.0))),
      "fraction_above_one_plus_2e_5": float(np.mean(maxima > 1.0 + 2e-5)),
      "source_anchor_remains_global_max_fraction": float(
          np.mean(np.argmax(candidate_off_magnitude, axis=1) == checked_anchors)
      ),
      "mean_nonanchor_bins_above_0p99999_per_sample": float(
          np.mean(
              np.sum(candidate_off_magnitude > 0.99999, axis=1) - 1
          )
      ),
      "magnitude_weighted_off_phase_change_rad": float(
          np.sum(
              source_off_magnitude
              * np.abs(np.angle(np.exp(1j * (candidate_off_phase - source_off_phase))))
          )
          / (np.sum(source_off_magnitude) + 1e-12)
      ),
      "magnitude_weighted_on_phase_change_rad": float(
          np.sum(
              source_on_magnitude
              * np.abs(np.angle(np.exp(1j * (candidate_on_phase - source_on_phase))))
          )
          / (np.sum(source_on_magnitude) + 1e-12)
      ),
  }
  return candidate_on, candidate_off, diagnostics


def scatter_paired_delta(
    source_on: np.ndarray,
    source_off: np.ndarray,
    delta_features: np.ndarray,
    keep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """Map [shared real/imag, difference real/imag] deltas back to ON/OFF."""

  n_roi = int(keep.sum())
  delta = delta_features.reshape(len(delta_features), 4, n_roi)
  shared_delta = delta[:, :2]
  difference_delta = delta[:, 2:]
  on = np.array(source_on, dtype=np.float32, copy=True)
  off = np.array(source_off, dtype=np.float32, copy=True)
  on[:, :, keep] += (shared_delta + 0.5 * difference_delta).astype(np.float32)
  off[:, :, keep] += (shared_delta - 0.5 * difference_delta).astype(np.float32)
  return on, off


def orthonormal_columns(columns: np.ndarray, relative_tolerance: float = 1e-7) -> np.ndarray:
  if columns.size == 0:
    return np.empty((columns.shape[0], 0), dtype=np.float64)
  u, singular, _ = np.linalg.svd(columns, full_matrices=False)
  if singular[0] <= 0:
    return np.empty((columns.shape[0], 0), dtype=np.float64)
  rank = int(np.sum(singular > singular[0] * relative_tolerance))
  return u[:, :rank]


def smooth_rows(values: np.ndarray) -> np.ndarray:
  """Fixed three-bin Gaussian-like smoothing along the spectral coordinate."""

  padded = np.pad(values, ((0, 0), (0, 0), (1, 1)), mode="reflect")
  return 0.25 * padded[:, :, :-2] + 0.5 * padded[:, :, 1:-1] + 0.25 * padded[:, :, 2:]


def build_protected_basis(
    sim_features: np.ndarray,
    sim_on: np.ndarray,
    sim_off: np.ndarray,
    concentrations: np.ndarray,
    keep: np.ndarray,
    taper: np.ndarray,
) -> tuple[np.ndarray, dict]:
  """Build explicit concentration and Cr/NAA linewidth tangent directions."""

  values = np.maximum(np.asarray(concentrations, dtype=np.float64), 0.0)
  fractions = values / (values.sum(axis=1, keepdims=True) + 1e-12)
  label_features = np.sqrt(fractions)
  label_features -= label_features.mean(axis=0, keepdims=True)
  label_features /= label_features.std(axis=0, keepdims=True) + 1e-12
  centered = sim_features - sim_features.mean(axis=0, keepdims=True)
  label_directions = np.linalg.lstsq(label_features, centered, rcond=1e-7)[0].T

  smooth_on = smooth_rows(sim_on)
  smooth_off = smooth_rows(sim_off)
  smooth_delta = paired_roi_features(
      smooth_on - sim_on,
      smooth_off - sim_off,
      keep,
      taper,
  )
  ppm = np.linspace(4.5, 1.0, sim_on.shape[-1])
  roi_ppm = ppm[keep]
  linewidth_columns = []
  for center_ppm in (3.03, 2.01):
    local = np.abs(roi_ppm - center_ppm) <= 0.12
    for component in ("shared", "difference"):
      direction = smooth_delta.mean(axis=0).reshape(4, len(roi_ppm))
      local_direction = np.zeros_like(direction)
      channel_slice = slice(0, 2) if component == "shared" else slice(2, 4)
      local_direction[channel_slice, local] = direction[channel_slice, local]
      linewidth_columns.append(local_direction.reshape(-1))

  all_columns = np.column_stack(
      [label_directions, np.column_stack(linewidth_columns)]
  )
  basis = orthonormal_columns(all_columns)
  diagnostics = {
      "requested_label_directions": int(label_directions.shape[1]),
      "requested_fwhm_directions": int(len(linewidth_columns)),
      "protected_rank": int(basis.shape[1]),
      "max_orthogonality_error": float(
          np.max(np.abs(basis.T @ basis - np.eye(basis.shape[1])))
          if basis.shape[1]
          else 0.0
      ),
  }
  return basis, diagnostics


def build_anchor_chart_protected_basis(
    sim_features: np.ndarray,
    sim_on: np.ndarray,
    sim_off: np.ndarray,
    concentrations: np.ndarray,
    keep: np.ndarray,
    taper: np.ndarray,
    anchor_indices: np.ndarray,
    phase_aware: bool = False,
) -> tuple[np.ndarray, dict]:
  """Protect concentration and linewidth directions in radial chart space."""

  values = np.maximum(np.asarray(concentrations, dtype=np.float64), 0.0)
  fractions = values / (values.sum(axis=1, keepdims=True) + 1e-12)
  label_features = np.sqrt(fractions)
  label_features -= label_features.mean(axis=0, keepdims=True)
  label_features /= label_features.std(axis=0, keepdims=True) + 1e-12
  centered = sim_features - sim_features.mean(axis=0, keepdims=True)
  label_directions = np.linalg.lstsq(label_features, centered, rcond=1e-7)[0].T

  smooth_features, _ = anchor_chart_features(
      smooth_rows(sim_on),
      smooth_rows(sim_off),
      keep,
      taper,
      anchor_indices,
      phase_aware,
  )
  smooth_delta = smooth_features - sim_features
  ppm = np.linspace(4.5, 1.0, sim_on.shape[-1])
  roi_ppm = ppm[keep]
  linewidth_columns = []
  n_channels = 6 if phase_aware else 2
  direction = smooth_delta.mean(axis=0).reshape(n_channels, len(roi_ppm))
  for center_ppm in (3.03, 2.01):
    local = np.abs(roi_ppm - center_ppm) <= 0.12
    for channel in range(2):
      local_direction = np.zeros_like(direction)
      local_direction[channel, local] = direction[channel, local]
      linewidth_columns.append(local_direction.reshape(-1))

  all_columns = np.column_stack(
      [label_directions, np.column_stack(linewidth_columns)]
  )
  basis = orthonormal_columns(all_columns)
  diagnostics = {
      "requested_label_directions": int(label_directions.shape[1]),
      "requested_fwhm_directions": int(len(linewidth_columns)),
      "protected_rank": int(basis.shape[1]),
      "max_orthogonality_error": float(
          np.max(np.abs(basis.T @ basis - np.eye(basis.shape[1])))
          if basis.shape[1]
          else 0.0
      ),
  }
  return basis, diagnostics


def project_complement(values: np.ndarray, protected: np.ndarray) -> np.ndarray:
  if protected.shape[1] == 0:
    return np.asarray(values, dtype=np.float64)
  return values - (values @ protected) @ protected.T


def covariance_root(matrix: np.ndarray, inverse: bool, ridge: float) -> np.ndarray:
  eigenvalues, eigenvectors = np.linalg.eigh(matrix)
  eigenvalues = np.maximum(eigenvalues, ridge)
  powers = 1.0 / np.sqrt(eigenvalues) if inverse else np.sqrt(eigenvalues)
  return (eigenvectors * powers[None, :]) @ eigenvectors.T


def fit_transport(
    real_fit: np.ndarray,
    sim_fit: np.ndarray,
    protected: np.ndarray,
    rank: int,
    covariance_ridge: float,
) -> dict:
  real_residual = project_complement(real_fit, protected)
  sim_residual = project_complement(sim_fit, protected)
  real_mean = real_residual.mean(axis=0)
  sim_mean = sim_residual.mean(axis=0)
  _, singular, vt = np.linalg.svd(real_residual - real_mean, full_matrices=False)
  used_rank = min(int(rank), len(real_fit) - 1, vt.shape[0])
  basis = vt[:used_rank].T
  real_scores = (real_residual - real_mean) @ basis
  sim_scores = (sim_residual - sim_mean) @ basis
  real_cov = np.cov(real_scores, rowvar=False)
  sim_cov = np.cov(sim_scores, rowvar=False)
  whitening = covariance_root(sim_cov, inverse=True, ridge=covariance_ridge)
  colouring = covariance_root(real_cov, inverse=False, ridge=covariance_ridge)
  transform = whitening @ colouring
  return {
      "real_mean": real_mean,
      "sim_mean": sim_mean,
      "basis": basis,
      "transform": transform,
      "real_singular_values": singular[:used_rank],
      "rank": used_rank,
  }


def apply_transport(
    values: np.ndarray,
    protected: np.ndarray,
    fitted: dict,
) -> tuple[np.ndarray, np.ndarray]:
  residual = project_complement(values, protected)
  protected_part = values - residual
  basis = fitted["basis"]
  scores = (residual - fitted["sim_mean"]) @ basis
  transported_scores = scores @ fitted["transform"]
  orthogonal_remainder = residual - fitted["sim_mean"] - scores @ basis.T
  transported_residual = (
      fitted["real_mean"]
      + transported_scores @ basis.T
      + orthogonal_remainder
  )
  candidate = protected_part + transported_residual
  return candidate, candidate - values


def distribution_metrics(
    real_fit: np.ndarray,
    real_eval: np.ndarray,
    arms: dict[str, np.ndarray],
) -> dict:
  bandwidths = reference_bandwidths(real_fit, MMD_SCALES)
  rows = {}
  for label, values in arms.items():
    fd = frechet_pca(real_eval, values)
    rows[label] = {
        "mmd2": mmd2_multiscale(real_eval, values, bandwidths).tolist(),
        "spread_ratio": spread_ratio(real_eval, values, bandwidths).tolist(),
        **fd,
        "fd_pca_covariance_part": float(fd["fd_pca"] - fd["fd_pca_mean_part"]),
    }
  return {
      "n_real_fit": int(len(real_fit)),
      "n_eval": int(len(real_eval)),
      "scales": list(MMD_SCALES),
      "bandwidths_from_real_fit": bandwidths.tolist(),
      "rows": rows,
  }


def complex_mean_by_window(candidate: np.ndarray, real: np.ndarray) -> dict:
  ppm = np.linspace(4.5, 1.0, candidate.shape[-1])
  windows = {"Glx": (3.65, 3.95), "Cr": (2.85, 3.35), "NAA": (1.80, 2.55)}
  delta = candidate.mean(axis=0, dtype=np.float64) - real.mean(axis=0, dtype=np.float64)
  magnitude = np.sqrt(np.square(delta).sum(axis=0))
  return {
      label: float(magnitude[(ppm >= lo) & (ppm <= hi)].mean())
      for label, (lo, hi) in windows.items()
  }


def quantify(model, spectra: np.ndarray, device, batch_size: int) -> np.ndarray:
  import torch

  rows = []
  with torch.no_grad():
    for start in range(0, len(spectra), batch_size):
      batch = torch.from_numpy(
          np.asarray(spectra[start : start + batch_size], dtype=np.float32)
      ).to(device)
      rows.append(model(batch).cpu().numpy())
  return np.concatenate(rows, axis=0)


def build_frozen_quantifier(
    donor_params: Path,
    length: int,
    device_name: str,
):
  donor = np.load(donor_params)
  basis = load_basis_matrix(METABOLITES, length)
  model, device = build_structured_quantifier(
      basis,
      np.asarray(donor["sigma_grid"], dtype=np.float64),
      4.0,
      COMPONENT_SCALES,
      device_name,
  )
  model.eval()
  return model, device


def candidate_audit(
    source_off: np.ndarray,
    candidate_off: np.ndarray,
    truth: np.ndarray,
    model,
    device,
    batch_size: int,
    n_fwhm: int,
) -> dict:
  source_q = quantify(model, source_off, device, batch_size)
  candidate_q = quantify(model, candidate_off, device, batch_size)
  truth_fraction = truth / (truth.sum(axis=1, keepdims=True) + 1e-12)
  source_agreement = agreement_summary(source_q, truth_fraction)
  candidate_agreement = agreement_summary(candidate_q, truth_fraction)
  return {
      "device": str(device),
      "q_change_rmse": float(np.sqrt(np.mean(np.square(candidate_q - source_q)))),
      "source_agreement": source_agreement,
      "candidate_agreement": candidate_agreement,
      "mean4_r_drop": float(source_agreement["mean4_r"] - candidate_agreement["mean4_r"]),
      "gaba_r_drop": float(source_agreement["gaba_r"] - candidate_agreement["gaba_r"]),
      "fwhm": fwhm_gate(
          {"source_a1": source_off, "candidate": candidate_off},
          min(int(n_fwhm), len(source_off)),
      ),
  }


def fwhm_preserved(fwhm: dict, tolerance: float = 0.10) -> bool:
  for metabolite in ("Cr", "NAA"):
    source_width = fwhm["source_a1"][metabolite]["median_ppm"]
    candidate_width = fwhm["candidate"][metabolite]["median_ppm"]
    if abs(candidate_width - source_width) > tolerance * source_width:
      return False
  return True


def select_safe_dose(
    doses: list[float],
    source_on: np.ndarray,
    source_off: np.ndarray,
    full_delta: np.ndarray,
    truth: np.ndarray,
    keep: np.ndarray,
    model,
    device,
    batch_size: int,
    n_fwhm: int,
    normalise_candidate: bool,
    projective_anchor: bool,
) -> tuple[float, list[dict]]:
  """Select the largest dose using labelled SIM safety only."""

  rows = []
  selected = 0.0
  for dose in sorted(doses):
    candidate_on, candidate_off = scatter_paired_delta(
        source_on,
        source_off,
        dose * full_delta,
        keep,
    )
    projective_diagnostics = None
    if projective_anchor:
      candidate_on, candidate_off, projective_diagnostics = projective_anchor_retraction(
          source_off,
          candidate_on,
          candidate_off,
      )
    elif normalise_candidate:
      candidate_on, candidate_off = jointly_normalise(candidate_on, candidate_off)
    audit = candidate_audit(
        source_off,
        candidate_off,
        truth,
        model,
        device,
        batch_size,
        n_fwhm,
    )
    safe = {
        "q_change_rmse_le_0p005": bool(audit["q_change_rmse"] <= 0.005),
        "mean4_r_drop_le_0p02": bool(audit["mean4_r_drop"] <= 0.02),
        "gaba_r_drop_le_0p03": bool(audit["gaba_r_drop"] <= 0.03),
        "cr_naa_fwhm_change_le_10pct": fwhm_preserved(audit["fwhm"]),
    }
    row = {
        "dose": float(dose),
        "safety": safe,
        "passes": bool(all(safe.values())),
        "q_change_rmse": audit["q_change_rmse"],
        "mean4_r_drop": audit["mean4_r_drop"],
        "gaba_r_drop": audit["gaba_r_drop"],
        "fwhm": audit["fwhm"],
        "projective_diagnostics": projective_diagnostics,
    }
    if projective_diagnostics is not None:
      row["safety"]["projective_off_max_valid"] = bool(
          projective_diagnostics["fraction_above_one_plus_2e_5"] == 0.0
          and projective_diagnostics["max_abs_from_one"] <= 2e-5
      )
      row["passes"] = bool(all(row["safety"].values()))
    rows.append(row)
    if row["passes"]:
      selected = float(dose)
  return selected, rows


def select_safe_anchor_chart_dose(
    doses: list[float],
    source_on: np.ndarray,
    source_off: np.ndarray,
    full_delta: np.ndarray,
    truth: np.ndarray,
    keep: np.ndarray,
    taper: np.ndarray,
    anchor_indices: np.ndarray,
    model,
    device,
    batch_size: int,
    n_fwhm: int,
    phase_aware: bool = False,
) -> tuple[float, list[dict]]:
  """Select the largest safe radial-chart dose using labelled SIM only."""

  rows = []
  selected = 0.0
  for dose in sorted(doses):
    candidate_on, candidate_off, chart_diagnostics = scatter_anchor_chart_delta(
        source_on,
        source_off,
        dose * full_delta,
        keep,
        taper,
        anchor_indices,
        phase_aware,
    )
    audit = candidate_audit(
        source_off,
        candidate_off,
        truth,
        model,
        device,
        batch_size,
        n_fwhm,
    )
    safe = {
        "q_change_rmse_le_0p005": bool(audit["q_change_rmse"] <= 0.005),
        "mean4_r_drop_le_0p02": bool(audit["mean4_r_drop"] <= 0.02),
        "gaba_r_drop_le_0p03": bool(audit["gaba_r_drop"] <= 0.03),
        "cr_naa_fwhm_change_le_10pct": fwhm_preserved(audit["fwhm"]),
        "anchor_chart_off_max_valid": bool(
            chart_diagnostics["fraction_above_one_plus_2e_5"] == 0.0
            and chart_diagnostics["max_abs_from_one"] <= 2e-5
        ),
    }
    row = {
        "dose": float(dose),
        "safety": safe,
        "passes": bool(all(safe.values())),
        "q_change_rmse": audit["q_change_rmse"],
        "mean4_r_drop": audit["mean4_r_drop"],
        "gaba_r_drop": audit["gaba_r_drop"],
        "fwhm": audit["fwhm"],
        "anchor_chart_diagnostics": chart_diagnostics,
    }
    rows.append(row)
    if row["passes"]:
      selected = float(dose)
  return selected, rows


def off_max_error(spectra: np.ndarray) -> dict:
  maxima = np.sqrt(np.square(spectra, dtype=np.float64).sum(axis=1)).max(axis=1)
  return {
      "median": float(np.median(maxima)),
      "q05": float(np.quantile(maxima, 0.05)),
      "q95": float(np.quantile(maxima, 0.95)),
      "max_abs_from_one": float(np.max(np.abs(maxima - 1.0))),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source", default=DEFAULT_SOURCE)
  parser.add_argument("--sim_dir", default=SIM_DIR)
  parser.add_argument("--biggaba_root", default=DEFAULT_BIGGABA_ROOT)
  parser.add_argument("--donor_params", default=DEFAULT_DONOR_PARAMS)
  parser.add_argument("--output", default=DEFAULT_OUTPUT)
  parser.add_argument("--split_seed", type=int, default=143)
  parser.add_argument("--half_seed", type=int, default=20261002)
  parser.add_argument("--identity_seed", type=int, default=20260927)
  parser.add_argument("--identity_offset", type=int, default=8000)
  parser.add_argument("--n_sim_fit", type=int, default=1024)
  parser.add_argument("--n_sim_eval", type=int, default=512)
  parser.add_argument("--rank", type=int, default=16)
  parser.add_argument(
      "--dose_grid",
      default="0,0.015625,0.03125,0.0625,0.125,0.25,0.5,0.75,1",
      help="fixed SIM-fit-only safety grid; real-eval metrics never select dose",
  )
  parser.add_argument("--roi_taper_bins", type=int, default=16)
  parser.add_argument("--covariance_ridge", type=float, default=1e-6)
  parser.add_argument("--batch_size", type=int, default=64)
  parser.add_argument("--n_fwhm", type=int, default=300)
  parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  parser.add_argument(
      "--normalise_candidate",
      action="store_true",
      help="apply the final shared max-|OFF| normalisation before safety and realism audits",
  )
  parser.add_argument(
      "--normalisation_attribution",
      action="store_true",
      help=(
          "decompose shared normalisation and make its first-order tangent projection "
          "the primary candidate; implies --normalise_candidate"
      ),
  )
  parser.add_argument(
      "--projective_anchor_probe",
      action="store_true",
      help=(
          "construct directly in max-normalised coordinates by retracting the source "
          "OFF anchor to the unit complex circle without global rescaling"
      ),
  )
  parser.add_argument(
      "--anchor_chart_probe",
      action="store_true",
      help=(
          "fit and apply the transport in a phase-preserving radial anchor chart: "
          "the source OFF maximum stays fixed at one, non-anchor OFF magnitudes "
          "use logit coordinates, and ON magnitudes use log-ratio coordinates"
      ),
  )
  parser.add_argument(
      "--phase_anchor_chart_probe",
      action="store_true",
      help=(
          "extend the radial anchor chart with magnitude-weighted complex phase "
          "coordinates and map updates back onto the unit circle"
      ),
  )
  args = parser.parse_args()
  exclusive_modes = sum(
      bool(value)
      for value in (
          args.normalisation_attribution,
          args.projective_anchor_probe,
          args.anchor_chart_probe,
          args.phase_anchor_chart_probe,
      )
  )
  if exclusive_modes > 1:
    raise ValueError(
        "normalisation_attribution, projective_anchor_probe, anchor_chart_probe and "
        "phase_anchor_chart_probe are mutually exclusive"
    )
  if args.normalisation_attribution:
    args.normalise_candidate = True
  if (
      args.projective_anchor_probe
      or args.anchor_chart_probe
      or args.phase_anchor_chart_probe
  ) and args.normalise_candidate:
    raise ValueError(
        "projective/anchor-chart probes cannot be combined with normalise_candidate"
    )

  source, source_summary = load_peakshape_source(
      ROOT / args.source,
      target_len=2048,
      expected_count=10000,
  )
  truth_all = load_truth(ROOT / args.sim_dir, METABOLITES)
  order = np.random.default_rng(args.identity_seed).permutation(len(truth_all))
  stop = args.identity_offset + args.n_sim_fit + args.n_sim_eval
  if args.identity_offset < 0 or stop > len(order):
    raise ValueError(f"SIM identity slice [{args.identity_offset}:{stop}] is invalid")
  fit_indices = order[args.identity_offset : args.identity_offset + args.n_sim_fit]
  eval_indices = order[args.identity_offset + args.n_sim_fit : stop]
  sim_fit_on = np.asarray(source["edit_on"][fit_indices], dtype=np.float32)
  sim_fit_off = np.asarray(source["edit_off"][fit_indices], dtype=np.float32)
  sim_eval_on = np.asarray(source["edit_on"][eval_indices], dtype=np.float32)
  sim_eval_off = np.asarray(source["edit_off"][eval_indices], dtype=np.float32)

  real_raw_on, real_raw_off = build_biggaba(
      args.biggaba_root,
      mode="paired",
      target_len=2048,
      post_norm="none",
      off_sources="mp",
  )
  real_on, real_off = jointly_normalise(real_raw_on, real_raw_off)
  real_train_on, real_train_off, real_split = paired_train_split(
      real_on,
      real_off,
      seed=args.split_seed,
      heldout_fraction=0.1,
  )
  half_order = np.random.default_rng(args.half_seed).permutation(len(real_train_off))
  midpoint = len(half_order) // 2
  half_indices = (half_order[:midpoint], half_order[midpoint:])

  keep = roi_mask(2048)
  taper = roi_taper_mask(2048, args.roi_taper_bins).astype(np.float64)
  sim_fit_cartesian = paired_roi_features(sim_fit_on, sim_fit_off, keep, taper)
  sim_eval_cartesian = paired_roi_features(sim_eval_on, sim_eval_off, keep, taper)
  real_cartesian = paired_roi_features(real_train_on, real_train_off, keep, taper)
  sim_fit_anchor_indices = np.argmax(
      np.sqrt(np.square(sim_fit_off, dtype=np.float64).sum(axis=1)), axis=1
  )
  sim_eval_anchor_indices = np.argmax(
      np.sqrt(np.square(sim_eval_off, dtype=np.float64).sum(axis=1)), axis=1
  )
  if args.anchor_chart_probe or args.phase_anchor_chart_probe:
    phase_aware = bool(args.phase_anchor_chart_probe)
    sim_fit_features, _ = anchor_chart_features(
        sim_fit_on,
        sim_fit_off,
        keep,
        taper,
        sim_fit_anchor_indices,
        phase_aware,
    )
    sim_eval_features, _ = anchor_chart_features(
        sim_eval_on,
        sim_eval_off,
        keep,
        taper,
        sim_eval_anchor_indices,
        phase_aware,
    )
    real_features, _ = anchor_chart_features(
        real_train_on,
        real_train_off,
        keep,
        taper,
        None,
        phase_aware,
    )
    protected, protected_diagnostics = build_anchor_chart_protected_basis(
        sim_fit_features,
        sim_fit_on,
        sim_fit_off,
        truth_all[fit_indices],
        keep,
        taper,
        sim_fit_anchor_indices,
        phase_aware,
    )
  else:
    sim_fit_features = sim_fit_cartesian
    sim_eval_features = sim_eval_cartesian
    real_features = real_cartesian
    protected, protected_diagnostics = build_protected_basis(
        sim_fit_features,
        sim_fit_on,
        sim_fit_off,
        truth_all[fit_indices],
        keep,
        taper,
    )
  doses = sorted({float(value) for value in args.dose_grid.split(",")})
  if not doses or doses[0] != 0.0 or any(value < 0.0 or value > 1.0 for value in doses):
    raise ValueError("dose_grid must contain 0 and stay within [0, 1]")
  q_model, q_device = build_frozen_quantifier(
      ROOT / args.donor_params,
      sim_fit_off.shape[-1],
      args.device,
  )

  folds = []
  candidates_on = []
  candidates_off = []
  delta_features = []
  fitted_bases = []
  dose_selections = []
  for fold_idx, (fit_half, eval_half) in enumerate(
      ((half_indices[0], half_indices[1]), (half_indices[1], half_indices[0]))
  ):
    fitted = fit_transport(
        real_features[fit_half],
        sim_fit_features,
        protected,
        args.rank,
        args.covariance_ridge,
    )
    _, fit_full_delta = apply_transport(
        sim_fit_features,
        protected,
        fitted,
    )
    if args.anchor_chart_probe or args.phase_anchor_chart_probe:
      selected_dose, dose_rows = select_safe_anchor_chart_dose(
          doses,
          sim_fit_on,
          sim_fit_off,
          fit_full_delta,
          truth_all[fit_indices],
          keep,
          taper,
          sim_fit_anchor_indices,
          q_model,
          q_device,
          args.batch_size,
          args.n_fwhm,
          bool(args.phase_anchor_chart_probe),
      )
    else:
      selected_dose, dose_rows = select_safe_dose(
          doses,
          sim_fit_on,
          sim_fit_off,
          fit_full_delta,
          truth_all[fit_indices],
          keep,
          q_model,
          q_device,
          args.batch_size,
          args.n_fwhm,
          args.normalise_candidate,
          args.projective_anchor_probe,
      )
    _, eval_full_delta = apply_transport(
        sim_eval_features,
        protected,
        fitted,
    )
    raw_delta = selected_dose * eval_full_delta
    anchor_chart_diagnostics = None
    if args.anchor_chart_probe or args.phase_anchor_chart_probe:
      raw_on, raw_off, anchor_chart_diagnostics = scatter_anchor_chart_delta(
          sim_eval_on,
          sim_eval_off,
          raw_delta,
          keep,
          taper,
          sim_eval_anchor_indices,
          bool(args.phase_anchor_chart_probe),
      )
    else:
      raw_on, raw_off = scatter_paired_delta(
          sim_eval_on,
          sim_eval_off,
          raw_delta,
          keep,
      )
    attribution_pairs = None
    projective_diagnostics = None
    if args.anchor_chart_probe or args.phase_anchor_chart_probe:
      candidate_on, candidate_off = raw_on, raw_off
      candidate_features = paired_roi_features(
          candidate_on,
          candidate_off,
          keep,
          taper,
      )
    elif args.normalisation_attribution:
      attribution_pairs = normalisation_attribution_arms(
          sim_eval_on,
          sim_eval_off,
          raw_on,
          raw_off,
      )
      candidate_on, candidate_off = attribution_pairs["normalization_tangent"]
      candidate_features = paired_roi_features(
          candidate_on,
          candidate_off,
          keep,
          taper,
      )
    elif args.projective_anchor_probe:
      candidate_on, candidate_off, projective_diagnostics = projective_anchor_retraction(
          sim_eval_off,
          raw_on,
          raw_off,
      )
      candidate_features = paired_roi_features(
          candidate_on,
          candidate_off,
          keep,
          taper,
      )
    elif args.normalise_candidate:
      candidate_on, candidate_off = jointly_normalise(raw_on, raw_off)
      candidate_features = paired_roi_features(
          candidate_on,
          candidate_off,
          keep,
          taper,
      )
    else:
      candidate_on, candidate_off = raw_on, raw_off
      candidate_features = sim_eval_features + raw_delta
    delta = candidate_features - sim_eval_cartesian
    n_eval = min(len(eval_half), len(sim_eval_features))
    sim_metric_indices = np.arange(n_eval)
    metric_arms = {
        "source_a1": sim_eval_cartesian[sim_metric_indices],
        "candidate": candidate_features[sim_metric_indices],
    }
    mean_arms = {
        "source_a1": sim_eval_off[sim_metric_indices],
        "candidate": candidate_off[sim_metric_indices],
    }
    if attribution_pairs is not None:
      for label, (arm_on, arm_off) in attribution_pairs.items():
        metric_arms[label] = paired_roi_features(
            arm_on,
            arm_off,
            keep,
            taper,
        )[sim_metric_indices]
        mean_arms[label] = arm_off[sim_metric_indices]
    metrics = distribution_metrics(
        real_cartesian[fit_half],
        real_cartesian[eval_half][:n_eval],
        metric_arms,
    )
    mean_residuals = {
        label: complex_mean_by_window(
            arm,
            real_train_off[eval_half][:n_eval],
        )
        for label, arm in mean_arms.items()
    }
    source_mean = mean_residuals["source_a1"]
    candidate_mean = mean_residuals["candidate"]
    rows = metrics["rows"]
    mmd_improvements = np.asarray(rows["source_a1"]["mmd2"]) - np.asarray(
        rows["candidate"]["mmd2"]
    )
    fold_gate = {
        "fd_improves": bool(rows["candidate"]["fd_pca"] < rows["source_a1"]["fd_pca"]),
        "fd_mean_improves": bool(
            rows["candidate"]["fd_pca_mean_part"]
            < rows["source_a1"]["fd_pca_mean_part"]
        ),
        "fd_covariance_improves": bool(
            rows["candidate"]["fd_pca_covariance_part"]
            < rows["source_a1"]["fd_pca_covariance_part"]
        ),
        "mmd_improves_at_least_4_of_5": bool(np.sum(mmd_improvements > 0) >= 4),
        "cr_complex_mean_improves": bool(candidate_mean["Cr"] < source_mean["Cr"]),
        "naa_complex_mean_improves": bool(candidate_mean["NAA"] < source_mean["NAA"]),
    }
    folds.append(
        {
            "fold": int(fold_idx),
            "real_fit_n": int(len(fit_half)),
            "real_eval_n": int(n_eval),
            "transport_rank": int(fitted["rank"]),
            "selected_dose_from_sim_fit": selected_dose,
            "dose_selection": dose_rows,
            "candidate_definition": (
                "phase_aware_radial_anchor_chart"
                if args.phase_anchor_chart_probe
                else "phase_preserving_radial_anchor_chart"
                if args.anchor_chart_probe
                else "normalization_tangent"
                if args.normalisation_attribution
                else "projective_anchor"
                if args.projective_anchor_probe
                else "full_normalized"
                if args.normalise_candidate
                else "raw_corrected"
            ),
            "metrics": metrics,
            "mmd_improvement": mmd_improvements.tolist(),
            "off_complex_mean_residual": {
                **mean_residuals,
            },
            "gate": fold_gate,
            "projective_diagnostics": projective_diagnostics,
            "anchor_chart_diagnostics": anchor_chart_diagnostics,
            "passes_fold_gate": bool(all(fold_gate.values())),
        }
    )
    candidates_on.append(candidate_on)
    candidates_off.append(candidate_off)
    delta_features.append(delta)
    fitted_bases.append(fitted["basis"])
    dose_selections.append(selected_dose)

  delta_flat = [delta.mean(axis=0) for delta in delta_features]
  delta_mean_cosine = float(
      np.dot(delta_flat[0], delta_flat[1])
      / (np.linalg.norm(delta_flat[0]) * np.linalg.norm(delta_flat[1]) + 1e-12)
  )
  rms = [float(np.sqrt(np.mean(np.square(delta)))) for delta in delta_features]
  delta_rms_ratio = float(min(rms) / (max(rms) + 1e-12))
  principal_cosines = np.linalg.svd(
      fitted_bases[0].T @ fitted_bases[1], compute_uv=False
  )

  audits = []
  for fold_idx in range(2):
    audits.append(
        candidate_audit(
            sim_eval_off,
            candidates_off[fold_idx],
            truth_all[eval_indices],
            q_model,
            q_device,
            args.batch_size,
            args.n_fwhm,
        )
    )

  fwhm_safe = [fwhm_preserved(audit["fwhm"]) for audit in audits]

  final_gate = {
      "both_crossfit_folds_pass": bool(all(fold["passes_fold_gate"] for fold in folds)),
      "crossfit_mean_delta_cosine_ge_0p90": bool(delta_mean_cosine >= 0.90),
      "crossfit_delta_rms_ratio_ge_0p80": bool(delta_rms_ratio >= 0.80),
      "q_change_rmse_le_0p005_both": bool(
          all(audit["q_change_rmse"] <= 0.005 for audit in audits)
      ),
      "mean4_r_drop_le_0p02_both": bool(
          all(audit["mean4_r_drop"] <= 0.02 for audit in audits)
      ),
      "gaba_r_drop_le_0p03_both": bool(
          all(audit["gaba_r_drop"] <= 0.03 for audit in audits)
      ),
      "cr_naa_fwhm_change_le_10pct_both": bool(all(fwhm_safe)),
      "nonzero_safe_dose_both": bool(all(dose > 0.0 for dose in dose_selections)),
  }
  if args.projective_anchor_probe:
    final_gate["projective_off_max_valid_both"] = bool(
        all(
            fold["projective_diagnostics"] is not None
            and fold["projective_diagnostics"]["fraction_above_one_plus_2e_5"] == 0.0
            and fold["projective_diagnostics"]["max_abs_from_one"] <= 2e-5
            for fold in folds
        )
    )
  if args.anchor_chart_probe or args.phase_anchor_chart_probe:
    final_gate["anchor_chart_off_max_valid_both"] = bool(
        all(
            fold["anchor_chart_diagnostics"] is not None
            and fold["anchor_chart_diagnostics"]["fraction_above_one_plus_2e_5"] == 0.0
            and fold["anchor_chart_diagnostics"]["max_abs_from_one"] <= 2e-5
            for fold in folds
        )
    )

  output = {
      "status": "training_only_paired_acquisition_subspace_feasibility",
      "decision": "PASS" if all(final_gate.values()) else "FAIL",
      "scientific_question": (
          "Can a phase-aware radial anchor chart improve the paired ON/OFF ROI distribution "
          "while satisfying max-|OFF| normalisation by construction and preserving "
          "concentration and peak topology?"
          if args.phase_anchor_chart_probe
          else "Can a phase-preserving radial anchor chart improve the paired ON/OFF ROI "
          "distribution while satisfying max-|OFF| normalisation by construction and "
          "preserving concentration and peak topology?"
          if args.anchor_chart_probe
          else "After protecting concentration-linked and Cr/NAA-linewidth directions, "
          "is the paired ON/OFF ROI gap a cross-split-stable low-rank acquisition component?"
      ),
      "prohibited_evidence": [
          "official BigGABA held-out split",
          "phantom",
          "MRSNet",
          "downstream model selection",
      ],
      "args": vars(args),
      "source": source_summary,
      "input_hashes": {
          "source": sha256(ROOT / args.source),
          "donor_params": sha256(ROOT / args.donor_params),
          "implementation": sha256(Path(__file__)),
      },
      "sim_identity_span": {
          "fit_n": int(len(fit_indices)),
          "eval_n": int(len(eval_indices)),
          "fit_sha1": hashlib.sha1(fit_indices.tobytes()).hexdigest(),
          "eval_sha1": hashlib.sha1(eval_indices.tobytes()).hexdigest(),
          "overlap": int(len(np.intersect1d(fit_indices, eval_indices))),
      },
      "real_split": real_split,
      "real_half_sizes": [int(len(indices)) for indices in half_indices],
      "feature_space": {
          "definition": (
              "ROI [OFF non-anchor logit magnitude, ON log magnitude, magnitude-weighted "
              "OFF/ON circular phase embeddings]; source OFF-max chart anchor fixed at unit magnitude"
              if args.phase_anchor_chart_probe
              else "ROI [OFF non-anchor logit magnitude, ON log magnitude]; source OFF-max "
              "chart anchor fixed at unit magnitude; complex phase preserved"
              if args.anchor_chart_probe
              else "ROI [shared=(ON+OFF)/2, difference=ON-OFF], complex channels"
          ),
          "roi_bins": int(keep.sum()),
          "dimension": int(sim_fit_features.shape[1]),
          "taper_bins": int(args.roi_taper_bins),
          **protected_diagnostics,
      },
      "crossfit_stability": {
          "mean_delta_cosine": delta_mean_cosine,
          "delta_rms": rms,
          "delta_rms_min_over_max": delta_rms_ratio,
          "transport_subspace_principal_cosines": principal_cosines.tolist(),
          "median_principal_cosine": float(np.median(principal_cosines)),
          "selected_safe_doses": dose_selections,
      },
      "folds": folds,
      "candidate_audits": audits,
      "candidate_off_normalisation": [off_max_error(values) for values in candidates_off],
      "final_gate": final_gate,
      "passes_final_gate": bool(all(final_gate.values())),
      "allowed_next_action": (
          (
              "Permit one phase-aware bounded-coordinate extension before any generator training."
              if args.anchor_chart_probe
              else "Permit one low-capacity stochastic chart generator before any held-out evaluation."
              if args.phase_anchor_chart_probe
              else "Implement one stochastic paired acquisition module at SIM generation and repeat "
              "the frozen upstream gate."
          )
          if all(final_gate.values())
          else (
              "Do not train this radial anchor-chart candidate; use the failure pattern to decide "
              "whether a phase-aware chart is justified."
              if args.anchor_chart_probe
              else "Do not train this phase-aware chart; redesign the physical renderer rather than "
              "adding another coordinate correction."
              if args.phase_anchor_chart_probe
              else "Do not train a paired ROI generator from this subspace; revise the acquisition target or data."
          )
      ),
  }
  output_path = ROOT / args.output
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
  print(f"[paired-roi] decision={output['decision']}")
  print(f"[paired-roi] final_gate={final_gate}")
  for fold in folds:
    base = fold["metrics"]["rows"]["source_a1"]
    candidate = fold["metrics"]["rows"]["candidate"]
    print(
        f"[paired-roi] fold={fold['fold']} pass={fold['passes_fold_gate']} "
        f"FD={base['fd_pca']:.5f}->{candidate['fd_pca']:.5f} "
        f"MMD_improved={sum(v > 0 for v in fold['mmd_improvement'])}/5"
    )
  print(f"[paired-roi] wrote {output_path}")


if __name__ == "__main__":
  main()
