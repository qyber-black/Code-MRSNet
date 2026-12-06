#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Training-only decomposition of the remaining CycleGAN ROI mean mismatch.

The diagnostic compares two already-constructed candidates against the exact
seed-143 BigGABA training split.  It never loads the held-out split.  The mean
offset is projected onto fixed FID-A metabolite amplitude/phase, first-
derivative (shift), second-derivative (linewidth/curvature), and piecewise
smooth ROI subspaces.  Two disjoint halves of the training donors establish
sampling noise and direction stability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import gaussian_filter1d


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import (  # noqa: E402
    split_biggaba,
)
from realism.lcm_probe import load_basis_matrix  # noqa: E402
from realism.two_sample_panel import ROI_WINDOWS_PPM, roi_mask  # noqa: E402


METABOLITES = ["Cr", "GABA", "Gln", "Glu", "NAA"]
DEFAULT_REAL_CACHE = "outputs/cache/two_sample_panel/biggaba_processed_big_gaba_off_2048.npy"
DEFAULT_BASE = "outputs/roi_design/s2b_mixclr_a000_line_seed1_off.joblib"
DEFAULT_MIX = "outputs/roi_design/s2b_mixclr_a010_line_seed1_off.joblib"
DEFAULT_OUT = "outputs/roi_design/roi_mean_structure_train_seed143.json"


def file_sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def load_candidate(path: Path, key: str) -> np.ndarray:
  payload = joblib.load(path, mmap_mode="r")
  array = np.asarray(payload[key] if isinstance(payload, dict) else payload)
  while array.ndim > 3:
    array = array[:, 0]
  if array.ndim != 3 or array.shape[1] != 2:
    raise ValueError(f"candidate {path} has unexpected shape {array.shape}")
  return np.asarray(array, dtype=np.float32)


def roi_flat(array: np.ndarray, mask: np.ndarray) -> np.ndarray:
  if array.ndim != 3 or array.shape[1] != 2 or array.shape[2] != len(mask):
    raise ValueError(f"expected (N,2,{len(mask)}), got {array.shape}")
  return np.ascontiguousarray(array[:, :, mask].reshape(len(array), -1))


def vectorize_complex(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
  return np.concatenate([np.real(values[mask]), np.imag(values[mask])])


def roi_segments(mask: np.ndarray) -> list[np.ndarray]:
  indices = np.flatnonzero(mask)
  return list(np.split(np.arange(len(indices)), np.where(np.diff(indices) > 1)[0] + 1))


def edge_taper(length: int, edge_bins: int) -> np.ndarray:
  weights = np.ones(length, dtype=np.float64)
  edge = min(edge_bins, length // 2)
  if edge > 0:
    ramp = np.sin(np.linspace(0.0, np.pi / 2.0, edge)) ** 2
    weights[:edge] = ramp
    weights[-edge:] = ramp[::-1]
  return weights


def build_subspaces(
    length: int,
    mask: np.ndarray,
    smooth_degree: int,
    edge_taper_bins: int = 0,
) -> dict[str, np.ndarray]:
  basis = load_basis_matrix(METABOLITES, length)
  families: dict[str, list[np.ndarray]] = {
      "amplitude_phase": [],
      "shift": [],
      "curvature": [],
      "smooth": [],
  }
  for column in basis.T:
    first = np.gradient(column)
    second = np.gradient(first)
    for values, family in (
        (column, "amplitude_phase"),
        (first, "shift"),
        (second, "curvature"),
    ):
      families[family].append(vectorize_complex(values, mask))
      families[family].append(vectorize_complex(1j * values, mask))

  width = int(mask.sum())
  for channel in range(2):
    offset = channel * width
    for segment in roi_segments(mask):
      coordinate = np.linspace(-1.0, 1.0, len(segment))
      taper = edge_taper(len(segment), edge_taper_bins)
      for degree in range(smooth_degree + 1):
        column = np.zeros(2 * width, dtype=np.float64)
        column[offset + segment] = coordinate**degree * taper
        families["smooth"].append(column)

  return {name: np.column_stack(columns) for name, columns in families.items()}


def orthonormal_basis(design: np.ndarray) -> np.ndarray:
  scale = np.linalg.norm(design, axis=0)
  keep = scale > 1e-12
  normalized = design[:, keep] / scale[keep]
  u, singular, _ = np.linalg.svd(normalized, full_matrices=False)
  tolerance = singular[0] * max(normalized.shape) * np.finfo(np.float64).eps
  rank = int(np.sum(singular > tolerance))
  return u[:, :rank]


def projection_stats(vector: np.ndarray, design: np.ndarray) -> dict:
  q = orthonormal_basis(design)
  rank = q.shape[1]
  projected = q @ (q.T @ vector)
  energy = float(np.dot(vector, vector))
  explained = float(np.dot(projected, projected) / max(energy, 1e-30))
  residual = vector - projected
  return {
      "n_columns": int(design.shape[1]),
      "rank": rank,
      "explained_energy_fraction": explained,
      "residual_rms": float(np.sqrt(np.mean(np.square(residual)))),
  }


def cosine(left: np.ndarray, right: np.ndarray) -> float:
  denominator = np.linalg.norm(left) * np.linalg.norm(right)
  return float(np.dot(left, right) / denominator) if denominator > 0 else float("nan")


def highpass_energy_fraction(
    vector: np.ndarray, mask: np.ndarray, sigma: float
) -> float:
  width = int(mask.sum())
  values = vector.reshape(2, width)
  low = np.zeros_like(values)
  for segment in roi_segments(mask):
    low[:, segment] = gaussian_filter1d(
        values[:, segment], sigma=sigma, axis=-1, mode="nearest"
    )
  high = values - low
  return float(np.sum(np.square(high)) / max(np.sum(np.square(values)), 1e-30))


def window_energy_fractions(vector: np.ndarray, mask: np.ndarray) -> dict[str, float]:
  length = len(mask)
  width = int(mask.sum())
  values = vector.reshape(2, width)
  ppm = np.linspace(4.5, 1.0, length)[mask]
  total = float(np.sum(np.square(values)))
  rows = {}
  for low, high in ROI_WINDOWS_PPM:
    selected = (ppm >= low) & (ppm <= high)
    rows[f"{high:.2f}-{low:.2f}_ppm"] = float(
        np.sum(np.square(values[:, selected])) / max(total, 1e-30)
    )
  return rows


def decompose_gap(
    gap: np.ndarray,
    mask: np.ndarray,
    subspaces: dict[str, np.ndarray],
) -> dict:
  amplitude = subspaces["amplitude_phase"]
  shift = subspaces["shift"]
  curvature = subspaces["curvature"]
  smooth = subspaces["smooth"]
  metabolite = np.column_stack([amplitude, shift, curvature])
  full = np.column_stack([metabolite, smooth])
  amplitude_stats = projection_stats(gap, amplitude)
  metabolite_stats = projection_stats(gap, metabolite)
  full_stats = projection_stats(gap, full)
  return {
      "gap_rms": float(np.sqrt(np.mean(np.square(gap)))),
      "highpass_sigma4_energy_fraction": highpass_energy_fraction(gap, mask, 4.0),
      "window_energy_fraction": window_energy_fractions(gap, mask),
      "standalone": {
          "amplitude_phase": amplitude_stats,
          "shift": projection_stats(gap, shift),
          "curvature": projection_stats(gap, curvature),
          "smooth": projection_stats(gap, smooth),
      },
      "nested": {
          "amplitude_phase": amplitude_stats,
          "metabolite_amp_phase_shift_curvature": metabolite_stats,
          "metabolite_plus_smooth": full_stats,
          "shift_curvature_increment": float(
              metabolite_stats["explained_energy_fraction"]
              - amplitude_stats["explained_energy_fraction"]
          ),
          "smooth_increment": float(
              full_stats["explained_energy_fraction"]
              - metabolite_stats["explained_energy_fraction"]
          ),
      },
  }


def direction_stats(
    base_mean: np.ndarray,
    mixed_mean: np.ndarray,
    real_mean: np.ndarray,
) -> dict:
  desired = real_mean - base_mean
  actual = mixed_mean - base_mean
  base_energy = float(np.dot(desired, desired))
  mixed_gap = real_mean - mixed_mean
  return {
      "cosine_actual_vs_desired": cosine(actual, desired),
      "optimal_multiplier_on_actual": float(
          np.dot(actual, desired) / max(np.dot(actual, actual), 1e-30)
      ),
      "mixed_to_base_squared_gap_ratio": float(
          np.dot(mixed_gap, mixed_gap) / max(base_energy, 1e-30)
      ),
      "actual_shift_rms": float(np.sqrt(np.mean(np.square(actual)))),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--real_cache", default=DEFAULT_REAL_CACHE)
  parser.add_argument("--base_candidate", default=DEFAULT_BASE)
  parser.add_argument("--mixed_candidate", default=DEFAULT_MIX)
  parser.add_argument("--joblib_key", default="edit_off")
  parser.add_argument("--split_seed", type=int, default=143)
  parser.add_argument("--half_seed", type=int, default=20260926)
  parser.add_argument("--smooth_degree", type=int, default=3)
  parser.add_argument("--out_json", default=DEFAULT_OUT)
  args = parser.parse_args()

  real_path = ROOT / args.real_cache
  base_path = ROOT / args.base_candidate
  mixed_path = ROOT / args.mixed_candidate
  raw_real = np.asarray(np.load(real_path), dtype=np.float32)
  real_train = split_biggaba(raw_real, "train", seed=args.split_seed).astype(np.float32)
  base = load_candidate(base_path, args.joblib_key)
  mixed = load_candidate(mixed_path, args.joblib_key)
  if base.shape != mixed.shape or base.shape[1:] != real_train.shape[1:]:
    raise ValueError(
        f"shape mismatch real={real_train.shape}, base={base.shape}, mixed={mixed.shape}"
    )

  length = base.shape[-1]
  mask = roi_mask(length)
  real_roi = roi_flat(real_train, mask)
  base_roi = roi_flat(base, mask)
  mixed_roi = roi_flat(mixed, mask)
  order = np.random.default_rng(args.half_seed).permutation(len(real_roi))
  midpoint = len(order) // 2
  halves = {"half_a": order[:midpoint], "half_b": order[midpoint:]}
  real_means = {
      "all": real_roi.mean(axis=0, dtype=np.float64),
      **{
          name: real_roi[index].mean(axis=0, dtype=np.float64)
          for name, index in halves.items()
      },
  }
  candidate_means = {
      "alpha0": base_roi.mean(axis=0, dtype=np.float64),
      "alpha0.10": mixed_roi.mean(axis=0, dtype=np.float64),
  }
  candidate_means = {"alpha0": base_roi.mean(axis=0), "alpha0.10": mixed_roi.mean(axis=0)}
  subspaces = build_subspaces(length, mask, args.smooth_degree)

  noise = real_means["half_a"] - real_means["half_b"]
  noise_rms = float(np.sqrt(np.mean(np.square(noise))))
  candidates = {}
  for name, candidate_mean in candidate_means.items():
    gaps = {
        split: real_mean - candidate_mean for split, real_mean in real_means.items()
    }
    rows = {
        split: decompose_gap(gap, mask, subspaces) for split, gap in gaps.items()
    }
    rows["all"]["gap_to_real_half_noise_rms_ratio"] = float(
        rows["all"]["gap_rms"] / max(noise_rms, 1e-30)
    )
    candidates[name] = {
        "half_gap_cosine": cosine(gaps["half_a"], gaps["half_b"]),
        "splits": rows,
    }

  base_halves = candidates["alpha0"]["splits"]
  metabolite_half = [
      base_halves[name]["nested"]["metabolite_amp_phase_shift_curvature"]
      ["explained_energy_fraction"]
      for name in ("half_a", "half_b")
  ]
  full_half = [
      base_halves[name]["nested"]["metabolite_plus_smooth"]
      ["explained_energy_fraction"]
      for name in ("half_a", "half_b")
  ]
  smooth_increment_half = [
      base_halves[name]["nested"]["smooth_increment"]
      for name in ("half_a", "half_b")
  ]
  stable = (
      base_halves["all"]["gap_to_real_half_noise_rms_ratio"] >= 3.0
      and candidates["alpha0"]["half_gap_cosine"] >= 0.90
  )
  if not stable:
    classification = "sampling_limited"
  elif min(metabolite_half) >= 0.50:
    classification = "metabolite_lineshape_or_basis_mismatch"
  elif min(full_half) >= 0.50 and min(smooth_increment_half) >= 0.20:
    classification = "smooth_acquisition_or_broad_background"
  else:
    classification = "unresolved_by_fixed_basis_and_smooth_models"

  payload = {
      "status": "training_only_upstream_diagnostic",
      "uses_heldout": False,
      "uses_downstream": False,
      "args": vars(args),
      "inputs": {
          "real_cache_sha256": file_sha256(real_path),
          "base_candidate_sha256": file_sha256(base_path),
          "mixed_candidate_sha256": file_sha256(mixed_path),
          "real_train_array_sha1": hashlib.sha1(real_train.tobytes()).hexdigest(),
      },
      "n_real_train": int(len(real_train)),
      "n_candidate": int(len(base)),
      "n_roi_bins_per_channel": int(mask.sum()),
      "real_half_sizes": {name: int(len(index)) for name, index in halves.items()},
      "real_half_noise_rms": noise_rms,
      "predeclared_rules": {
          "stable_gap": "gap/noise RMS >= 3 and half-gap cosine >= 0.90",
          "lineshape": "metabolite joint explained energy >= 0.50 in both halves",
          "smooth": (
              "metabolite joint < 0.50, full joint >= 0.50, and smooth increment "
              ">= 0.20 in both halves"
          ),
      },
      "classification": classification,
      "candidates": candidates,
      "alpha_direction": {
          split: direction_stats(
              candidate_means["alpha0"], candidate_means["alpha0.10"], real_mean
          )
          for split, real_mean in real_means.items()
      },
  }

  output = ROOT / args.out_json
  if ROOT / "outputs" not in output.parents:
    raise ValueError("generated diagnostics must be written under outputs/")
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(payload, indent=2))
  print(f"classification={classification}")
  print(
      "alpha0 gap/noise={:.3f} half_cos={:.3f} met_R2={:.3f}/{:.3f} "
      "full_R2={:.3f}/{:.3f} smooth_inc={:.3f}/{:.3f}".format(
          base_halves["all"]["gap_to_real_half_noise_rms_ratio"],
          candidates["alpha0"]["half_gap_cosine"],
          *metabolite_half,
          *full_half,
          *smooth_increment_half,
      )
  )
  direction = payload["alpha_direction"]["all"]
  print(
      "alpha_direction cosine={:.4f} optimal_multiplier={:.4f} gap_ratio={:.4f}".format(
          direction["cosine_actual_vs_desired"],
          direction["optimal_multiplier_on_actual"],
          direction["mixed_to_base_squared_gap_ratio"],
      )
  )
  print(f"wrote {output}")


if __name__ == "__main__":
  main()
