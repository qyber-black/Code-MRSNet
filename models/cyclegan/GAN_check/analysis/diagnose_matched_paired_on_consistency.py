#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Diagnose paired OFF/ON consistency in the matched four-cell experiment.

This is a read-only analysis of the accepted S/O/N/P CAEQ input banks.  It
does not train a generator or quantifier and does not use the phantom
benchmark.  Canonical bank order is [row, OFF/ON, imaginary/real, frequency];
all calculations below first restore [real, imaginary] order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RUN = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
DEFAULT_OUTPUT = (
    ROOT
    / "outputs/analysis/matched_paired_on_consistency_20261105/v1/summary.json"
)
ARMS = ("S", "O", "N", "P")
REGIONS = ("full", "roi", "nonroi")


def sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def load_json(path: Path) -> dict:
  return json.loads(path.read_text())


def canonical_bank(path: Path) -> np.ndarray:
  """Return final CAEQ input in [row, OFF/ON, real/imaginary, frequency]."""
  bank = np.load(path, mmap_mode="r")
  if bank.ndim != 4 or bank.shape[1:3] != (2, 2) or bank.shape[-1] != 2048:
    raise ValueError(f"unexpected bank shape: {path} {bank.shape}")
  if bank.dtype != np.float32 or not np.isfinite(bank).all():
    raise ValueError(f"invalid bank: {path}")
  return np.asarray(bank[:, :, [1, 0], :])


def finalise_real_pair(on: np.ndarray, off: np.ndarray) -> np.ndarray:
  """Apply the production full-band complex-OFF denominator to donor pairs."""
  if on.shape != off.shape or on.ndim != 3 or on.shape[1:] != (2, 2048):
    raise ValueError("unexpected donor pair shape")
  scale = np.hypot(off[:, 0], off[:, 1]).max(axis=1)
  if np.any(scale < 1e-8) or not np.isfinite(scale).all():
    raise ValueError("invalid donor full-band OFF scale")
  return np.stack((off, on), axis=1) / scale[:, None, None, None]


def summarise(values: np.ndarray) -> dict:
  values = np.asarray(values, dtype=np.float64)
  finite = values[np.isfinite(values)]
  if not len(finite):
    return {"n": 0, "valid_fraction": 0.0}
  return {
      "n": int(len(finite)),
      "valid_fraction": float(len(finite) / len(values)),
      "mean": float(np.mean(finite)),
      "median": float(np.median(finite)),
      "sample_SD": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
      "q05": float(np.quantile(finite, 0.05)),
      "q25": float(np.quantile(finite, 0.25)),
      "q75": float(np.quantile(finite, 0.75)),
      "q95": float(np.quantile(finite, 0.95)),
  }


def quantile_distance(values: np.ndarray, reference: np.ndarray) -> dict:
  """One-dimensional quantile distance, scaled by the reference IQR."""
  values = np.asarray(values, dtype=np.float64)
  reference = np.asarray(reference, dtype=np.float64)
  values = values[np.isfinite(values)]
  reference = reference[np.isfinite(reference)]
  if not len(values) or not len(reference):
    return {"n": 0}
  q = np.linspace(0.0, 1.0, 1001)
  raw = float(np.mean(np.abs(np.quantile(values, q) - np.quantile(reference, q))))
  iqr = float(np.quantile(reference, 0.75) - np.quantile(reference, 0.25))
  return {
      "n": int(len(values)),
      "reference_n": int(len(reference)),
      "mean_absolute_quantile_distance": raw,
      "reference_IQR": iqr,
      "IQR_scaled_distance": float(raw / max(iqr, 1e-8)),
  }


def fwhm_ppm(magnitude: np.ndarray, ppm: np.ndarray, center: float,
             half_window: float = 0.12) -> float:
  """Reuse the project's magnitude-domain half-maximum walk."""
  target = -float(center)
  indices = np.flatnonzero(np.abs(ppm - target) <= half_window)
  if len(indices) < 5:
    return np.nan
  lo, hi = int(indices[0]), int(indices[-1])
  segment = magnitude[lo:hi + 1]
  peak = lo + int(np.argmax(segment))
  baseline = float(segment.min())
  peak_value = float(magnitude[peak])
  if peak_value <= baseline:
    return np.nan
  half = baseline + 0.5 * (peak_value - baseline)
  left = peak
  while left > lo and magnitude[left] > half:
    left -= 1
  right = peak
  while right < hi and magnitude[right] > half:
    right += 1
  if magnitude[left] > half or magnitude[right] > half:
    return np.nan
  left_den = magnitude[left + 1] - magnitude[left]
  right_den = magnitude[right] - magnitude[right - 1]
  left_frac = 0.0 if left_den == 0 else (half - magnitude[left]) / left_den
  right_frac = 0.0 if right_den == 0 else (half - magnitude[right - 1]) / right_den
  left_ppm = ppm[left] + left_frac * (ppm[left + 1] - ppm[left])
  right_ppm = ppm[right - 1] + right_frac * (ppm[right] - ppm[right - 1])
  return float(abs(right_ppm - left_ppm))


def pair_metrics(pair: np.ndarray, masks: dict[str, np.ndarray], ppm: np.ndarray) -> dict:
  """Return per-row scale-aware and scale-invariant paired metrics."""
  if pair.ndim != 4 or pair.shape[1:3] != (2, 2):
    raise ValueError("expected canonical paired spectra")
  z = pair[:, :, 0] + 1j * pair[:, :, 1]
  off, on = z[:, 0], z[:, 1]
  result: dict[str, dict[str, np.ndarray]] = {"regions": {}, "peaks": {}}
  eps = np.finfo(np.float64).eps
  for name, mask in masks.items():
    x = off[:, mask]
    y = on[:, mask]
    x_energy = np.sum(np.abs(x) ** 2, axis=1)
    y_energy = np.sum(np.abs(y) ** 2, axis=1)
    dot = np.sum(np.conj(x) * y, axis=1)
    difference_energy = np.mean(np.abs(y - x) ** 2, axis=1)
    projection = dot / np.maximum(x_energy, eps)
    projection_residual = np.sum(np.abs(y - projection[:, None] * x) ** 2, axis=1)
    result["regions"][name] = {
        "difference_RMS": np.sqrt(difference_energy),
        "edit_fraction": np.sqrt(
            difference_energy
            / np.maximum(0.5 * (x_energy + y_energy) / int(mask.sum()), eps)
        ),
        "complex_coherence": np.abs(dot)
        / np.sqrt(np.maximum(x_energy * y_energy, eps)),
        "absolute_relative_phase_deg": np.abs(np.rad2deg(np.angle(dot))),
        "projection_residual_fraction": np.sqrt(
            projection_residual / np.maximum(y_energy, eps)
        ),
    }

  magnitude = np.abs(z)
  for metabolite, center in (("Cr", 3.03), ("NAA", 2.01)):
    window = np.flatnonzero(np.abs(ppm + center) <= 0.12)
    off_peak = window[np.argmax(magnitude[:, 0, window], axis=1)]
    on_peak = window[np.argmax(magnitude[:, 1, window], axis=1)]
    off_width = np.array([
        fwhm_ppm(row, ppm, center) for row in magnitude[:, 0]
    ])
    on_width = np.array([
        fwhm_ppm(row, ppm, center) for row in magnitude[:, 1]
    ])
    result["peaks"][metabolite] = {
        "absolute_peak_offset_ppm": np.abs(ppm[on_peak] - ppm[off_peak]),
        "OFF_FWHM_ppm": off_width,
        "ON_FWHM_ppm": on_width,
        "absolute_FWHM_difference_ppm": np.abs(on_width - off_width),
    }
  return result


def summarise_metrics(metrics: dict) -> dict:
  return {
      group: {
          name: {metric: summarise(values) for metric, values in row.items()}
          for name, row in groups.items()
      }
      for group, groups in metrics.items()
  }


def proportionality(target: np.ndarray, source: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Fit one real scalar per row: target ~= scalar * source."""
  axes = tuple(range(1, source.ndim))
  denominator = np.sum(source.astype(np.float64) ** 2, axis=axes)
  scalar = np.sum(
      target.astype(np.float64) * source.astype(np.float64), axis=axes
  ) / np.maximum(denominator, np.finfo(np.float64).eps)
  residual = target - scalar[(slice(None),) + (None,) * (source.ndim - 1)] * source
  relative = np.sqrt(
      np.sum(residual.astype(np.float64) ** 2, axis=axes)
      / np.maximum(
          np.sum(target.astype(np.float64) ** 2, axis=axes),
          np.finfo(np.float64).eps,
      )
  )
  return scalar, relative


def metric_distances(condition: dict, reference: dict) -> dict:
  result: dict[str, dict] = {"regions": {}, "peaks": {}}
  for region in REGIONS:
    result["regions"][region] = {
        metric: quantile_distance(values, reference["regions"][region][metric])
        for metric, values in condition["regions"][region].items()
    }
  for peak in ("Cr", "NAA"):
    result["peaks"][peak] = {
        metric: quantile_distance(values, reference["peaks"][peak][metric])
        for metric, values in condition["peaks"][peak].items()
    }
  return result


def block_analysis(block: Path, masks: dict[str, np.ndarray], ppm: np.ndarray) -> dict:
  launch = load_json(block / "launch.json")
  acceptance = load_json(block / "suite_export_acceptance.json")
  if acceptance["status"] != "MATCHED_PAIRED_ON_SUITE_EXPORT_ACCEPTED":
    raise RuntimeError(f"unaccepted export: {block}")
  for name, digest in acceptance["artifact_sha256"].items():
    path = block / "banks" / name
    if sha256(path) != digest:
      raise RuntimeError(f"changed accepted bank: {path}")

  with np.load(block / "membership_labels.npz") as split:
    validation = np.asarray(split["validation"], dtype=np.int64)
  banks = {
      arm: canonical_bank(block / "banks" / f"{arm}_input.npy")[validation]
      for arm in ARMS
  }
  if not np.array_equal(banks["O"][:, 0], banks["P"][:, 0]):
    raise AssertionError("O and P final OFF inputs differ")
  if not np.array_equal(banks["S"][:, 0], banks["N"][:, 0]):
    raise AssertionError("S and N final OFF inputs differ")
  for arm, bank in banks.items():
    peak = np.hypot(bank[:, 0, 0], bank[:, 0, 1]).max(axis=1)
    if not np.allclose(peak, 1.0, rtol=2e-6, atol=2e-6):
      raise AssertionError(f"{arm} final OFF scale is not one")

  with np.load(block / "paired_donors.npz") as donors:
    donor_validation = np.asarray(donors["validation_indices"], dtype=np.int64)
    real_pair = finalise_real_pair(
        np.asarray(donors["scaled_on"][donor_validation]),
        np.asarray(donors["scaled_off"][donor_validation]),
    )

  condition_metrics = {arm: pair_metrics(bank, masks, ppm) for arm, bank in banks.items()}
  real_metrics = pair_metrics(real_pair, masks, ppm)

  # P and N use the same raw generated ON.  O and S use the same raw SIM ON.
  # A single per-row positive scale should therefore map S->O ON and N->P ON.
  beta_os, residual_os = proportionality(banks["O"][:, 1], banks["S"][:, 1])
  beta_pn, residual_pn = proportionality(banks["P"][:, 1], banks["N"][:, 1])
  delta_n = banks["N"][:, 1] - banks["S"][:, 1]
  delta_p = banks["P"][:, 1] - banks["O"][:, 1]
  beta_delta, residual_delta = proportionality(delta_p, delta_n)
  interaction = delta_p - delta_n
  axes = (1, 2)
  interaction_ratio = np.sqrt(
      np.sum(interaction.astype(np.float64) ** 2, axis=axes)
      / np.maximum(
          np.sum(delta_n.astype(np.float64) ** 2, axis=axes),
          np.finfo(np.float64).eps,
      )
  )

  return {
      "block": block.name,
      "simulation_validation_rows": int(len(validation)),
      "real_validation_donors": int(len(donor_validation)),
      "condition_metrics": {
          arm: summarise_metrics(values) for arm, values in condition_metrics.items()
      },
      "real_reference_metrics": summarise_metrics(real_metrics),
      "distance_to_real_reference": {
          arm: metric_distances(values, real_metrics)
          for arm, values in condition_metrics.items()
      },
      "normalisation_interaction": {
          "beta_definition": (
              "final O_ON = beta*S_ON and final P_ON = beta*N_ON; "
              "beta equals original_OFF_denominator/transferred_OFF_denominator"
          ),
          "O_ON_from_S_ON_beta": summarise(beta_os),
          "O_ON_from_S_ON_relative_residual": summarise(residual_os),
          "P_ON_from_N_ON_beta": summarise(beta_pn),
          "P_ON_from_N_ON_relative_residual": summarise(residual_pn),
          "maximum_absolute_beta_disagreement": float(np.max(np.abs(beta_os - beta_pn))),
          "P_minus_O_ON_from_N_minus_S_ON_beta": summarise(beta_delta),
          "P_minus_O_ON_from_N_minus_S_ON_relative_residual": summarise(residual_delta),
          "factorial_input_interaction_over_ON_main_effect": summarise(interaction_ratio),
          "rows_with_beta_below_0.99_fraction": float(np.mean(beta_os < 0.99)),
          "rows_with_beta_above_1.01_fraction": float(np.mean(beta_os > 1.01)),
      },
      "input_hashes": {
          str((block / "launch.json").resolve()): sha256(block / "launch.json"),
          str((block / "suite_export_acceptance.json").resolve()): sha256(
              block / "suite_export_acceptance.json"
          ),
          str((block / "membership_labels.npz").resolve()): sha256(
              block / "membership_labels.npz"
          ),
          str((block / "paired_donors.npz").resolve()): sha256(
              block / "paired_donors.npz"
          ),
      },
      "protocol": launch["protocol_version"],
  }


def aggregate_block_medians(blocks: list[dict]) -> dict:
  output: dict[str, dict] = {}
  for arm in ARMS:
    output[arm] = {"regions": {}, "peaks": {}}
    for region in REGIONS:
      output[arm]["regions"][region] = {}
      metrics = blocks[0]["condition_metrics"][arm]["regions"][region]
      for metric in metrics:
        values = np.array([
            block["condition_metrics"][arm]["regions"][region][metric]["median"]
            for block in blocks
        ])
        output[arm]["regions"][region][metric] = {
            "block_medians": values.tolist(),
            "mean_of_block_medians": float(np.mean(values)),
            "sample_SD_across_block_medians": float(np.std(values, ddof=1)),
        }
    for peak in ("Cr", "NAA"):
      output[arm]["peaks"][peak] = {}
      metrics = blocks[0]["condition_metrics"][arm]["peaks"][peak]
      for metric in metrics:
        values = np.array([
            block["condition_metrics"][arm]["peaks"][peak][metric]["median"]
            for block in blocks
        ])
        output[arm]["peaks"][peak][metric] = {
            "block_medians": values.tolist(),
            "mean_of_block_medians": float(np.mean(values)),
            "sample_SD_across_block_medians": float(np.std(values, ddof=1)),
        }
  return output


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  args = parser.parse_args()
  run = args.run.resolve()
  output = args.output.resolve()
  if output.exists():
    raise FileExistsError(f"refusing to overwrite {output}")
  if not run.is_dir():
    raise FileNotFoundError(run)

  from models.cyclegan.matched_inputs import protected_mask

  ppm = np.linspace(-4.5, -1.0, 2048)
  roi = protected_mask(2048)
  masks = {"full": np.ones(2048, dtype=bool), "roi": roi, "nonroi": ~roi}
  blocks = [block_analysis(run / f"block{index:02d}", masks, ppm) for index in range(1, 4)]
  payload = {
      "status": "MATCHED_PAIRED_ON_CONSISTENCY_DIAGNOSTIC_COMPLETE",
      "run": str(run),
      "analysis_unit": (
          "same-row SIM-validation identities within each upstream block; "
          "real-reference summaries use that block's paired donor validation pool"
      ),
      "conditions": {
          "S": "noisy simulated OFF/ON",
          "O": "OFF transfer only",
          "N": "ON transfer only",
          "P": "paired OFF+ON transfer",
      },
      "regions": {
          "roi": "3.95-3.65, 3.35-2.85 and 2.55-1.80 ppm",
          "nonroi": "complete analysis band outside those windows",
          "full": "4.5-1.0 ppm complete analysis band",
      },
      "blocks": blocks,
      "aggregate_of_block_medians": aggregate_block_medians(blocks),
      "boundaries": [
          "diagnostic input analysis only; no generator or CAEQ training",
          "does not use the 144-acquisition phantom benchmark",
          "real-reference donors are GAN validation donors, not an independent official test set",
          "marginal paired-spectrum metrics do not establish the cause of downstream MAE",
          "magnitude-domain FWHM is a lineshape diagnostic, not a concentration estimate",
      ],
      "implementation_sha256": sha256(Path(__file__)),
  }
  output.parent.mkdir(parents=True, exist_ok=False)
  output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
  print(json.dumps({
      "status": payload["status"],
      "output": str(output),
      "sha256": sha256(output),
  }, indent=2))


if __name__ == "__main__":
  main()
