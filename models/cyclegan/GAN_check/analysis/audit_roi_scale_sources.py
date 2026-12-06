#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Audit ROI/full-band OFF scaling for the paired-texture factorial.

This is a read-only scientific audit of frozen inputs and models.  It rebuilds
the three native training constructions in chunks, verifies every saved input
bank, measures full-band/ROI OFF-maximum ratios and maximum locations, and
replays Q1 phantom predictions under the declared scale rule.  It never fits a
model and never writes into an existing run directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
FACTORIAL_ROOT = ROOT / "outputs/cycle_gan_run/roi_scale_paired_texture_factorial_20261115_v1"
OLD_ROOT = ROOT / "outputs/cycle_gan_run/matched_five_arm_20261006"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/roi_scale_audit_20261116_v1"
ARMS = ("R0", "RO", "RP", "F0", "FO", "FP", "Full-O", "Full-P")
RULES = {
    "R0": "roi_restricted",
    "RO": "roi_restricted",
    "RP": "roi_restricted",
    "F0": "full_restricted",
    "FO": "full_restricted",
    "FP": "full_restricted",
    "Full-O": "full",
    "Full-P": "full",
}
PAIR_FOR_ARM = {
    "R0": "pair0",
    "RO": "pairO",
    "RP": "pairP",
    "F0": "pair0",
    "FO": "pairO",
    "FP": "pairP",
    "Full-O": "pairO",
    "Full-P": "pairP",
}


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def write(path: Path, payload: dict) -> None:
  temporary = path.with_suffix(path.suffix + ".tmp")
  temporary.write_text(json.dumps(plain(payload), indent=2) + "\n")
  temporary.replace(path)


def plain(value):
  if isinstance(value, dict):
    return {str(key): plain(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [plain(item) for item in value]
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, np.generic):
    return value.item()
  return value


def sha256(path: str | Path) -> str:
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def require(condition: bool, message: str) -> None:
  if not condition:
    raise RuntimeError(message)


def scales_and_locations(pair: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  magnitude = np.hypot(pair[:, 0, 0], pair[:, 0, 1])
  roi = magnitude[:, mask].max(axis=1)
  full_index = magnitude.argmax(axis=1)
  full = magnitude[np.arange(len(pair)), full_index]
  require(np.isfinite(roi).all() and np.isfinite(full).all(), "nonfinite scale")
  require(np.all(roi > 0) and np.all(full > 0), "nonpositive scale")
  require(np.all(full + 8 * np.finfo(full.dtype).eps >= roi), "full scale below ROI scale")
  return roi.astype(np.float64), full.astype(np.float64), full_index.astype(np.int32)


def distribution(values: np.ndarray) -> dict:
  values = np.asarray(values, dtype=np.float64)
  return {
      "n": int(values.size),
      "mean": float(values.mean()),
      "sample_SD": float(values.std(ddof=1)),
      "minimum": float(values.min()),
      "q05": float(np.quantile(values, 0.05)),
      "q25": float(np.quantile(values, 0.25)),
      "median": float(np.median(values)),
      "q75": float(np.quantile(values, 0.75)),
      "q95": float(np.quantile(values, 0.95)),
      "maximum": float(values.max()),
  }


def location_summary(indices: np.ndarray, mask: np.ndarray) -> dict:
  indices = np.asarray(indices, dtype=np.int64)
  ppm_internal = np.linspace(-4.5, -1.0, num=mask.size)
  counts = np.bincount(indices, minlength=mask.size)
  order = np.argsort(counts)[::-1]
  top = []
  for index in order[:10]:
    if counts[index] == 0:
      break
    top.append({
        "index": int(index),
        "ppm_internal": float(ppm_internal[index]),
        "ppm_display": float(abs(ppm_internal[index])),
        "inside_ROI": bool(mask[index]),
        "count": int(counts[index]),
        "fraction": float(counts[index] / len(indices)),
    })
  inside = mask[indices]
  return {
      "inside_ROI_count": int(inside.sum()),
      "outside_ROI_count": int((~inside).sum()),
      "inside_ROI_fraction": float(inside.mean()),
      "outside_ROI_fraction": float((~inside).mean()),
      "top_locations": top,
  }


def finalise(pair: np.ndarray, mask: np.ndarray, rule: str) -> tuple[np.ndarray, np.ndarray]:
  from models.cyclegan import matched_inputs as mi

  if rule == "roi_restricted":
    result, scale = mi.finalise_pair(pair, mask, True)
  elif rule == "full_restricted":
    result, scale = mi.finalise_mrsnet_pair(pair, mask, True)
  elif rule == "full":
    result, scale = mi.finalise_mrsnet_pair(pair, mask, False)
  elif rule == "roi_full":
    result, scale = mi.finalise_pair(pair, mask, False)
  else:
    raise ValueError(rule)
  return mi._mrsnet_order(result), scale


def freeze(output: Path) -> None:
  output = output.resolve()
  if output.exists() or not output.is_relative_to((ROOT / "outputs/analysis").resolve()):
    raise ValueError("choose a NEW directory under outputs/analysis")
  output.mkdir(parents=True)
  sources = [
      Path(__file__),
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_roi_scale_paired_texture_factorial.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "mrsnet/ae_quantifier.py",
  ]
  inputs = []
  for block_index in range(1, 4):
    block = FACTORIAL_ROOT / f"block{block_index:02d}"
    launch = read(block / "launch.json")
    inputs.extend([
        block / "launch.json",
        block / "export_acceptance.json",
        Path(launch["paths"]["noisy_pair"]),
        Path(launch["paths"]["paired_donors"]),
        Path(launch["paths"]["construction"]),
        Path(launch["paths"]["benchmark"]),
        Path(launch["paths"]["old_R0_input"]),
    ])
    inputs.extend(block / "banks" / f"{arm}_input.npy" for arm in ARMS if arm != "R0")
  for path in inputs:
    require(path.is_file(), f"missing input: {path}")
  write(output / "launch.json", {
      "status": "ROI_SCALE_AUDIT_FROZEN",
      "protocol_version": "roi-scale-audit-current-paired-bank-v1-20261116",
      "authorization": "2026-11-16 user: 开始第一阶段",
      "scope": "read-only scale audit; no model fitting; no manuscript change",
      "factorial_root": str(FACTORIAL_ROOT),
      "old_root": str(OLD_ROOT),
      "arms": list(ARMS),
      "rules": RULES,
      "primary_ratio_source": "pair0: Paste OFF Non-ROI, original noisy OFF ROI, original noisy ON",
      "source_sha256": {str(path): sha256(path) for path in sources},
      "input_sha256": {str(path): sha256(path) for path in inputs},
      "created_unix": time.time(),
  })
  write(output / "status.json", {"status": "FROZEN_NOT_RUN", "created_unix": time.time()})
  print(f"[freeze] {output}")


def binding(output: Path) -> dict:
  launch = read(output / "launch.json")
  require(launch["status"] == "ROI_SCALE_AUDIT_FROZEN", "wrong launch status")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in launch[group].items():
      require(sha256(path) == digest, f"changed {group}: {path}")
  return launch


def array_audit(output: Path) -> None:
  binding(output)
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass
  import torch

  mask = mi.protected_mask(2048)
  ppm_internal = np.linspace(-4.5, -1.0, num=2048)
  summary_rows = []
  arm_contracts = []
  block_reports = {}
  benchmark_hashes = []

  for block_index in range(1, 4):
    block_id = f"block{block_index:02d}"
    block = FACTORIAL_ROOT / block_id
    cfg = read(block / "launch.json")
    paths = {name: Path(path) for name, path in cfg["paths"].items()}
    for group in ("source_sha256", "input_sha256"):
      for path, digest in cfg[group].items():
        require(sha256(path) == digest, f"{block_id}: changed frozen {group}: {path}")

    noisy = np.load(paths["noisy_pair"], mmap_mode="r")
    with np.load(paths["paired_donors"]) as donors:
      donor_off = np.asarray(donors["scaled_off"], dtype=np.float32)
      donor_on = np.asarray(donors["scaled_on"], dtype=np.float32)
      assignment = np.asarray(donors["assignment"], dtype=np.int64)
    with np.load(paths["construction"]) as construction:
      mean_off = np.asarray(construction["mean_sim_off"], dtype=np.float32)
    mean_on = np.load(block / "mean_sim_on_train.npy")
    require(noisy.shape == (10000, 2, 2, 2048), f"{block_id}: noisy shape")
    require(assignment.shape == (10000,), f"{block_id}: assignment shape")

    saved_banks = {
        "R0": np.load(paths["old_R0_input"], mmap_mode="r"),
        **{
            arm: np.load(block / "banks" / f"{arm}_input.npy", mmap_mode="r")
            for arm in ARMS if arm != "R0"
        },
    }
    scale_arrays = {
        pair_name: {
            "roi": np.empty(10000, dtype=np.float64),
            "full": np.empty(10000, dtype=np.float64),
            "index": np.empty(10000, dtype=np.int32),
        }
        for pair_name in ("pair0", "pairO", "pairP")
    }
    bank_max_difference = {arm: 0.0 for arm in ARMS}

    for start in range(0, 10000, 64):
      stop = min(start + 64, 10000)
      z = np.asarray(noisy[start:stop])
      donor_indices = assignment[start:stop]
      doff = np.ascontiguousarray(donor_off[donor_indices])
      don = np.ascontiguousarray(donor_on[donor_indices])
      with torch.no_grad():
        hp_off = _highpass(torch.from_numpy(doff), 33).numpy().astype(np.float32)
        hp_on = _highpass(torch.from_numpy(don), 33).numpy().astype(np.float32)
      paste_off = z[:, 0] + doff - mean_off[None]
      paste_on = z[:, 1] + don - mean_on[None]

      pair0 = z.copy()
      pair0[:, 0] = np.where(mask[None, None], z[:, 0], paste_off)
      pair_o = z.copy()
      pair_o[:, 0] = np.where(mask[None, None], z[:, 0] + np.float32(0.5) * hp_off, paste_off)
      pair_p = z.copy()
      pair_p[:, 0] = pair_o[:, 0]
      pair_p[:, 1] = np.where(mask[None, None], z[:, 1] + np.float32(0.5) * hp_on, paste_on)
      pairs = {"pair0": pair0, "pairO": pair_o, "pairP": pair_p}

      for pair_name, pair in pairs.items():
        roi, full, index = scales_and_locations(pair, mask)
        scale_arrays[pair_name]["roi"][start:stop] = roi
        scale_arrays[pair_name]["full"][start:stop] = full
        scale_arrays[pair_name]["index"][start:stop] = index

      for arm in ARMS:
        replay, _ = finalise(pairs[PAIR_FOR_ARM[arm]], mask, RULES[arm])
        difference = float(np.max(np.abs(replay - saved_banks[arm][start:stop])))
        bank_max_difference[arm] = max(bank_max_difference[arm], difference)

    require(all(value == 0.0 for value in bank_max_difference.values()),
            f"{block_id}: input bank replay failed: {bank_max_difference}")

    npz_payload = {}
    construction_reports = {}
    for pair_name, arrays in scale_arrays.items():
      ratio = arrays["full"] / arrays["roi"]
      npz_payload[f"{pair_name}_roi_scale"] = arrays["roi"]
      npz_payload[f"{pair_name}_full_scale"] = arrays["full"]
      npz_payload[f"{pair_name}_ratio"] = ratio
      npz_payload[f"{pair_name}_full_argmax"] = arrays["index"]
      report = {
          "roi_scale": distribution(arrays["roi"]),
          "full_scale": distribution(arrays["full"]),
          "full_to_roi_ratio": distribution(ratio),
          "ratio_above_one_count": int(np.count_nonzero(ratio > 1.0 + 1e-7)),
          "ratio_above_one_fraction": float(np.mean(ratio > 1.0 + 1e-7)),
          "full_max_location": location_summary(arrays["index"], mask),
      }
      construction_reports[pair_name] = report
      summary_rows.append({
          "block": block_id,
          "dataset": "training",
          "construction": pair_name,
          **report["full_to_roi_ratio"],
          "outside_ROI_count": report["full_max_location"]["outside_ROI_count"],
          "outside_ROI_fraction": report["full_max_location"]["outside_ROI_fraction"],
      })
    np.savez_compressed(output / f"{block_id}_training_scales.npz", **npz_payload)

    with np.load(paths["benchmark"]) as benchmark:
      phantom = np.asarray(benchmark["pairs"], dtype=np.float32)
    benchmark_hashes.append(sha256(paths["benchmark"]))
    phantom_roi, phantom_full, phantom_index = scales_and_locations(phantom, mask)
    phantom_ratio = phantom_full / phantom_roi
    np.savez_compressed(
        output / f"{block_id}_phantom_scales.npz",
        roi_scale=phantom_roi,
        full_scale=phantom_full,
        ratio=phantom_ratio,
        full_argmax=phantom_index,
    )
    phantom_report = {
        "roi_scale": distribution(phantom_roi),
        "full_scale": distribution(phantom_full),
        "full_to_roi_ratio": distribution(phantom_ratio),
        "ratio_above_one_count": int(np.count_nonzero(phantom_ratio > 1.0 + 1e-7)),
        "ratio_above_one_fraction": float(np.mean(phantom_ratio > 1.0 + 1e-7)),
        "full_max_location": location_summary(phantom_index, mask),
    }
    summary_rows.append({
        "block": block_id,
        "dataset": "phantom",
        "construction": "native_144",
        **phantom_report["full_to_roi_ratio"],
        "outside_ROI_count": phantom_report["full_max_location"]["outside_ROI_count"],
        "outside_ROI_fraction": phantom_report["full_max_location"]["outside_ROI_fraction"],
    })

    for arm in ARMS:
      arm_contracts.append({
          "block": block_id,
          "arm": arm,
          "training_construction": PAIR_FOR_ARM[arm],
          "training_scale_rule": RULES[arm],
          "phantom_scale_rule": RULES[arm],
          "same_rule": True,
          "training_bank_replay_max_difference": bank_max_difference[arm],
          "phantom_rows": 144,
          "phantom_source_sha256": sha256(paths["benchmark"]),
          "prediction_replay": "pending",
      })

    block_reports[block_id] = {
        "paired_donor_rows": int(len(donor_off)),
        "assignment_rows": int(len(assignment)),
        "training_constructions": construction_reports,
        "phantom": phantom_report,
        "training_bank_replay_max_difference": bank_max_difference,
        "scale_array_sha256": sha256(output / f"{block_id}_training_scales.npz"),
        "phantom_scale_array_sha256": sha256(output / f"{block_id}_phantom_scales.npz"),
    }
    print(f"[arrays] {block_id} PASS", flush=True)

  require(len(set(benchmark_hashes)) == 1, "phantom benchmark differs across blocks")
  with (output / "scale_summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
    writer.writeheader()
    writer.writerows(summary_rows)
  with (output / "arm_scale_contract.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(arm_contracts[0]))
    writer.writeheader()
    writer.writerows(arm_contracts)

  report = {
      "status": "ROI_SCALE_ARRAY_AUDIT_PASS_PENDING_PREDICTION_REPLAY",
      "headline": "full-band to ROI complex-OFF maximum ratio",
      "mask": {
          "ranges": mi.ROI_RANGES,
          "points": int(mask.sum()),
          "total_points": int(mask.size),
          "ppm_internal_min": float(ppm_internal.min()),
          "ppm_internal_max": float(ppm_internal.max()),
      },
      "primary_distribution_for_donor_free_scale": "training/pair0 within each block",
      "benchmark_identical_across_blocks": True,
      "benchmark_sha256": benchmark_hashes[0],
      "blocks": block_reports,
      "arm_scale_contracts": arm_contracts,
      "no_model_fitting": True,
      "completed_unix": time.time(),
  }
  write(output / "array_audit.json", report)
  write(output / "status.json", {
      "status": "ARRAY_AUDIT_PASS_PENDING_PREDICTION_REPLAY",
      "array_audit_sha256": sha256(output / "array_audit.json"),
      "completed_unix": time.time(),
  })


def normalise_max(values: np.ndarray) -> np.ndarray:
  values = np.asarray(values, dtype=np.float64).copy()
  scale = values.max(axis=1)
  require(np.all(scale > 0) and np.isfinite(values).all(), "invalid prediction")
  values /= scale[:, None]
  return values


def prediction_replay(output: Path) -> None:
  binding(output)
  array_report = read(output / "array_audit.json")
  require(array_report["status"] == "ROI_SCALE_ARRAY_AUDIT_PASS_PENDING_PREDICTION_REPLAY",
          "array audit not ready")
  from models.cyclegan import matched_inputs as mi
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  import tensorflow as tf

  mask = mi.protected_mask(2048)
  cells = []
  for block_index in range(1, 4):
    block_id = f"block{block_index:02d}"
    block = FACTORIAL_ROOT / block_id
    cfg = read(block / "launch.json")
    with np.load(Path(cfg["paths"]["benchmark"])) as benchmark:
      phantom = np.asarray(benchmark["pairs"], dtype=np.float32)
    for arm in ARMS:
      if arm == "R0":
        folder = OLD_ROOT / block_id / "CAEQ/Q1/B"
      else:
        folder = block / arm / "CAEQ/Q1/A"
      official_path = folder / "benchmark_all_max_concentration_errors.json"
      completion = read(folder / "completion.json")
      require(sha256(folder / "model.keras") == completion["model_sha256"],
              f"{block_id}/{arm}: model changed")
      official = read(official_path)
      saved = np.asarray(official["predicted"], dtype=np.float64)
      expected_input, expected_scale = finalise(phantom, mask, RULES[arm])
      if RULES[arm] == "roi_restricted":
        alternative_rule = "full_restricted"
      elif RULES[arm] == "full_restricted":
        alternative_rule = "roi_restricted"
      else:
        alternative_rule = "roi_full"
      alternative_input, alternative_scale = finalise(phantom, mask, alternative_rule)

      model = AutoencoderQuantifier.load(str(folder))
      expected = normalise_max(model.predict(expected_input, verbose=0))
      alternative = normalise_max(model.predict(alternative_input, verbose=0))
      expected_difference = float(np.max(np.abs(expected - saved)))
      alternative_difference = float(np.max(np.abs(alternative - saved)))
      require(expected_difference <= 1e-3,
              f"{block_id}/{arm}: declared phantom scale does not replay official prediction: {expected_difference}")
      require(expected_difference < alternative_difference,
              f"{block_id}/{arm}: declared rule is not closer than alternative: "
              f"{expected_difference} versus {alternative_difference}")
      cells.append({
          "block": block_id,
          "arm": arm,
          "model": str(folder / "model.keras"),
          "model_sha256": completion["model_sha256"],
          "official_JSON_sha256": sha256(official_path),
          "declared_rule": RULES[arm],
          "alternative_rule": alternative_rule,
          "declared_prediction_max_abs_difference": expected_difference,
          "alternative_prediction_max_abs_difference": alternative_difference,
          "declared_scale": distribution(expected_scale),
          "alternative_scale": distribution(alternative_scale),
          "rows": 144,
          "status": "PASS",
      })
      tf.keras.backend.clear_session()
      print(f"[predict] {block_id}/{arm} PASS {expected_difference:.3e}", flush=True)

  contract_rows = array_report["arm_scale_contracts"]
  replay_lookup = {(cell["block"], cell["arm"]): cell for cell in cells}
  for row in contract_rows:
    cell = replay_lookup[(row["block"], row["arm"])]
    row["prediction_replay"] = "PASS"
    row["declared_prediction_max_abs_difference"] = cell["declared_prediction_max_abs_difference"]
    row["alternative_prediction_max_abs_difference"] = cell["alternative_prediction_max_abs_difference"]
  with (output / "arm_scale_contract.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(contract_rows[0]))
    writer.writeheader()
    writer.writerows(contract_rows)

  report = {
      "status": "ROI_SCALE_PREDICTION_REPLAY_PASS",
      "scope": "Q1 replay for all 3 blocks x 8 arms; no fitting",
      "tolerance": 1e-3,
      "tolerance_reason": "saved official predictions used the TensorFlow GPU backend; read-only replay used CPU/oneDNN to avoid PTX JIT, so backend-level floating-point differences are allowed",
      "cells": cells,
      "maximum_declared_prediction_difference": max(
          cell["declared_prediction_max_abs_difference"] for cell in cells
      ),
      "minimum_alternative_prediction_difference": min(
          cell["alternative_prediction_max_abs_difference"] for cell in cells
      ),
      "completed_unix": time.time(),
  }
  write(output / "prediction_replay.json", report)
  array_report["status"] = "ROI_SCALE_AUDIT_COMPLETE"
  array_report["arm_scale_contracts"] = contract_rows
  array_report["prediction_replay_sha256"] = sha256(output / "prediction_replay.json")
  array_report["maximum_declared_prediction_difference"] = report["maximum_declared_prediction_difference"]
  array_report["minimum_alternative_prediction_difference"] = report["minimum_alternative_prediction_difference"]
  array_report["completed_unix"] = time.time()
  write(output / "scale_audit.json", array_report)
  write(output / "completion.json", {
      "status": "ROI_SCALE_AUDIT_COMPLETE_PASS",
      "no_model_fitting": True,
      "training_rows_per_block": 10000,
      "phantom_rows": 144,
      "blocks": 3,
      "arms": list(ARMS),
      "scale_audit_sha256": sha256(output / "scale_audit.json"),
      "prediction_replay_sha256": sha256(output / "prediction_replay.json"),
      "summary_csv_sha256": sha256(output / "scale_summary.csv"),
      "contract_csv_sha256": sha256(output / "arm_scale_contract.csv"),
      "completed_unix": time.time(),
  })
  write(output / "status.json", {
      "status": "COMPLETE_PASS",
      "completion_sha256": sha256(output / "completion.json"),
      "completed_unix": time.time(),
  })


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", choices=("freeze", "arrays", "predict", "all"), default="all")
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  args = parser.parse_args()
  output = args.output.resolve()
  if args.stage in ("freeze", "all"):
    freeze(output)
  if args.stage in ("arrays", "all"):
    array_audit(output)
  if args.stage in ("predict", "all"):
    prediction_replay(output)


if __name__ == "__main__":
  main()
