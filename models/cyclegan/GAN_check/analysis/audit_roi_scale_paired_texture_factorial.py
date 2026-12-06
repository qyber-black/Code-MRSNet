#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independent artifact and metric audit for the ROI scale/texture factorial."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/roi_scale_paired_texture_factorial_20261115_v1"
OLD_ROOT = ROOT / "outputs/cycle_gan_run/matched_five_arm_20261006"
ARMS = ("R0", "RO", "RP", "F0", "FO", "FP", "Full-O", "Full-P")
NEW_ARMS = ARMS[1:]
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
COMPARISONS = (
    ("F0", "R0"), ("FO", "RO"), ("FP", "RP"), ("RO", "R0"),
    ("FO", "F0"), ("RP", "RO"), ("FP", "FO"),
    ("Full-P", "Full-O"), ("Full-O", "FO"), ("Full-P", "FP"),
)


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def write(path: Path, payload: dict) -> None:
  temporary = path.with_suffix(path.suffix + ".tmp")
  temporary.write_text(json.dumps(payload, indent=2) + "\n")
  temporary.replace(path)


def sha256(path: str | Path) -> str:
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def require(condition: bool, message: str) -> None:
  if not condition:
    raise RuntimeError(message)


def close(actual: float, expected: float, label: str, differences: list[float]) -> None:
  difference = abs(float(actual) - float(expected))
  differences.append(difference)
  require(difference <= 1e-15, f"{label}: numerical difference {difference}")


def audit_cell(root: Path, block_id: str, arm: str, repeat: int) -> dict:
  if arm == "R0":
    out = OLD_ROOT / block_id
    folder = out / "CAEQ" / f"Q{repeat}" / "B"
    receipt = read(out / "benchmark_completion.json")["results"][f"Q{repeat}/B"]
    expected_initial = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
    block = read(out / "launch.json")["block"]
  else:
    out = root / block_id / arm
    launch = read(out / "launch.json")
    folder = out / "CAEQ" / f"Q{repeat}" / "A"
    receipt = read(out / "benchmark_completion.json")["results"][f"Q{repeat}"]
    expected_initial = launch["expected_initial_weight_sha256"][f"Q{repeat}"]
    block = launch["block"]

  completion = read(folder / "completion.json")
  official_path = folder / "benchmark_all_max_concentration_errors.json"
  official = read(official_path)
  error = np.asarray(official["error"], dtype=np.float64)
  require(error.shape == (144, 5), f"{block_id}/{arm}/Q{repeat}: official error shape")
  require(official["norm"] == "max", f"{block_id}/{arm}/Q{repeat}: norm")
  total = float(np.abs(error).mean())
  per_metabolite = {
      metabolite: float(np.abs(error[:, index]).mean())
      for index, metabolite in enumerate(METABOLITES)
  }
  close(total, official["total"]["abserror"]["mean"], f"{block_id}/{arm}/Q{repeat}: official total", [])
  close(total, receipt["official_5met_MAE"], f"{block_id}/{arm}/Q{repeat}: receipt total", [])
  for metabolite in METABOLITES:
    close(
        per_metabolite[metabolite],
        receipt["per_metabolite_MAE"][metabolite],
        f"{block_id}/{arm}/Q{repeat}: {metabolite}",
        [],
    )
  require(sha256(official_path) == receipt["official_JSON_sha256"], f"{block_id}/{arm}/Q{repeat}: official hash")
  require(sha256(folder / "model.keras") == completion["model_sha256"], f"{block_id}/{arm}/Q{repeat}: model hash")
  require(completion["seed"] == block["quantifier_initialisation_seeds"][repeat - 1], f"{block_id}/{arm}/Q{repeat}: seed")
  require(completion["shuffle_seed"] == block["quantifier_shuffle_seeds"][repeat - 1], f"{block_id}/{arm}/Q{repeat}: shuffle seed")
  require(completion["initial_sha256"] == expected_initial, f"{block_id}/{arm}/Q{repeat}: initial weights")
  return {
      "run": f"{block_id}/{arm}/Q{repeat}",
      "config": "CAEQ; 10000 rows; 2048 points; sum labels; official max benchmark",
      "best_epoch": int(completion["actual_restored_epoch"]),
      "epochs_completed": int(completion["epochs_completed"]),
      "train_Q_MAE": float(completion["train_scores"]["Q_MAE"]),
      "SIM_validation_Q_MAE": float(completion["validation_scores"]["Q_MAE"]),
      "official_5met_MAE": total,
      "per_metabolite_MAE": per_metabolite,
      "initial_weights_sha256": completion["initial_sha256"],
      "model_sha256": completion["model_sha256"],
      "official_JSON_sha256": sha256(official_path),
  }


def main(root: Path) -> None:
  root = root.resolve()
  queue_path = root / "queue_status.json"
  summary_path = root / "three_block_summary.json"
  queue = read(queue_path)
  summary = read(summary_path)
  require(queue["status"] == "COMPLETE_PENDING_INDEPENDENT_AUDIT", "queue is not ready for audit")
  require(sha256(summary_path) == queue["summary_sha256"], "summary hash mismatch")
  require(summary["status"] == "ROI_SCALE_PAIRED_TEXTURE_THREE_BLOCK_SUMMARY_COMPLETE", "summary status")
  require(summary["headline"] == "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)", "headline")

  cells: list[dict] = []
  results: dict[str, dict[str, list[dict]]] = {}
  structure: dict[str, dict] = {}
  maximum_differences: list[float] = []

  for block_index in range(1, 4):
    block_id = f"block{block_index:02d}"
    block_out = root / block_id
    block_launch = read(block_out / "launch.json")
    acceptance = read(block_out / "export_acceptance.json")
    require(block_launch["status"] == "ROI_SCALE_PAIRED_TEXTURE_BLOCK_FROZEN", f"{block_id}: launch status")
    require(acceptance["status"] == "ROI_SCALE_PAIRED_TEXTURE_EXPORT_ACCEPTED", f"{block_id}: export status")
    require(read(block_out / "status.json")["status"] == "EXPORTED_ARMS_FROZEN", f"{block_id}: block status")
    for group in ("source_sha256", "input_sha256"):
      for path, digest in block_launch[group].items():
        require(sha256(path) == digest, f"{block_id}: changed frozen {group}: {path}")
    for label, value in acceptance["checks"].items():
      require(float(value) == 0.0, f"{block_id}: failed export check {label}")

    source_membership = Path(block_launch["paths"]["membership"])
    source_benchmark = Path(block_launch["paths"]["benchmark"])
    source_labels = Path(block_launch["paths"]["labels"])
    with np.load(source_membership) as membership:
      require(membership["train"].shape == (8000,), f"{block_id}: train membership")
      require(membership["validation"].shape == (2000,), f"{block_id}: validation membership")
    with np.load(source_benchmark) as benchmark:
      require(benchmark["pairs"].shape == (144, 2, 2, 2048), f"{block_id}: benchmark pair shape")
      require(benchmark["reference"].shape == (144, 5), f"{block_id}: benchmark target shape")

    old_out = OLD_ROOT / block_id
    require(sha256(old_out / "membership_labels.npz") == sha256(source_membership), f"{block_id}: reused membership")
    require(sha256(old_out / "benchmark_native.npz") == sha256(source_benchmark), f"{block_id}: reused benchmark")
    require(sha256(old_out / "banks/labels_sum.npy") == sha256(source_labels), f"{block_id}: reused labels")

    arm_hashes = {}
    for arm in NEW_ARMS:
      arm_out = block_out / arm
      launch = read(arm_out / "launch.json")
      arm_acceptance = read(arm_out / "suite_export_acceptance.json")
      require(launch["status"] == "ROI_SCALE_PAIRED_TEXTURE_ARM_FROZEN", f"{block_id}/{arm}: launch status")
      require(launch["arm"] == arm, f"{block_id}/{arm}: arm identity")
      require(arm_acceptance["status"] == "ROI_SCALE_PAIRED_TEXTURE_ARM_ACCEPTED", f"{block_id}/{arm}: acceptance")
      require(read(arm_out / "status.json")["status"] == "ARM_COMPLETE", f"{block_id}/{arm}: completion status")
      for group in ("source_sha256", "input_sha256"):
        for path, digest in launch[group].items():
          require(sha256(path) == digest, f"{block_id}/{arm}: changed {group}: {path}")
      for name, digest in arm_acceptance["artifact_sha256"].items():
        require(sha256(arm_out / "banks" / name) == digest, f"{block_id}/{arm}: bank hash {name}")
      require(sha256(arm_out / "membership_labels.npz") == sha256(source_membership), f"{block_id}/{arm}: membership")
      require(sha256(arm_out / "benchmark_native.npz") == sha256(source_benchmark), f"{block_id}/{arm}: benchmark")
      input_array = np.load(arm_out / "banks/A_input.npy", mmap_mode="r")
      target_array = np.load(arm_out / "banks/full_target.npy", mmap_mode="r")
      labels = np.load(arm_out / "banks/labels_sum.npy", mmap_mode="r")
      require(input_array.shape == target_array.shape == (10000, 2, 2, 2048), f"{block_id}/{arm}: spectra shape")
      require(labels.shape == (10000, 5), f"{block_id}/{arm}: label shape")
      require(sha256(arm_out / "banks/labels_sum.npy") == sha256(source_labels), f"{block_id}/{arm}: labels")
      arm_hashes[arm] = {
          "input": sha256(arm_out / "banks/A_input.npy"),
          "target": sha256(arm_out / "banks/full_target.npy"),
          "membership": sha256(arm_out / "membership_labels.npz"),
          "benchmark": sha256(arm_out / "benchmark_native.npz"),
      }

    results[block_id] = {}
    for arm in ARMS:
      results[block_id][arm] = []
      for repeat in (1, 2):
        cell = audit_cell(root, block_id, arm, repeat)
        results[block_id][arm].append(cell)
        cells.append(cell)
    for repeat in (1, 2):
      hashes = {results[block_id][arm][repeat - 1]["initial_weights_sha256"] for arm in ARMS}
      require(len(hashes) == 1, f"{block_id}/Q{repeat}: initial weights differ across arms")
    structure[block_id] = {
        "rows": 10000,
        "membership": "8000/2000",
        "target_length": 2048,
        "benchmark_rows": 144,
        "export_checks": acceptance["checks"],
        "artifact_sha256": arm_hashes,
    }

  recomputed_rows = {}
  for arm in ARMS:
    block_values = []
    per_metabolite = {metabolite: [] for metabolite in METABOLITES}
    q_values = {}
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      q_values[block_id] = [cell["official_5met_MAE"] for cell in results[block_id][arm]]
      block_values.append(float(np.mean(q_values[block_id])))
      for metabolite in METABOLITES:
        per_metabolite[metabolite].append(float(np.mean([
            cell["per_metabolite_MAE"][metabolite] for cell in results[block_id][arm]
        ])))
    saved = summary["rows"][arm]
    require(q_values == saved["Q_values"], f"{arm}: Q values")
    require(np.allclose(block_values, saved["official_5met_MAE"]["block_values"], atol=1e-15, rtol=0), f"{arm}: block values")
    close(np.mean(block_values), saved["official_5met_MAE"]["mean"], f"{arm}: mean", maximum_differences)
    close(np.std(block_values, ddof=1), saved["official_5met_MAE"]["sample_SD"], f"{arm}: SD", maximum_differences)
    for metabolite in METABOLITES:
      saved_metabolite = saved["per_metabolite"][metabolite]
      require(np.allclose(per_metabolite[metabolite], saved_metabolite["block_values"], atol=1e-15, rtol=0), f"{arm}/{metabolite}: blocks")
      close(np.mean(per_metabolite[metabolite]), saved_metabolite["mean"], f"{arm}/{metabolite}: mean", maximum_differences)
      close(np.std(per_metabolite[metabolite], ddof=1), saved_metabolite["sample_SD"], f"{arm}/{metabolite}: SD", maximum_differences)
    recomputed_rows[arm] = {
        "official_5met_MAE": {
            "block_values": block_values,
            "mean": float(np.mean(block_values)),
            "sample_SD": float(np.std(block_values, ddof=1)),
        },
        "per_metabolite": {
            metabolite: {
                "block_values": values,
                "mean": float(np.mean(values)),
                "sample_SD": float(np.std(values, ddof=1)),
            }
            for metabolite, values in per_metabolite.items()
        },
    }

  recomputed_comparisons = {}
  for left, right in COMPARISONS:
    values = [
        left_value - right_value
        for left_value, right_value in zip(
            recomputed_rows[left]["official_5met_MAE"]["block_values"],
            recomputed_rows[right]["official_5met_MAE"]["block_values"],
            strict=True,
        )
    ]
    saved = summary["matched_comparisons"][f"{left}-{right}"]
    require(np.allclose(values, saved["block_values"], atol=1e-15, rtol=0), f"{left}-{right}: block values")
    close(np.mean(values), saved["mean"], f"{left}-{right}: mean", maximum_differences)
    close(np.std(values, ddof=1), saved["sample_SD"], f"{left}-{right}: SD", maximum_differences)
    recomputed_comparisons[f"{left}-{right}"] = {
        "block_values": values,
        "mean": float(np.mean(values)),
        "sample_SD": float(np.std(values, ddof=1)),
    }

  report_path = root / "independent_audit.json"
  report = {
      "status": "ROI_SCALE_PAIRED_TEXTURE_INDEPENDENT_AUDIT_PASS",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "replication_unit": "upstream block mean after nested Q1/Q2",
      "comparability": "PASS: same 10000 identities, 8000/2000 membership, Q1/Q2 initial weights and shuffle seeds, 2048 points, 144-acquisition benchmark and max normalisation within each block",
      "duplicate_avoidance": "PASS: R0 uses accepted B receipts; only seven new arms were fitted",
      "audited_cells": len(cells),
      "new_cells": sum(cell["run"].split("/")[1] != "R0" for cell in cells),
      "reused_cells": sum(cell["run"].split("/")[1] == "R0" for cell in cells),
      "maximum_summary_numerical_difference": max(maximum_differences, default=0.0),
      "structure": structure,
      "cells": cells,
      "recomputed_rows": recomputed_rows,
      "recomputed_comparisons": recomputed_comparisons,
      "summary_sha256": sha256(summary_path),
      "completed_unix": time.time(),
  }
  write(report_path, report)
  write(queue_path, {
      "status": "COMPLETE_INDEPENDENT_AUDIT_PASS",
      "new_CAEQ_fits": 42,
      "new_official_evaluations": 42,
      "reused_CAEQ_fits": 6,
      "summary_sha256": sha256(summary_path),
      "independent_audit_sha256": sha256(report_path),
      "completed_unix": time.time(),
  })
  print(json.dumps({
      "status": report["status"],
      "audited_cells": report["audited_cells"],
      "maximum_summary_numerical_difference": report["maximum_summary_numerical_difference"],
  }, indent=2))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  args = parser.parse_args()
  main(args.root)
