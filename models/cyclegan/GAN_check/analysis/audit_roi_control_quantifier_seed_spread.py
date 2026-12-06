#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independent audit of the mixed five-/ten-seed ROI control experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/roi_control_quantifier_seed_spread_20261116_v1"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def sha256(path: str | Path) -> str:
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def require(condition: bool, message: str) -> None:
  if not condition:
    raise RuntimeError(message)


def check_close(actual: float, expected: float, label: str, differences: list[float]) -> None:
  difference = abs(float(actual) - float(expected))
  differences.append(difference)
  require(difference <= 1e-15, f"summary mismatch {label}: {difference}")


def pooled_sd(values: list[list[float]]) -> float:
  return float(np.sqrt(np.mean([np.std(row, ddof=1) ** 2 for row in values])))


def cell_paths(runner, root: Path, block_id: str, arm: str, repeat: int) -> tuple[Path, dict]:
  if arm in runner.REUSED_ARMS and repeat <= 2:
    return runner.reused_folder(block_id, arm, repeat), runner.reused_result(block_id, arm, repeat)
  folder = root / block_id / arm / "CAEQ" / f"Q{repeat}" / "A"
  return folder, read(folder / "evaluation_completion.json")


def audit_cell(runner, root: Path, block_id: str, arm: str, repeat: int) -> dict:
  out = root / block_id / arm
  cfg = read(out / "launch.json")
  folder, receipt = cell_paths(runner, root, block_id, arm, repeat)
  completion = read(folder / "completion.json")
  official_path = folder / "benchmark_all_max_concentration_errors.json"
  official = read(official_path)
  error = np.asarray(official["error"], dtype=np.float64)
  require(error.shape == (144, 5), f"{block_id}/{arm}/Q{repeat}: error shape")
  require(official["norm"] == "max", f"{block_id}/{arm}/Q{repeat}: norm")
  total = float(np.abs(error).mean())
  per_metabolite = {
      met: float(np.abs(error[:, index]).mean())
      for index, met in enumerate(METABOLITES)
  }
  require(np.isclose(total, official["total"]["abserror"]["mean"], atol=1e-15), "official total")
  require(np.isclose(total, receipt["official_5met_MAE"], atol=1e-15), "receipt total")
  for met in METABOLITES:
    require(
        np.isclose(per_metabolite[met], receipt["per_metabolite_MAE"][met], atol=1e-15),
        f"{block_id}/{arm}/Q{repeat}: {met}",
    )
  require(sha256(official_path) == receipt["official_JSON_sha256"], "official hash")
  require(sha256(folder / "model.keras") == completion["model_sha256"], "model hash")
  require(
      completion["seed"] == cfg["block"]["quantifier_initialisation_seeds"][repeat - 1],
      f"{block_id}/{arm}/Q{repeat}: seed",
  )
  require(
      completion["shuffle_seed"] == cfg["block"]["quantifier_shuffle_seeds"][repeat - 1],
      f"{block_id}/{arm}/Q{repeat}: shuffle seed",
  )
  require(
      completion["initial_sha256"] == cfg["expected_initial_weight_sha256"][f"Q{repeat}"],
      f"{block_id}/{arm}/Q{repeat}: initial weights",
  )
  if not (arm in runner.REUSED_ARMS and repeat <= 2):
    require(
        receipt["benchmark_input_sha256"] == sha256(out / "banks/benchmark_input.npy"),
        f"{block_id}/{arm}/Q{repeat}: benchmark input",
    )
  return {
      "run": f"{block_id}/{arm}/Q{repeat}",
      "arm": arm,
      "repeat": repeat,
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
  from models.cyclegan.GAN_check.analysis import run_roi_control_quantifier_seed_spread as runner

  root = root.resolve()
  queue_path = root / "queue_status.json"
  queue = read(queue_path)
  summary_path = root / "seed_spread_summary.json"
  summary = read(summary_path)
  require(queue["status"] == "COMPLETE_PENDING_INDEPENDENT_AUDIT", "queue not ready")
  require(sha256(summary_path) == queue["summary_sha256"], "summary hash")
  require(summary["status"] == "ROI_CONTROL_MIXED_SEED_SUMMARY_COMPLETE", "summary status")
  root_launch = read(root / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in root_launch[group].items():
      require(sha256(path) == digest, f"changed root {group}: {path}")

  differences: list[float] = []
  all_results: dict[str, dict[str, list[dict]]] = {}
  initial_hashes = {}
  structure = {}
  for block_index in range(1, 4):
    block_id = f"block{block_index:02d}"
    all_results[block_id] = {}
    arm_hashes = {}
    for arm in runner.ARMS:
      out = root / block_id / arm
      cfg = read(out / "launch.json")
      acceptance = read(out / "suite_export_acceptance.json")
      require(cfg["status"] == "ROI_CONTROL_SEED_SPREAD_ARM_FROZEN", "launch status")
      require(acceptance["status"] == "ROI_CONTROL_SEED_SPREAD_BANKS_ACCEPTED", "bank status")
      require(read(out / "status.json")["status"] == "ARM_COMPLETE", "arm status")
      for group in ("source_sha256", "input_sha256"):
        for path, digest in cfg[group].items():
          require(sha256(path) == digest, f"{block_id}/{arm}: changed {group} {path}")
      for name, digest in acceptance["artifact_sha256"].items():
        require(sha256(out / "banks" / name) == digest, f"{block_id}/{arm}: bank {name}")
      with np.load(out / "membership_labels.npz") as membership:
        require(len(membership["train"]) == 8000, f"{block_id}/{arm}: train")
        require(len(membership["validation"]) == 2000, f"{block_id}/{arm}: validation")
      with np.load(out / "benchmark_native.npz") as benchmark:
        require(benchmark["pairs"].shape == (144, 2, 2, 2048), "benchmark pair")
        require(benchmark["reference"].shape == (144, 5), "benchmark reference")
      benchmark_input = np.load(out / "banks/benchmark_input.npy", mmap_mode="r")
      require(benchmark_input.shape == (144, 2, 2, 2048), "benchmark input")
      arm_hashes[arm] = {
          "membership": sha256(out / "membership_labels.npz"),
          "benchmark": sha256(out / "benchmark_native.npz"),
          **{name: sha256(out / "banks" / name) for name in acceptance["artifact_sha256"]},
      }
      all_results[block_id][arm] = [
          audit_cell(runner, root, block_id, arm, repeat)
          for repeat in range(1, runner.SEED_COUNTS[arm] + 1)
      ]
    require(len({value["membership"] for value in arm_hashes.values()}) == 1, f"{block_id}: membership")
    require(len({value["benchmark"] for value in arm_hashes.values()}) == 1, f"{block_id}: benchmark")
    require(
        arm_hashes["F0"]["benchmark_input.npy"] == arm_hashes["DFNoise"]["benchmark_input.npy"],
        f"{block_id}: F0/DFNoise phantom scaling",
    )
    structure[block_id] = {
        "rows": 10000,
        "membership": "8000/2000",
        "target_length": 2048,
        "benchmark_rows": 144,
        "arm_hashes": arm_hashes,
    }
    for repeat in range(1, 11):
      available = [arm for arm in runner.ARMS if repeat <= runner.SEED_COUNTS[arm]]
      hashes = {all_results[block_id][arm][repeat - 1]["initial_weights_sha256"] for arm in available}
      require(len(hashes) == 1, f"{block_id}/Q{repeat}: unmatched initial weights")
      initial_hashes[f"{block_id}/Q{repeat}"] = hashes.pop()

  for arm in runner.ARMS:
    block_totals = []
    block_met = {met: [] for met in METABOLITES}
    seed_rows = []
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      results = all_results[block_id][arm]
      totals = [row["official_5met_MAE"] for row in results]
      seed_rows.append(totals)
      expected = summary["rows"][arm]["blocks"][block_id]
      require(np.allclose(totals, expected["five_metabolite_MAE"]["values"], atol=1e-15, rtol=0), "values")
      check_close(np.mean(totals), expected["five_metabolite_MAE"]["mean"], f"{block_id}/{arm}/mean", differences)
      check_close(np.std(totals, ddof=1), expected["five_metabolite_MAE"]["sample_SD"], f"{block_id}/{arm}/sd", differences)
      block_totals.append(float(np.mean(totals)))
      for met in METABOLITES:
        values = [row["per_metabolite_MAE"][met] for row in results]
        expected_met = expected["per_metabolite"][met]
        require(np.allclose(values, expected_met["values"], atol=1e-15, rtol=0), f"{block_id}/{arm}/{met}")
        check_close(np.mean(values), expected_met["mean"], f"{block_id}/{arm}/{met}/mean", differences)
        check_close(np.std(values, ddof=1), expected_met["sample_SD"], f"{block_id}/{arm}/{met}/sd", differences)
        block_met[met].append(float(np.mean(values)))
    expected_arm = summary["rows"][arm]
    check_close(np.mean(block_totals), expected_arm["official_5met_MAE"]["mean"], f"{arm}/mean", differences)
    check_close(np.std(block_totals, ddof=1), expected_arm["official_5met_MAE"]["sample_SD_across_blocks"], f"{arm}/block_sd", differences)
    check_close(pooled_sd(seed_rows), expected_arm["official_5met_MAE"]["pooled_within_block_seed_SD"], f"{arm}/seed_sd", differences)
    for met in METABOLITES:
      check_close(np.mean(block_met[met]), expected_arm["per_metabolite"][met]["mean"], f"{arm}/{met}/mean", differences)
      check_close(np.std(block_met[met], ddof=1), expected_arm["per_metabolite"][met]["sample_SD_across_blocks"], f"{arm}/{met}/block_sd", differences)

  comparison_recompute = {}
  for left, right, count in runner.COMPARISONS:
    block_deltas = []
    paired_rows = []
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      deltas = [
          all_results[block_id][left][repeat - 1]["official_5met_MAE"]
          - all_results[block_id][right][repeat - 1]["official_5met_MAE"]
          for repeat in range(1, count + 1)
      ]
      paired_rows.append(deltas)
      block_deltas.append(float(np.mean(deltas)))
    key = f"{left}-{right}"
    expected = summary["matched_comparisons"][key]
    require(np.allclose(block_deltas, expected["block_mean_differences"], atol=1e-15, rtol=0), key)
    check_close(np.mean(block_deltas), expected["mean_difference"], f"{key}/mean", differences)
    check_close(np.std(block_deltas, ddof=1), expected["sample_SD_across_block_mean_differences"], f"{key}/block_sd", differences)
    check_close(pooled_sd(paired_rows), expected["pooled_within_block_paired_seed_SD"], f"{key}/seed_sd", differences)
    comparison_recompute[key] = {
        "paired_seed_count": count,
        "block_mean_differences": block_deltas,
        "mean_difference": float(np.mean(block_deltas)),
        "sample_SD_across_blocks": float(np.std(block_deltas, ddof=1)),
        "pooled_within_block_paired_seed_SD": pooled_sd(paired_rows),
    }

  comparison_table = []
  for arm in runner.ARMS:
    cells = [row for block in all_results.values() for row in block[arm]]
    comparison_table.append({
        "run_name": arm,
        "config": runner.CONDITIONS[arm],
        "seed_count_per_block": runner.SEED_COUNTS[arm],
        "best_epoch_range": [min(row["best_epoch"] for row in cells), max(row["best_epoch"] for row in cells)],
        "train_Q_MAE_mean": float(np.mean([row["train_Q_MAE"] for row in cells])),
        "SIM_validation_Q_MAE_mean": float(np.mean([row["SIM_validation_Q_MAE"] for row in cells])),
        "official_5met_MAE_mean": summary["rows"][arm]["official_5met_MAE"]["mean"],
        "conclusion": "fair only under the prespecified matched-seed comparisons",
    })

  report = {
      "status": "ROI_CONTROL_MIXED_SEED_INDEPENDENT_AUDIT_PASS",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "metric_recomputation_max_abs_difference": float(max(differences, default=0.0)),
      "audited_cells": 150,
      "new_cells": 126,
      "reused_cells": 24,
      "comparability": {
          "verdict": "fair within prespecified matched-seed comparisons",
          "same_rows": 10000,
          "same_membership": "8000/2000 within block",
          "same_target_length": 2048,
          "same_CAEQ_architecture_and_loss": True,
          "matched_initialisation_and_shuffle_seeds": True,
          "same_official_benchmark_rows": 144,
          "same_normalisation": "max",
          "mixed_seed_guard": "comparisons involving a five-seed arm use Q1-Q5 only",
      },
      "structure": structure,
      "initial_weight_hashes": initial_hashes,
      "comparison_recompute": comparison_recompute,
      "comparison_table": comparison_table,
      "summary_sha256": sha256(summary_path),
      "audited_unix": time.time(),
  }
  audit_path = root / "independent_audit.json"
  audit_path.write_text(json.dumps(report, indent=2) + "\n")
  queue.update({
      "status": "COMPLETE",
      "audit_sha256": sha256(audit_path),
      "audited_unix": time.time(),
  })
  queue_path.write_text(json.dumps(queue, indent=2) + "\n")
  print(json.dumps({
      "status": report["status"],
      "metric_recomputation_max_abs_difference": report["metric_recomputation_max_abs_difference"],
      "comparison_table": comparison_table,
      "comparison_recompute": comparison_recompute,
  }, indent=2), flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  args = parser.parse_args()
  main(args.root)
