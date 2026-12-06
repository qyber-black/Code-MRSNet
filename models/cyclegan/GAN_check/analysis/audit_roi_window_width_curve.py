#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independent structural and metric audit of the ROI-width curve."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/roi_window_width_curve_20261117_v1"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")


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


def pooled_sd(rows: list[list[float]]) -> float:
  return float(np.sqrt(np.mean([np.std(row, ddof=1) ** 2 for row in rows])))


def check_close(actual: float, expected: float, label: str, differences: list[float]) -> None:
  difference = abs(float(actual) - float(expected))
  differences.append(difference)
  require(difference <= 1e-15, f"summary mismatch {label}: {difference}")


def cell_folder(runner, root: Path, block_id: str, arm: str, repeat: int) -> Path:
  if arm == "W10":
    return runner.reused_folder(block_id, repeat)
  return root / block_id / arm / "CAEQ" / f"Q{repeat}" / "A"


def audit_cell(runner, root: Path, block_id: str, arm: str, repeat: int) -> dict:
  out = root / block_id / arm
  cfg = read(out / "launch.json")
  folder = cell_folder(runner, root, block_id, arm, repeat)
  receipt = read(folder / "evaluation_completion.json")
  completion = read(folder / "completion.json")
  official_path = folder / "benchmark_all_max_concentration_errors.json"
  official = read(official_path)
  error = np.asarray(official["error"], dtype=np.float64)
  require(official["norm"] == "max" and error.shape == (144, 5), f"{block_id}/{arm}/Q{repeat}: official")
  total = float(np.abs(error).mean())
  per_metabolite = {
      metabolite: float(np.abs(error[:, index]).mean())
      for index, metabolite in enumerate(METABOLITES)
  }
  require(np.isclose(total, official["total"]["abserror"]["mean"], atol=1e-15), "official total")
  require(np.isclose(total, receipt["official_5met_MAE"], atol=1e-15), "receipt total")
  for metabolite in METABOLITES:
    require(np.isclose(per_metabolite[metabolite], receipt["per_metabolite_MAE"][metabolite], atol=1e-15),
            f"{block_id}/{arm}/Q{repeat}/{metabolite}")
  require(sha256(official_path) == receipt["official_JSON_sha256"], "official JSON hash")
  require(sha256(folder / "model.keras") == completion["model_sha256"], "model hash")
  require(completion["seed"] == cfg["block"]["quantifier_initialisation_seeds"][repeat - 1], "seed")
  require(completion["shuffle_seed"] == cfg["block"]["quantifier_shuffle_seeds"][repeat - 1], "shuffle seed")
  require(completion["initial_sha256"] == cfg["expected_initial_weight_sha256"][f"Q{repeat}"], "initial hash")
  if arm != "W10":
    require(receipt["benchmark_input_sha256"] == sha256(out / "banks/benchmark_input.npy"), "phantom input")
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


def replay_banks(runner, root: Path, block_id: str) -> dict:
  paths = runner.source_paths(block_id)
  noisy = np.load(paths["noisy"], mmap_mode="r")
  full_target = np.load(paths["full_target"], mmap_mode="r")
  with np.load(paths["benchmark"]) as benchmark:
    pairs = np.asarray(benchmark["pairs"], dtype=np.float32)
  with np.load(paths["draws"]) as draws:
    train_divisor = np.asarray(draws["train_DFScale_divisor"], dtype=np.float64)
    phantom_divisor = np.asarray(draws["phantom_DFScale_divisor"], dtype=np.float64)

  report = {}
  for arm in runner.ARMS:
    mask = runner.arm_mask(arm)
    out = root / block_id / arm
    saved_input = np.load(out / "banks/A_input.npy", mmap_mode="r")
    saved_target = np.load(out / "banks/full_target.npy", mmap_mode="r")
    saved_benchmark = np.load(out / "banks/benchmark_input.npy", mmap_mode="r")
    input_max = 0.0
    target_max = 0.0
    for start in range(0, len(noisy), 64):
      stop = min(start + 64, len(noisy))
      replay_input = np.asarray(noisy[start:stop], dtype=np.float64) / train_divisor[start:stop, None, None, None]
      replay_input[..., ~mask] = 0.0
      replay_input = runner.mi._mrsnet_order(replay_input.astype(np.float32))
      replay_target = np.where(mask[None, None, None, :], full_target[start:stop], np.float32(0))
      input_max = max(input_max, float(np.max(np.abs(replay_input - saved_input[start:stop]))))
      target_max = max(target_max, float(np.max(np.abs(replay_target - saved_target[start:stop]))))
    replay_benchmark = pairs.astype(np.float64) / phantom_divisor[:, None, None, None]
    replay_benchmark[..., ~mask] = 0.0
    replay_benchmark = runner.mi._mrsnet_order(replay_benchmark.astype(np.float32))
    benchmark_max = float(np.max(np.abs(replay_benchmark - saved_benchmark)))
    require(input_max == target_max == benchmark_max == 0.0, f"{block_id}/{arm}: bank replay")
    if arm == "W10":
      require(sha256(out / "banks/A_input.npy") == sha256(paths["current_input"]), "W10 input reuse")
      require(sha256(out / "banks/full_target.npy") == sha256(paths["current_target"]), "W10 target reuse")
      require(sha256(out / "banks/benchmark_input.npy") == sha256(paths["current_benchmark_input"]),
              "W10 benchmark reuse")
    report[arm] = {
        "input_replay_max_difference": input_max,
        "target_replay_max_difference": target_max,
        "phantom_replay_max_difference": benchmark_max,
        "retained_bins": int(mask.sum()),
    }
  return report


def main(root: Path) -> None:
  from models.cyclegan.GAN_check.analysis import run_roi_window_width_curve as runner

  root = root.resolve()
  queue = read(root / "queue_status.json")
  summary_path = root / "width_curve_summary.json"
  summary = read(summary_path)
  require(queue["status"] == "COMPLETE_PENDING_INDEPENDENT_AUDIT", "queue not ready")
  require(sha256(summary_path) == queue["summary_sha256"], "summary hash")
  require(summary["status"] == "ROI_WINDOW_WIDTH_CURVE_SUMMARY_COMPLETE", "summary status")
  root_launch = read(root / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in root_launch[group].items():
      require(sha256(path) == digest, f"changed root {group}: {path}")

  differences: list[float] = []
  all_results = {}
  replay = {}
  structure = {}
  initial_hashes = {}
  for block_index in range(1, 4):
    block_id = f"block{block_index:02d}"
    replay[block_id] = replay_banks(runner, root, block_id)
    all_results[block_id] = {}
    common = {}
    for arm in runner.ARMS:
      out = root / block_id / arm
      cfg = read(out / "launch.json")
      acceptance = read(out / "suite_export_acceptance.json")
      require(cfg["status"] == "ROI_WINDOW_WIDTH_ARM_FROZEN", "arm launch")
      require(acceptance["status"] == "ROI_WINDOW_WIDTH_BANKS_ACCEPTED", "bank acceptance")
      status = read(out / "status.json")["status"]
      require(status == ("REUSED_COMPLETE" if arm == "W10" else "ARM_COMPLETE"), f"{block_id}/{arm}: status")
      for group in ("source_sha256", "input_sha256"):
        for path, digest in cfg[group].items():
          require(sha256(path) == digest, f"{block_id}/{arm}: changed {group} {path}")
      for name, digest in acceptance["artifact_sha256"].items():
        require(sha256(out / "banks" / name) == digest, f"{block_id}/{arm}: bank {name}")
      with np.load(out / "membership_labels.npz") as membership:
        require(len(membership["train"]) == 8000 and len(membership["validation"]) == 2000, "membership")
      with np.load(out / "benchmark_native.npz") as benchmark:
        require(benchmark["pairs"].shape == (144, 2, 2, 2048), "benchmark pairs")
        require(benchmark["reference"].shape == (144, 5), "benchmark reference")
      hashes = {
          "membership": sha256(out / "membership_labels.npz"),
          "benchmark": sha256(out / "benchmark_native.npz"),
          "labels": sha256(out / "banks/labels_sum.npy"),
      }
      if not common:
        common = hashes
      else:
        require(hashes == common, f"{block_id}/{arm}: common artifacts")
      all_results[block_id][arm] = [
          audit_cell(runner, root, block_id, arm, repeat)
          for repeat in range(1, runner.SEED_COUNT + 1)
      ]
    for repeat in range(1, runner.SEED_COUNT + 1):
      hashes = {all_results[block_id][arm][repeat - 1]["initial_weights_sha256"] for arm in runner.ARMS}
      require(len(hashes) == 1, f"{block_id}/Q{repeat}: unmatched initial weights")
      initial_hashes[f"{block_id}/Q{repeat}"] = hashes.pop()
    structure[block_id] = {
        "rows": 10000, "membership": "8000/2000", "target_length": 2048,
        "benchmark_rows": 144, "common_hashes": common,
    }

  for arm in runner.ARMS:
    block_totals = []
    seed_rows = []
    metabolite_blocks = {metabolite: [] for metabolite in METABOLITES}
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      results = all_results[block_id][arm]
      totals = [result["official_5met_MAE"] for result in results]
      seed_rows.append(totals)
      expected = summary["rows"][arm]["blocks"][block_id]
      require(np.allclose(totals, expected["five_metabolite_MAE"]["values"], atol=1e-15, rtol=0), "totals")
      check_close(np.mean(totals), expected["five_metabolite_MAE"]["mean"], f"{block_id}/{arm}/mean", differences)
      check_close(np.std(totals, ddof=1), expected["five_metabolite_MAE"]["sample_SD"],
                  f"{block_id}/{arm}/sd", differences)
      block_totals.append(float(np.mean(totals)))
      for metabolite in METABOLITES:
        values = [result["per_metabolite_MAE"][metabolite] for result in results]
        expected_metabolite = expected["per_metabolite"][metabolite]
        require(np.allclose(values, expected_metabolite["values"], atol=1e-15, rtol=0), "metabolite values")
        check_close(np.mean(values), expected_metabolite["mean"], f"{block_id}/{arm}/{metabolite}", differences)
        metabolite_blocks[metabolite].append(float(np.mean(values)))
    expected_arm = summary["rows"][arm]
    check_close(np.mean(block_totals), expected_arm["official_5met_MAE"]["mean"], f"{arm}/mean", differences)
    check_close(np.std(block_totals, ddof=1), expected_arm["official_5met_MAE"]["sample_SD_across_blocks"],
                f"{arm}/block-sd", differences)
    check_close(pooled_sd(seed_rows), expected_arm["official_5met_MAE"]["pooled_within_block_seed_SD"],
                f"{arm}/seed-sd", differences)
    for metabolite in METABOLITES:
      check_close(np.mean(metabolite_blocks[metabolite]), expected_arm["per_metabolite"][metabolite]["mean"],
                  f"{arm}/{metabolite}/mean", differences)
      check_close(np.std(metabolite_blocks[metabolite], ddof=1),
                  expected_arm["per_metabolite"][metabolite]["sample_SD_across_blocks"],
                  f"{arm}/{metabolite}/block-sd", differences)

  comparison_recompute = {}
  for left, right in runner.COMPARISONS:
    block_rows = []
    block_means = []
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      values = [
          all_results[block_id][left][repeat - 1]["official_5met_MAE"]
          - all_results[block_id][right][repeat - 1]["official_5met_MAE"]
          for repeat in range(1, runner.SEED_COUNT + 1)
      ]
      block_rows.append(values)
      block_means.append(float(np.mean(values)))
    key = f"{left}-{right}"
    expected = summary["matched_comparisons"][key]
    require(np.allclose(block_means, expected["block_mean_differences"], atol=1e-15, rtol=0), key)
    check_close(np.mean(block_means), expected["mean_difference"], f"{key}/mean", differences)
    check_close(np.std(block_means, ddof=1), expected["sample_SD_across_block_mean_differences"],
                f"{key}/block-sd", differences)
    check_close(pooled_sd(block_rows), expected["pooled_within_block_paired_seed_SD"],
                f"{key}/seed-sd", differences)
    comparison_recompute[key] = {
        "block_mean_differences": block_means,
        "mean_difference": float(np.mean(block_means)),
        "sample_SD_across_blocks": float(np.std(block_means, ddof=1)),
        "pooled_within_block_paired_seed_SD": pooled_sd(block_rows),
    }

  comparison_table = []
  for arm in runner.ARMS:
    cells = [all_results[f"block{block_index:02d}"][arm][repeat - 1]
             for block_index in range(1, 4) for repeat in range(1, runner.SEED_COUNT + 1)]
    comparison_table.append({
        "run_name": arm,
        "width_multiplier": runner.WIDTH_MULTIPLIERS[arm],
        "retained_bins": int(runner.arm_mask(arm).sum()),
        "seed_count_per_block": runner.SEED_COUNT,
        "best_epoch_range": [min(cell["best_epoch"] for cell in cells), max(cell["best_epoch"] for cell in cells)],
        "train_Q_MAE_mean": float(np.mean([cell["train_Q_MAE"] for cell in cells])),
        "SIM_validation_Q_MAE_mean": float(np.mean([cell["SIM_validation_Q_MAE"] for cell in cells])),
        "official_5met_MAE_mean": summary["rows"][arm]["official_5met_MAE"]["mean"],
        "conclusion": "fair matched-width comparison under the frozen constant-divisor design",
    })

  report = {
      "status": "ROI_WINDOW_WIDTH_CURVE_INDEPENDENT_AUDIT_PASS",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "metric_recomputation_max_abs_difference": float(max(differences, default=0.0)),
      "audited_cells": 75,
      "new_cells": 60,
      "reused_cells": 15,
      "bank_replay": replay,
      "comparability": {
          "verdict": "fair matched width curve",
          "same_rows": 10000, "same_membership": "8000/2000 within block",
          "same_rowwise_divisor_across_widths": True,
          "same_CAEQ_architecture_and_loss": True,
          "matched_initialisation_and_shuffle_seeds": True,
          "same_official_benchmark_rows": 144, "same_normalisation": "max",
          "current_width_reused_without_refit": True,
      },
      "structure": structure,
      "matched_initial_weight_sha256": initial_hashes,
      "matched_comparisons_recomputed": comparison_recompute,
      "comparison_table": comparison_table,
      "completed_unix": time.time(),
  }
  write(root / "independent_audit.json", report)
  queue.update({
      "status": "COMPLETE", "audit_sha256": sha256(root / "independent_audit.json"),
      "audited_cells": 75, "audited_unix": time.time(),
  })
  write(root / "queue_status.json", queue)
  print("ROI_WINDOW_WIDTH_CURVE_INDEPENDENT_AUDIT_PASS", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  arguments = parser.parse_args()
  main(arguments.root)
