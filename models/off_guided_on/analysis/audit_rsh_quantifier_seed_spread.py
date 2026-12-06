#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independent audit of the accepted RSH S/O/P/D ten-seed experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = ROOT / "outputs/off_guided_on/rsh_quantifier_seed_spread_20261114_v1"
ARMS = ("S", "O", "P", "D")
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
COMPARISONS = (("O", "S"), ("P", "O"), ("D", "O"), ("D", "P"))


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


def cell_paths(out: Path, cfg: dict, arm: str, repeat: int) -> tuple[Path, dict]:
  primary = Path(cfg["paths"]["primary_launch"]).parent
  dose = Path(cfg["paths"]["dose_launch"]).parent
  if repeat >= 3:
    folder = out / "CAEQ" / f"Q{repeat}" / arm
    return folder, read(folder / "evaluation_completion.json")
  if arm == "D":
    folder = dose / "CAEQ" / f"Q{repeat}" / "L0"
    receipt = read(dose / "benchmark_completion.json")["results"][f"Q{repeat}/L0"]
    return folder, receipt
  primary_benchmark = read(primary / "benchmark_completion.json")
  if arm in ("O", "P"):
    folder = primary / "CAEQ" / f"Q{repeat}" / arm
    return folder, primary_benchmark["results"][f"Q{repeat}/{arm}"]
  reused_benchmark = Path(primary_benchmark["reused_control"]["source"])
  folder = reused_benchmark.parent / "CAEQ" / f"Q{repeat}" / "A"
  return folder, read(reused_benchmark)["results"][f"Q{repeat}/A"]


def audit_cell(out: Path, cfg: dict, arm: str, repeat: int) -> dict:
  folder, receipt = cell_paths(out, cfg, arm, repeat)
  completion = read(folder / "completion.json")
  official_path = folder / "benchmark_all_max_concentration_errors.json"
  official = read(official_path)
  error = np.asarray(official["error"], dtype=np.float64)
  require(error.shape == (144, 5), f"{out.name}/Q{repeat}/{arm}: error shape")
  require(official["norm"] == "max", f"{out.name}/Q{repeat}/{arm}: norm")
  total = float(np.abs(error).mean())
  per_metabolite = {
      met: float(np.abs(error[:, index]).mean())
      for index, met in enumerate(METABOLITES)
  }
  require(
      np.isclose(total, official["total"]["abserror"]["mean"], atol=1e-15),
      f"{out.name}/Q{repeat}/{arm}: official total",
  )
  require(
      np.isclose(total, receipt["official_5met_MAE"], atol=1e-15),
      f"{out.name}/Q{repeat}/{arm}: receipt total",
  )
  for met in METABOLITES:
    require(
        np.isclose(per_metabolite[met], receipt["per_metabolite_MAE"][met], atol=1e-15),
        f"{out.name}/Q{repeat}/{arm}: {met}",
    )
  require(
      sha256(official_path) == receipt["official_JSON_sha256"],
      f"{out.name}/Q{repeat}/{arm}: official hash",
  )
  require(
      sha256(folder / "model.keras") == completion["model_sha256"],
      f"{out.name}/Q{repeat}/{arm}: model hash",
  )
  block = cfg["block"]
  require(
      completion["seed"] == block["quantifier_initialisation_seeds"][repeat - 1],
      f"{out.name}/Q{repeat}/{arm}: initialisation seed",
  )
  require(
      completion["shuffle_seed"] == block["quantifier_shuffle_seeds"][repeat - 1],
      f"{out.name}/Q{repeat}/{arm}: shuffle seed",
  )
  if repeat >= 3:
    initial = read(out / f"Q{repeat}_initial_weights.json")
    require(
        completion["initial_sha256"] == initial["sha256"],
        f"{out.name}/Q{repeat}/{arm}: initial weights",
    )
  return {
      "run": f"{out.name}/Q{repeat}/{arm}",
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


def check_close(actual: float, expected: float, label: str, differences: list[float]) -> None:
  difference = abs(float(actual) - float(expected))
  differences.append(difference)
  require(difference <= 1e-15, f"summary mismatch {label}: {difference}")


def main(root: Path) -> None:
  root = root.resolve()
  queue = read(root / "queue_status.json")
  summary_path = root / "ten_seed_summary.json"
  summary = read(summary_path)
  require(queue["status"] == "COMPLETE_PENDING_INDEPENDENT_AUDIT", "queue not ready")
  require(sha256(summary_path) == queue["summary_sha256"], "summary hash")
  require(summary["status"] == "RSH_QUANTIFIER_TEN_SEED_SUMMARY_COMPLETE", "summary status")

  all_results: dict[str, dict[str, list[dict]]] = {}
  shared_hashes = {}
  structure = {}
  differences: list[float] = []
  initial_hashes = {}
  for block_index in range(1, 4):
    block_id = f"block{block_index:02d}"
    out = root / block_id
    cfg = read(out / "launch.json")
    acceptance = read(out / "suite_export_acceptance.json")
    require(cfg["status"] == "RSH_QUANTIFIER_SEED_SPREAD_BLOCK_FROZEN", "launch status")
    require(acceptance["status"] == "RSH_QUANTIFIER_SEED_SPREAD_BANKS_ACCEPTED", "bank status")
    require(read(out / "status.json")["status"] == "BLOCK_COMPLETE", "block status")
    for group in ("source_sha256", "input_sha256"):
      for path, digest in cfg[group].items():
        require(sha256(path) == digest, f"{block_id}: changed {group} {path}")
    for name, digest in acceptance["artifact_sha256"].items():
      require(sha256(out / "banks" / name) == digest, f"{block_id}: bank {name}")
    with np.load(out / "membership_labels.npz") as membership:
      train = np.asarray(membership["train"])
      validation = np.asarray(membership["validation"])
    require(len(train) == 8000 and len(validation) == 2000, f"{block_id}: membership")
    with np.load(out / "benchmark_native.npz") as benchmark:
      require(benchmark["pairs"].shape[0] == 144, f"{block_id}: benchmark rows")
      require(benchmark["reference"].shape == (144, 5), f"{block_id}: benchmark targets")
    o_bank = np.load(out / "banks/O_input.npy", mmap_mode="r")
    d_bank = np.load(out / "banks/D_input.npy", mmap_mode="r")
    require(o_bank.shape == d_bank.shape == (10000, 2, 2, 2048), f"{block_id}: bank shape")
    off_max = 0.0
    for start in range(0, 10000, 256):
      stop = min(start + 256, 10000)
      off_max = max(off_max, float(np.max(np.abs(o_bank[start:stop, 0] - d_bank[start:stop, 0]))))
    require(off_max == 0.0, f"{block_id}: D/O OFF")
    structure[block_id] = {
        "rows": 10000,
        "membership": "8000/2000",
        "target_length": 2048,
        "benchmark_rows": 144,
        "D_vs_O_OFF_max_difference": off_max,
    }
    shared_hashes[block_id] = {
        "membership": sha256(out / "membership_labels.npz"),
        "benchmark": sha256(out / "benchmark_native.npz"),
        **{name: sha256(out / "banks" / name) for name in acceptance["artifact_sha256"]},
    }

    all_results[block_id] = {}
    for repeat in range(1, 11):
      hashes = []
      for arm in ARMS:
        result = audit_cell(out, cfg, arm, repeat)
        all_results[block_id].setdefault(arm, []).append(result)
        hashes.append(result["initial_weights_sha256"])
      require(len(set(hashes)) == 1, f"{block_id}/Q{repeat}: unmatched initial weights")
      initial_hashes[f"{block_id}/Q{repeat}"] = hashes[0]

  for arm in ARMS:
    block_totals = []
    block_met = {met: [] for met in METABOLITES}
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      results = all_results[block_id][arm]
      totals = [row["official_5met_MAE"] for row in results]
      expected_block = summary["rows"][arm]["blocks"][block_id]
      require(np.allclose(totals, expected_block["five_metabolite_MAE"]["values"], atol=1e-15, rtol=0), f"{block_id}/{arm}: values")
      check_close(np.mean(totals), expected_block["five_metabolite_MAE"]["mean"], f"{block_id}/{arm}/mean", differences)
      check_close(np.std(totals, ddof=1), expected_block["five_metabolite_MAE"]["sample_SD"], f"{block_id}/{arm}/sd", differences)
      block_totals.append(float(np.mean(totals)))
      for met in METABOLITES:
        values = [row["per_metabolite_MAE"][met] for row in results]
        expected_met = expected_block["per_metabolite"][met]
        require(np.allclose(values, expected_met["values"], atol=1e-15, rtol=0), f"{block_id}/{arm}/{met}: values")
        check_close(np.mean(values), expected_met["mean"], f"{block_id}/{arm}/{met}/mean", differences)
        check_close(np.std(values, ddof=1), expected_met["sample_SD"], f"{block_id}/{arm}/{met}/sd", differences)
        block_met[met].append(float(np.mean(values)))
    expected_arm = summary["rows"][arm]
    check_close(np.mean(block_totals), expected_arm["official_5met_MAE"]["mean"], f"{arm}/aggregate", differences)
    check_close(np.std(block_totals, ddof=1), expected_arm["official_5met_MAE"]["sample_SD_across_blocks"], f"{arm}/block_sd", differences)
    for met in METABOLITES:
      check_close(np.mean(block_met[met]), expected_arm["per_metabolite"][met]["mean"], f"{arm}/{met}/aggregate", differences)
      check_close(np.std(block_met[met], ddof=1), expected_arm["per_metabolite"][met]["sample_SD_across_blocks"], f"{arm}/{met}/block_sd", differences)

  comparison_recompute = {}
  for left, right in COMPARISONS:
    block_means = []
    block_seed_sds = []
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      deltas = [
          a["official_5met_MAE"] - b["official_5met_MAE"]
          for a, b in zip(all_results[block_id][left], all_results[block_id][right])
      ]
      block_means.append(float(np.mean(deltas)))
      block_seed_sds.append(float(np.std(deltas, ddof=1)))
    key = f"{left}-{right}"
    expected = summary["matched_comparisons"][key]
    require(np.allclose(block_means, expected["block_mean_differences"], atol=1e-15, rtol=0), f"{key}: block means")
    check_close(np.mean(block_means), expected["mean_difference"], f"{key}/mean", differences)
    check_close(np.std(block_means, ddof=1), expected["sample_SD_across_block_mean_differences"], f"{key}/block_sd", differences)
    pooled = float(np.sqrt(np.mean(np.square(block_seed_sds))))
    check_close(pooled, expected["pooled_within_block_paired_seed_SD"], f"{key}/seed_sd", differences)
    comparison_recompute[key] = {
        "block_mean_differences": block_means,
        "mean_difference": float(np.mean(block_means)),
        "sample_SD_across_blocks": float(np.std(block_means, ddof=1)),
        "pooled_within_block_paired_seed_SD": pooled,
    }

  comparison_table = []
  for arm in ARMS:
    cells = [row for block in all_results.values() for row in block[arm]]
    validation = np.asarray([row["SIM_validation_Q_MAE"] for row in cells])
    training = np.asarray([row["train_Q_MAE"] for row in cells])
    epochs = [row["best_epoch"] for row in cells]
    comparison_table.append({
        "run_name": arm,
        "config": summary["rows"][arm]["condition"],
        "best_epoch_range": [int(min(epochs)), int(max(epochs))],
        "train_Q_MAE_mean": float(training.mean()),
        "SIM_validation_Q_MAE_mean": float(validation.mean()),
        "official_5met_MAE_mean": summary["rows"][arm]["official_5met_MAE"]["mean"],
        "conclusion": "fair matched 3-block x 10-Q comparison",
    })

  report = {
      "status": "RSH_QUANTIFIER_TEN_SEED_INDEPENDENT_AUDIT_PASS",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "metric_recomputation_max_abs_difference": float(max(differences, default=0.0)),
      "audited_cells": 120,
      "new_cells": 96,
      "reused_cells": 24,
      "comparability": {
          "verdict": "fair matched comparison within the accepted original-RSH protocol",
          "same_rows": 10000,
          "same_membership": "8000/2000 within block",
          "same_target_length": 2048,
          "same_CAEQ_architecture_and_loss": True,
          "matched_initialisation_and_shuffle_seeds_within_block_repeat": True,
          "same_official_benchmark_rows": 144,
          "same_normalisation": "max",
          "replication": "three upstream blocks; ten nested CAEQ seeds per arm and block",
          "scope_boundary": "original-RSH banks only; not directly pooled with the later clean-input protocol",
      },
      "structure": structure,
      "shared_hashes": shared_hashes,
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
  (root / "queue_status.json").write_text(json.dumps(queue, indent=2) + "\n")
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
