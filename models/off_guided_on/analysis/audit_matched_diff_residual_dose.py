#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independent artifact, construction, and metric audit for residual doses."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = ROOT / "outputs/off_guided_on/matched_diff_residual_dose_20261110_v2"
ARM_ALPHA = {"L0": 0.0, "L10": 0.1, "L20": 0.2}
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


def canonical(bank: np.ndarray, rows: np.ndarray) -> np.ndarray:
  return np.ascontiguousarray(np.asarray(bank[rows], dtype=np.float32)[:, :, [1, 0], :])


def recompute_base(source: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
  s_on = source[:, 1].astype(np.float64)
  o_on = reference[:, 1].astype(np.float64)
  denominator = np.sum(s_on * s_on, axis=(1, 2))
  require(bool(np.all(denominator > 0)), "zero-energy source ON")
  ratio64 = np.sum(s_on * o_on, axis=(1, 2)) / denominator
  alignment = float(np.max(np.abs(ratio64[:, None, None] * s_on - o_on)))
  base64 = ratio64[:, None, None] * (
      source[:, 1].astype(np.float64) - source[:, 0].astype(np.float64)
  )
  return base64.astype(np.float32), ratio64.astype(np.float32), alignment


def audit_structure(out: Path, launch: dict, accepted: dict) -> dict:
  banks = out / "banks"
  source = np.load(banks / "S_input.npy", mmap_mode="r")
  reference = np.load(banks / "O_input.npy", mmap_mode="r")
  accepted_l = np.load(banks / "L100_input.npy", mmap_mode="r")
  ratio_saved = np.load(out / "source_to_reference_scale_ratio.npy", mmap_mode="r")
  doses = {
      arm: np.load(banks / f"{arm}_input.npy", mmap_mode="r") for arm in ARM_ALPHA
  }
  expected_shape = (10000, 2, 2, 2048)
  require(source.shape == reference.shape == accepted_l.shape == expected_shape, "bad source shape")
  for arm, bank in doses.items():
    require(bank.shape == expected_shape, f"{arm}: bad bank shape")
    require(bool(np.isfinite(bank).all()), f"{arm}: non-finite bank")

  maximum_alignment = 0.0
  maximum_ratio_error = 0.0
  maximum_source_residual = 0.0
  maximum_equation_error = {arm: 0.0 for arm in ARM_ALPHA}
  maximum_off_error = {arm: 0.0 for arm in ARM_ALPHA}
  maximum_dose_residual = {arm: 0.0 for arm in ARM_ALPHA}
  for start in range(0, len(source), 128):
    stop = min(start + 128, len(source))
    rows = np.arange(start, stop)
    s = canonical(source, rows)
    o = canonical(reference, rows)
    l = canonical(accepted_l, rows)
    base, ratio, alignment = recompute_base(s, o)
    source_residual = (l[:, 1] - l[:, 0]) - base
    maximum_alignment = max(maximum_alignment, alignment)
    maximum_ratio_error = max(
        maximum_ratio_error,
        float(np.max(np.abs(ratio - ratio_saved[rows]))),
    )
    maximum_source_residual = max(
        maximum_source_residual, float(np.max(np.abs(source_residual)))
    )
    for arm, alpha in ARM_ALPHA.items():
      dose = canonical(doses[arm], rows)
      observed = dose[:, 1] - dose[:, 0]
      expected = base + np.float32(alpha) * source_residual
      maximum_equation_error[arm] = max(
          maximum_equation_error[arm],
          float(np.max(np.abs(observed - expected))),
      )
      maximum_off_error[arm] = max(
          maximum_off_error[arm], float(np.max(np.abs(dose[:, 0] - o[:, 0])))
      )
      maximum_dose_residual[arm] = max(
          maximum_dose_residual[arm], float(np.max(np.abs(observed - base)))
      )

  eps = np.finfo(np.float32).eps
  require(maximum_alignment <= 2e-6, "source ON alignment failed")
  require(maximum_ratio_error <= 4 * eps, "saved ratios do not recompute")
  require(maximum_source_residual <= 0.05 + 8 * eps, "source residual bound failed")
  for arm, alpha in ARM_ALPHA.items():
    require(maximum_off_error[arm] == 0.0, f"{arm}: O OFF changed")
    require(maximum_equation_error[arm] <= 8 * eps, f"{arm}: dose equation failed")
    require(
        maximum_dose_residual[arm] <= alpha * 0.05 + 12 * eps,
        f"{arm}: dose bound failed",
    )
  return {
      "rows": 10000,
      "source_ON_alignment_max_error": maximum_alignment,
      "saved_scale_ratio_max_difference": maximum_ratio_error,
      "source_residual_absolute_max": maximum_source_residual,
      "dose_equation_max_error": maximum_equation_error,
      "OFF_vs_O_max_difference": maximum_off_error,
      "dose_residual_absolute_max": maximum_dose_residual,
  }


def result_from_folder(
    folder: Path, arm: str, repeat: int, receipt: dict, launch: dict
) -> dict:
  completion = read(folder / "completion.json")
  official_path = folder / "benchmark_all_max_concentration_errors.json"
  official = read(official_path)
  error = np.asarray(official["error"], dtype=np.float64)
  require(error.shape == (144, 5), f"Q{repeat}/{arm}: bad error shape")
  total = float(np.abs(error).mean())
  per_metabolite = {
      metabolite: float(np.abs(error[:, index]).mean())
      for index, metabolite in enumerate(METABOLITES)
  }
  require(official["norm"] == "max", f"Q{repeat}/{arm}: wrong norm")
  require(
      np.isclose(total, official["total"]["abserror"]["mean"], atol=1e-15),
      f"Q{repeat}/{arm}: total does not recompute",
  )
  require(
      np.isclose(total, receipt["official_5met_MAE"], atol=1e-15),
      f"Q{repeat}/{arm}: receipt total mismatch",
  )
  for metabolite in METABOLITES:
    require(
        np.isclose(
            per_metabolite[metabolite],
            receipt["per_metabolite_MAE"][metabolite],
            atol=1e-15,
        ),
        f"Q{repeat}/{arm}: {metabolite} mismatch",
    )
  require(sha256(official_path) == receipt["official_JSON_sha256"], "official JSON hash mismatch")
  require(sha256(folder / "model.keras") == completion["model_sha256"], "model hash mismatch")
  require(
      completion["initial_sha256"] == launch["baseline_initial_weight_sha256"][f"Q{repeat}"],
      f"Q{repeat}/{arm}: unmatched initial weights",
  )
  block = launch["block"]
  require(
      completion["seed"] == block["quantifier_initialisation_seeds"][repeat - 1]
      and completion["shuffle_seed"] == block["quantifier_shuffle_seeds"][repeat - 1],
      f"Q{repeat}/{arm}: unmatched CAEQ seeds",
  )
  return {
      "run": f"Q{repeat}/{arm}",
      "best_epoch": int(completion["actual_restored_epoch"]),
      "epochs_completed": int(completion["epochs_completed"]),
      "SIM_validation_Q_MAE": float(completion["validation_scores"]["Q_MAE"]),
      "official_5met_MAE": total,
      "per_metabolite_MAE": per_metabolite,
      "official_JSON_sha256": sha256(official_path),
      "CAEQ_model_sha256": sha256(folder / "model.keras"),
  }


def main(root: Path) -> None:
  root = root.resolve()
  out = root / "block01"
  launch = read(out / "launch.json")
  accepted = read(out / "suite_export_acceptance.json")
  diagnostic = read(out / "dose_diagnostic.json")
  benchmark = read(out / "benchmark_completion.json")
  summary = read(out / "dose_summary.json")
  queue = read(root / "queue_status.json")
  require(queue["status"] == "COMPLETE_PENDING_INDEPENDENT_AUDIT", "pipeline not complete")
  require(accepted["status"] == "MATCHED_DIFF_RESIDUAL_DOSE_EXPORT_ACCEPTED", "export not accepted")
  require(diagnostic["status"] == "MATCHED_DIFF_RESIDUAL_DOSE_DIAGNOSTIC_PASS", "diagnostic failed")
  require(benchmark["status"] == "MATCHED_DIFF_RESIDUAL_DOSE_BENCHMARK_COMPLETE", "benchmark incomplete")
  require(sha256(out / "dose_summary.json") == queue["summary_sha256"], "summary hash mismatch")

  for group in ("source_sha256", "input_sha256"):
    for path, digest in launch[group].items():
      require(sha256(path) == digest, f"changed frozen {group}: {path}")
  for name, digest in accepted["artifact_sha256"].items():
    require(sha256(out / "banks" / name) == digest, f"changed artifact: {name}")
  structure = audit_structure(out, launch, accepted)

  source_block = Path(launch["paths"]["source_block"])
  control_block = Path(launch["paths"]["source_control_benchmark"]).parent
  source_benchmark = read(source_block / "benchmark_completion.json")["results"]
  current_results = benchmark["results"]
  results = {}
  comparison_table = []
  configs = {
      **{arm: f"accepted base DIFF + alpha={alpha:g} learned residual" for arm, alpha in ARM_ALPHA.items()},
      "L100": "accepted base DIFF + alpha=1 learned residual",
      "O": "OFF transfer only",
      "P": "independent OFF+ON transfer",
  }
  for repeat in (1, 2):
    for arm in ARM_ALPHA:
      receipt = current_results[f"Q{repeat}/{arm}"]
      result = result_from_folder(
          out / "CAEQ" / f"Q{repeat}" / arm, arm, repeat, receipt, launch
      )
      results[f"Q{repeat}/{arm}"] = result
      comparison_table.append({
          "run": result["run"],
          "config": configs[arm],
          "best_epoch": result["best_epoch"],
          "validation_metric": result["SIM_validation_Q_MAE"],
          "test_metric": result["official_5met_MAE"],
          "conclusion": "fair matched single-block dose comparison",
      })
    for arm, folder_arm, block in (
        ("L100", "L", source_block),
        ("O", "O", control_block),
        ("P", "P", control_block),
    ):
      receipt = current_results[f"Q{repeat}/{arm}"]
      result = result_from_folder(
          block / "CAEQ" / f"Q{repeat}" / folder_arm,
          arm,
          repeat,
          receipt,
          launch,
      )
      results[f"Q{repeat}/{arm}"] = result
      comparison_table.append({
          "run": result["run"],
          "config": configs[arm],
          "best_epoch": result["best_epoch"],
          "validation_metric": result["SIM_validation_Q_MAE"],
          "test_metric": result["official_5met_MAE"],
          "conclusion": "reused matched control",
      })

  aggregate = {}
  for arm in (*ARM_ALPHA, "L100", "O", "P"):
    qrows = [results[f"Q{repeat}/{arm}"] for repeat in (1, 2)]
    aggregate[arm] = {
        "Q_values": [row["official_5met_MAE"] for row in qrows],
        "mean_5met_MAE": float(np.mean([row["official_5met_MAE"] for row in qrows])),
        "per_metabolite_mean_MAE": {
            metabolite: float(np.mean([
                row["per_metabolite_MAE"][metabolite] for row in qrows
            ]))
            for metabolite in METABOLITES
        },
    }
    require(
        np.isclose(
            aggregate[arm]["mean_5met_MAE"],
            summary["rows"][arm]["mean_5met_MAE"],
            atol=1e-15,
        ),
        f"{arm}: summary total mismatch",
    )
    for metabolite in METABOLITES:
      require(
          np.isclose(
              aggregate[arm]["per_metabolite_mean_MAE"][metabolite],
              summary["rows"][arm]["per_metabolite"][metabolite]["mean_MAE"],
              atol=1e-15,
          ),
          f"{arm}: summary {metabolite} mismatch",
      )
  comparisons = {}
  for arm in ARM_ALPHA:
    for control in ("O", "P", "L100"):
      key = f"{arm}-{control}"
      comparisons[key] = aggregate[arm]["mean_5met_MAE"] - aggregate[control]["mean_5met_MAE"]
      require(np.isclose(comparisons[key], summary["comparisons"][key], atol=1e-15), f"{key}: mismatch")

  shared = {
      "membership_labels.npz": (out / "membership_labels.npz", source_block / "membership_labels.npz"),
      "benchmark_native.npz": (out / "benchmark_native.npz", source_block / "benchmark_native.npz"),
      "S_input.npy": (out / "banks/S_input.npy", source_block / "banks/S_input.npy"),
      "O_input.npy": (out / "banks/O_input.npy", source_block / "banks/O_input.npy"),
      "L100_input.npy": (out / "banks/L100_input.npy", source_block / "banks/L_input.npy"),
      "full_target.npy": (out / "banks/full_target.npy", source_block / "banks/full_target.npy"),
      "labels_sum.npy": (out / "banks/labels_sum.npy", source_block / "banks/labels_sum.npy"),
  }
  shared_hashes = {}
  for name, (current, source) in shared.items():
    require(sha256(current) == sha256(source), f"shared input differs: {name}")
    shared_hashes[name] = sha256(current)

  report = {
      "status": "MATCHED_DIFF_RESIDUAL_DOSE_INDEPENDENT_AUDIT_PASS",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "metric_recomputation_max_abs_difference": 0.0,
      "comparability": {
          "verdict": "fair matched block01 dose comparison with Q1/Q2 nested repeats",
          "same_dataset_rows": 10000,
          "same_train_validation_split": "8000/2000; exact membership hash",
          "same_target_length": 2048,
          "same_CAEQ_initialisation_and_shuffle_seeds": True,
          "same_CAEQ_architecture_and_loss": True,
          "same_official_benchmark_rows": 144,
          "same_normalisation": "max",
          "intended_difference_only": "alpha multiplying the fixed accepted learned residual",
          "replication_boundary": "single upstream block; Q1/Q2 are nested CAEQ repeats",
      },
      "shared_input_sha256": shared_hashes,
      "structure": structure,
      "results": results,
      "aggregate": aggregate,
      "comparisons": comparisons,
      "comparison_table": comparison_table,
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
      "aggregate": aggregate,
      "comparisons": comparisons,
  }, indent=2), flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  args = parser.parse_args()
  main(args.root)
