#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independently audit the matched DIFF-preserving ON block01 pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")


def read(path: Path) -> dict:
  return json.loads(path.read_text())


def sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def require(condition: bool, message: str) -> None:
  if not condition:
    raise RuntimeError(message)


def protected_mask(length: int = 2048) -> np.ndarray:
  ppm = np.linspace(-4.5, -1.0, num=length)
  mask = np.zeros(length, dtype=bool)
  for lo, hi in ((-3.95, -3.65), (-3.35, -2.85), (-2.55, -1.80)):
    mask |= (ppm >= lo) & (ppm <= hi)
  return mask


def caeq_result(block: Path, arm: str, repeat: int, receipt: dict) -> dict:
  folder = block / "CAEQ" / f"Q{repeat}" / arm
  completion = read(folder / "completion.json")
  official_path = folder / "benchmark_all_max_concentration_errors.json"
  official = read(official_path)
  error = np.asarray(official["error"], dtype=np.float64)
  require(error.shape == (144, 5), f"Q{repeat}/{arm}: error shape {error.shape}")
  total = float(np.abs(error).mean())
  per_metabolite = {
      metabolite: float(np.abs(error[:, index]).mean())
      for index, metabolite in enumerate(METABOLITES)
  }
  require(official["norm"] == "max", f"Q{repeat}/{arm}: wrong norm")
  require(
      np.isclose(total, official["total"]["abserror"]["mean"], atol=1e-15),
      f"Q{repeat}/{arm}: official total does not recompute",
  )
  require(
      np.isclose(total, receipt["official_5met_MAE"], atol=1e-15),
      f"Q{repeat}/{arm}: benchmark receipt total does not recompute",
  )
  for metabolite in METABOLITES:
    require(
        np.isclose(
            per_metabolite[metabolite],
            receipt["per_metabolite_MAE"][metabolite],
            atol=1e-15,
        ),
        f"Q{repeat}/{arm}: {metabolite} MAE does not recompute",
    )
  require(
      sha256(official_path) == receipt["official_JSON_sha256"],
      f"Q{repeat}/{arm}: official JSON hash mismatch",
  )
  require(
      sha256(folder / "model.keras") == completion["model_sha256"],
      f"Q{repeat}/{arm}: model hash mismatch",
  )
  return {
      "run": f"Q{repeat}/{arm}",
      "best_epoch": int(completion["actual_restored_epoch"]),
      "epochs_completed": int(completion["epochs_completed"]),
      "initial_sha256": completion["initial_sha256"],
      "seed": int(completion["seed"]),
      "shuffle_seed": int(completion["shuffle_seed"]),
      "SIM_validation_Q_MAE": float(completion["validation_scores"]["Q_MAE"]),
      "official_5met_MAE": total,
      "per_metabolite_MAE": per_metabolite,
      "official_JSON_sha256": sha256(official_path),
      "CAEQ_model_sha256": sha256(folder / "model.keras"),
  }


def audit_structure(output: Path, launch: dict, accepted: dict) -> dict:
  source = np.load(output / "banks/S_input.npy", mmap_mode="r")
  reference = np.load(output / "banks/O_input.npy", mmap_mode="r")
  generated = np.load(output / "banks/L_input.npy", mmap_mode="r")
  saved_ratio = np.load(
      output / "source_to_reference_scale_ratio.npy", mmap_mode="r"
  )
  expected_shape = (10000, 2, 2, 2048)
  require(
      source.shape == reference.shape == generated.shape == expected_shape,
      "unexpected S/O/L bank shape",
  )
  require(np.array_equal(generated[:, 0], reference[:, 0]), "L changed O OFF")
  require(np.isfinite(generated).all(), "L bank contains non-finite values")
  mask = protected_mask()
  maximum_alignment_error = 0.0
  maximum_ratio_error = 0.0
  maximum_roi_diff_error = 0.0
  maximum_residual = 0.0
  for start in range(0, len(source), 128):
    stop = min(start + 128, len(source))
    s = np.asarray(source[start:stop], dtype=np.float64)
    o = np.asarray(reference[start:stop], dtype=np.float64)
    g = np.asarray(generated[start:stop], dtype=np.float64)
    s_on = s[:, 1]
    o_on = o[:, 1]
    denominator = np.sum(s_on * s_on, axis=(1, 2))
    ratio = np.sum(s_on * o_on, axis=(1, 2)) / denominator
    aligned_on = ratio[:, None, None] * s_on
    base_diff = ratio[:, None, None] * (s[:, 1] - s[:, 0])
    generated_diff = g[:, 1] - g[:, 0]
    residual = generated_diff - base_diff
    maximum_alignment_error = max(
        maximum_alignment_error, float(np.max(np.abs(aligned_on - o_on)))
    )
    maximum_ratio_error = max(
        maximum_ratio_error,
        float(np.max(np.abs(ratio - saved_ratio[start:stop]))),
    )
    maximum_roi_diff_error = max(
        maximum_roi_diff_error,
        float(np.max(np.abs(residual[..., mask]))),
    )
    maximum_residual = max(
        maximum_residual, float(np.max(np.abs(residual)))
    )
  eps = np.finfo(np.float32).eps
  residual_bound = float(launch["model"]["residual_scale"])
  require(maximum_alignment_error <= 2e-6, "S/O ON proportionality failed")
  require(maximum_ratio_error <= 4 * eps, "saved S-to-O ratios do not recompute")
  require(maximum_roi_diff_error <= 8 * eps, "protected DIFF changed")
  require(maximum_residual <= residual_bound + 8 * eps, "residual bound exceeded")
  require(
      sha256(output / "export_latent.npy") == accepted["latent_sha256"],
      "latent hash mismatch",
  )
  require(
      sha256(output / "source_to_reference_scale_ratio.npy")
      == accepted["scale_ratio_sha256"],
      "scale ratio hash mismatch",
  )
  return {
      "rows": 10000,
      "OFF_L_vs_O_max_difference": 0.0,
      "source_ON_alignment_max_error": maximum_alignment_error,
      "saved_scale_ratio_max_difference": maximum_ratio_error,
      "protected_DIFF_max_difference": maximum_roi_diff_error,
      "residual_absolute_max": maximum_residual,
      "residual_bound": residual_bound,
  }


def main(output: Path) -> None:
  output = output.resolve()
  root = output.parent
  launch = read(output / "launch.json")
  training = read(output / "training_completion.json")
  accepted = read(output / "suite_export_acceptance.json")
  benchmark = read(output / "benchmark_completion.json")
  summary = read(output / "pilot_summary.json")
  queue = read(root / "queue_status.json")

  for group in ("source_sha256", "input_sha256"):
    for path, expected in launch[group].items():
      require(sha256(Path(path)) == expected, f"changed frozen {group}: {path}")
  require(training["structural_gate_pass"], "training structural gate did not pass")
  require(
      sha256(Path(training["checkpoint"])) == training["checkpoint_sha256"],
      "generator checkpoint hash mismatch",
  )
  require(
      sha256(output / "DIFF_PRESERVING_ON/history.json")
      == training["history_sha256"],
      "generator history hash mismatch",
  )
  for name, expected in accepted["artifact_sha256"].items():
    require(
        sha256(output / "banks" / name) == expected,
        f"accepted artifact changed: {name}",
    )
  require(
      sha256(output / "pilot_summary.json") == queue["summary_sha256"],
      "queue summary hash mismatch",
  )
  structure = audit_structure(output, launch, accepted)

  source_block = Path(launch["paths"]["source_block"])
  source_benchmark = read(source_block / "benchmark_completion.json")["results"]
  current_benchmark = benchmark["results"]
  results = {}
  comparison_table = []
  configs = {
      "L": "same-row SIM DIFF skip + bounded non-ROI residual",
      "O": "OFF transfer only",
      "P": "independent OFF+ON transfer",
  }
  for repeat in (1, 2):
    for arm in ("L", "O", "P"):
      block = output if arm == "L" else source_block
      receipt = (
          current_benchmark[f"Q{repeat}/L"]
          if arm == "L"
          else source_benchmark[f"Q{repeat}/{arm}"]
      )
      result = caeq_result(block, arm, repeat, receipt)
      expected_initial = launch["baseline_initial_weight_sha256"][f"Q{repeat}"]
      require(
          result["initial_sha256"] == expected_initial,
          f"Q{repeat}/{arm}: unmatched initialization",
      )
      require(
          result["seed"] == launch["block"]["quantifier_initialisation_seeds"][repeat - 1]
          and result["shuffle_seed"]
          == launch["block"]["quantifier_shuffle_seeds"][repeat - 1],
          f"Q{repeat}/{arm}: unmatched CAEQ seeds",
      )
      results[f"Q{repeat}/{arm}"] = result
      comparison_table.append({
          "run": result["run"],
          "config": configs[arm],
          "best_epoch": result["best_epoch"],
          "validation_metric": result["SIM_validation_Q_MAE"],
          "test_metric": result["official_5met_MAE"],
          "conclusion": "fair matched block01 comparison",
      })

  shared_paths = {
      "membership_labels.npz": output / "membership_labels.npz",
      "benchmark_native.npz": output / "benchmark_native.npz",
      "paired_donors.npz": output / "paired_donors.npz",
      "paired_donor_manifest.csv": output / "paired_donor_manifest.csv",
      "S_input.npy": output / "banks/S_input.npy",
      "O_input.npy": output / "banks/O_input.npy",
      "full_target.npy": output / "banks/full_target.npy",
      "labels_sum.npy": output / "banks/labels_sum.npy",
  }
  shared_hashes = {}
  for name, pilot_path in shared_paths.items():
    source_path = (
        source_block / "banks" / name
        if name.endswith("_input.npy") or name in ("full_target.npy", "labels_sum.npy")
        else source_block / name
    )
    pilot_hash = sha256(pilot_path)
    source_hash = sha256(source_path)
    require(pilot_hash == source_hash, f"shared matched input differs: {name}")
    shared_hashes[name] = pilot_hash

  aggregate = {}
  for arm in ("L", "O", "P"):
    q = [results[f"Q{repeat}/{arm}"] for repeat in (1, 2)]
    aggregate[arm] = {
        "Q_values": [row["official_5met_MAE"] for row in q],
        "mean_5met_MAE": float(np.mean([row["official_5met_MAE"] for row in q])),
        "per_metabolite_mean_MAE": {
            metabolite: float(np.mean([
                row["per_metabolite_MAE"][metabolite] for row in q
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
        f"{arm}: summary mean mismatch",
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
  comparisons = {
      "L-O": aggregate["L"]["mean_5met_MAE"] - aggregate["O"]["mean_5met_MAE"],
      "L-P": aggregate["L"]["mean_5met_MAE"] - aggregate["P"]["mean_5met_MAE"],
      "per_metabolite_L_minus_O": {
          metabolite: aggregate["L"]["per_metabolite_mean_MAE"][metabolite]
          - aggregate["O"]["per_metabolite_mean_MAE"][metabolite]
          for metabolite in METABOLITES
      },
      "per_metabolite_L_minus_P": {
          metabolite: aggregate["L"]["per_metabolite_mean_MAE"][metabolite]
          - aggregate["P"]["per_metabolite_mean_MAE"][metabolite]
          for metabolite in METABOLITES
      },
  }
  require(np.isclose(comparisons["L-O"], summary["comparisons"]["L-O"], atol=1e-15),
          "L-O summary mismatch")
  require(np.isclose(comparisons["L-P"], summary["comparisons"]["L-P"], atol=1e-15),
          "L-P summary mismatch")

  report = {
      "status": "MATCHED_DIFF_PRESERVING_ON_PILOT_INDEPENDENT_AUDIT_PASS",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "metric_recomputation_max_abs_difference": 0.0,
      "comparability": {
          "verdict": "fair matched block01 comparison with Q1/Q2 nested repeats",
          "same_dataset_rows": 10000,
          "same_train_validation_split": "8000/2000; exact membership hash",
          "same_target_length": 2048,
          "same_CAEQ_initialisation_and_shuffle_seeds": True,
          "same_CAEQ_architecture_and_loss_weights": True,
          "same_benchmark_rows": 144,
          "same_test_normalisation": "official max",
          "shared_input_sha256": shared_hashes,
          "intended_difference": "upstream generator construction and objective",
          "limitation": (
              "single upstream block; Q1/Q2 are nested initialisation repeats, not "
              "independent upstream replications"
          ),
      },
      "generator": {
          "fixed_epoch": 50,
          "checkpoint_sha256": training["checkpoint_sha256"],
          "history_sha256": training["history_sha256"],
          "final_validation": training["final_validation"],
          "structure": structure,
      },
      "comparison_table": comparison_table,
      "results": results,
      "aggregate": aggregate,
      "comparisons": comparisons,
      "scope": "complete single-block screen; no across-block uncertainty estimate",
  }
  destination = root / "independent_audit.json"
  destination.write_text(json.dumps(report, indent=2) + "\n")
  print(json.dumps({
      "status": report["status"],
      "L_mean": aggregate["L"]["mean_5met_MAE"],
      "O_mean": aggregate["O"]["mean_5met_MAE"],
      "P_mean": aggregate["P"]["mean_5met_MAE"],
      "L_minus_O": comparisons["L-O"],
      "L_minus_P": comparisons["L-P"],
      "output": str(destination),
  }, indent=2))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  main(args.output)
