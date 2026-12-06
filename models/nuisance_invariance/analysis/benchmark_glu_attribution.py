# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Localize a paired benchmark Glu trade-off by sequence and label stratum."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np


ARMS = ("standard_noisy_erm", "randomized_erm")
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
PRIMARY_METABOLITES = ("Cr", "GABA", "Gln", "Glu")


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def parse_quantification_csv(path: str | Path) -> list[dict[str, object]]:
  """Parse MRSNet's block-form quantification CSV into one row per spectrum."""

  rows: list[dict[str, object]] = []
  current: dict[str, object] | None = None
  with Path(path).open(newline="", encoding="utf-8-sig") as handle:
    for csv_row in csv.reader(handle):
      if not csv_row:
        continue
      if csv_row[0].startswith("Spectrum: "):
        if current is not None:
          rows.append(current)
        spectrum = csv_row[0].removeprefix("Spectrum: ").rstrip("/")
        current = {"spectrum": spectrum, "predicted": {}, "actual": {}}
      elif current is not None and csv_row[0] in METABOLITES and len(csv_row) >= 4:
        metabolite = csv_row[0]
        current["predicted"][metabolite] = float(csv_row[1])
        current["actual"][metabolite] = float(csv_row[2])
  if current is not None:
    rows.append(current)
  for row in rows:
    missing = set(METABOLITES) - set(row["predicted"])
    if missing:
      raise ValueError(f"Missing metabolites {sorted(missing)} in {path}: {row['spectrum']}")
  if not rows:
    raise ValueError(f"No spectrum blocks found in {path}")
  return rows


def _sequence_from_path(path: Path) -> str:
  suffix = "_max_quantify.csv"
  if not path.name.endswith(suffix):
    raise ValueError(f"Unexpected benchmark filename: {path.name}")
  stem = path.name[: -len(suffix)]
  return stem.split("_MEGA_", maxsplit=1)[0]


def _load_predictions(model_root: Path, folds: int) -> tuple[list[dict[str, object]], list[Path]]:
  rows: list[dict[str, object]] = []
  source_paths: list[Path] = []
  for fold in range(folds):
    for arm in ARMS:
      arm_root = model_root / f"fold-{fold}" / arm
      paths = sorted(
        path for path in arm_root.glob("*_max_quantify.csv")
        if not path.name.startswith("benchmark_all_")
      )
      if not paths:
        raise FileNotFoundError(f"No per-sequence benchmark CSVs under {arm_root}")
      for path in paths:
        sequence = _sequence_from_path(path)
        for row in parse_quantification_csv(path):
          rows.append({**row, "fold": fold, "arm": arm, "sequence": sequence})
        source_paths.append(path)
  return rows, source_paths


def _metrics(rows: list[dict[str, object]]) -> dict[str, object]:
  if not rows:
    raise ValueError("Cannot summarize an empty row collection")
  mae = {}
  for metabolite in METABOLITES:
    values = [
      abs(float(row["predicted"][metabolite]) - float(row["actual"][metabolite]))
      for row in rows
    ]
    mae[metabolite] = float(np.mean(values))
  glx = [
    abs(
      float(row["predicted"]["Gln"]) + float(row["predicted"]["Glu"])
      - float(row["actual"]["Gln"]) - float(row["actual"]["Glu"])
    )
    for row in rows
  ]
  return {
    "n_predictions": len(rows),
    "n_unique_recipes": len({str(row["spectrum"]) for row in rows}),
    "mae_per_metabolite": mae,
    "mean4_mae": float(np.mean([mae[name] for name in PRIMARY_METABOLITES])),
    "glx_mae": float(np.mean(glx)),
  }


def _paired_summary(rows: list[dict[str, object]]) -> dict[str, object]:
  by_arm = {arm: _metrics([row for row in rows if row["arm"] == arm]) for arm in ARMS}
  standard = by_arm[ARMS[0]]
  randomized = by_arm[ARMS[1]]
  return {
    "arms": by_arm,
    "randomized_minus_standard": {
      "mae_per_metabolite": {
        metabolite: (
          randomized["mae_per_metabolite"][metabolite]
          - standard["mae_per_metabolite"][metabolite]
        )
        for metabolite in METABOLITES
      },
      "mean4_mae": randomized["mean4_mae"] - standard["mean4_mae"],
      "glx_mae": randomized["glx_mae"] - standard["glx_mae"],
    },
  }


def _training_support(info_path: Path) -> dict[str, object]:
  info = joblib.load(info_path)
  metabolites = list(info["metabolites"])
  concentrations = np.asarray(
    [[row[name] for name in metabolites] for row in info["concentrations"]],
    dtype=np.float64,
  )
  concentrations /= np.maximum(concentrations.sum(axis=1, keepdims=True), 1e-12)
  indices = {name: metabolites.index(name) for name in metabolites}
  gln = concentrations[:, indices["Gln"]]
  glu = concentrations[:, indices["Glu"]]
  return {
    "info_path": str(info_path.resolve()),
    "info_sha256": _sha256(info_path),
    "samples": int(len(concentrations)),
    "exact_zero_count_by_metabolite": {
      name: int(np.count_nonzero(concentrations[:, index] == 0.0))
      for name, index in indices.items()
    },
    "gln_and_glu_both_exact_zero": int(np.count_nonzero((gln == 0.0) & (glu == 0.0))),
    "gln_and_glu_both_at_most_0p01": int(np.count_nonzero((gln <= 0.01) & (glu <= 0.01))),
    "gln_at_most_0p01": int(np.count_nonzero(gln <= 0.01)),
    "glu_at_most_0p01": int(np.count_nonzero(glu <= 0.01)),
    "sum_normalized_quantiles": {
      name: [float(value) for value in np.quantile(concentrations[:, index], [0, 0.01, 0.5, 0.99, 1])]
      for name, index in indices.items()
    },
  }


def analyse(model_root: Path, info_path: Path, folds: int) -> dict[str, object]:
  rows, source_paths = _load_predictions(model_root, folds)
  by_sequence: dict[str, object] = {}
  for sequence in sorted({str(row["sequence"]) for row in rows}):
    by_sequence[sequence] = _paired_summary([row for row in rows if row["sequence"] == sequence])

  strata = {
    "E2": [row for row in rows if row["sequence"] == "E2"],
    "not_E2": [row for row in rows if row["sequence"] != "E2"],
    "true_Glu_zero": [row for row in rows if float(row["actual"]["Glu"]) == 0.0],
    "true_Glu_positive": [row for row in rows if float(row["actual"]["Glu"]) > 0.0],
    "true_Gln_and_Glu_zero": [
      row for row in rows
      if float(row["actual"]["Gln"]) == 0.0 and float(row["actual"]["Glu"]) == 0.0
    ],
  }
  stratum_results = {name: _paired_summary(group) for name, group in strata.items()}
  overall = _paired_summary(rows)
  unique_recipes = overall["arms"][ARMS[0]]["n_unique_recipes"]
  e2_recipes = stratum_results["E2"]["arms"][ARMS[0]]["n_unique_recipes"]
  e2_glu_delta = stratum_results["E2"]["randomized_minus_standard"]["mae_per_metabolite"]["Glu"]
  not_e2_glu_delta = stratum_results["not_E2"]["randomized_minus_standard"]["mae_per_metabolite"]["Glu"]

  fold_e2 = {}
  for fold in range(folds):
    fold_e2[str(fold)] = _paired_summary(
      [row for row in strata["E2"] if int(row["fold"]) == fold]
    )["randomized_minus_standard"]["mae_per_metabolite"]["Glu"]

  e2_randomized = [
    row for row in strata["E2"] if row["arm"] == "randomized_erm"
  ]
  top_e2 = sorted(
    (
      {
        "fold": int(row["fold"]),
        "spectrum": str(row["spectrum"]),
        "predicted_Gln": float(row["predicted"]["Gln"]),
        "predicted_Glu": float(row["predicted"]["Glu"]),
        "predicted_Glx": float(row["predicted"]["Gln"]) + float(row["predicted"]["Glu"]),
      }
      for row in e2_randomized
    ),
    key=lambda row: row["predicted_Glu"],
    reverse=True,
  )[:10]

  source_hashes = {str(path.resolve()): _sha256(path) for path in source_paths}
  return {
    "schema": "nuisance-benchmark-glu-attribution-v1",
    "model_root": str(model_root.resolve()),
    "folds": folds,
    "source_csv_count": len(source_paths),
    "source_csv_sha256": source_hashes,
    "overall": overall,
    "by_sequence": by_sequence,
    "strata": stratum_results,
    "attribution": {
      "overall_Glu_delta": overall["randomized_minus_standard"]["mae_per_metabolite"]["Glu"],
      "E2_recipe_fraction": e2_recipes / unique_recipes,
      "E2_Glu_delta": e2_glu_delta,
      "E2_contribution_to_overall_Glu_delta": (e2_recipes / unique_recipes) * e2_glu_delta,
      "not_E2_Glu_delta": not_e2_glu_delta,
      "E2_fold_Glu_deltas": fold_e2,
      "interpretation": (
        "The paired Glu disadvantage is E2-specific if E2 is worse in every fold while the "
        "pooled non-E2 delta is non-positive. E2 has structural Gln=Glu=0 labels."
      ),
    },
    "training_concentration_support": _training_support(info_path),
    "top_E2_randomized_Glu_false_positives": top_e2,
  }


def _load_gate_arm(root: Path, fold: int, arm: str) -> list[dict[str, object]]:
  rows = []
  arm_root = root / f"fold-{fold}" / arm
  paths = sorted(
    path for path in arm_root.glob("*_max_quantify.csv")
    if not path.name.startswith("benchmark_all_")
  )
  if not paths:
    raise FileNotFoundError(f"No benchmark CSVs found under {arm_root}")
  for path in paths:
    sequence = _sequence_from_path(path)
    rows.extend({**row, "sequence": sequence} for row in parse_quantification_csv(path))
  return rows


def _gate_delta(candidate: dict[str, object], control: dict[str, object]) -> dict[str, object]:
  return {
    "mae_per_metabolite": {
      name: candidate["mae_per_metabolite"][name] - control["mae_per_metabolite"][name]
      for name in candidate["mae_per_metabolite"]
    },
    "mean4_mae": candidate["mean4_mae"] - control["mean4_mae"],
    "glx_mae": candidate["glx_mae"] - control["glx_mae"],
  }


def _gate_stratum(rows: dict, predicate, arms: tuple, contrast: str) -> dict:
  metrics = {arm: _metrics([row for row in rows[arm] if predicate(row)]) for arm in arms}
  return {"arms": metrics, contrast: _gate_delta(metrics[arms[1]], metrics[arms[0]])}


def summarize_gate(model_root: Path, fold: int = 0, *, gate: str) -> dict:
  """Apply the unchanged predeclared boundary or hierarchical Glx gate."""
  if gate == "boundary":
    arms = ("interior_control", "boundary_replace")
    contrast = "boundary_replace_minus_interior_control"
    schema = "boundary-support-gate-results-v1"
    decision_pass = "generate fresh-seed boundary challenge, then promote unchanged intervention to five folds"
    decision_fail = "do not sweep replacement fraction; distinguish Glx-total failure from component-allocation failure"
  elif gate == "structured-glx":
    arms = ("direct_boundary", "hierarchical_boundary")
    contrast = "hierarchical_minus_direct"
    schema = "structured-glx-gate-results-v1"
    decision_pass = "run one fresh-seed synthetic boundary challenge before five-fold confirmation"
    decision_fail = "close the label/output route and audit E2-specific acquisition mismatch"
  else:
    raise ValueError(f"Unknown gate: {gate}")
  design = json.loads((model_root / "run_config.json").read_text())
  if gate == "structured-glx" and design.get("schema") != "structured-glx-gate-v1":
    raise ValueError("Run config is not a structured Glx gate")
  rows = {arm: _load_gate_arm(model_root, fold, arm) for arm in arms}
  results = {"schema": schema, "design": design,
             "overall": _gate_stratum(rows, lambda row: True, arms, contrast)}
  if gate == "structured-glx":
    results["E1"] = _gate_stratum(rows, lambda row: row["sequence"] == "E1", arms, contrast)
  results["E2"] = _gate_stratum(rows, lambda row: row["sequence"] == "E2", arms, contrast)
  results["not_E2"] = _gate_stratum(rows, lambda row: row["sequence"] != "E2", arms, contrast)
  overall_delta = results["overall"][contrast]
  e2_delta = results["E2"][contrast]
  not_e2_delta = results["not_E2"][contrast]
  thresholds = design["promotion_thresholds"]
  checks = {
    "E2_Glu": e2_delta["mae_per_metabolite"]["Glu"] <= thresholds["E2_Glu_delta_max"],
    "E2_Glx": e2_delta["glx_mae"] <= thresholds["E2_Glx_delta_max"],
    "full_4met": overall_delta["mean4_mae"] <= thresholds["full_4met_delta_max"],
    "GABA": overall_delta["mae_per_metabolite"]["GABA"] <= thresholds["GABA_delta_max"],
    "not_E2_Glu": not_e2_delta["mae_per_metabolite"]["Glu"] <= thresholds["not_E2_Glu_delta_max"],
  }
  results["gate"] = {"checks": checks, "pass": all(checks.values()),
                     "decision_if_pass": decision_pass, "decision_if_fail": decision_fail}
  return results


def gate_main(gate: str) -> None:
  """Compatibility entry for the historical gate command names."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model-root", type=Path, required=True)
  parser.add_argument("--fold", type=int, default=0)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  _write_gate(args.model_root, args.fold, args.output, gate)


def _write_gate(model_root: Path, fold: int, output: Path, gate: str) -> None:
  if output.exists():
    raise FileExistsError(f"Refusing to overwrite {output}")
  results = summarize_gate(model_root, fold, gate=gate)
  contrast = ("boundary_replace_minus_interior_control" if gate == "boundary" else "hierarchical_minus_direct")
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  print(json.dumps({"gate": results["gate"], "E2_delta": results["E2"][contrast],
                    "overall_delta": results["overall"][contrast]}, indent=2))


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model-root", required=True, type=Path)
  parser.add_argument("--training-info", type=Path)
  parser.add_argument("--gate", choices=("boundary", "structured-glx"))
  parser.add_argument("--fold", type=int, default=0)
  parser.add_argument("--folds", type=int, default=5)
  parser.add_argument("--output", required=True, type=Path)
  args = parser.parse_args()
  if args.gate is None and args.training_info is None:
    parser.error("attribution requires training-info")
  if args.gate is not None and args.training_info is not None:
    parser.error("gate summaries do not consume training-info")
  return args


def main() -> None:
  args = parse_args()
  if args.gate is not None:
    _write_gate(args.model_root, args.fold, args.output, args.gate)
    return
  results = analyse(args.model_root, args.training_info, args.folds)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  if args.output.exists():
    raise FileExistsError(f"Refusing to overwrite existing result: {args.output}")
  args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  print(json.dumps(results["attribution"], indent=2, sort_keys=True))
  print(f"Saved {args.output}")


if __name__ == "__main__":
  main()
