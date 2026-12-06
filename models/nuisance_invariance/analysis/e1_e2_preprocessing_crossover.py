# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Frozen-model E1/E2 crossover across three existing preprocessing representations."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


ARMS = ("standard_noisy_erm", "randomized_erm")
SEQUENCES = ("E1", "E2")
RAW_VARIANT = "MEGA_RAW_Combi_WS_ON"
VARIANTS = (RAW_VARIANT, "MEGA_Combi_WS_ON", "Osprey_WS_ON")
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
PRIMARY_METABOLITES = ("Cr", "GABA", "Gln", "Glu")


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _input_manifest(paths: list[Path], root: Path) -> dict[str, Any]:
  entries = []
  aggregate = hashlib.sha256()
  for path in sorted(paths):
    rel = str(path.resolve().relative_to(root.resolve()))
    sha = _sha256(path)
    entries.append({"path": rel, "sha256": sha, "size": path.stat().st_size})
    aggregate.update(f"{rel}\0{sha}\n".encode())
  return {
    "root": str(root.resolve()),
    "file_count": len(entries),
    "aggregate_sha256": aggregate.hexdigest(),
    "files": entries,
  }


def _recipe_name(spectrum_id: str, recipe_folders: list[str]) -> str:
  parts = spectrum_id.rstrip("/").split("/")
  element = parts[2] if len(parts) > 2 else parts[-1]
  matches = [folder for folder in recipe_folders if element.startswith(folder)]
  if not matches:
    raise ValueError(f"Cannot map spectrum id to recipe: {spectrum_id}")
  return max(matches, key=len)


def _normalise_max(values: np.ndarray) -> np.ndarray:
  maxima = np.max(values, axis=1, keepdims=True)
  if np.any(maxima <= 0):
    raise ValueError("Cannot max-normalize a non-positive concentration vector")
  return values / maxima


def _load_export(
    benchmark_root: Path,
    sequence: str,
    variant: str,
    model_meta: dict[str, Any],
) -> dict[str, Any]:
  from mrsnet.dataset import Dataset

  variant_root = benchmark_root / sequence / variant
  recipe_folders = sorted(path.name for path in variant_root.iterdir() if path.is_dir())
  data = Dataset(sequence).load_dicoms(
    str(variant_root),
    concentrations=str(benchmark_root / sequence / "concentrations.json"),
    metabolites=list(METABOLITES),
    verbose=0,
  )
  inputs, targets = data.export(
    metabolites=list(METABOLITES),
    n_fft_pts=2048,
    high_ppm=-4.5,
    low_ppm=-1.0,
    norm=model_meta["norm"],
    acquisitions=model_meta["acquisitions"],
    datatype=model_meta["datatype"],
    verbose=0,
  )
  id_key = sorted(data.spectra[0])[0]
  recipes = [
    _recipe_name(spectrum[id_key].id, recipe_folders)
    for spectrum in data.spectra
  ]
  if len(recipes) != len(set(recipes)):
    raise ValueError(f"Duplicate recipes in {sequence}/{variant}")
  return {
    "inputs": inputs,
    "targets": _normalise_max(targets),
    "recipes": recipes,
  }


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
  if not rows:
    raise ValueError("Cannot summarize empty rows")
  errors = {
    metabolite: np.asarray([
      abs(row["predicted"][metabolite] - row["actual"][metabolite])
      for row in rows
    ])
    for metabolite in METABOLITES
  }
  glx = np.asarray([
    abs(
      row["predicted"]["Gln"] + row["predicted"]["Glu"]
      - row["actual"]["Gln"] - row["actual"]["Glu"]
    )
    for row in rows
  ])
  mae = {name: float(np.mean(values)) for name, values in errors.items()}
  return {
    "n_predictions": len(rows),
    "n_recipes": len({row["recipe"] for row in rows}),
    "mae_per_metabolite": mae,
    "mean4_mae": float(np.mean([mae[name] for name in PRIMARY_METABOLITES])),
    "glx_mae": float(np.mean(glx)),
  }


def _metric_delta(candidate: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
  return {
    "mae_per_metabolite": {
      name: candidate["mae_per_metabolite"][name] - reference["mae_per_metabolite"][name]
      for name in METABOLITES
    },
    "mean4_mae": candidate["mean4_mae"] - reference["mean4_mae"],
    "glx_mae": candidate["glx_mae"] - reference["glx_mae"],
  }


def _summarize(rows: list[dict[str, Any]], folds: int) -> dict[str, Any]:
  by_sequence: dict[str, Any] = {}
  changes: dict[str, Any] = {}
  fold_changes: dict[str, Any] = {}
  for sequence in SEQUENCES:
    by_sequence[sequence] = {}
    changes[sequence] = {}
    fold_changes[sequence] = {}
    for arm in ARMS:
      by_sequence[sequence][arm] = {}
      changes[sequence][arm] = {}
      fold_changes[sequence][arm] = {}
      for variant in VARIANTS:
        subset = [
          row for row in rows
          if row["sequence"] == sequence and row["arm"] == arm and row["variant"] == variant
        ]
        by_sequence[sequence][arm][variant] = _metrics(subset)
      raw = by_sequence[sequence][arm][RAW_VARIANT]
      for variant in VARIANTS[1:]:
        changes[sequence][arm][variant] = _metric_delta(
          by_sequence[sequence][arm][variant], raw
        )
        fold_changes[sequence][arm][variant] = {}
        for fold in range(folds):
          def fold_metric(which: str) -> dict[str, Any]:
            return _metrics([
              row for row in rows
              if row["sequence"] == sequence and row["arm"] == arm
              and row["variant"] == which and row["fold"] == fold
            ])
          fold_changes[sequence][arm][variant][str(fold)] = _metric_delta(
            fold_metric(variant), fold_metric(RAW_VARIANT)
          )

  did: dict[str, Any] = {}
  for arm in ARMS:
    did[arm] = {}
    for variant in VARIANTS[1:]:
      did[arm][variant] = {
        "mae_per_metabolite": {
          name: (
            changes["E2"][arm][variant]["mae_per_metabolite"][name]
            - changes["E1"][arm][variant]["mae_per_metabolite"][name]
          )
          for name in METABOLITES
        },
        "mean4_mae": (
          changes["E2"][arm][variant]["mean4_mae"]
          - changes["E1"][arm][variant]["mean4_mae"]
        ),
        "glx_mae": (
          changes["E2"][arm][variant]["glx_mae"]
          - changes["E1"][arm][variant]["glx_mae"]
        ),
      }

  osprey = "Osprey_WS_ON"
  primary = changes["E2"]["randomized_erm"][osprey]
  e1 = changes["E1"]["randomized_erm"][osprey]
  per_fold = fold_changes["E2"]["randomized_erm"][osprey]
  improving_folds = sum(
    fold["mae_per_metabolite"]["Glu"] < 0 for fold in per_fold.values()
  )
  checks = {
    "E2_Glu_delta_at_most_minus_0p10": primary["mae_per_metabolite"]["Glu"] <= -0.10,
    "E2_Glu_improves_at_least_4_of_5_folds": improving_folds >= 4,
    "E1_mean4_delta_at_most_plus_0p01": e1["mean4_mae"] <= 0.01,
    "E2_GABA_delta_at_most_plus_0p01": primary["mae_per_metabolite"]["GABA"] <= 0.01,
  }
  return {
    "by_sequence": by_sequence,
    "changes_vs_raw": changes,
    "fold_changes_vs_raw": fold_changes,
    "difference_in_differences_E2_minus_E1": did,
    "gate": {
      "primary_comparison": "randomized_erm Osprey_WS_ON minus MEGA_RAW_Combi_WS_ON",
      "E2_Glu_improving_fold_count": improving_folds,
      "checks": checks,
      "pass": all(checks.values()),
      "decision_if_fail": (
        "If neither fixed reprocessing route materially reduces E2 Glu, deprioritize ordinary "
        "preprocessing mismatch and test sequence/acquisition physics without retraining first."
      ),
    },
  }


def run(args: argparse.Namespace) -> dict[str, Any]:
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.cfg import Cfg
  import tensorflow as tf

  Cfg.init(os.path.realpath("mrsnet.py"))
  reference_meta = json.loads(
    (args.model_root / "fold-0" / ARMS[0] / "mrsnet.json").read_text()
  )
  comparable_keys = ("model", "metabolites", "pulse_sequence", "acquisitions", "datatype", "norm")
  model_paths: list[Path] = []
  model_hashes: dict[str, str] = {}
  for fold in range(args.folds):
    for arm in ARMS:
      root = args.model_root / f"fold-{fold}" / arm
      meta = json.loads((root / "mrsnet.json").read_text())
      if any(meta[key] != reference_meta[key] for key in comparable_keys):
        raise ValueError(f"Incomparable model metadata: {root}")
      model_path = root / "model.keras"
      model_paths.append(model_path)
      model_hashes[str(model_path.resolve())] = _sha256(model_path)

  exported: dict[tuple[str, str], dict[str, Any]] = {}
  source_paths: list[Path] = []
  for sequence in SEQUENCES:
    concentration_path = args.benchmark_root / sequence / "concentrations.json"
    source_paths.append(concentration_path)
    for variant in VARIANTS:
      exported[(sequence, variant)] = _load_export(
        args.benchmark_root, sequence, variant, reference_meta
      )
      source_paths.extend(
        path for path in (args.benchmark_root / sequence / variant).rglob("*") if path.is_file()
      )

  for sequence in SEQUENCES:
    reference = exported[(sequence, RAW_VARIANT)]
    reference_targets = {
      recipe: target for recipe, target in zip(reference["recipes"], reference["targets"], strict=True)
    }
    for variant in VARIANTS[1:]:
      candidate = exported[(sequence, variant)]
      if set(candidate["recipes"]) != set(reference_targets):
        raise ValueError(f"Recipe mismatch in {sequence}/{variant}")
      for recipe, target in zip(candidate["recipes"], candidate["targets"], strict=True):
        if not np.allclose(target, reference_targets[recipe], atol=1e-12, rtol=0):
          raise ValueError(f"Target mismatch for {sequence}/{variant}/{recipe}")

  rows: list[dict[str, Any]] = []
  for fold in range(args.folds):
    for arm in ARMS:
      root = args.model_root / f"fold-{fold}" / arm
      model = AutoencoderQuantifier.load(str(root))
      for sequence in SEQUENCES:
        for variant in VARIANTS:
          batch = exported[(sequence, variant)]
          predictions = _normalise_max(model.predict(batch["inputs"], verbose=0))
          for recipe, predicted, actual in zip(
              batch["recipes"], predictions, batch["targets"], strict=True
          ):
            rows.append({
              "fold": fold,
              "arm": arm,
              "sequence": sequence,
              "variant": variant,
              "recipe": recipe,
              "predicted": {name: float(predicted[i]) for i, name in enumerate(METABOLITES)},
              "actual": {name: float(actual[i]) for i, name in enumerate(METABOLITES)},
            })
      del model
      tf.keras.backend.clear_session()
      gc.collect()

  summary = _summarize(rows, args.folds)
  return {
    "schema": "e1-e2-preprocessing-crossover-v1",
    "classification": "consumed-phantom frozen-model mechanism diagnostic",
    "design": {
      "model_root": str(args.model_root.resolve()),
      "benchmark_root": str(args.benchmark_root.resolve()),
      "folds": args.folds,
      "arms": list(ARMS),
      "sequences": list(SEQUENCES),
      "variants": list(VARIANTS),
      "metabolites": list(METABOLITES),
      "no_retraining": True,
      "no_roi_change": True,
    },
    "model_sha256": model_hashes,
    "benchmark_input_manifest": _input_manifest(source_paths, args.benchmark_root),
    "rows": rows,
    **summary,
  }


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model-root", type=Path, required=True)
  parser.add_argument("--benchmark-root", type=Path, default=Path("data/benchmark"))
  parser.add_argument("--folds", type=int, default=5)
  parser.add_argument("--output", type=Path, required=True)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  if args.output.exists():
    raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")
  result = run(args)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
  print(json.dumps({
    "gate": result["gate"],
    "randomized_changes_vs_raw": {
      sequence: result["changes_vs_raw"][sequence]["randomized_erm"]
      for sequence in SEQUENCES
    },
  }, indent=2, sort_keys=True))
  print(f"Saved {args.output}")


if __name__ == "__main__":
  main()
