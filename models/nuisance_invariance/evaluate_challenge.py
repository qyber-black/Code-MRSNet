# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Evaluate saved arms on clean SIM and the held-out A1 peak-shape challenge."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mrsnet.ae_quantifier import AutoencoderQuantifier
from models.nuisance_invariance.constants import ARMS, SUPPORTED_ARMS
from models.nuisance_invariance.data import DEFAULT_METABOLITES, load_sim_arrays, make_fold_assignments
from models.nuisance_invariance.training import evaluate_views


def parse_args() -> argparse.Namespace:
  """Parse command-line arguments."""

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--challenge-joblib", required=True)
  parser.add_argument("--model-root", required=True, help="Directory containing fold-N/arm folders")
  parser.add_argument("--training-folds", type=int, default=5)
  parser.add_argument("--folds", type=int, nargs="+", help="Fold IDs to evaluate; default is every training fold")
  parser.add_argument("--fold-seed", type=int, default=20260929)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--max-samples", type=int)
  parser.add_argument("--arms", nargs="+", choices=SUPPORTED_ARMS, default=list(ARMS))
  parser.add_argument("--output", required=True)
  return parser.parse_args()


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def main() -> None:
  """Measure accuracy, pairwise shift, and counterfactual stability."""

  args = parse_args()
  clean, concentrations = load_sim_arrays(args.sim_path, max_samples=args.max_samples)
  challenge, challenge_concentrations = load_sim_arrays(
    args.sim_path,
    gan_path=args.challenge_joblib,
    max_samples=args.max_samples,
  )
  if clean.shape != challenge.shape or not np.array_equal(concentrations, challenge_concentrations):
    raise RuntimeError("Clean and challenge rows are not aligned")
  assignments = make_fold_assignments(clean.shape[0], args.training_folds, args.fold_seed)
  selected_folds = list(range(args.training_folds)) if args.folds is None else args.folds
  if any(fold < 0 or fold >= args.training_folds for fold in selected_folds):
    raise ValueError(f"Fold IDs must be in [0, {args.training_folds - 1}]")
  challenge_path = Path(args.challenge_joblib)
  results: dict[str, object] = {
    "schema": "counterfactual-challenge-evaluation-v1",
    "challenge": str(challenge_path.resolve()),
    "challenge_sha256": _sha256(challenge_path),
    "metabolites": list(DEFAULT_METABOLITES),
    "training_folds": args.training_folds,
    "fold_seed": args.fold_seed,
    "folds": {},
  }
  model_root = Path(args.model_root)
  for fold in selected_folds:
    validation_indices = np.flatnonzero(assignments == fold)
    fold_clean = clean[validation_indices]
    fold_challenge = challenge[validation_indices]
    fold_concentrations = concentrations[validation_indices]
    paired_views = np.stack([fold_clean, fold_challenge], axis=1)
    clean_views = fold_clean[:, None, ...]
    fold_results: dict[str, object] = {}
    for arm in args.arms:
      model_path = model_root / f"fold-{fold}" / arm
      model = AutoencoderQuantifier.load(model_path)
      clean_metrics = evaluate_views(model.caeq, clean_views, fold_concentrations, batch_size=args.batch_size)
      challenge_metrics = evaluate_views(
        model.caeq,
        fold_challenge[:, None, ...],
        fold_concentrations,
        batch_size=args.batch_size,
      )
      paired_metrics = evaluate_views(model.caeq, paired_views, fold_concentrations, batch_size=args.batch_size)
      fold_results[arm] = {
        "clean": clean_metrics,
        "a1": challenge_metrics,
        "clean_a1_stability": {
          "counterfactual_stability_score": paired_metrics["counterfactual_stability_score"],
          "counterfactual_sd_per_metabolite": paired_metrics["counterfactual_sd_per_metabolite"],
          "paired_prediction_shift_mae": paired_metrics["paired_prediction_shift_mae"],
        },
      }
    fold_results["validation_samples"] = int(validation_indices.size)
    results["folds"][str(fold)] = fold_results
  Path(args.output).parent.mkdir(parents=True, exist_ok=True)
  Path(args.output).write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  print(f"Saved {args.output}")


if __name__ == "__main__":
  main()
