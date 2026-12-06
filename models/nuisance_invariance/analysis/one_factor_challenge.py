# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Attribute frozen-model errors with matched one-factor nuisance challenges."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import tensorflow as tf

from mrsnet.ae_quantifier import AutoencoderQuantifier
from models.nuisance_invariance.constants import SUPPORTED_ARMS
from models.nuisance_invariance.data import DEFAULT_METABOLITES, load_sim_arrays, make_fold_assignments
from models.nuisance_invariance.paired_nuisance import (
  NuisanceDraw,
  NuisancePrior,
  apply_paired_nuisance,
  sample_nuisance,
)
from models.nuisance_invariance.training import predict_views

ARMS = ("standard_noisy_erm", "randomized_erm")
SINGLE_FACTORS = (
  "phase0",
  "phase1",
  "shift",
  "gain",
  "line_broadening",
  "baseline",
  "colored_noise",
  "white_noise",
)
FACTORS = ("zero", *SINGLE_FACTORS, "composite")
FACTOR_FIELDS = {
  "phase0": "phase0",
  "phase1": "phase1",
  "shift": "shift",
  "gain": "gain",
  "line_broadening": "line_broadening_sigma",
  "baseline": "baseline_scale",
  "colored_noise": "colored_noise_scale",
  "white_noise": "white_noise_scale",
}
IDENTITY_DRAW = NuisanceDraw(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def project_draw(draw: NuisanceDraw, factor: str) -> NuisanceDraw:
  """Project a complete draw onto one nuisance coordinate."""

  if factor == "zero":
    return IDENTITY_DRAW
  if factor == "composite":
    return draw
  try:
    field = FACTOR_FIELDS[factor]
  except KeyError as exc:
    raise ValueError(f"Unknown nuisance factor: {factor}") from exc
  return replace(IDENTITY_DRAW, **{field: getattr(draw, field)})


def generate_factor_challenge(
  clean: np.ndarray,
  sample_indices: np.ndarray,
  *,
  factor: str,
  seed: int,
  prior: NuisancePrior,
) -> np.ndarray:
  """Generate one factor challenge with row-stable, factor-matched draws."""

  clean = np.asarray(clean, dtype=np.float32)
  sample_indices = np.asarray(sample_indices, dtype=np.int64)
  if clean.shape[0] != sample_indices.size:
    raise ValueError("clean rows and sample_indices must align")
  if factor not in FACTORS:
    raise ValueError(f"factor must be selected from {FACTORS}, got {factor!r}")
  prior.validate()
  challenge = np.empty_like(clean)
  for local_index, sample_index in enumerate(sample_indices):
    draw_rng = np.random.default_rng(np.random.SeedSequence([seed, int(sample_index), 0]))
    apply_rng = np.random.default_rng(np.random.SeedSequence([seed, int(sample_index), 1]))
    draw = project_draw(sample_nuisance(prior, draw_rng), factor)
    challenge[local_index] = apply_paired_nuisance(
      clean[local_index],
      draw,
      apply_rng,
      baseline_knots=prior.baseline_knots,
    )
  return challenge


def _prediction_metrics(
  predictions: np.ndarray,
  clean_predictions: np.ndarray,
  targets: np.ndarray,
  *,
  evaluation_norm: str,
) -> dict[str, object]:
  if evaluation_norm == "max":
    predictions = predictions / np.maximum(np.max(predictions, axis=1, keepdims=True), 1e-12)
    clean_predictions = clean_predictions / np.maximum(
      np.max(clean_predictions, axis=1, keepdims=True),
      1e-12,
    )
    targets = targets / np.maximum(np.max(targets, axis=1, keepdims=True), 1e-12)
  elif evaluation_norm != "sum":
    raise ValueError(f"Unknown evaluation norm: {evaluation_norm}")
  absolute_error = np.abs(predictions - targets)
  clean_absolute_error = np.abs(clean_predictions - targets)
  shift = np.abs(predictions - clean_predictions)
  mae_per_metabolite = np.mean(absolute_error, axis=0)
  clean_mae_per_metabolite = np.mean(clean_absolute_error, axis=0)
  shift_per_metabolite = np.mean(shift, axis=0)
  return {
    "mae": float(np.mean(absolute_error)),
    "prediction_shift_mae": float(np.mean(shift)),
    "mae_per_metabolite": {
      metabolite: float(value)
      for metabolite, value in zip(DEFAULT_METABOLITES, mae_per_metabolite, strict=True)
    },
    "excess_mae_per_metabolite": {
      metabolite: float(value - clean_value)
      for metabolite, value, clean_value in zip(
        DEFAULT_METABOLITES,
        mae_per_metabolite,
        clean_mae_per_metabolite,
        strict=True,
      )
    },
    "prediction_shift_per_metabolite": {
      metabolite: float(value)
      for metabolite, value in zip(DEFAULT_METABOLITES, shift_per_metabolite, strict=True)
    },
  }


def _describe(values: list[float]) -> dict[str, object]:
  array = np.asarray(values, dtype=np.float64)
  return {
    "values": [float(value) for value in array],
    "mean": float(np.mean(array)),
    "sample_sd": float(np.std(array, ddof=1)) if array.size > 1 else None,
  }


def _aggregate(fold_results: dict[str, object], folds: list[int]) -> dict[str, object]:
  aggregate: dict[str, object] = {"factors": {}, "paired_randomized_minus_standard": {}}
  for factor in FACTORS:
    aggregate["factors"][factor] = {}
    aggregate["paired_randomized_minus_standard"][factor] = {}
    for arm in ARMS:
      aggregate["factors"][factor][arm] = {
        "mae": _describe(
          [float(fold_results[str(fold)]["factors"][factor][arm]["mae"]) for fold in folds]
        ),
        "prediction_shift_mae": _describe(
          [
            float(fold_results[str(fold)]["factors"][factor][arm]["prediction_shift_mae"])
            for fold in folds
          ]
        ),
        "mae_per_metabolite": {},
        "excess_mae_per_metabolite": {},
        "prediction_shift_per_metabolite": {},
      }
      for metric in (
        "mae_per_metabolite",
        "excess_mae_per_metabolite",
        "prediction_shift_per_metabolite",
      ):
        aggregate["factors"][factor][arm][metric] = {
          metabolite: _describe(
            [
              float(fold_results[str(fold)]["factors"][factor][arm][metric][metabolite])
              for fold in folds
            ]
          )
          for metabolite in DEFAULT_METABOLITES
        }
    for metabolite in DEFAULT_METABOLITES:
      raw_gaps: list[float] = []
      differential_excess: list[float] = []
      shift_gaps: list[float] = []
      for fold in folds:
        factor_results = fold_results[str(fold)]["factors"][factor]
        standard = factor_results["standard_noisy_erm"]
        randomized = factor_results["randomized_erm"]
        raw_gaps.append(
          float(randomized["mae_per_metabolite"][metabolite])
          - float(standard["mae_per_metabolite"][metabolite])
        )
        differential_excess.append(
          float(randomized["excess_mae_per_metabolite"][metabolite])
          - float(standard["excess_mae_per_metabolite"][metabolite])
        )
        shift_gaps.append(
          float(randomized["prediction_shift_per_metabolite"][metabolite])
          - float(standard["prediction_shift_per_metabolite"][metabolite])
        )
      aggregate["paired_randomized_minus_standard"][factor][metabolite] = {
        "raw_mae_gap": _describe(raw_gaps),
        "differential_excess_mae": _describe(differential_excess),
        "prediction_shift_gap": _describe(shift_gaps),
      }

  glu_rank = sorted(
    (
      {
        "factor": factor,
        "mean_differential_excess_mae": float(
          aggregate["paired_randomized_minus_standard"][factor]["Glu"]
          ["differential_excess_mae"]["mean"]
        ),
      }
      for factor in SINGLE_FACTORS
    ),
    key=lambda row: row["mean_differential_excess_mae"],
    reverse=True,
  )
  aggregate["primary_glu_attribution"] = {
    "ranking": glu_rank,
    "largest_positive_single_factor": glu_rank[0],
    "composite_differential_excess_mae": aggregate["paired_randomized_minus_standard"]
    ["composite"]["Glu"]["differential_excess_mae"],
  }
  return aggregate


def parse_args() -> argparse.Namespace:
  """Parse command-line arguments."""

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--model-root", required=True)
  parser.add_argument("--output-dir", required=True)
  parser.add_argument("--training-folds", type=int, default=5)
  parser.add_argument("--folds", type=int, nargs="+")
  parser.add_argument("--fold-seed", type=int, default=20260929)
  parser.add_argument("--challenge-seed", type=int, default=20261002)
  parser.add_argument("--batch-size", type=int, default=64)
  parser.add_argument("--max-samples", type=int)
  parser.add_argument("--evaluation-norm", choices=("sum", "max"), default="sum")
  parser.add_argument("--arms", nargs="+", choices=SUPPORTED_ARMS, default=list(ARMS))
  parser.add_argument("--allow-cpu", action="store_true")
  return parser.parse_args()


def main() -> None:
  """Evaluate frozen models on predeclared, matched one-factor interventions."""

  args = parse_args()
  if tuple(args.arms) != ARMS:
    raise ValueError(f"This matched diagnostic requires arms in order {ARMS}")
  gpus = tf.config.list_physical_devices("GPU")
  if not gpus and not args.allow_cpu:
    raise RuntimeError("No TensorFlow GPU is visible; use --allow-cpu only for a small smoke test")
  output_dir = Path(args.output_dir)
  if output_dir.exists() and any(output_dir.iterdir()):
    raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
  output_dir.mkdir(parents=True, exist_ok=True)
  clean, concentrations = load_sim_arrays(args.sim_path, max_samples=args.max_samples)
  assignments = make_fold_assignments(clean.shape[0], args.training_folds, args.fold_seed)
  folds = list(range(args.training_folds)) if args.folds is None else args.folds
  if not folds or len(set(folds)) != len(folds):
    raise ValueError("folds must be a non-empty list of unique fold IDs")
  if any(fold < 0 or fold >= args.training_folds for fold in folds):
    raise ValueError(f"fold IDs must be in [0, {args.training_folds - 1}]")
  prior = NuisancePrior()
  model_root = Path(args.model_root)
  run_config_path = model_root / "run_config.json"
  design = {
    "schema": "nuisance-one-factor-challenge-design-v1",
    "status": "predeclared-before-model-evaluation",
    "sim_path": str(Path(args.sim_path).resolve()),
    "model_root": str(model_root.resolve()),
    "model_run_config_sha256": _sha256(run_config_path),
    "training_folds": args.training_folds,
    "folds": folds,
    "fold_seed": args.fold_seed,
    "challenge_seed": args.challenge_seed,
    "evaluation_norm": args.evaluation_norm,
    "factors": list(FACTORS),
    "single_factors": list(SINGLE_FACTORS),
    "prior": prior.to_dict(),
    "arms": list(ARMS),
    "samples": int(clean.shape[0]),
    "tensorflow_version": tf.__version__,
    "tensorflow_gpus": [device.name for device in gpus],
    "primary_endpoint": (
      f"Glu differential excess MAE under {args.evaluation_norm} evaluation: "
      "(randomized factor MAE - randomized clean MAE) - "
      "(standard factor MAE - standard clean MAE), averaged across folds"
    ),
    "controls": {
      "zero": "negative control for the transform/evaluation path",
      "gain": "expected identity alone after OFF-max renormalization; interaction control",
      "composite": "positive control using the complete matched nuisance draw",
    },
    "interpretation_rule": (
      "Rank single factors by mean Glu differential excess MAE. Report raw Glu gaps, "
      "clean-adjusted excess, prediction shifts, fold directions, and controls. Do not "
      "change nuisance bounds from this diagnostic or reuse the official benchmark."
    ),
  }
  (output_dir / "design.json").write_text(
    json.dumps(design, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
  )

  fold_results: dict[str, object] = {}
  for fold in folds:
    validation_indices = np.flatnonzero(assignments == fold)
    fold_clean = clean[validation_indices]
    fold_targets = concentrations[validation_indices]
    models = {
      arm: AutoencoderQuantifier.load(model_root / f"fold-{fold}" / arm)
      for arm in ARMS
    }
    clean_predictions = {
      arm: predict_views(model.caeq, fold_clean[:, None, ...], batch_size=args.batch_size)[:, 0]
      for arm, model in models.items()
    }
    factor_results: dict[str, object] = {}
    normalization_errors: dict[str, float] = {}
    zero_max_absolute_change = None
    for factor in FACTORS:
      challenge = generate_factor_challenge(
        fold_clean,
        validation_indices,
        factor=factor,
        seed=args.challenge_seed,
        prior=prior,
      )
      off_magnitude = np.sqrt(np.sum(np.square(challenge[:, 0]), axis=1))
      normalization_errors[factor] = float(np.max(np.abs(np.max(off_magnitude, axis=-1) - 1.0)))
      if factor == "zero":
        zero_max_absolute_change = float(np.max(np.abs(challenge - fold_clean)))
      factor_results[factor] = {}
      for arm, model in models.items():
        predictions = predict_views(model.caeq, challenge[:, None, ...], batch_size=args.batch_size)[:, 0]
        factor_results[factor][arm] = _prediction_metrics(
          predictions,
          clean_predictions[arm],
          fold_targets,
          evaluation_norm=args.evaluation_norm,
        )
      print(
        f"fold={fold} factor={factor} "
        f"std_glu={factor_results[factor]['standard_noisy_erm']['mae_per_metabolite']['Glu']:.6f} "
        f"rand_glu={factor_results[factor]['randomized_erm']['mae_per_metabolite']['Glu']:.6f}",
        flush=True,
      )
      del challenge
    fold_results[str(fold)] = {
      "validation_samples": int(validation_indices.size),
      "zero_max_absolute_change": zero_max_absolute_change,
      "max_off_normalization_error_by_factor": normalization_errors,
      "factors": factor_results,
    }
    del models, clean_predictions, fold_clean, fold_targets
    tf.keras.backend.clear_session()
    gc.collect()

  results = {
    "schema": "nuisance-one-factor-challenge-results-v1",
    "design": design,
    "fold_results": fold_results,
    "aggregate": _aggregate(fold_results, folds),
  }
  output_path = output_dir / "results.json"
  output_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  print(json.dumps(results["aggregate"]["primary_glu_attribution"], indent=2, sort_keys=True))
  print(f"Saved {output_path}")


if __name__ == "__main__":
  main()
