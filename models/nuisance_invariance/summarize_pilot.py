# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Summarize fold-level accuracy, stability and matched five-fold contrasts."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from models.nuisance_invariance.constants import ARMS

PRIMARY_METABOLITES = ("Cr", "GABA", "Gln", "Glu")
DOMAIN_ARMS = ("standard_noisy_erm", "randomized_erm")

def load_four_metabolite_mae(path: str | Path) -> tuple[float, dict[str, float]]:
  """Read the established 4-met-max endpoint from a benchmark error JSON."""

  payload = json.loads(Path(path).read_text())
  per_metabolite = {
    metabolite: float(payload[metabolite]["abserror"]["mean"])
    for metabolite in PRIMARY_METABOLITES
  }
  return sum(per_metabolite.values()) / len(per_metabolite), per_metabolite


def classify_contrast(delta_accuracy: float, delta_shift: float) -> str:
  """Classify direction only; a single fold never establishes efficacy."""

  if delta_accuracy <= 0 and delta_shift < 0:
    return "promising_both"
  if delta_accuracy <= 0:
    return "accuracy_only"
  if delta_shift < 0:
    return "stability_only"
  return "no_gain"


def _describe(values: list[float]) -> dict[str, object]:
  array = np.asarray(values, dtype=np.float64)
  return {
    "values": [float(value) for value in array],
    "mean": float(np.mean(array)),
    "sample_sd": float(np.std(array, ddof=1)) if array.size > 1 else None,
  }


def _paired_sign_flip_pvalue(deltas: list[float]) -> float:
  """Return the exact two-sided paired sign-flip p value."""

  array = np.asarray(deltas, dtype=np.float64)
  observed = abs(float(np.mean(array)))
  extreme = 0
  total = 0
  for signs in itertools.product((-1.0, 1.0), repeat=array.size):
    statistic = abs(float(np.mean(array * np.asarray(signs))))
    extreme += statistic >= observed - 1e-15
    total += 1
  return extreme / total


def _fold_results(model_root: Path, challenge_fold: dict, fold: int, arms: tuple,
                  *, cast_challenge: bool = False) -> dict:
  results = {}
  for arm in arms:
    path = model_root / f"fold-{fold}" / arm / "benchmark_all_max_concentration_errors.json"
    mean, per_metabolite = load_four_metabolite_mae(path)
    challenge_values = {
      "a1_mae_sum_norm": challenge_fold[arm]["a1"]["mae"],
      "clean_a1_prediction_shift": challenge_fold[arm]["clean_a1_stability"]["paired_prediction_shift_mae"],
      "clean_a1_css": challenge_fold[arm]["clean_a1_stability"]["counterfactual_stability_score"],
    }
    if cast_challenge:
      challenge_values = {key: float(value) for key, value in challenge_values.items()}
    results[arm] = {"benchmark_4met_max": mean, "benchmark_per_metabolite": per_metabolite,
                    **challenge_values}
  return results


def summarize_fold(model_root: Path, challenge_json: Path, fold: int = 0, *,
                   comparison: str = "pilot") -> dict:
  """Preserve the declared contrast and schema for each single-fold campaign."""
  if comparison == "pilot":
    selected_arms = ARMS
    control, candidate = "randomized_erm", "counterfactual_invariant"
    contrast = "counterfactual_minus_randomized"
    schema = "counterfactual-fold-pilot-summary-v1"
    limit = "Single-fold kill gate only; efficacy requires the prespecified five-fold run."
  elif comparison == "domain":
    selected_arms = DOMAIN_ARMS
    control, candidate = DOMAIN_ARMS
    contrast = "randomized_minus_standard"
    schema = "domain-randomization-fold-summary-v1"
    limit = "Single-fold gate only; efficacy requires a matched five-fold run."
  else:
    raise ValueError(f"Unknown single-fold comparison: {comparison}")
  challenge = json.loads(Path(challenge_json).read_text())
  arms = _fold_results(Path(model_root), challenge["folds"][str(fold)], fold, selected_arms)
  delta_accuracy = float(arms[candidate]["benchmark_4met_max"]) - float(arms[control]["benchmark_4met_max"])
  delta_shift = float(arms[candidate]["clean_a1_prediction_shift"]) - float(arms[control]["clean_a1_prediction_shift"])
  return {
    "schema": schema, "fold": fold, "arms": arms,
    "primary_contrast": {
      f"{contrast}_4met_max": delta_accuracy,
      f"{contrast}_a1_prediction_shift": delta_shift,
      "directional_classification": classify_contrast(delta_accuracy, delta_shift),
    },
    "interpretation_limit": limit,
  }


def summarize_fivefold(model_root: Path, challenge_json: Path, folds: list[int]) -> dict:
  if not folds or len(set(folds)) != len(folds):
    raise ValueError("folds must be a non-empty list of unique fold IDs")
  model_root = Path(model_root)
  challenge = json.loads(Path(challenge_json).read_text())
  fold_rows: dict[str, dict[str, object]] = {}
  for fold in folds:
    challenge_fold = challenge["folds"][str(fold)]
    fold_rows[str(fold)] = _fold_results(model_root, challenge_fold, fold, DOMAIN_ARMS, cast_challenge=True)

  aggregate_arms: dict[str, object] = {}
  scalar_endpoints = (
    "benchmark_4met_max",
    "a1_mae_sum_norm",
    "clean_a1_prediction_shift",
    "clean_a1_css",
  )
  for arm in DOMAIN_ARMS:
    aggregate_arms[arm] = {
      endpoint: _describe([float(fold_rows[str(fold)][arm][endpoint]) for fold in folds])
      for endpoint in scalar_endpoints
    }
    aggregate_arms[arm]["benchmark_per_metabolite"] = {
      metabolite: _describe(
        [
          float(fold_rows[str(fold)][arm]["benchmark_per_metabolite"][metabolite])
          for fold in folds
        ]
      )
      for metabolite in PRIMARY_METABOLITES
    }

  paired_endpoints = {
    "benchmark_4met_max": "benchmark_4met_max",
    "a1_prediction_shift": "clean_a1_prediction_shift",
    "a1_mae_sum_norm": "a1_mae_sum_norm",
    **{f"benchmark_{metabolite}": ("benchmark_per_metabolite", metabolite) for metabolite in PRIMARY_METABOLITES},
  }
  paired: dict[str, object] = {}
  for name, source in paired_endpoints.items():
    deltas: list[float] = []
    for fold in folds:
      standard = fold_rows[str(fold)]["standard_noisy_erm"]
      randomized = fold_rows[str(fold)]["randomized_erm"]
      if isinstance(source, tuple):
        delta = float(randomized[source[0]][source[1]]) - float(standard[source[0]][source[1]])
      else:
        delta = float(randomized[source]) - float(standard[source])
      deltas.append(delta)
    paired[name] = {
      **_describe(deltas),
      "randomized_better_folds": int(sum(delta < 0 for delta in deltas)),
      "exact_two_sided_sign_flip_p": _paired_sign_flip_pvalue(deltas),
    }

  delta_accuracy = float(paired["benchmark_4met_max"]["mean"])
  delta_shift = float(paired["a1_prediction_shift"]["mean"])
  return {
    "schema": "domain-randomization-fivefold-summary-v1",
    "folds": folds,
    "fold_results": fold_rows,
    "aggregate_arms": aggregate_arms,
    "paired_randomized_minus_standard": paired,
    "primary_contrast": {
      "directional_classification": classify_contrast(delta_accuracy, delta_shift),
      "mean_4met_delta": delta_accuracy,
      "mean_a1_prediction_shift_delta": delta_shift,
    },
    "interpretation": (
      "Matched five-fold result. Report paired fold dispersion and metabolite-level trade-offs; "
      "the exact sign-flip p value has minimum attainable two-sided value 0.0625 at n=5."
    ),
  }


def parse_args(comparison: str = "pilot") -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--comparison", choices=("pilot", "domain", "domain-fivefold"), default=comparison)
  parser.add_argument("--model-root", required=True)
  parser.add_argument("--challenge-json", required=True)
  parser.add_argument("--fold", type=int, default=0)
  parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
  parser.add_argument("--output", required=True)
  return parser.parse_args()


def main(comparison: str = "pilot") -> None:
  args = parse_args(comparison)
  if args.comparison == "domain-fivefold":
    summary = summarize_fivefold(Path(args.model_root), Path(args.challenge_json), args.folds)
  else:
    summary = summarize_fold(Path(args.model_root), Path(args.challenge_json), args.fold,
                             comparison=args.comparison)
  output = Path(args.output)
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  print(json.dumps(summary["primary_contrast"], indent=2, sort_keys=True))
  print(f"Saved {output}")


if __name__ == "__main__":
  main()
