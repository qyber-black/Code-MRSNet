# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Train the clean, randomized, and counterfactual-invariant CAEQ arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from models.nuisance_invariance.constants import ARMS, SUPPORTED_ARMS
from models.nuisance_invariance.data import load_sim_arrays, save_manifest, validate_alignment
from models.nuisance_invariance.training import run_three_arm_experiment


def parse_args() -> argparse.Namespace:
  """Parse command-line arguments."""

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--view-bank", required=True)
  parser.add_argument("--output-root", required=True)
  parser.add_argument("--benchmark-root", default="data/model")
  parser.add_argument("--experiment-id", help="Unique path-safe run ID; defaults to output-root basename")
  parser.add_argument("--folds", type=int, default=5)
  parser.add_argument("--only-fold", type=int)
  parser.add_argument("--epochs", type=int, default=200)
  parser.add_argument("--batch-size", type=int, default=16)
  parser.add_argument("--lambda-counterfactual", type=float, default=1.0)
  parser.add_argument("--fold-seed", type=int, default=20260929)
  parser.add_argument("--model-seed", type=int, default=3101)
  parser.add_argument("--max-samples", type=int)
  parser.add_argument("--arms", nargs="+", choices=SUPPORTED_ARMS, default=list(ARMS))
  parser.add_argument(
    "--restore-best-validation",
    action="store_true",
    help="Save the lowest-validation-MAE weights observed after the CAEQ warmup.",
  )
  parser.add_argument(
    "--allow-cpu",
    action="store_true",
    help="Allow training without a visible TensorFlow GPU; intended only for smoke tests.",
  )
  return parser.parse_args()


def main() -> None:
  """Validate inputs and run the controlled three-arm experiment."""

  args = parse_args()
  if args.epochs < 1 or args.batch_size < 1:
    raise ValueError("epochs and batch-size must be positive")
  if args.lambda_counterfactual < 0:
    raise ValueError("lambda-counterfactual must be non-negative")
  if args.max_samples is not None and args.max_samples < 2:
    raise ValueError("max-samples must be at least 2")
  gpus = tf.config.list_physical_devices("GPU")
  if not gpus and not args.allow_cpu:
    raise RuntimeError("No TensorFlow GPU is visible. Use --allow-cpu only for a small smoke test.")
  output_root = Path(args.output_root)
  if output_root.exists() and any(output_root.iterdir()):
    raise FileExistsError(f"Refusing to overwrite non-empty output root: {output_root}")
  experiment_id = args.experiment_id or output_root.name
  if not experiment_id or Path(experiment_id).name != experiment_id:
    raise ValueError(f"experiment-id must be one path component, got {experiment_id!r}")
  clean, concentrations = load_sim_arrays(args.sim_path, max_samples=args.max_samples)
  standard_noisy = None
  if "standard_noisy_erm" in args.arms:
    standard_noisy, noisy_concentrations = load_sim_arrays(
      args.sim_path,
      max_samples=args.max_samples,
      force_clean=False,
    )
    if not np.array_equal(concentrations, noisy_concentrations):
      raise RuntimeError("Standard noisy and clean SIM concentrations are not aligned")
  views = np.load(args.view_bank, mmap_mode="r", allow_pickle=False)
  if args.max_samples is not None:
    views = views[: args.max_samples]
  validate_alignment(clean, concentrations, views)
  output_root.mkdir(parents=True, exist_ok=True)
  view_manifest_path = Path(args.view_bank).with_suffix(".json")
  view_manifest = json.loads(view_manifest_path.read_text()) if view_manifest_path.exists() else None
  save_manifest(
    output_root / "run_config.json",
    {
      "schema": "counterfactual-three-arm-v1",
      "sim_path": str(Path(args.sim_path).resolve()),
      "view_bank": str(Path(args.view_bank).resolve()),
      "view_bank_manifest": view_manifest,
      "benchmark_root": str(Path(args.benchmark_root).resolve()),
      "experiment_id": experiment_id,
      "folds": args.folds,
      "only_fold": args.only_fold,
      "epochs": args.epochs,
      "batch_size": args.batch_size,
      "lambda_counterfactual": args.lambda_counterfactual,
      "fold_seed": args.fold_seed,
      "model_seed": args.model_seed,
      "max_samples": args.max_samples,
      "arms": args.arms,
      "restore_best_validation": args.restore_best_validation,
      "tensorflow_version": tf.__version__,
      "tensorflow_gpus": [device.name for device in gpus],
    },
  )
  run_three_arm_experiment(
    clean=clean,
    concentrations=concentrations,
    views=views,
    output_root=output_root,
    folds=args.folds,
    fold_seed=args.fold_seed,
    model_seed=args.model_seed,
    epochs=args.epochs,
    batch_size=args.batch_size,
    lambda_counterfactual=args.lambda_counterfactual,
    benchmark_root=args.benchmark_root,
    experiment_id=experiment_id,
    restore_best_validation=args.restore_best_validation,
    only_fold=args.only_fold,
    arms=tuple(args.arms),
    standard_noisy=standard_noisy,
  )


if __name__ == "__main__":
  main()
