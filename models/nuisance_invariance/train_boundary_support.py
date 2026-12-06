# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run an equal-size interior-control versus simplex-face replacement gate."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from models.nuisance_invariance.data import (
  load_sim_arrays,
  make_fold_assignments,
  save_manifest,
  validate_alignment,
)
from models.nuisance_invariance.training import (
  build_quantifier,
  publish_benchmark_link,
  train_arm,
)
from models.nuisance_invariance.objectives import DIRECT_OUTPUT, HIERARCHICAL_GLX_OUTPUT


ARM_NAMES = ("interior_control", "boundary_replace")
STRUCTURED_ARM_NAMES = ("direct_boundary", "hierarchical_boundary")


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
  return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--view-bank", required=True)
  parser.add_argument("--boundary-sim-path", required=True)
  parser.add_argument("--boundary-view-bank", required=True)
  parser.add_argument("--output-root", required=True)
  parser.add_argument("--benchmark-root", default="data/model")
  parser.add_argument("--experiment-id", required=True)
  parser.add_argument("--folds", type=int, default=5)
  parser.add_argument("--only-fold", type=int, default=0)
  parser.add_argument("--replace-rows", type=int, default=2000)
  parser.add_argument("--replacement-seed", type=int, default=20261003)
  parser.add_argument("--fold-seed", type=int, default=20260929)
  parser.add_argument("--model-seed", type=int, default=3101)
  parser.add_argument("--epochs", type=int, default=200)
  parser.add_argument("--batch-size", type=int, default=16)
  parser.add_argument(
    "--comparison",
    choices=("boundary-support", "structured-glx"),
    default="boundary-support",
    help="Frozen boundary-support gate or matched direct-versus-hierarchical Glx gate.",
  )
  parser.add_argument("--allow-cpu", action="store_true")
  parser.add_argument("--resume", action="store_true", help="Resume only an arm that has no saved files.")
  parser.add_argument(
    "--only-arm",
    choices=ARM_NAMES + STRUCTURED_ARM_NAMES,
    help="Train one arm; with --resume, reuse the immutable existing design.",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  if args.epochs < 1 or args.batch_size < 1 or args.replace_rows < 1:
    raise ValueError("epochs, batch-size, and replace-rows must be positive")
  if not 0 <= args.only_fold < args.folds:
    raise ValueError(f"only-fold must be in [0, {args.folds - 1}]")
  gpus = tf.config.list_physical_devices("GPU")
  if not gpus and not args.allow_cpu:
    raise RuntimeError("No TensorFlow GPU is visible; --allow-cpu is for smoke tests only")

  output_root = Path(args.output_root)
  if output_root.exists() and any(output_root.iterdir()) and not args.resume:
    raise FileExistsError(f"Refusing to overwrite non-empty output root: {output_root}")
  if args.resume and not (output_root / "run_config.json").is_file():
    raise FileNotFoundError("--resume requires an existing run_config.json")
  if Path(args.experiment_id).name != args.experiment_id:
    raise ValueError("experiment-id must be one path component")

  clean, concentrations = load_sim_arrays(args.sim_path)
  views = np.load(args.view_bank, mmap_mode="r", allow_pickle=False)
  boundary_clean, boundary_concentrations = load_sim_arrays(args.boundary_sim_path)
  boundary_views = np.load(args.boundary_view_bank, mmap_mode="r", allow_pickle=False)
  validate_alignment(clean, concentrations, views)
  validate_alignment(boundary_clean, boundary_concentrations, boundary_views)
  if args.replace_rows > len(boundary_clean):
    raise ValueError("replace-rows exceeds the boundary source")

  assignments = make_fold_assignments(len(clean), args.folds, args.fold_seed)
  validation_indices = np.flatnonzero(assignments == args.only_fold)
  interior_train_indices = np.flatnonzero(assignments != args.only_fold)
  if args.replace_rows >= len(interior_train_indices):
    raise ValueError("replace-rows must be smaller than the interior training fold")
  selection_rng = np.random.default_rng(args.replacement_seed)
  order = selection_rng.permutation(interior_train_indices)
  kept_interior_indices = np.sort(order[args.replace_rows:])
  replaced_interior_indices = np.sort(order[: args.replace_rows])

  boundary_clean = boundary_clean[: args.replace_rows]
  boundary_concentrations = boundary_concentrations[: args.replace_rows]
  boundary_views = np.asarray(boundary_views[: args.replace_rows], dtype=np.float32)
  combined_clean = np.concatenate([clean, boundary_clean], axis=0)
  combined_concentrations = np.concatenate([concentrations, boundary_concentrations], axis=0)
  combined_views = np.concatenate([np.asarray(views), boundary_views], axis=0)
  boundary_indices = np.arange(len(clean), len(combined_clean), dtype=np.int64)
  intervention_indices = np.concatenate([kept_interior_indices, boundary_indices])
  if len(intervention_indices) != len(interior_train_indices):
    raise RuntimeError("Control and intervention training sizes diverged")

  output_root.mkdir(parents=True, exist_ok=True)
  arms = ARM_NAMES if args.comparison == "boundary-support" else STRUCTURED_ARM_NAMES
  if args.only_arm is not None and args.only_arm not in arms:
    raise ValueError(f"only-arm {args.only_arm!r} is not part of {args.comparison}")
  design = {
    "schema": (
      "boundary-support-gate-v1"
      if args.comparison == "boundary-support"
      else "structured-glx-gate-v1"
    ),
    "status": "predeclared-before-model-evaluation",
    "experiment_id": args.experiment_id,
    "sim_path": str(Path(args.sim_path).resolve()),
    "view_bank": str(Path(args.view_bank).resolve()),
    "view_bank_sha256": _sha256(Path(args.view_bank)),
    "boundary_sim_path": str(Path(args.boundary_sim_path).resolve()),
    "boundary_info_sha256": _sha256(Path(args.boundary_sim_path) / "info.joblib"),
    "boundary_view_bank": str(Path(args.boundary_view_bank).resolve()),
    "boundary_view_bank_sha256": _sha256(Path(args.boundary_view_bank)),
    "folds": args.folds,
    "only_fold": args.only_fold,
    "fold_seed": args.fold_seed,
    "model_seed": args.model_seed,
    "replacement_seed": args.replacement_seed,
    "epochs": args.epochs,
    "batch_size": args.batch_size,
    "comparison": args.comparison,
    "arms": list(arms),
    "control_train_rows": int(len(interior_train_indices)),
    "intervention_train_rows": int(len(intervention_indices)),
    "replacement_rows": int(args.replace_rows),
    "replacement_fraction": float(args.replace_rows / len(interior_train_indices)),
    "kept_interior_indices_sha256": _array_sha256(kept_interior_indices),
    "replaced_interior_indices_sha256": _array_sha256(replaced_interior_indices),
    "validation_indices_sha256": _array_sha256(validation_indices),
    "checkpoint_policy": "lowest randomized-view validation MAE after warmup",
    "nuisance_prior_change": "none",
    "roi_change": "none",
    "primary_endpoint": "candidate minus control E2 Glu MAE under official max normalization",
    "supporting_endpoint": "candidate minus control E2 Glx MAE",
    "promotion_thresholds": {
      "E2_Glu_delta_max": -0.10,
      "E2_Glx_delta_max": 0.0,
      "full_4met_delta_max": 0.005,
      "GABA_delta_max": 0.01,
      "not_E2_Glu_delta_max": 0.01,
    },
    "interpretation_limit": (
      "E2 was used for mechanism discovery, so this gate cannot be described as untouched "
      "external efficacy validation. No fraction or head sweep is permitted on this benchmark."
    ),
    "tensorflow_version": tf.__version__,
    "tensorflow_gpus": [device.name for device in gpus],
  }
  if args.comparison == "structured-glx":
    design.update(
      {
        "output_modes": {
          "direct_boundary": DIRECT_OUTPUT,
          "hierarchical_boundary": HIERARCHICAL_GLX_OUTPUT,
        },
        "structured_raw_order": ["Cr", "GABA", "Glx_total", "Glu_fraction", "NAA"],
        "structured_saved_order": ["Cr", "GABA", "Gln", "Glu", "NAA"],
        "structured_loss": (
          "mean elementwise Huber over Cr, GABA, Glx_total, Glu_fraction, NAA; "
          "mask Glu_fraction where true Glx_total <= 1e-8"
        ),
        "control_and_candidate_rows_identical": True,
      }
    )
  if args.resume:
    existing_design = json.loads((output_root / "run_config.json").read_text(encoding="utf-8"))
    if existing_design != design:
      raise RuntimeError("Resume design differs from the frozen run_config.json")
    for filename, expected in (
      ("kept_interior_indices.npy", kept_interior_indices),
      ("replaced_interior_indices.npy", replaced_interior_indices),
      ("validation_indices.npy", validation_indices),
    ):
      np.testing.assert_array_equal(np.load(output_root / filename, allow_pickle=False), expected)
  else:
    save_manifest(output_root / "run_config.json", design)
    np.save(output_root / "kept_interior_indices.npy", kept_interior_indices, allow_pickle=False)
    np.save(output_root / "replaced_interior_indices.npy", replaced_interior_indices, allow_pickle=False)
    np.save(output_root / "validation_indices.npy", validation_indices, allow_pickle=False)

  template = build_quantifier(tuple(clean.shape[1:]), seed=args.model_seed + args.only_fold)
  initial_weights = template.caeq.get_weights()
  del template
  gc.collect()

  boundary_data = (
    combined_clean,
    combined_concentrations,
    combined_views,
    intervention_indices,
  )
  arm_data = (
    {
      "interior_control": (clean, concentrations, views, interior_train_indices),
      "boundary_replace": boundary_data,
    }
    if args.comparison == "boundary-support"
    else {
      "direct_boundary": boundary_data,
      "hierarchical_boundary": boundary_data,
    }
  )
  output_modes = {
    "interior_control": DIRECT_OUTPUT,
    "boundary_replace": DIRECT_OUTPUT,
    "direct_boundary": DIRECT_OUTPUT,
    "hierarchical_boundary": HIERARCHICAL_GLX_OUTPUT,
  }
  selected_arms = arms if args.only_arm is None else (args.only_arm,)
  for arm_name in selected_arms:
    arm_output = output_root / f"fold-{args.only_fold}" / arm_name
    if args.resume and arm_output.exists() and any(arm_output.iterdir()):
      raise FileExistsError(f"Refusing to overwrite non-empty resumed arm: {arm_output}")
    arm_clean, arm_concentrations, arm_views, train_indices = arm_data[arm_name]
    model = build_quantifier(tuple(clean.shape[1:]), seed=args.model_seed + args.only_fold)
    model.caeq.set_weights(initial_weights)
    train_arm(
      model,
      arm="randomized_erm",
      clean=arm_clean,
      concentrations=arm_concentrations,
      views=arm_views,
      train_indices=train_indices,
      validation_indices=validation_indices,
      output_dir=arm_output,
      epochs=args.epochs,
      batch_size=args.batch_size,
      lambda_counterfactual=0.0,
      seed=args.model_seed + args.only_fold,
      restore_best_validation=True,
      output_mode=output_modes[arm_name],
    )
    link = publish_benchmark_link(
      arm_output,
      benchmark_root=args.benchmark_root,
      experiment_id=args.experiment_id,
      arm=arm_name,
      fold=args.only_fold,
      batch_size=args.batch_size,
      epochs=args.epochs,
    )
    print(f"benchmark_model={link}", flush=True)
    tf.keras.backend.clear_session()
    del model
    gc.collect()


if __name__ == "__main__":
  main()
