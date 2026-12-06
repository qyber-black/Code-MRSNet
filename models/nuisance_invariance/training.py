# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Three-arm training and evaluation primitives."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import tensorflow as tf

from mrsnet.ae_quantifier import AutoencoderQuantifier
from mrsnet.cfg import Cfg
from models.nuisance_invariance.constants import ARMS, MODEL_ARCHITECTURE, SUPPORTED_ARMS
from models.nuisance_invariance.data import (
  DEFAULT_ACQUISITIONS,
  DEFAULT_DATATYPES,
  DEFAULT_METABOLITES,
  make_fold_assignments,
  validate_alignment,
)
from models.nuisance_invariance.objectives import (
  DIRECT_OUTPUT,
  HIERARCHICAL_GLX_OUTPUT,
  SUPPORTED_OUTPUT_MODES,
  compute_loss_terms,
  decode_hierarchical_glx,
)


def build_quantifier(input_shape: tuple[int, int, int], *, seed: int) -> AutoencoderQuantifier:
  """Construct the production CAEQ architecture with deterministic initialization."""

  tf.keras.utils.set_random_seed(seed)
  acquisitions, datatypes, frequencies = input_shape
  model = AutoencoderQuantifier(
    MODEL_ARCHITECTURE,
    list(DEFAULT_METABOLITES),
    "megapress",
    list(DEFAULT_ACQUISITIONS),
    list(DEFAULT_DATATYPES),
    "sum",
  )
  model._construct((acquisitions * datatypes, frequencies), output_conc=len(DEFAULT_METABOLITES))
  model.output = "concentrations"
  model.seed = seed
  model.shuffle_seed = seed
  return model


def build_hierarchical_glx_inference_model(backbone: tf.keras.Model) -> tf.keras.Model:
  """Attach a serializable, parameter-free Glx decoder using built-in layers only."""

  raw = tf.keras.layers.Reshape((5, 1), name="glx_raw_reshape")(backbone.outputs[1])
  cr_gaba = tf.keras.layers.Cropping1D((0, 3), name="glx_take_cr_gaba")(raw)
  total = tf.keras.layers.Cropping1D((2, 2), name="glx_take_total")(raw)
  fraction = tf.keras.layers.Cropping1D((3, 1), name="glx_take_fraction")(raw)
  naa = tf.keras.layers.Cropping1D((4, 0), name="glx_take_naa")(raw)
  one_minus_fraction = tf.keras.layers.Rescaling(
    scale=-1.0,
    offset=1.0,
    name="glx_one_minus_fraction",
  )(fraction)
  gln = tf.keras.layers.Multiply(name="glx_decode_gln")([total, one_minus_fraction])
  glu = tf.keras.layers.Multiply(name="glx_decode_glu")([total, fraction])
  decoded = tf.keras.layers.Concatenate(axis=1, name="glx_decoded_columns")(
    [cr_gaba, gln, glu, naa]
  )
  concentrations = tf.keras.layers.Reshape((5,), name="q_structured")(decoded)
  return tf.keras.Model(
    inputs=backbone.inputs,
    outputs=[backbone.outputs[0], concentrations],
    name="CAEQ_hierarchical_glx",
  )


def publish_benchmark_link(
  model_dir: str | Path,
  *,
  benchmark_root: str | Path,
  experiment_id: str,
  arm: str,
  fold: int,
  batch_size: int,
  epochs: int,
) -> Path:
  """Expose a saved arm through the directory grammar required by ``mrsnet.py``."""

  model_dir = Path(model_dir).absolute()
  if not experiment_id or Path(experiment_id).name != experiment_id:
    raise ValueError(f"experiment_id must be one path component, got {experiment_id!r}")
  link = (
    Path(benchmark_root).absolute()
    / MODEL_ARCHITECTURE
    / "Cr-GABA-Gln-Glu-NAA"
    / "megapress"
    / "edit_off-edit_on"
    / "imaginary-real"
    / "sum"
    / str(batch_size)
    / str(epochs)
    / "counterfactual_views_v1"
    / f"{experiment_id}_{arm}"
    / f"fold-{fold}"
  )
  link.parent.mkdir(parents=True, exist_ok=True)
  if link.is_symlink():
    if link.resolve() != model_dir:
      raise RuntimeError(f"Benchmark link points to a different model: {link}")
  elif link.exists():
    raise RuntimeError(f"Benchmark publication path already exists and is not a symlink: {link}")
  else:
    link.symlink_to(os.path.relpath(model_dir, start=link.parent), target_is_directory=True)
  return link


def _batches(indices: np.ndarray, batch_size: int) -> Iterable[np.ndarray]:
  for start in range(0, indices.size, batch_size):
    yield indices[start : start + batch_size]


def _arm_views(
  arm: str,
  clean: np.ndarray,
  views: np.ndarray,
  indices: np.ndarray,
  standard_noisy: np.ndarray | None = None,
) -> np.ndarray:
  if arm == "clean_erm":
    return np.repeat(clean[indices, None, ...], repeats=views.shape[1], axis=1)
  if arm == "standard_noisy_erm":
    if standard_noisy is None:
      raise ValueError("standard_noisy is required for standard_noisy_erm")
    return np.repeat(standard_noisy[indices, None, ...], repeats=views.shape[1], axis=1)
  if arm in {"randomized_erm", "counterfactual_invariant"}:
    return np.asarray(views[indices], dtype=np.float32)
  raise ValueError(f"Unknown arm: {arm}")


def predict_views(
  backbone: tf.keras.Model,
  views: np.ndarray,
  *,
  batch_size: int,
  output_mode: str = DIRECT_OUTPUT,
) -> np.ndarray:
  """Predict all views and restore shape ``[sample, view, metabolite]``."""

  views = np.asarray(views, dtype=np.float32)
  if views.ndim != 5:
    raise ValueError(f"Expected [N, K, A, D, F], got {views.shape}")
  outputs: list[np.ndarray] = []
  for indices in _batches(np.arange(views.shape[0]), batch_size):
    batch = views[indices]
    flat = batch.reshape(
      batch.shape[0] * batch.shape[1],
      batch.shape[2] * batch.shape[3],
      batch.shape[4],
    )
    _, raw_predictions = backbone(flat, training=False)
    predictions = (
      decode_hierarchical_glx(raw_predictions)
      if output_mode == HIERARCHICAL_GLX_OUTPUT
      else raw_predictions
    )
    outputs.append(np.asarray(predictions).reshape(batch.shape[0], batch.shape[1], -1))
  return np.concatenate(outputs, axis=0)


def evaluate_views(
  backbone: tf.keras.Model,
  views: np.ndarray,
  concentrations: np.ndarray,
  *,
  batch_size: int,
  output_mode: str = DIRECT_OUTPUT,
) -> dict[str, object]:
  """Calculate accuracy and stability without pooling away nuisance variation."""

  predictions = predict_views(backbone, views, batch_size=batch_size, output_mode=output_mode)
  targets = np.asarray(concentrations, dtype=np.float32)[:, None, :]
  absolute_error = np.abs(predictions - targets)
  per_metabolite = np.mean(absolute_error, axis=(0, 1))
  view_sd = np.std(predictions, axis=1, ddof=0)
  result: dict[str, object] = {
    "mae": float(np.mean(absolute_error)),
    "mae_per_metabolite": {
      metabolite: float(value) for metabolite, value in zip(DEFAULT_METABOLITES, per_metabolite, strict=True)
    },
    "counterfactual_stability_score": float(np.mean(view_sd)),
    "counterfactual_sd_per_metabolite": {
      metabolite: float(value)
      for metabolite, value in zip(DEFAULT_METABOLITES, np.mean(view_sd, axis=0), strict=True)
    },
  }
  if predictions.shape[1] == 2:
    result["paired_prediction_shift_mae"] = float(np.mean(np.abs(predictions[:, 1] - predictions[:, 0])))
  return result


def train_arm(
  model: AutoencoderQuantifier,
  *,
  arm: str,
  clean: np.ndarray,
  concentrations: np.ndarray,
  views: np.ndarray,
  train_indices: np.ndarray,
  validation_indices: np.ndarray,
  output_dir: str | Path,
  epochs: int,
  batch_size: int,
  lambda_counterfactual: float,
  seed: int,
  restore_best_validation: bool = False,
  standard_noisy: np.ndarray | None = None,
  output_mode: str = DIRECT_OUTPUT,
) -> dict[str, list[float]]:
  """Train one arm while keeping architecture, initialization, and data fixed."""

  if arm not in SUPPORTED_ARMS:
    raise ValueError(f"Unknown arm: {arm}")
  if output_mode not in SUPPORTED_OUTPUT_MODES:
    raise ValueError(f"Unknown output mode: {output_mode}")
  if arm != "counterfactual_invariant" and lambda_counterfactual != 0:
    raise ValueError("Only counterfactual_invariant may use a non-zero counterfactual weight")
  output_dir = Path(output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  backbone = model.caeq
  learning_rate = float(Cfg.val["base_learning_rate"]) * batch_size / 16.0
  optimizer = tf.keras.optimizers.Adam(
    learning_rate=learning_rate,
    beta_1=float(Cfg.val["beta1"]),
    beta_2=float(Cfg.val["beta2"]),
    epsilon=float(Cfg.val["epsilon"]),
  )
  warmup_epochs = int(Cfg.val.get("caeq_weight_ramp_warmup_epochs", 25))
  q_weight_start = float(Cfg.val.get("caeq_weight_q_start", 0.1))
  q_weight_target = float(Cfg.val.get("caeq_weight_q", 1.0))
  reconstruction_weight = float(Cfg.val.get("caeq_weight_ae", 1.0))
  rng = np.random.default_rng(seed)
  history: dict[str, list[float]] = {
    "loss": [],
    "reconstruction_loss": [],
    "supervised_loss": [],
    "counterfactual_loss": [],
    "validation_mae": [],
    "validation_css": [],
    "epoch_seconds": [],
  }
  selection_start_epoch = min(warmup_epochs, epochs - 1)
  best_validation_mae = float("inf")
  best_epoch = selection_start_epoch
  best_weights: list[np.ndarray] | None = None

  @tf.function(reduce_retracing=True)
  def train_batch(
    batch_views: tf.Tensor,
    batch_clean: tf.Tensor,
    batch_concentrations: tf.Tensor,
    q_weight: tf.Tensor,
  ) -> tf.Tensor:
    with tf.GradientTape() as tape:
      terms = compute_loss_terms(
        backbone,
        batch_views,
        batch_clean,
        batch_concentrations,
        lambda_counterfactual=lambda_counterfactual,
        reconstruction_weight=reconstruction_weight,
        supervised_weight=q_weight,
        output_mode=output_mode,
        training=True,
      )
    gradients = tape.gradient(terms.total, backbone.trainable_variables)
    optimizer.apply_gradients(zip(gradients, backbone.trainable_variables, strict=True))
    return tf.stack([terms.total, terms.reconstruction, terms.supervised, terms.counterfactual])

  for epoch in range(epochs):
    epoch_start = time.perf_counter()
    shuffled = rng.permutation(train_indices)
    alpha = min(1.0, epoch / float(max(1, warmup_epochs)))
    q_weight = q_weight_start + (q_weight_target - q_weight_start) * alpha
    epoch_terms: list[np.ndarray] = []
    for batch_indices in _batches(shuffled, batch_size):
      batch_views = _arm_views(arm, clean, views, batch_indices, standard_noisy)
      batch_clean = clean[batch_indices]
      batch_concentrations = concentrations[batch_indices]
      epoch_terms.append(
        np.asarray(
          train_batch(
            batch_views,
            batch_clean,
            batch_concentrations,
            tf.constant(q_weight, dtype=tf.float32),
          ),
          dtype=np.float64,
        )
      )

    mean_terms = np.mean(epoch_terms, axis=0)
    validation_views = _arm_views(arm, clean, views, validation_indices, standard_noisy)
    validation = evaluate_views(
      backbone,
      validation_views,
      concentrations[validation_indices],
      batch_size=max(batch_size, 32),
      output_mode=output_mode,
    )
    for key, value in zip(
      ("loss", "reconstruction_loss", "supervised_loss", "counterfactual_loss"),
      mean_terms,
      strict=True,
    ):
      history[key].append(float(value))
    history["validation_mae"].append(float(validation["mae"]))
    history["validation_css"].append(float(validation["counterfactual_stability_score"]))
    if epoch >= selection_start_epoch and float(validation["mae"]) < best_validation_mae:
      best_validation_mae = float(validation["mae"])
      best_epoch = epoch
      if restore_best_validation:
        best_weights = backbone.get_weights()
    epoch_seconds = time.perf_counter() - epoch_start
    history["epoch_seconds"].append(float(epoch_seconds))
    print(
      f"{arm} epoch={epoch + 1}/{epochs} loss={mean_terms[0]:.6f} "
      f"val_mae={validation['mae']:.6f} val_css={validation['counterfactual_stability_score']:.6f} "
      f"seconds={epoch_seconds:.2f}",
      flush=True,
    )

  final_validation_mae = history["validation_mae"][-1]
  if restore_best_validation:
    if best_weights is None:
      raise RuntimeError("No best-validation weights were captured")
    backbone.set_weights(best_weights)
    selected_epoch = best_epoch
    selected_validation_mae = best_validation_mae
  else:
    selected_epoch = epochs - 1
    selected_validation_mae = final_validation_mae
  if output_mode == HIERARCHICAL_GLX_OUTPUT:
    model.caeq = build_hierarchical_glx_inference_model(backbone)
  model.train_dataset_name = "counterfactual_nuisance_views_v1"
  model.save(output_dir)
  (output_dir / "output_transform.json").write_text(
    json.dumps(
      {
        "schema": "quantifier-output-transform-v1",
        "mode": output_mode,
        "raw_order": (
          ["Cr", "GABA", "Glx_total", "Glu_fraction", "NAA"]
          if output_mode == HIERARCHICAL_GLX_OUTPUT
          else list(DEFAULT_METABOLITES)
        ),
        "saved_model_order": list(DEFAULT_METABOLITES),
        "zero_total_epsilon": 1e-8 if output_mode == HIERARCHICAL_GLX_OUTPUT else None,
      },
      indent=2,
      sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
  )
  (output_dir / "history.json").write_text(
    json.dumps(history, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
  )
  (output_dir / "selection.json").write_text(
    json.dumps(
      {
        "schema": "counterfactual-model-selection-v1",
        "monitor": "validation_mae",
        "restore_best_validation": restore_best_validation,
        "selection_start_epoch": selection_start_epoch + 1,
        "selected_epoch": selected_epoch + 1,
        "selected_validation_mae": selected_validation_mae,
        "final_epoch": epochs,
        "final_validation_mae": final_validation_mae,
        "output_mode": output_mode,
      },
      indent=2,
      sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
  )
  return history


def run_three_arm_experiment(
  *,
  clean: np.ndarray,
  concentrations: np.ndarray,
  views: np.ndarray,
  output_root: str | Path,
  folds: int,
  fold_seed: int,
  model_seed: int,
  epochs: int,
  batch_size: int,
  lambda_counterfactual: float,
  benchmark_root: str | Path,
  experiment_id: str,
  restore_best_validation: bool = False,
  only_fold: int | None = None,
  arms: tuple[str, ...] = ARMS,
  standard_noisy: np.ndarray | None = None,
) -> None:
  """Run clean ERM, randomized ERM, and CF-invariant arms on identical folds."""

  validate_alignment(clean, concentrations, views)
  if not arms or any(arm not in SUPPORTED_ARMS for arm in arms):
    raise ValueError(f"arms must be selected from {SUPPORTED_ARMS}, got {arms}")
  if "standard_noisy_erm" in arms:
    if standard_noisy is None or standard_noisy.shape != clean.shape:
      raise ValueError("standard_noisy must align with clean for standard_noisy_erm")
    if not np.all(np.isfinite(standard_noisy)):
      raise ValueError("standard_noisy contains NaN or infinite values")
  output_root = Path(output_root)
  output_root.mkdir(parents=True, exist_ok=True)
  assignments = make_fold_assignments(clean.shape[0], folds, fold_seed)
  selected_folds = range(folds) if only_fold is None else (only_fold,)
  if only_fold is not None and not 0 <= only_fold < folds:
    raise ValueError(f"only_fold must be in [0, {folds - 1}]")

  for fold in selected_folds:
    validation_indices = np.flatnonzero(assignments == fold)
    train_indices = np.flatnonzero(assignments != fold)
    template = build_quantifier(tuple(clean.shape[1:]), seed=model_seed + fold)
    initial_weights = template.caeq.get_weights()
    del template
    gc.collect()

    for arm in arms:
      model = build_quantifier(tuple(clean.shape[1:]), seed=model_seed + fold)
      model.caeq.set_weights(initial_weights)
      arm_lambda = lambda_counterfactual if arm == "counterfactual_invariant" else 0.0
      train_arm(
        model,
        arm=arm,
        clean=clean,
        concentrations=concentrations,
        views=views,
        train_indices=train_indices,
        validation_indices=validation_indices,
        output_dir=output_root / f"fold-{fold}" / arm,
        epochs=epochs,
        batch_size=batch_size,
        lambda_counterfactual=arm_lambda,
        seed=model_seed + fold,
        restore_best_validation=restore_best_validation,
        standard_noisy=standard_noisy,
      )
      benchmark_link = publish_benchmark_link(
        output_root / f"fold-{fold}" / arm,
        benchmark_root=benchmark_root,
        experiment_id=experiment_id,
        arm=arm,
        fold=fold,
        batch_size=batch_size,
        epochs=epochs,
      )
      print(f"benchmark_model={benchmark_link}", flush=True)
      tf.keras.backend.clear_session()
      del model
      gc.collect()
