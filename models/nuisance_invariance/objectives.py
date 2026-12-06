# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Losses and metrics for counterfactual nuisance-invariant training."""

from __future__ import annotations

from typing import NamedTuple

import tensorflow as tf


class LossTerms(NamedTuple):
  """Decomposed loss values for one batch."""

  total: tf.Tensor
  reconstruction: tf.Tensor
  supervised: tf.Tensor
  counterfactual: tf.Tensor
  predictions: tf.Tensor


DIRECT_OUTPUT = "direct"
HIERARCHICAL_GLX_OUTPUT = "hierarchical_glx"
SUPPORTED_OUTPUT_MODES = (DIRECT_OUTPUT, HIERARCHICAL_GLX_OUTPUT)


def decode_hierarchical_glx(raw_predictions: tf.Tensor) -> tf.Tensor:
  """Decode ``[Cr, GABA, Glx, Glu/Glx, NAA]`` to standard concentrations."""

  raw_predictions = tf.convert_to_tensor(raw_predictions, dtype=tf.float32)
  if raw_predictions.shape[-1] is not None and raw_predictions.shape[-1] != 5:
    raise ValueError("hierarchical Glx output requires Cr-GABA-Gln-Glu-NAA order")
  if raw_predictions.shape.rank is not None and raw_predictions.shape.rank != 2:
    raise ValueError("hierarchical Glx decoder expects a rank-2 prediction tensor")
  glx_total = raw_predictions[:, 2:3]
  glu_fraction = raw_predictions[:, 3:4]
  gln = glx_total * (1.0 - glu_fraction)
  glu = glx_total * glu_fraction
  return tf.concat(
    [raw_predictions[:, 0:2], gln, glu, raw_predictions[:, 4:5]],
    axis=-1,
  )


def hierarchical_glx_supervised_loss(
  concentrations: tf.Tensor,
  raw_predictions: tf.Tensor,
  *,
  zero_total_epsilon: float = 1e-8,
) -> tf.Tensor:
  """Huber loss on Glx total and split, masking the split at structural zero.

  Inputs use the fixed ``Cr, GABA, Gln, Glu, NAA`` order. The five supervised
  coordinates are ``Cr, GABA, Glx total, Glu fraction, NAA``. For a true
  zero Glx total the fraction has no definition and is excluded from both the
  numerator and denominator.
  """

  concentrations = tf.convert_to_tensor(concentrations, dtype=tf.float32)
  raw_predictions = tf.convert_to_tensor(raw_predictions, dtype=tf.float32)
  tf.debugging.assert_equal(tf.shape(concentrations)[-1], 5)
  tf.debugging.assert_equal(tf.shape(raw_predictions)[-1], 5)
  glx_total = concentrations[..., 2:3] + concentrations[..., 3:4]
  has_glx = glx_total > tf.cast(zero_total_epsilon, tf.float32)
  glu_fraction = tf.math.divide_no_nan(concentrations[..., 3:4], glx_total)
  structured_targets = tf.concat(
    [concentrations[..., 0:2], glx_total, glu_fraction, concentrations[..., 4:5]],
    axis=-1,
  )
  split_mask = tf.cast(has_glx, tf.float32)
  mask = tf.concat(
    [tf.ones_like(concentrations[..., 0:3]), split_mask, tf.ones_like(concentrations[..., 4:5])],
    axis=-1,
  )
  absolute_error = tf.abs(structured_targets - raw_predictions)
  elementwise_huber = tf.where(
    absolute_error <= 1.0,
    0.5 * tf.square(absolute_error),
    absolute_error - 0.5,
  )
  return tf.math.divide_no_nan(tf.reduce_sum(mask * elementwise_huber), tf.reduce_sum(mask))


def counterfactual_variance(predictions: tf.Tensor) -> tf.Tensor:
  """Mean within-content prediction variance over nuisance views.

  Parameters
  ----------
  predictions
      Tensor shaped ``[batch, views, metabolites]``.
  """

  predictions = tf.convert_to_tensor(predictions, dtype=tf.float32)
  tf.debugging.assert_rank(predictions, 3)
  tf.debugging.assert_greater_equal(tf.shape(predictions)[1], 2)
  centered = predictions - tf.reduce_mean(predictions, axis=1, keepdims=True)
  return tf.reduce_mean(tf.square(centered))


def compute_loss_terms(
  backbone: tf.keras.Model,
  views: tf.Tensor,
  clean_targets: tf.Tensor,
  concentrations: tf.Tensor,
  *,
  lambda_counterfactual: float,
  reconstruction_weight: float = 1.0,
  supervised_weight: float = 1.0,
  output_mode: str = DIRECT_OUTPUT,
  training: bool,
) -> LossTerms:
  """Run a CAEQ backbone and calculate the three training-loss terms."""

  views = tf.convert_to_tensor(views, dtype=tf.float32)
  clean_targets = tf.convert_to_tensor(clean_targets, dtype=tf.float32)
  concentrations = tf.convert_to_tensor(concentrations, dtype=tf.float32)
  tf.debugging.assert_rank(views, 5)
  tf.debugging.assert_rank(clean_targets, 4)
  tf.debugging.assert_rank(concentrations, 2)

  shape = tf.shape(views)
  batch_size = shape[0]
  n_views = shape[1]
  n_channels = shape[2] * shape[3]
  n_freq = shape[4]
  flat_views = tf.reshape(views, (batch_size * n_views, n_channels, n_freq))

  if output_mode not in SUPPORTED_OUTPUT_MODES:
    raise ValueError(f"Unknown output mode: {output_mode}")
  reconstruction, flat_raw_predictions = backbone(flat_views, training=training)
  flat_clean_targets = tf.reshape(clean_targets, (batch_size, n_channels, n_freq))
  target_reconstruction = tf.repeat(flat_clean_targets, repeats=n_views, axis=0)
  target_concentrations = tf.repeat(concentrations, repeats=n_views, axis=0)
  huber = tf.keras.losses.Huber()
  reconstruction_loss = huber(target_reconstruction, reconstruction)
  if output_mode == HIERARCHICAL_GLX_OUTPUT:
    supervised_loss = hierarchical_glx_supervised_loss(target_concentrations, flat_raw_predictions)
    flat_predictions = decode_hierarchical_glx(flat_raw_predictions)
  else:
    supervised_loss = huber(target_concentrations, flat_raw_predictions)
    flat_predictions = flat_raw_predictions
  predictions = tf.reshape(flat_predictions, (batch_size, n_views, tf.shape(flat_predictions)[-1]))
  cf_loss = tf.cond(
    n_views >= 2,
    lambda: counterfactual_variance(predictions),
    lambda: tf.constant(0.0, dtype=tf.float32),
  )
  total = (
    tf.cast(reconstruction_weight, tf.float32) * reconstruction_loss
    + tf.cast(supervised_weight, tf.float32) * supervised_loss
    + tf.cast(lambda_counterfactual, tf.float32) * cf_loss
  )
  return LossTerms(total, reconstruction_loss, supervised_loss, cf_loss, predictions)


def counterfactual_stability_score(predictions: tf.Tensor) -> tf.Tensor:
  """Mean prediction SD across views, averaged over samples and metabolites."""

  predictions = tf.convert_to_tensor(predictions, dtype=tf.float32)
  tf.debugging.assert_rank(predictions, 3)
  return tf.reduce_mean(tf.math.reduce_std(predictions, axis=1))
