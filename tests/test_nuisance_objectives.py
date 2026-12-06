# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""TensorFlow objective tests for counterfactual invariance."""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from models.nuisance_invariance.objectives import (
  counterfactual_variance,
  decode_hierarchical_glx,
  hierarchical_glx_supervised_loss,
)


def test_counterfactual_variance_is_zero_for_identical_views() -> None:
  predictions = tf.constant([[[0.1, 0.9], [0.1, 0.9]]], dtype=tf.float32)
  assert float(counterfactual_variance(predictions)) == 0.0


def test_counterfactual_variance_matches_population_variance() -> None:
  predictions = np.asarray([[[0.0, 1.0], [2.0, 3.0]]], dtype=np.float32)
  expected = np.mean(np.var(predictions, axis=1, ddof=0))
  np.testing.assert_allclose(float(counterfactual_variance(predictions)), expected)


def test_counterfactual_variance_has_finite_gradient() -> None:
  predictions = tf.Variable([[[0.0, 1.0], [2.0, 3.0]]], dtype=tf.float32)
  with tf.GradientTape() as tape:
    loss = counterfactual_variance(predictions)
  gradient = tape.gradient(loss, predictions)
  assert gradient is not None
  assert bool(tf.reduce_all(tf.math.is_finite(gradient)))
  assert float(tf.reduce_sum(tf.abs(gradient))) > 0


def test_hierarchical_glx_decode_conserves_total() -> None:
  raw = tf.constant([[0.1, 0.2, 0.8, 0.25, 0.3]], dtype=tf.float32)
  decoded = decode_hierarchical_glx(raw).numpy()
  np.testing.assert_allclose(decoded, [[0.1, 0.2, 0.6, 0.2, 0.3]], atol=1e-7)
  np.testing.assert_allclose(decoded[:, 2] + decoded[:, 3], raw.numpy()[:, 2], atol=1e-7)


def test_hierarchical_glx_loss_masks_undefined_zero_total_split() -> None:
  target = tf.constant([[0.2, 0.1, 0.0, 0.0, 0.7]], dtype=tf.float32)
  first = tf.constant([[0.2, 0.1, 0.0, 0.0, 0.7]], dtype=tf.float32)
  second = tf.constant([[0.2, 0.1, 0.0, 1.0, 0.7]], dtype=tf.float32)
  np.testing.assert_allclose(
    float(hierarchical_glx_supervised_loss(target, first)),
    float(hierarchical_glx_supervised_loss(target, second)),
    atol=0.0,
  )


def test_hierarchical_glx_loss_has_finite_nonzero_gradient() -> None:
  target = tf.constant(
    [[0.2, 0.1, 0.0, 0.0, 0.7], [0.1, 0.2, 0.3, 0.1, 0.3]],
    dtype=tf.float32,
  )
  raw = tf.Variable(
    [[0.3, 0.2, 0.1, 0.9, 0.6], [0.2, 0.1, 0.5, 0.8, 0.2]],
    dtype=tf.float32,
  )
  with tf.GradientTape() as tape:
    loss = hierarchical_glx_supervised_loss(target, raw)
  gradient = tape.gradient(loss, raw)
  assert gradient is not None
  assert bool(tf.reduce_all(tf.math.is_finite(gradient)))
  assert float(tf.reduce_sum(tf.abs(gradient))) > 0
  assert float(gradient[0, 3]) == 0.0
