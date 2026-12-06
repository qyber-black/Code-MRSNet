# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Finite-support stochastic neural linewidth sampler; no waveform/amplitude head."""
from __future__ import annotations

import numpy as np


def make_codebook(extra_caps, seed: int) -> np.ndarray:
  from scipy.stats import qmc
  unit = qmc.Sobol(d=5, scramble=True, seed=seed).random_base2(4)[:14]
  return (2.0 + np.vstack([np.zeros(5), np.ones(5), unit]) * np.asarray(extra_caps)).astype(np.float64)


def draw_actions(probabilities: np.ndarray, seed: int) -> np.ndarray:
  p = np.asarray(probabilities, dtype=np.float64)
  if p.ndim != 2 or p.shape[1] != 16 or not np.isfinite(p).all() or np.any(p < 0):
    raise ValueError("invalid action probabilities")
  total = p.sum(axis=1, keepdims=True)
  if not np.isfinite(total).all() or np.any(total <= 0):
    raise ValueError("action probability rows must have positive finite mass")
  p = p / total
  u = np.random.default_rng(seed).random(len(p))
  return np.minimum(np.sum(u[:, None] > np.cumsum(p, axis=1), axis=1), 15).astype(np.int16)


def build_sampler(seed: int):
  import tensorflow as tf
  tf.keras.utils.set_random_seed(seed)
  return tf.keras.Sequential([
      tf.keras.layers.Input((5,)), tf.keras.layers.Dense(32, activation="relu"),
      tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dense(16),
  ], name="conditional_joint_linewidth_sampler")


def normalized_action_rewards(gaba_squared_error: np.ndarray) -> np.ndarray:
  x = np.asarray(gaba_squared_error, np.float32)
  lower = x.min(axis=1, keepdims=True)
  span = x.max(axis=1, keepdims=True) - lower
  return np.divide(x-lower, span, out=np.zeros_like(x), where=span > 1e-12)
