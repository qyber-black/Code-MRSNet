# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for frozen-model one-factor nuisance challenge construction."""

from __future__ import annotations

import numpy as np

from models.nuisance_invariance.analysis.one_factor_challenge import (
  IDENTITY_DRAW,
  _prediction_metrics,
  generate_factor_challenge,
  project_draw,
)
from models.nuisance_invariance.paired_nuisance import NuisanceDraw, NuisancePrior, normalize_by_off_max


def _toy_clean(samples: int = 2, length: int = 64) -> np.ndarray:
  grid = np.linspace(-1.0, 1.0, length, dtype=np.float32)
  peak = np.exp(-np.square(grid / 0.15)).astype(np.float32)
  spectra = np.zeros((samples, 2, 2, length), dtype=np.float32)
  spectra[:, :, 1] = peak
  return np.stack([normalize_by_off_max(row) for row in spectra])


def test_project_draw_keeps_only_requested_coordinate() -> None:
  draw = NuisanceDraw(0.1, 0.2, 3.0, 1.1, 2.0, 0.03, 0.02, 0.01)
  assert project_draw(draw, "phase0") == NuisanceDraw(0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
  assert project_draw(draw, "zero") == IDENTITY_DRAW
  assert project_draw(draw, "composite") == draw


def test_zero_and_gain_are_identity_after_renormalization() -> None:
  clean = _toy_clean()
  indices = np.array([7, 11])
  prior = NuisancePrior()
  zero = generate_factor_challenge(clean, indices, factor="zero", seed=13, prior=prior)
  gain = generate_factor_challenge(clean, indices, factor="gain", seed=13, prior=prior)
  np.testing.assert_allclose(zero, clean, atol=1e-6)
  np.testing.assert_allclose(gain, clean, atol=1e-6)


def test_factor_challenge_is_row_stable() -> None:
  clean = _toy_clean()
  indices = np.array([7, 11])
  prior = NuisancePrior()
  first = generate_factor_challenge(clean, indices, factor="shift", seed=13, prior=prior)
  second = generate_factor_challenge(clean[::-1], indices[::-1], factor="shift", seed=13, prior=prior)
  np.testing.assert_array_equal(first, second[::-1])


def test_max_evaluation_matches_rowwise_benchmark_normalization() -> None:
  targets = np.array([[0.2, 0.1, 0.05, 0.05, 0.1]], dtype=np.float32)
  clean = np.array([[0.1, 0.2, 0.05, 0.05, 0.1]], dtype=np.float32)
  challenge = np.array([[0.3, 0.15, 0.075, 0.075, 0.15]], dtype=np.float32)
  result = _prediction_metrics(challenge, clean, targets, evaluation_norm="max")
  assert result["mae"] == 0.0
  np.testing.assert_allclose(result["prediction_shift_mae"], 0.2, rtol=0, atol=1e-8)
