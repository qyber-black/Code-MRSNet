# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the counterfactual nuisance-invariance route."""

from __future__ import annotations

import numpy as np
import pytest

from models.nuisance_invariance.data import make_fold_assignments, validate_alignment
from models.nuisance_invariance.paired_nuisance import (
  NuisanceDraw,
  NuisancePrior,
  apply_paired_nuisance,
  generate_view_bank,
  normalize_by_off_max,
)


def _toy_clean(samples: int = 4, length: int = 64) -> np.ndarray:
  grid = np.linspace(-1.0, 1.0, length, dtype=np.float32)
  peak = np.exp(-np.square(grid / 0.15)).astype(np.float32)
  spectra = np.zeros((samples, 2, 2, length), dtype=np.float32)
  for sample in range(samples):
    spectra[sample, 0, 1] = peak * (1.0 + 0.1 * sample)
    spectra[sample, 1, 1] = peak * (0.8 + 0.1 * sample)
  return np.stack([normalize_by_off_max(row) for row in spectra])


def test_zero_nuisance_preserves_normalized_spectra() -> None:
  clean = _toy_clean(samples=1)[0]
  draw = NuisanceDraw(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
  actual = apply_paired_nuisance(clean, draw, np.random.default_rng(1))
  np.testing.assert_allclose(actual, clean, atol=1e-6)


def test_view_bank_is_reproducible_and_counterfactual() -> None:
  clean = _toy_clean()
  prior = NuisancePrior(
    phase0_limit=0.1,
    phase1_limit=0.05,
    shift_limit=1.0,
    gain_limit=0.1,
    line_broadening_sigma_min=0.5,
    line_broadening_sigma_max=1.5,
    baseline_scale_min=0.001,
    baseline_scale_max=0.005,
    colored_noise_scale_min=0.001,
    colored_noise_scale_max=0.005,
    white_noise_scale_min=0.001,
    white_noise_scale_max=0.005,
  )
  first = generate_view_bank(clean, views=2, seed=7, prior=prior)
  second = generate_view_bank(clean, views=2, seed=7, prior=prior)
  assert first.shape == (4, 2, 2, 2, 64)
  np.testing.assert_array_equal(first, second)
  assert np.mean(np.abs(first[:, 0] - first[:, 1])) > 0
  off_magnitudes = np.sqrt(np.sum(np.square(first[:, :, 0]), axis=2))
  np.testing.assert_allclose(np.max(off_magnitudes, axis=-1), 1.0, atol=1e-5)


def test_fold_assignments_are_reproducible_and_balanced() -> None:
  first = make_fold_assignments(101, 5, 11)
  second = make_fold_assignments(101, 5, 11)
  np.testing.assert_array_equal(first, second)
  counts = np.bincount(first)
  assert counts.max() - counts.min() <= 1


def test_alignment_rejects_mismatched_rows() -> None:
  clean = _toy_clean()
  concentrations = np.zeros((4, 5), dtype=np.float32)
  views = np.zeros((3, 2, 2, 2, 64), dtype=np.float32)
  with pytest.raises(ValueError, match="views do not align"):
    validate_alignment(clean, concentrations, views)
