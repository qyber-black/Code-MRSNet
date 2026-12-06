# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Aligned SIM, nuisance-view, and held-out challenge data utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from mrsnet.dataset import Dataset

DEFAULT_METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
DEFAULT_ACQUISITIONS = ("edit_off", "edit_on")
DEFAULT_DATATYPES = ("imaginary", "real")


def load_sim_arrays(
  sim_path: str | Path,
  *,
  gan_path: str | Path | None = None,
  metabolites: Sequence[str] = DEFAULT_METABOLITES,
  acquisitions: Sequence[str] = DEFAULT_ACQUISITIONS,
  datatypes: Sequence[str] = DEFAULT_DATATYPES,
  target_length: int = 2048,
  concentration_norm: str = "sum",
  max_samples: int | None = None,
  force_clean: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
  """Export clean SIM or an aligned ``gan_path`` tensor through MRSNet's contract."""

  if gan_path is None:
    dataset = Dataset.load(str(sim_path), force_clean=force_clean)
  else:
    dataset = Dataset.load(str(sim_path), force_clean=False, gan_path=str(gan_path))
  spectra, concentrations = dataset.export(
    metabolites=list(metabolites),
    acquisitions=list(acquisitions),
    datatype=list(datatypes),
    n_fft_pts=target_length,
    norm=concentration_norm,
    normalise=True,
    verbose=0,
  )
  if max_samples is not None:
    spectra = spectra[:max_samples]
    concentrations = concentrations[:max_samples]
  return np.asarray(spectra, dtype=np.float32), np.asarray(concentrations, dtype=np.float32)


def flatten_spectra(spectra: np.ndarray) -> np.ndarray:
  """Flatten acquisition and datatype into the CAEQ channel dimension."""

  spectra = np.asarray(spectra, dtype=np.float32)
  if spectra.ndim != 4:
    raise ValueError(f"Expected [N, A, D, F], got {spectra.shape}")
  return spectra.reshape(spectra.shape[0], spectra.shape[1] * spectra.shape[2], spectra.shape[3])


def make_fold_assignments(size: int, folds: int, seed: int) -> np.ndarray:
  """Return deterministic balanced fold IDs, matching MRSNet's shuffled round-robin logic."""

  if size < 2:
    raise ValueError("At least two samples are required")
  if folds < 2 or folds > size:
    raise ValueError(f"folds must be in [2, {size}], got {folds}")
  rng = np.random.default_rng(seed)
  permutation = rng.permutation(size)
  assignments = np.empty(size, dtype=np.int16)
  assignments[permutation] = np.arange(size, dtype=np.int64) % folds
  return assignments


def validate_alignment(
  clean: np.ndarray,
  concentrations: np.ndarray,
  views: np.ndarray,
  challenge: np.ndarray | None = None,
) -> None:
  """Fail fast if any counterfactual tensor can no longer share labels by row."""

  clean = np.asarray(clean)
  concentrations = np.asarray(concentrations)
  views = np.asarray(views)
  if clean.ndim != 4:
    raise ValueError(f"clean must have shape [N, A, D, F], got {clean.shape}")
  if concentrations.ndim != 2 or concentrations.shape[0] != clean.shape[0]:
    raise ValueError(f"concentrations do not align with clean spectra: {concentrations.shape} vs {clean.shape}")
  if views.ndim != 5 or views.shape[0] != clean.shape[0] or views.shape[2:] != clean.shape[1:]:
    raise ValueError(f"views do not align with clean spectra: {views.shape} vs {clean.shape}")
  if views.shape[1] < 2:
    raise ValueError("At least two counterfactual views per content are required")
  if challenge is not None and np.asarray(challenge).shape != clean.shape:
    raise ValueError(f"challenge does not align with clean spectra: {np.asarray(challenge).shape} vs {clean.shape}")
  for name, array in (("clean", clean), ("concentrations", concentrations), ("views", views)):
    if not np.all(np.isfinite(array)):
      raise ValueError(f"{name} contains NaN or infinite values")


def save_manifest(path: str | Path, payload: dict[str, object]) -> None:
  """Write a stable JSON manifest next to a generated view bank."""

  Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
