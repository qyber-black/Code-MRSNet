# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Validated I/O for a pre-rendered CycleGAN peak-shape SIM source."""

from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import numpy as np


ACQUISITIONS = ("edit_on", "edit_off")


def sha256(path: str | Path) -> str:
  digest = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _canonical(array: np.ndarray, key: str) -> np.ndarray:
  value = np.asarray(array)
  if value.ndim == 4 and value.shape[1] == 1:
    value = value[:, 0]
  if value.ndim != 3 or value.shape[1] != 2:
    raise ValueError(
        f"peak-shape source {key} must have shape (N,2,L) or "
        f"(N,1,2,L), got {value.shape}"
    )
  return value


def load_peakshape_source(
    path: str | Path,
    *,
    target_len: int,
    expected_count: int | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
  """Load and validate a paired, commonly normalised ON/OFF source."""

  source_path = Path(path).expanduser().resolve()
  payload = joblib.load(source_path, mmap_mode="r")
  if not isinstance(payload, dict):
    raise ValueError("peak-shape source must be a joblib dictionary")
  missing = [key for key in ACQUISITIONS if key not in payload]
  if missing:
    raise ValueError(f"peak-shape source is missing acquisitions: {missing}")

  arrays = {
      key: _canonical(payload[key], key)
      for key in ACQUISITIONS
  }
  shapes = {key: value.shape for key, value in arrays.items()}
  if len({shape for shape in shapes.values()}) != 1:
    raise ValueError(f"peak-shape ON/OFF shapes differ: {shapes}")
  n_samples, _, length = arrays["edit_off"].shape
  if length != int(target_len):
    raise ValueError(
        f"peak-shape source length {length} != requested {target_len}"
    )
  if expected_count is not None and n_samples != int(expected_count):
    raise ValueError(
        f"peak-shape source count {n_samples} != SIM metadata count "
        f"{expected_count}"
    )
  for key, value in arrays.items():
    if value.dtype != np.float32:
      raise ValueError(f"peak-shape source {key} dtype must be float32")
    if not np.isfinite(value).all():
      raise ValueError(f"peak-shape source {key} contains non-finite values")

  off = arrays["edit_off"]
  magnitude = np.sqrt(np.square(off[:, 0]) + np.square(off[:, 1]))
  off_max = magnitude.max(axis=1)
  if np.max(np.abs(off_max - 1.0)) > 2e-5:
    raise ValueError(
        "peak-shape source is not commonly normalised by max |edit_off|"
    )

  summary = {
      "path": str(source_path),
      "sha256": sha256(source_path),
      "n_samples": int(n_samples),
      "target_len": int(length),
      "shapes": {key: list(shape) for key, shape in shapes.items()},
      "dtype": "float32",
      "normalisation": "shared max complex magnitude of edit_off",
      "off_max_abs_error": float(np.max(np.abs(off_max - 1.0))),
  }
  return arrays, summary
