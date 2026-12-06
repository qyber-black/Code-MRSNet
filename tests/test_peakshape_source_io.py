# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from models.cyclegan.peakshape_source_io import load_peakshape_source


def valid_payload(n: int = 3, length: int = 16) -> dict[str, np.ndarray]:
  off = np.zeros((n, 1, 2, length), dtype=np.float32)
  on = np.zeros_like(off)
  off[:, 0, 0, 2] = 1.0
  on[:, 0, 0, 2] = 0.8
  on[:, 0, 1, 5] = 0.2
  return {"edit_on": on, "edit_off": off}


def test_load_peakshape_source_accepts_canonical_export() -> None:
  with TemporaryDirectory() as directory:
    path = Path(directory) / "source.joblib"
    joblib.dump(valid_payload(), path, compress=0)
    arrays, summary = load_peakshape_source(
        path, target_len=16, expected_count=3
    )
    assert arrays["edit_on"].shape == (3, 2, 16)
    assert arrays["edit_off"].shape == (3, 2, 16)
    assert summary["n_samples"] == 3
    assert summary["off_max_abs_error"] == 0.0


def test_load_peakshape_source_rejects_bad_normalisation() -> None:
  with TemporaryDirectory() as directory:
    path = Path(directory) / "source.joblib"
    payload = valid_payload()
    payload["edit_off"] *= 0.5
    joblib.dump(payload, path, compress=0)
    try:
      load_peakshape_source(path, target_len=16, expected_count=3)
    except ValueError as error:
      assert "not commonly normalised" in str(error)
    else:
      raise AssertionError("bad normalisation was accepted")


def test_load_peakshape_source_rejects_count_mismatch() -> None:
  with TemporaryDirectory() as directory:
    path = Path(directory) / "source.joblib"
    joblib.dump(valid_payload(), path, compress=0)
    try:
      load_peakshape_source(path, target_len=16, expected_count=4)
    except ValueError as error:
      assert "count 3" in str(error)
    else:
      raise AssertionError("count mismatch was accepted")
