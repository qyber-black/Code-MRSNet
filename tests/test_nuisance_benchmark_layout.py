# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for legacy benchmark-path publication."""

from __future__ import annotations

from pathlib import Path

from models.nuisance_invariance.constants import MODEL_ARCHITECTURE
from models.nuisance_invariance.training import publish_benchmark_link


def test_publish_benchmark_link_uses_parseable_layout(tmp_path: Path) -> None:
  model_dir = tmp_path / "fold-0" / "clean_erm"
  model_dir.mkdir(parents=True)
  link = publish_benchmark_link(
    model_dir,
    benchmark_root=tmp_path / "data" / "model",
    experiment_id="pilot_seed13",
    arm="clean_erm",
    fold=0,
    batch_size=16,
    epochs=200,
  )
  assert link.is_symlink()
  assert link.resolve() == model_dir.resolve()
  assert link.parts[-11:] == (
    MODEL_ARCHITECTURE,
    "Cr-GABA-Gln-Glu-NAA",
    "megapress",
    "edit_off-edit_on",
    "imaginary-real",
    "sum",
    "16",
    "200",
    "counterfactual_views_v1",
    "pilot_seed13_clean_erm",
    "fold-0",
  )
