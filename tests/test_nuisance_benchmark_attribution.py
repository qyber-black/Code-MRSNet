# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

import csv

import unittest
import json
from pathlib import Path

from models.nuisance_invariance.analysis.benchmark_glu_attribution import (
  parse_quantification_csv,
)


def test_parse_quantification_csv(tmp_path):
  path = tmp_path / "E2_MEGA_RAW_Combi_WS_ON_max_quantify.csv"
  rows = [
    ["header"],
    ["Metabolite", "Predicted", "Actual", "Error"],
    ["Spectrum: E2/example/"],
    ["Cr", "0.2", "0.1", "0.1"],
    ["GABA", "0.3", "0.2", "0.1"],
    ["Gln", "0.0", "0.0", "0.0"],
    ["Glu", "0.1", "0.0", "0.1"],
    ["NAA", "1.0", "1.0", "0.0"],
  ]
  with path.open("w", newline="", encoding="utf-8") as handle:
    csv.writer(handle).writerows(rows)

  parsed = parse_quantification_csv(path)

  assert parsed == [{
    "spectrum": "E2/example",
    "predicted": {"Cr": 0.2, "GABA": 0.3, "Gln": 0.0, "Glu": 0.1, "NAA": 1.0},
    "actual": {"Cr": 0.1, "GABA": 0.2, "Gln": 0.0, "Glu": 0.0, "NAA": 1.0},
  }]


def test_parse_quantification_csv_rejects_incomplete_block(tmp_path):
  path = tmp_path / "incomplete.csv"
  path.write_text("Spectrum: E2/example/\nCr,0.2,0.1,0.1\n", encoding="utf-8")

  with unittest.TestCase().assertRaisesRegex(ValueError, "Missing metabolites"):
    parse_quantification_csv(path)


from models.nuisance_invariance.summarize_pilot import (
  classify_contrast, load_four_metabolite_mae, _describe, _paired_sign_flip_pvalue,
)


def test_load_four_metabolite_mae_excludes_naa(tmp_path: Path) -> None:
  payload = {
    "Cr": {"abserror": {"mean": 0.1}},
    "GABA": {"abserror": {"mean": 0.2}},
    "Gln": {"abserror": {"mean": 0.3}},
    "Glu": {"abserror": {"mean": 0.4}},
    "NAA": {"abserror": {"mean": 9.0}},
  }
  path = tmp_path / "benchmark.json"
  path.write_text(json.dumps(payload))
  mean, per_metabolite = load_four_metabolite_mae(path)
  assert mean == 0.25
  assert "NAA" not in per_metabolite


def test_classify_contrast_requires_accuracy_and_stability() -> None:
  assert classify_contrast(-0.01, -0.02) == "promising_both"
  assert classify_contrast(-0.01, 0.02) == "accuracy_only"
  assert classify_contrast(0.01, -0.02) == "stability_only"
  assert classify_contrast(0.01, 0.02) == "no_gain"


def test_describe_uses_sample_sd() -> None:
  result = _describe([1.0, 2.0, 3.0])
  assert result["mean"] == 2.0
  assert result["sample_sd"] == 1.0


def test_sign_flip_minimum_two_sided_p_at_five_folds() -> None:
  assert _paired_sign_flip_pvalue([-1.0] * 5) == 0.0625
