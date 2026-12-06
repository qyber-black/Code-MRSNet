#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Descriptive matched comparisons of completed CFM arm F with arms C and D.

This script performs no training and no model selection. It recomputes absolute
errors from the six saved predictions per arm, averages the two Q repeats within
each block, and treats the three block means as the replication units. The
series summaries are descriptive because F-C and F-D were not prespecified in
the original A-E statistical plan.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
AE = ROOT / "outputs/cycle_gan_run/matched_fullband_mrsnet_20261014_v1"
F = ROOT / "outputs/cfm/matched_fullband_f_20261023_v3"
MANIFEST = ROOT / "outputs/analysis/matched_protocol_20261006/group_benchmark_adoption_v1/benchmark144_series.csv"
OUT = ROOT / "outputs/analysis/matched_fullband_f_comparison_20261023_v1"
BLOCKS = ("block01", "block02", "block03")
ARMS = ("C", "D", "F")
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
ENDPOINTS = ("5met", *METABOLITES)


def read_json(path: Path) -> dict:
  return json.loads(path.read_text())


def sha256(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def prediction_path(block: str, repeat: int, arm: str) -> Path:
  base = F if arm == "F" else AE
  return base / block / "CAEQ" / f"Q{repeat}" / arm / "benchmark_all_max_concentration_errors.json"


def main() -> None:
  if OUT.exists():
    raise FileExistsError(f"refusing to overwrite {OUT}")
  assert read_json(AE / "three_block_summary.json")["status"] == "PASS"
  assert read_json(F / "three_block_summary.json")["status"] == "PASS"
  rows = list(csv.DictReader(MANIFEST.open(newline="")))
  assert len(rows) == 144
  series = np.array([row["series"] for row in rows])
  unique_series = sorted(set(series.tolist()))
  assert len(unique_series) == 14

  # block, Q repeat, arm, acquisition, metabolite
  error = np.empty((3, 2, 3, 144, 5), dtype=np.float64)
  bound = {}
  common_true = None
  for bi, block in enumerate(BLOCKS):
    for qi, repeat in enumerate((1, 2)):
      for ai, arm in enumerate(ARMS):
        path = prediction_path(block, repeat, arm)
        result = read_json(path)
        predicted = np.asarray(result["predicted"], dtype=np.float64)
        true = np.asarray(result["true"], dtype=np.float64)
        assert result["norm"] == "max"
        assert predicted.shape == true.shape == (144, 5)
        assert np.isfinite(predicted).all() and np.isfinite(true).all()
        if common_true is None:
          common_true = true
        np.testing.assert_allclose(true, common_true, rtol=0, atol=1e-14)
        error[bi, qi, ai] = np.abs(predicted - true)
        np.testing.assert_allclose(
            error[bi, qi, ai].mean(),
            result["total"]["abserror"]["mean"],
            rtol=0,
            atol=1e-14,
        )
        bound[str(path.relative_to(ROOT))] = sha256(path)

  block_error = error.mean(axis=1)
  summary = read_json(F / "three_block_summary.json")
  np.testing.assert_allclose(
      block_error[:, 2].mean(axis=(1, 2)),
      summary["official_5met_MAE"]["block_means"],
      rtol=0,
      atol=1e-14,
  )

  # Average blocks before forming the established 14 series summaries.
  acquisition_error = block_error.mean(axis=0)
  extended = np.concatenate(
      (acquisition_error.mean(axis=-1, keepdims=True), acquisition_error), axis=-1
  )
  per_series = np.stack(
      [extended[:, series == name].mean(axis=1) for name in unique_series], axis=1
  )

  contrasts = []
  for label, left, right in (("F-C", 2, 0), ("F-D", 2, 1)):
    for ei, endpoint in enumerate(ENDPOINTS):
      series_difference = per_series[left, :, ei] - per_series[right, :, ei]
      block_difference = block_error[:, left] - block_error[:, right]
      if endpoint == "5met":
        block_values = block_difference.mean(axis=(1, 2))
      else:
        block_values = block_difference[:, :, ei - 1].mean(axis=1)
      contrasts.append(
          {
              "contrast": label,
              "endpoint": endpoint,
              "mean_series_difference": float(series_difference.mean()),
              "lower_series": int(np.sum(series_difference < 0)),
              "tie_series": int(np.sum(series_difference == 0)),
              "higher_series": int(np.sum(series_difference > 0)),
              "strict_lower_fraction_all14": float(np.mean(series_difference < 0)),
              "acquisition_weighted_difference": float(block_values.mean()),
              "paired_block_difference_sampleSD_ddof1": float(block_values.std(ddof=1)),
              "block_differences": block_values.tolist(),
          }
      )

  OUT.mkdir(parents=True)
  with (OUT / "descriptive_contrasts.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(contrasts[0]))
    writer.writeheader()
    writer.writerows(contrasts)
  receipt = {
      "status": "PASS",
      "scope": "descriptive post-completion comparisons; no prespecified inferential test",
      "arms": list(ARMS),
      "blocks": 3,
      "nested_Q_repeats_per_block": 2,
      "benchmark_acquisitions": 144,
      "series": 14,
      "normalisation": "official max",
      "contrasts": contrasts,
      "input_sha256": bound,
  }
  (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
  print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
  main()
