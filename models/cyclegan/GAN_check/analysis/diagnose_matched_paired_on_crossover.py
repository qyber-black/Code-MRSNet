#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fixed-CAEQ crossover diagnostic for matched S/O/N/P input banks.

Each already-trained CAEQ is evaluated on the SIM-validation inputs from all
four construction cells while labels and membership remain fixed.  This is a
synthetic label-consistency/domain-response diagnostic, not a phantom result
and not a replacement for official 5-met MAE.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RUN = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
DEFAULT_OUTPUT = (
    ROOT
    / "outputs/analysis/matched_paired_on_consistency_20261105/v1/crossover.json"
)
ARMS = ("S", "O", "N", "P")
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")


def sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def read(path: Path) -> dict:
  return json.loads(path.read_text())


def model_folder(run: Path, block: Path, arm: str, repeat: int) -> Path:
  if arm != "S":
    return block / "CAEQ" / f"Q{repeat}" / arm
  primary = Path(read(block / "launch.json")["paths"]["primary_control_block"])
  return primary / "CAEQ" / f"Q{repeat}" / "A"


def score(prediction: np.ndarray, target: np.ndarray) -> dict:
  error = prediction.astype(np.float64) - target.astype(np.float64)
  return {
      "5met_fraction_MAE": float(np.mean(np.abs(error))),
      "per_metabolite_MAE": {
          metabolite: float(np.mean(np.abs(error[:, index])))
          for index, metabolite in enumerate(METABOLITES)
      },
      "per_metabolite_signed_bias": {
          metabolite: float(np.mean(error[:, index]))
          for index, metabolite in enumerate(METABOLITES)
      },
  }


def aggregate(rows: list[dict]) -> dict:
  output: dict[str, dict] = {}
  for trained in ARMS:
    output[trained] = {}
    for input_arm in ARMS:
      block_values = []
      block_per_met = {metabolite: [] for metabolite in METABOLITES}
      for block_id in ("block01", "block02", "block03"):
        selected = [
            row for row in rows
            if row["block"] == block_id
            and row["trained_arm"] == trained
            and row["input_arm"] == input_arm
        ]
        if len(selected) != 2:
          raise RuntimeError("expected two nested Q repeats per cell")
        block_values.append(float(np.mean([
            row["score"]["5met_fraction_MAE"] for row in selected
        ])))
        for metabolite in METABOLITES:
          block_per_met[metabolite].append(float(np.mean([
              row["score"]["per_metabolite_MAE"][metabolite]
              for row in selected
          ])))
      values = np.asarray(block_values)
      output[trained][input_arm] = {
          "block_means": values.tolist(),
          "mean_5met_fraction_MAE": float(values.mean()),
          "sample_SD_across_blocks": float(values.std(ddof=1)),
          "per_metabolite": {
              metabolite: {
                  "block_means": block_per_met[metabolite],
                  "mean_MAE": float(np.mean(block_per_met[metabolite])),
                  "sample_SD_across_blocks": float(
                      np.std(block_per_met[metabolite], ddof=1)
                  ),
              }
              for metabolite in METABOLITES
          },
      }
  return output


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  args = parser.parse_args()
  run = args.run.resolve()
  output = args.output.resolve()
  if output.exists():
    raise FileExistsError(f"refusing to overwrite {output}")

  import tensorflow as tf
  from mrsnet.ae_quantifier import AutoencoderQuantifier

  rows = []
  input_hashes = {}
  maximum_own_input_score_difference = 0.0
  for block_index in range(1, 4):
    block = run / f"block{block_index:02d}"
    with np.load(block / "membership_labels.npz") as split:
      validation = np.asarray(split["validation"], dtype=np.int64)
    target = np.asarray(np.load(block / "banks/labels_sum.npy", mmap_mode="r")[validation])
    inputs = {
        arm: np.asarray(
            np.load(block / "banks" / f"{arm}_input.npy", mmap_mode="r")[validation]
        )
        for arm in ARMS
    }
    for path in (
        block / "membership_labels.npz",
        block / "banks/labels_sum.npy",
        *(block / "banks" / f"{arm}_input.npy" for arm in ARMS),
    ):
      input_hashes[str(path.resolve())] = sha256(path)

    for repeat in (1, 2):
      for trained in ARMS:
        folder = model_folder(run, block, trained, repeat)
        completion = read(folder / "completion.json")
        if sha256(folder / "model.keras") != completion["model_sha256"]:
          raise RuntimeError(f"changed saved model: {folder}")
        model = AutoencoderQuantifier.load(str(folder))
        for input_arm in ARMS:
          prediction = np.asarray(model.predict(inputs[input_arm], verbose=0))
          if prediction.shape != target.shape or not np.isfinite(prediction).all():
            raise RuntimeError(
                f"invalid prediction {block.name} Q{repeat} {trained}->{input_arm}"
            )
          result = score(prediction, target)
          if trained == input_arm:
            expected = float(completion["validation_scores"]["Q_MAE"])
            maximum_own_input_score_difference = max(
                maximum_own_input_score_difference,
                abs(result["5met_fraction_MAE"] - expected),
            )
          rows.append({
              "block": block.name,
              "repeat": repeat,
              "trained_arm": trained,
              "input_arm": input_arm,
              "score": result,
              "model_sha256": completion["model_sha256"],
          })
        tf.keras.backend.clear_session()

  if maximum_own_input_score_difference > 5e-7:
    raise AssertionError(
        "own-input replay differs from saved validation Q_MAE: "
        f"{maximum_own_input_score_difference}"
    )
  payload = {
      "status": "MATCHED_PAIRED_ON_CAEQ_CROSSOVER_DIAGNOSTIC_COMPLETE",
      "run": str(run),
      "metric": (
          "MAE between CAEQ output and known normalized five-metabolite SIM labels; "
          "not physical-mM phantom MAE"
      ),
      "replication_unit": "upstream block mean after two nested Q repeats",
      "rows": rows,
      "aggregate": aggregate(rows),
      "maximum_own_input_score_difference": maximum_own_input_score_difference,
      "input_hashes": input_hashes,
      "implementation_sha256": sha256(Path(__file__)),
      "boundaries": [
          "diagnostic only; no model training or checkpoint selection",
          "same SIM-validation identities and labels within each block",
          "cross-input response measures model/domain compatibility, not physical concentration error",
          "does not use or select on the 144-acquisition phantom benchmark",
      ],
  }
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
  print(json.dumps({
      "status": payload["status"],
      "output": str(output),
      "sha256": sha256(output),
      "maximum_own_input_score_difference": maximum_own_input_score_difference,
  }, indent=2))


if __name__ == "__main__":
  main()
