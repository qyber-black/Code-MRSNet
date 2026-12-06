#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""TensorFlow-only worker for the matched clean-OFF unlocked suite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


ARMS = ("UP", "UG", "UF")
ARM_NAMES = {
    "UP": "Paste-Unlocked",
    "UG": "GAN-Unlocked",
    "UF": "CFM-Unlocked",
}


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def evaluate(out: Path) -> None:
  matched.binding(out)
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model

  with np.load(out / "benchmark_native.npz") as data:
    pairs = data["pairs"]
    reference = data["reference"]
    ids = data["ids"].tolist()
  benchmark_input, _ = mi.evaluation_input(pairs, "A")
  results = {}
  for repeat in (1, 2):
    for arm in ARMS:
      folder = out / "CAEQ" / f"Q{repeat}" / arm
      done = read(folder / "completion.json")
      if sha(folder / "model.keras") != done["model_sha256"]:
        raise RuntimeError(f"saved CAEQ changed: {arm} Q{repeat}")
      model = AutoencoderQuantifier.load(str(folder))
      raw = model.predict(benchmark_input, verbose=0)
      if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
        raise RuntimeError(f"invalid predictions: {arm} Q{repeat}")
      model.predict = lambda inp, verbose=0, values=raw: values.copy()
      analyse_model(
          model, benchmark_input, reference.copy(), str(folder), "benchmark_all_max",
          id=ids, norm="max", save_conc=True, verbose=0,
          image_dpi=[], create_plots=False,
      )
      result_path = folder / "benchmark_all_max_concentration_errors.json"
      official = read(result_path)
      if official["norm"] != "max" or len(official["predicted"]) != 144:
        raise RuntimeError("wrong official benchmark output")
      results[f"Q{repeat}/{arm}"] = {
          "condition": ARM_NAMES[arm],
          "official_5met_MAE": official["total"]["abserror"]["mean"],
          "per_metabolite_MAE": {
              met: official[met]["abserror"]["mean"] for met in mi.METABOLITES
          },
          "official_JSON_sha256": sha(result_path),
      }
      tf.keras.backend.clear_session()
  write(out / "benchmark_completion.json", {
      "status": "CLEAN_OFF_UNLOCKED_BLOCK_BENCHMARK_COMPLETE",
      "results": results,
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream block with two nested Q repeats",
      "tensorflow_only_recovery_worker": True,
  })


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=("environment", "caeq", "evaluate"))
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--arm", choices=ARMS)
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()
  out = args.output.resolve()
  if args.stage == "environment":
    matched.tf_environment(out)
  elif args.stage == "caeq":
    if args.arm is None or args.repeat is None:
      raise ValueError("caeq requires --arm and --repeat")
    matched.caeq(out, args.arm, args.repeat)
  else:
    evaluate(out)
