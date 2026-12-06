#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""TensorFlow-only CAEQ/evaluation worker for the three-block OFF-guided ON suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


ARM = "H"
CONDITION = "OFF-guided conditional ON generation"


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def verify_upstream(out: Path) -> dict:
  cfg = matched.binding(out)
  training = read(out / "training_completion.json")
  if not training["donor_gate_pass"] or sha(training["checkpoint"]) != training["checkpoint_sha256"]:
    raise RuntimeError("invalid fixed-G50 generator completion")
  accepted = read(out / "suite_export_acceptance.json")
  if accepted["status"] != "MATCHED_OFF_GUIDED_ON_PILOT_EXPORT_ACCEPTED":
    raise RuntimeError("conditional export is not accepted")
  for name, digest in accepted["artifact_sha256"].items():
    if sha(out / "banks" / name) != digest:
      raise RuntimeError(f"changed conditional bank: {name}")
  diagnostic = read(out / "pair_diagnostic.json")
  if diagnostic["status"] != "MATCHED_OFF_GUIDED_ON_PILOT_DIAGNOSTIC_COMPLETE":
    raise RuntimeError("pair diagnostic is incomplete")
  return cfg


def environment(out: Path) -> None:
  verify_upstream(out)
  matched.tf_environment(out)


def caeq(out: Path, repeat: int) -> None:
  cfg = verify_upstream(out)
  matched.caeq(out, ARM, repeat)
  actual = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
  expected = cfg["baseline_initial_weight_sha256"][f"Q{repeat}"]
  if actual != expected:
    raise RuntimeError(f"conditional Q{repeat} initial weights differ from matched controls")


def evaluate(out: Path, repeat: int) -> None:
  verify_upstream(out)
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model

  with np.load(out / "benchmark_native.npz") as data:
    pairs = data["pairs"]
    reference = data["reference"]
    ids = data["ids"].tolist()
  benchmark_input, _ = mi.evaluation_input(pairs, "A")
  folder = out / "CAEQ" / f"Q{repeat}" / ARM
  done = read(folder / "completion.json")
  if sha(folder / "model.keras") != done["model_sha256"]:
    raise RuntimeError("changed conditional CAEQ model")
  model = AutoencoderQuantifier.load(str(folder))
  raw = model.predict(benchmark_input, verbose=0)
  if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
    raise RuntimeError("invalid conditional benchmark prediction")
  model.predict = lambda inp, verbose=0, values=raw: values.copy()
  analyse_model(
      model,
      benchmark_input,
      reference.copy(),
      str(folder),
      "benchmark_all_max",
      id=ids,
      norm="max",
      save_conc=True,
      verbose=0,
      image_dpi=[],
      create_plots=False,
  )
  official_path = folder / "benchmark_all_max_concentration_errors.json"
  official = read(official_path)
  if official["norm"] != "max" or len(official["predicted"]) != 144:
    raise RuntimeError("wrong official benchmark output")
  result = {
      "condition": CONDITION,
      "official_5met_MAE": official["total"]["abserror"]["mean"],
      "per_metabolite_MAE": {
          metabolite: official[metabolite]["abserror"]["mean"]
          for metabolite in mi.METABOLITES
      },
      "official_JSON_sha256": sha(official_path),
  }
  tf.keras.backend.clear_session()

  benchmark_path = out / "benchmark_completion.json"
  results = read(benchmark_path)["results"] if benchmark_path.exists() else {}
  results[f"Q{repeat}/{ARM}"] = result
  write(benchmark_path, {
      "status": (
          "MATCHED_OFF_GUIDED_ON_THREE_BLOCK_BLOCK_COMPLETE"
          if len(results) == 2 else "MATCHED_OFF_GUIDED_ON_THREE_BLOCK_BLOCK_PARTIAL"
      ),
      "results": results,
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": f"one upstream block with {len(results)} nested CAEQ repeat(s)",
  })
  write(out / f"Q{repeat}_evaluation_receipt.json", {
      "status": f"MATCHED_OFF_GUIDED_ON_Q{repeat}_EVALUATION_COMPLETE",
      "CAEQ_model_sha256": done["model_sha256"],
      "official_JSON_sha256": result["official_JSON_sha256"],
      "official_5met_MAE": result["official_5met_MAE"],
      "completed_unix": time.time(),
  })


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=("environment", "caeq", "evaluate"))
  parser.add_argument("--repeat", type=int, choices=(1, 2), default=1)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  output = args.output.resolve()
  if args.stage == "environment":
    environment(output)
  elif args.stage == "caeq":
    caeq(output, args.repeat)
  else:
    evaluate(output, args.repeat)
