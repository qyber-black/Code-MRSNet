#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""TensorFlow-only recovery worker for the frozen OFF-guided ON pilot.

The frozen scientific runner imports PyTorch at module load, while the project's
TensorFlow GPU environment intentionally excludes PyTorch.  This worker verifies
the frozen launch and completed upstream receipts, then performs only environment,
Q1 CAEQ, and official evaluation stages.  It never trains or exports the generator.
"""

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
DIRECT_ROOT = ROOT / "outputs/cycle_gan_run/matched_joint_paired_on_20261106_v1"
OFFDIFF_ROOT = ROOT / "outputs/cycle_gan_run/matched_joint_offdiff_pilot_20261109_v1"


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def verify_upstream(out: Path) -> dict:
  cfg = matched.binding(out)
  training = read(out / "training_completion.json")
  if not training["donor_gate_pass"] or sha(training["checkpoint"]) != training["checkpoint_sha256"]:
    raise RuntimeError("invalid frozen generator completion")
  accepted = read(out / "suite_export_acceptance.json")
  if accepted["status"] != "MATCHED_OFF_GUIDED_ON_PILOT_EXPORT_ACCEPTED":
    raise RuntimeError("conditional export is not accepted")
  for name, digest in accepted["artifact_sha256"].items():
    if sha(out / "banks" / name) != digest:
      raise RuntimeError(f"changed conditional bank: {name}")
  if not (out / "pair_diagnostic.json").is_file():
    raise RuntimeError("pair diagnostic is incomplete")
  return cfg


def freeze_q2(out: Path) -> None:
  cfg = verify_upstream(out)
  q1 = read(out.parent / "pilot_summary.json")
  if not q1["expansion_gate_pass"]:
    raise RuntimeError("Q1 did not pass the prespecified H < P expansion gate")
  if (out / "CAEQ/Q2/H/completion.json").exists():
    raise RuntimeError("Q2 already has a completion receipt")
  source = Path(cfg["paths"]["source_block"])
  source_initial = read(source / "Q2_initial_weights.json")
  worker = Path(__file__).resolve()
  write(out / "q2_extension.json", {
      "status": "MATCHED_OFF_GUIDED_ON_Q2_EXTENSION_FROZEN",
      "authorization": cfg["authorization"],
      "trigger": {
          "gate": q1["expansion_gate"],
          "H_5met_MAE": q1["pilot"]["official_5met_MAE"],
          "P_5met_MAE": q1["controls"]["independent_pair_P"]["official_5met_MAE"],
          "pass": True,
      },
      "scope": "same block01 bank and official benchmark; one fresh Q2 CAEQ repeat only",
      "initialisation_seed": cfg["block"]["quantifier_initialisation_seeds"][1],
      "shuffle_seed": cfg["block"]["quantifier_shuffle_seeds"][1],
      "expected_initial_weight_sha256": source_initial["sha256"],
      "source_Q2_initial_weights_file_sha256": sha(source / "Q2_initial_weights.json"),
      "source_benchmark_completion_sha256": sha(source / "benchmark_completion.json"),
      "direct_joint_benchmark_completion_sha256": sha(DIRECT_ROOT / "block01/benchmark_completion.json"),
      "frozen_launch_sha256": sha(out / "launch.json"),
      "worker_sha256": sha(worker),
      "created_unix": time.time(),
  })


def verify_q2_extension(out: Path) -> dict:
  extension = read(out / "q2_extension.json")
  if extension["status"] != "MATCHED_OFF_GUIDED_ON_Q2_EXTENSION_FROZEN":
    raise RuntimeError("invalid Q2 extension contract")
  if sha(Path(__file__).resolve()) != extension["worker_sha256"]:
    raise RuntimeError("Q2 worker changed after extension freeze")
  if sha(out / "launch.json") != extension["frozen_launch_sha256"]:
    raise RuntimeError("frozen Q1 launch changed before Q2")
  source = Path(verify_upstream(out)["paths"]["source_block"])
  if sha(source / "Q2_initial_weights.json") != extension["source_Q2_initial_weights_file_sha256"]:
    raise RuntimeError("source Q2 initial weights changed")
  if sha(source / "benchmark_completion.json") != extension["source_benchmark_completion_sha256"]:
    raise RuntimeError("source control result changed")
  if sha(DIRECT_ROOT / "block01/benchmark_completion.json") != extension["direct_joint_benchmark_completion_sha256"]:
    raise RuntimeError("direct-joint control result changed")
  return extension


def environment(out: Path) -> None:
  verify_upstream(out)
  matched.tf_environment(out)


def caeq(out: Path, repeat: int) -> None:
  cfg = verify_upstream(out)
  extension = verify_q2_extension(out) if repeat == 2 else None
  matched.caeq(out, ARM, repeat)
  actual = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
  expected = (
      extension["expected_initial_weight_sha256"]
      if extension is not None else cfg["baseline_initial_weight_sha256"]["Q1"]
  )
  if actual != expected:
    raise RuntimeError(f"conditional Q{repeat} initial weights differ from matched controls")


def evaluate(out: Path, repeat: int) -> None:
  cfg = verify_upstream(out)
  extension = verify_q2_extension(out) if repeat == 2 else None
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
    raise RuntimeError("wrong conditional official benchmark output")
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
  prior_results = read(benchmark_path)["results"] if benchmark_path.exists() else {}
  prior_results[f"Q{repeat}/{ARM}"] = result
  write(benchmark_path, {
      "status": (
          "MATCHED_OFF_GUIDED_ON_Q1_Q2_BENCHMARK_COMPLETE"
          if repeat == 2 else "MATCHED_OFF_GUIDED_ON_PILOT_BENCHMARK_COMPLETE"
      ),
      "results": prior_results,
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": f"one upstream block with {len(prior_results)} nested CAEQ repeat(s)",
      "tensorflow_only_recovery_worker": True,
  })

  source_results = read(Path(cfg["paths"]["source_block"]) / "benchmark_completion.json")["results"]
  direct_results = read(DIRECT_ROOT / "block01/benchmark_completion.json")["results"]
  controls = {
      "OFF_only_O": source_results[f"Q{repeat}/O"],
      "independent_pair_P": source_results[f"Q{repeat}/P"],
      "direct_joint_J": direct_results[f"Q{repeat}/J"],
  }
  if repeat == 1:
    offdiff_results = read(OFFDIFF_ROOT / "block01/benchmark_completion.json")["results"]
    controls["joint_OFFDIFF_K"] = offdiff_results["Q1/K"]
  pilot_value = float(result["official_5met_MAE"])
  comparisons = {
      name: {
          "control_5met_MAE": float(value["official_5met_MAE"]),
          "pilot_minus_control": pilot_value - float(value["official_5met_MAE"]),
      }
      for name, value in controls.items()
  }
  expansion_gate_pass = pilot_value < float(controls["independent_pair_P"]["official_5met_MAE"])
  root = out.parent
  summary_path = root / ("q2_summary.json" if repeat == 2 else "pilot_summary.json")
  summary_payload = {
      "status": "MATCHED_OFF_GUIDED_ON_SINGLE_BLOCK_SCREEN_COMPLETE",
      "repeat": f"Q{repeat}",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "pilot": result,
      "controls": controls,
      "comparisons": comparisons,
      "expansion_gate": f"H < same-block/Q{repeat} independent P",
      "expansion_gate_pass": expansion_gate_pass,
      "next_step": (
          "review both nested Q repeats before any block expansion"
          if repeat == 2 else (
              "run Q2 before any block expansion"
              if expansion_gate_pass else "stop unchanged recipe; do not add Q2 or blocks"
          )
      ),
      "interpretation_boundary": (
          "one block and one Q repeat; a screening result, not a replicated method conclusion"
      ),
  }
  if repeat == 2:
    q1 = read(root / "pilot_summary.json")
    q1_h = float(q1["pilot"]["official_5met_MAE"])
    q1_o = float(q1["controls"]["OFF_only_O"]["official_5met_MAE"])
    q1_p = float(q1["controls"]["independent_pair_P"]["official_5met_MAE"])
    q1_j = float(q1["controls"]["direct_joint_J"]["official_5met_MAE"])
    q2_o = float(controls["OFF_only_O"]["official_5met_MAE"])
    q2_p = float(controls["independent_pair_P"]["official_5met_MAE"])
    q2_j = float(controls["direct_joint_J"]["official_5met_MAE"])
    summary_payload["two_repeat_means"] = {
        "H": (q1_h + pilot_value) / 2.0,
        "O": (q1_o + q2_o) / 2.0,
        "P": (q1_p + q2_p) / 2.0,
        "J": (q1_j + q2_j) / 2.0,
    }
    summary_payload["two_repeat_checks"] = {
        "H_below_P_in_both_Q_repeats": q1_h < q1_p and pilot_value < q2_p,
        "H_below_O_in_both_Q_repeats": q1_h < q1_o and pilot_value < q2_o,
    }
  write(summary_path, summary_payload)
  frozen_runner = ROOT / "models/off_guided_on/analysis/run_matched_off_guided_on_pilot.py"
  receipt_path = out / ("q2_tfgpu_recovery_receipt.json" if repeat == 2 else "tfgpu_recovery_receipt.json")
  write(receipt_path, {
      "status": f"TENSORFLOW_ONLY_Q{repeat}_PATH_RECOVERY_COMPLETE",
      "reason": "frozen scientific runner imports PyTorch absent from .venv-tfgpu",
      "scientific_rerun": False,
      "generator_retrained": False,
      "bank_reexported": False,
      "frozen_launch_sha256": sha(out / "launch.json"),
      "frozen_runner_sha256": sha(frozen_runner),
      "recovery_worker": str(Path(__file__).resolve()),
      "recovery_worker_sha256": sha(Path(__file__).resolve()),
      "checkpoint_sha256": read(out / "training_completion.json")["checkpoint_sha256"],
      "H_bank_sha256": read(out / "suite_export_acceptance.json")["artifact_sha256"]["H_input.npy"],
      "CAEQ_model_sha256": done["model_sha256"],
      "official_JSON_sha256": result["official_JSON_sha256"],
      "summary_sha256": sha(summary_path),
      "q2_extension_sha256": sha(out / "q2_extension.json") if extension is not None else None,
      "completed_unix": time.time(),
  })
  write(out / "status.json", {
      "status": f"BLOCK_Q{repeat}_COMPLETE_VIA_TENSORFLOW_ONLY_RECOVERY",
      "completed_unix": time.time(),
  })
  write(root / "queue_status.json", {
      "status": f"Q{repeat}_COMPLETE_VIA_TENSORFLOW_ONLY_RECOVERY",
      "summary_sha256": sha(summary_path),
      "recovery_receipt_sha256": sha(receipt_path),
      "completed_unix": time.time(),
  })


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=("environment", "freeze-q2", "caeq", "evaluate"))
  parser.add_argument("--repeat", type=int, choices=(1, 2), default=1)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  output = args.output.resolve()
  if args.stage == "environment":
    environment(output)
  elif args.stage == "freeze-q2":
    freeze_q2(output)
  elif args.stage == "caeq":
    caeq(output, args.repeat)
  else:
    evaluate(output, args.repeat)
