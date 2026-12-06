#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Complete the OFF-guided conditional ON experiment across three matched blocks.

The audited block01 generator/bank/Q1/Q2 results are reused without rerunning.
Blocks02/03 use the identical fixed-G50 method, each followed by Q1/Q2 CAEQ and
the official 144-acquisition max-normalised benchmark.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import (
    binding as source_binding,
    hardlink_or_copy,
)
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write
from models.off_guided_on.analysis import run_matched_off_guided_on_pilot as pilot


SOURCE_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
DIRECT_ROOT = ROOT / "outputs/cycle_gan_run/matched_joint_paired_on_20261106_v1"
PILOT_ROOT = ROOT / "outputs/off_guided_on/matched_off_guided_on_pilot_20261110_v1"
DEFAULT_ROOT = ROOT / "outputs/off_guided_on/matched_off_guided_on_three_block_20261110_v1"
TF_WORKER = ROOT / "models/off_guided_on/analysis/run_matched_off_guided_on_three_block_tfgpu_worker.py"
ARM = "H"
CONDITION = "OFF-guided conditional ON generation"


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def plain(value):
  if isinstance(value, dict):
    return {str(key): plain(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [plain(item) for item in value]
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, np.generic):
    return value.item()
  return value


def verify_pilot_block() -> Path:
  block = (PILOT_ROOT / "block01").resolve()
  benchmark = read(block / "benchmark_completion.json")
  audit = read(PILOT_ROOT / "independent_audit.json")
  if benchmark["status"] != "MATCHED_OFF_GUIDED_ON_Q1_Q2_BENCHMARK_COMPLETE":
    raise RuntimeError("audited block01 Q1/Q2 result is incomplete")
  if set(benchmark["results"]) != {"Q1/H", "Q2/H"}:
    raise RuntimeError("unexpected block01 result set")
  if audit["status"] != "MATCHED_OFF_GUIDED_ON_PILOT_INDEPENDENT_AUDIT_PASS":
    raise RuntimeError("block01 independent audit did not pass")
  return block


def freeze_block(out: Path, source_block: Path, pilot_block: Path) -> None:
  import torch

  out = out.resolve()
  source_block = source_block.resolve()
  if out.exists() or not out.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW block directory under outputs/")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required before freezing a formal block")
  source_cfg = source_binding(source_block)
  source_acceptance = read(source_block / "suite_export_acceptance.json")
  if source_acceptance["status"] != "MATCHED_PAIRED_ON_SUITE_EXPORT_ACCEPTED":
    raise RuntimeError("source paired suite is not accepted")
  pilot_cfg = read(pilot_block / "launch.json")

  source_paths = {
      "launch": source_block / "launch.json",
      "acceptance": source_block / "suite_export_acceptance.json",
      "benchmark": source_block / "benchmark_completion.json",
      "membership": source_block / "membership_labels.npz",
      "benchmark_native": source_block / "benchmark_native.npz",
      "paired_donors": source_block / "paired_donors.npz",
      "paired_manifest": source_block / "paired_donor_manifest.csv",
      "O_input": source_block / "banks/O_input.npy",
      "full_target": source_block / "banks/full_target.npy",
      "labels": source_block / "banks/labels_sum.npy",
      "Q1_weights": source_block / "Q1_initial_weights.json",
      "Q2_weights": source_block / "Q2_initial_weights.json",
  }
  for path in source_paths.values():
    if not path.is_file():
      raise FileNotFoundError(path)
  for name in ("O_input.npy", "full_target.npy", "labels_sum.npy"):
    expected = source_acceptance["artifact_sha256"].get(name)
    if expected is None or sha(source_block / "banks" / name) != expected:
      raise RuntimeError(f"changed source bank: {name}")

  out.mkdir(parents=True)
  banks = out / "banks"
  banks.mkdir()
  link_modes = {}
  for source_name, destination_name in (
      ("membership", "membership_labels.npz"),
      ("benchmark_native", "benchmark_native.npz"),
      ("paired_donors", "paired_donors.npz"),
      ("paired_manifest", "paired_donor_manifest.csv"),
  ):
    link_modes[destination_name] = hardlink_or_copy(
        source_paths[source_name], out / destination_name
    )
  for source_name, destination_name in (
      ("O_input", "O_input.npy"),
      ("full_target", "full_target.npy"),
      ("labels", "labels_sum.npy"),
  ):
    link_modes[destination_name] = hardlink_or_copy(
        source_paths[source_name], banks / destination_name
    )

  code = [
      Path(__file__).resolve(),
      TF_WORKER,
      Path(pilot.__file__).resolve(),
      ROOT / "models/off_guided_on/model.py",
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_paired_on_suite.py",
      ROOT / "mrsnet/gan_torch/cyclegan_1d.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "run-tfgpu.sh",
  ]
  input_paths = list(source_paths.values()) + [
      out / "membership_labels.npz",
      out / "benchmark_native.npz",
      out / "paired_donors.npz",
      out / "paired_donor_manifest.csv",
      banks / "O_input.npy",
      banks / "full_target.npy",
      banks / "labels_sum.npy",
  ]
  training = copy.deepcopy(pilot_cfg["training"])
  training["generator_seed"] = source_cfg["block"]["generator_seed"]
  launch = {
      "status": "MATCHED_OFF_GUIDED_ON_THREE_BLOCK_BLOCK_FROZEN",
      "protocol_version": "matched-off-guided-on-three-block-v1-20261110",
      "authorization": "2026-11-10 user: 请你先完成这个实验",
      "block": copy.deepcopy(source_cfg["block"]),
      "condition": {ARM: CONDITION},
      "scope": (
          f"{source_block.name}, fixed G50, Q1/Q2 CAEQ, official 144-acquisition benchmark"
      ),
      "primary_endpoint": (
          "official max-normalised 5-met MAE; report Cr/GABA/Gln/Glu/NAA; "
          "aggregate each block over Q1/Q2 before three-block mean and sample SD"
      ),
      "selection": "fixed generator epoch50; restored CAEQ validation weights; no phantom selection",
      "prespecified_comparisons": ["H-O", "H-P", "H-J"],
      "model": copy.deepcopy(pilot_cfg["model"]),
      "training": training,
      "donor_gate": pilot_cfg["donor_gate"],
      "fixed_variables": [
          "accepted source O bank and exact 8000/2000 membership",
          "same source-group-disjoint paired donor split",
          "block-specific frozen generator seed",
          "same full-band complex OFF maximum",
          "same Q1/Q2 CAEQ initialisation and shuffle seeds",
          "same native 144-acquisition benchmark and official max analysis",
          "same conditional model and loss weights as audited block01",
      ],
      "interpretation_boundaries": [
          "upstream block is the replication unit; Q1/Q2 are nested CAEQ repeats",
          "paired-donor reconstruction is a necessary check, not phantom efficacy",
          "latent-use and difference-amplitude diagnostics remain mechanism evidence",
      ],
      "paths": {
          "source_block": str(source_block),
          "source_O_bank": str(banks / "O_input.npy"),
          "paired_donors": str(out / "paired_donors.npz"),
          "paired_donor_manifest": str(out / "paired_donor_manifest.csv"),
          "source_manifest": source_cfg["paths"]["source_manifest"],
      },
      "CAEQ": copy.deepcopy(source_cfg["CAEQ"]),
      "baseline_initial_weight_sha256": {
          "Q1": read(source_paths["Q1_weights"])["sha256"],
          "Q2": read(source_paths["Q2_weights"])["sha256"],
      },
      "source_result_sha256": {
          str(path): sha(path)
          for path in (
              source_paths["launch"], source_paths["acceptance"], source_paths["benchmark"]
          )
      },
      "block01_method_source": {
          "launch": str(pilot_block / "launch.json"),
          "launch_sha256": sha(pilot_block / "launch.json"),
          "checkpoint_sha256": read(pilot_block / "training_completion.json")["checkpoint_sha256"],
      },
      "link_modes": link_modes,
      "source_sha256": {str(path): sha(path) for path in code},
      "input_sha256": {str(path): sha(path) for path in dict.fromkeys(input_paths)},
      "torch_environment": {
          "python": sys.version,
          "torch": torch.__version__,
          "numpy": np.__version__,
          "cuda": torch.version.cuda,
          "cudnn": torch.backends.cudnn.version(),
          "gpu": torch.cuda.get_device_name(0),
      },
      "created_unix": time.time(),
  }
  write(out / "launch.json", plain(launch))
  pilot.binding(out)
  print(f"[freeze] {out.name} OFF-guided ON contract PASS", flush=True)


def freeze_all(root: Path, source_root: Path) -> None:
  root = root.resolve()
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW root under outputs/")
  pilot_block = verify_pilot_block()
  root.mkdir(parents=True)
  reuse_paths = {
      "launch": pilot_block / "launch.json",
      "training": pilot_block / "training_completion.json",
      "acceptance": pilot_block / "suite_export_acceptance.json",
      "diagnostic": pilot_block / "pair_diagnostic.json",
      "benchmark": pilot_block / "benchmark_completion.json",
      "audit": PILOT_ROOT / "independent_audit.json",
  }
  write(root / "block01_reuse.json", {
      "status": "AUDITED_BLOCK01_REUSED_WITHOUT_SCIENTIFIC_RERUN",
      "block": str(pilot_block),
      "artifact_sha256": {name: sha(path) for name, path in reuse_paths.items()},
  })
  for index in (2, 3):
    freeze_block(root / f"block{index:02d}", source_root / f"block{index:02d}", pilot_block)
  suite_code = [Path(__file__).resolve(), TF_WORKER, Path(pilot.__file__).resolve()]
  write(root / "suite_launch.json", {
      "status": "MATCHED_OFF_GUIDED_ON_THREE_BLOCK_SUITE_FROZEN",
      "authorization": "2026-11-10 user: 请你先完成这个实验，可以把这个结果放到正文里",
      "blocks": ["block01 reused", "block02 fresh", "block03 fresh"],
      "CAEQ_repeats_per_block": 2,
      "replication_unit": "upstream block mean after Q1/Q2",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "source_root": str(source_root.resolve()),
      "direct_control_root": str(DIRECT_ROOT.resolve()),
      "pilot_root": str(PILOT_ROOT.resolve()),
      "source_sha256": {str(path): sha(path) for path in suite_code},
      "block_launch_sha256": {
          f"block{index:02d}": sha(root / f"block{index:02d}" / "launch.json")
          for index in (2, 3)
      },
      "block01_reuse_sha256": sha(root / "block01_reuse.json"),
      "created_unix": time.time(),
  })
  write(root / "queue_status.json", {
      "status": "FROZEN_NOT_STARTED",
      "fresh_blocks": 2,
      "reused_blocks": 1,
      "created_unix": time.time(),
  })


def run_worker(out: Path, stage: str, repeat: int | None = None) -> None:
  if stage in ("train", "export", "diagnostic"):
    command = [
        sys.executable, str(Path(pilot.__file__).resolve()),
        "--stage", stage, "--output", str(out),
    ]
  else:
    command = [
        str(ROOT / "run-tfgpu.sh"), str(TF_WORKER),
        "--stage", stage, "--output", str(out),
    ]
    if repeat is not None:
      command.extend(("--repeat", str(repeat)))
  label = f"{stage}-Q{repeat}" if repeat is not None else stage
  log_path = out / f"{label}.log"
  if log_path.exists():
    log_path = out / f"{label}-retry-{int(time.time())}.log"
  with log_path.open("x") as stream:
    child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(out / "status.json", {
        "status": "RUNNING",
        "stage": stage,
        "repeat": repeat,
        "pipeline_pid": os.getpid(),
        "worker_pid": child.pid,
        "updated_unix": time.time(),
        "command": command,
        "log": str(log_path),
    })
    code = child.wait()
  if code:
    raise RuntimeError(f"{label} exited {code}; inspect {log_path}")


def run_block(out: Path) -> None:
  pilot.binding(out)
  write(out / "pipeline_launch.json", {
      "pid": os.getpid(),
      "started_unix": time.time(),
      "launch_sha256": sha(out / "launch.json"),
  })
  if not (out / "training_completion.json").is_file():
    run_worker(out, "train")
  if not (out / "suite_export_acceptance.json").is_file():
    run_worker(out, "export")
  if not (out / "pair_diagnostic.json").is_file():
    run_worker(out, "diagnostic")
  if not (out / "tensorflow_environment.json").is_file():
    run_worker(out, "environment")
  for repeat in (1, 2):
    if not (out / "CAEQ" / f"Q{repeat}" / ARM / "completion.json").is_file():
      run_worker(out, "caeq", repeat)
    if not (out / f"Q{repeat}_evaluation_receipt.json").is_file():
      run_worker(out, "evaluate", repeat)
  results = read(out / "benchmark_completion.json")["results"]
  if set(results) != {"Q1/H", "Q2/H"}:
    raise RuntimeError("block benchmark is incomplete")
  write(out / "status.json", {
      "status": "BLOCK_COMPLETE",
      "pipeline_pid": os.getpid(),
      "completed_unix": time.time(),
  })


def _block_result(block: Path, source_block: Path, direct_block: Path) -> dict:
  h = read(block / "benchmark_completion.json")["results"]
  source = read(source_block / "benchmark_completion.json")["results"]
  direct = read(direct_block / "benchmark_completion.json")["results"]
  return {
      "H": {f"Q{q}": h[f"Q{q}/H"] for q in (1, 2)},
      "O": {f"Q{q}": source[f"Q{q}/O"] for q in (1, 2)},
      "P": {f"Q{q}": source[f"Q{q}/P"] for q in (1, 2)},
      "J": {f"Q{q}": direct[f"Q{q}/J"] for q in (1, 2)},
  }


def summarise(root: Path, source_root: Path) -> None:
  pilot_block = verify_pilot_block()
  block_paths = {
      "block01": pilot_block,
      "block02": root / "block02",
      "block03": root / "block03",
  }
  raw = {
      name: _block_result(
          block,
          source_root / name,
          DIRECT_ROOT / name,
      )
      for name, block in block_paths.items()
  }
  block_rows = []
  for block_name, arms in raw.items():
    for arm, repeats in arms.items():
      q_values = [float(repeats[f"Q{q}"]["official_5met_MAE"]) for q in (1, 2)]
      block_rows.append({
          "block": block_name,
          "arm": arm,
          "Q_values": q_values,
          "block_mean_5met_MAE": float(np.mean(q_values)),
          "per_metabolite_block_mean": {
              metabolite: float(np.mean([
                  repeats[f"Q{q}"]["per_metabolite_MAE"][metabolite]
                  for q in (1, 2)
              ]))
              for metabolite in mi.METABOLITES
          },
      })

  summary = {}
  for arm in ("H", "O", "P", "J"):
    rows = [row for row in block_rows if row["arm"] == arm]
    values = np.asarray([row["block_mean_5met_MAE"] for row in rows], dtype=np.float64)
    summary[arm] = {
        "block_means": values.tolist(),
        "mean_5met_MAE": float(values.mean()),
        "sample_SD_across_blocks": float(values.std(ddof=1)),
        "per_metabolite": {},
    }
    for metabolite in mi.METABOLITES:
      met_values = np.asarray([
          row["per_metabolite_block_mean"][metabolite] for row in rows
      ], dtype=np.float64)
      summary[arm]["per_metabolite"][metabolite] = {
          "block_means": met_values.tolist(),
          "mean": float(met_values.mean()),
          "sample_SD_across_blocks": float(met_values.std(ddof=1)),
      }

  comparisons = {}
  for control in ("O", "P", "J"):
    h = np.asarray(summary["H"]["block_means"])
    c = np.asarray(summary[control]["block_means"])
    difference = h - c
    comparisons[f"H-{control}"] = {
        "block_differences": difference.tolist(),
        "mean_difference": float(difference.mean()),
        "sample_SD_across_blocks": float(difference.std(ddof=1)),
        "per_metabolite": {},
    }
    for metabolite in mi.METABOLITES:
      hm = np.asarray(summary["H"]["per_metabolite"][metabolite]["block_means"])
      cm = np.asarray(summary[control]["per_metabolite"][metabolite]["block_means"])
      met_difference = hm - cm
      comparisons[f"H-{control}"]["per_metabolite"][metabolite] = {
          "block_differences": met_difference.tolist(),
          "mean_difference": float(met_difference.mean()),
          "sample_SD_across_blocks": float(met_difference.std(ddof=1)),
      }

  generator_diagnostics = {
      name: {
          "training": read(block / "training_completion.json"),
          "pair_diagnostic": read(block / "pair_diagnostic.json"),
      }
      for name, block in block_paths.items()
  }
  payload = {
      "status": "MATCHED_OFF_GUIDED_ON_THREE_BLOCK_SUMMARY_COMPLETE",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "replication_unit": "upstream block mean after two nested CAEQ repeats",
      "summary": summary,
      "comparisons": comparisons,
      "block_rows": block_rows,
      "raw_results": raw,
      "generator_diagnostics": generator_diagnostics,
      "interpretation_boundary": (
          "descriptive three-block comparison; Q1/Q2 are nested training repeats, not extra blocks"
      ),
  }
  write(root / "three_block_summary.json", plain(payload))
  write(root / "queue_status.json", {
      "status": "COMPLETE_PENDING_INDEPENDENT_AUDIT",
      "summary_sha256": sha(root / "three_block_summary.json"),
      "completed_unix": time.time(),
  })


def queue(root: Path, source_root: Path) -> None:
  write(root / "queue_status.json", {
      "status": "RUNNING",
      "pid": os.getpid(),
      "started_unix": time.time(),
  })
  try:
    for index in (2, 3):
      run_block(root / f"block{index:02d}")
    summarise(root, source_root)
  except Exception as error:
    write(root / "failure.json", {
        "status": "FAILED",
        "error": repr(error),
        "traceback": traceback.format_exc(),
        "failed_unix": time.time(),
    })
    write(root / "queue_status.json", {
        "status": "FAILED",
        "error": repr(error),
        "failed_unix": time.time(),
    })
    raise


def self_test() -> None:
  pilot.self_test()
  if not TF_WORKER.is_file():
    raise FileNotFoundError(TF_WORKER)
  print("OFF-guided ON three-block runner self-test PASS")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--stage", required=True,
      choices=("self-test", "freeze", "queue", "block", "summary"),
  )
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  if args.stage == "self-test":
    self_test()
  elif args.stage == "freeze":
    freeze_all(args.root, args.source_root)
  elif args.stage == "queue":
    queue(args.root.resolve(), args.source_root.resolve())
  elif args.stage == "summary":
    summarise(args.root.resolve(), args.source_root.resolve())
  else:
    if args.output is None:
      parser.error("--output is required for --stage block")
    run_block(args.output.resolve())


if __name__ == "__main__":
  main()
