#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ten-seed CAEQ spread for the accepted RSH S/O/P/D banks.

Q1/Q2 are reused from the independently audited source experiments.  This
runner freezes and fits Q3--Q10 only, with matched initialisation and shuffle
seeds across S/O/P/D within each upstream block.  No generator or spectral
bank is retrained or regenerated.
"""

from __future__ import annotations

import argparse
import hashlib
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
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import (
    hardlink_or_copy,
)
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import (
    sha,
    write,
)


PRIMARY_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
DOSE_THREE_ROOT = (
    ROOT / "outputs/off_guided_on/matched_diff_residual_dose_three_block_20261111_v1"
)
DOSE_BLOCK_ROOTS = {
    "block01": ROOT / "outputs/off_guided_on/matched_diff_residual_dose_20261110_v2/block01",
    "block02": DOSE_THREE_ROOT / "workers/block02/block01",
    "block03": DOSE_THREE_ROOT / "workers/block03/block01",
}
DEFAULT_ROOT = ROOT / "outputs/off_guided_on/rsh_quantifier_seed_spread_20261114_v1"
ARMS = ("S", "O", "P", "D")
NEW_REPEATS = tuple(range(3, 11))
ALL_REPEATS = tuple(range(1, 11))
METABOLITES = tuple(mi.METABOLITES)
CONDITIONS = {
    "S": "original noisy simulation",
    "O": "OFF-only NG-RSH^M",
    "P": "independent OFF/ON NG-RSH^{M,I}",
    "D": "OFF-only O plus same-row simulated DIFF NG-RSH^{M,D}",
}
COMPARISONS = (("O", "S"), ("P", "O"), ("D", "O"), ("D", "P"))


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


def require(condition: bool, message: str) -> None:
  if not condition:
    raise RuntimeError(message)


def binding(out: Path) -> dict:
  cfg = read(out / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in cfg[group].items():
      require(sha(path) == digest, f"changed frozen {group}: {path}")
  return cfg


def dose_block(block_id: str) -> Path:
  return DOSE_BLOCK_ROOTS[block_id]


def derived_seed(block_id: str, repeat: int, role: str) -> int:
  payload = f"rsh-quantifier-seed-spread-v1:{block_id}:Q{repeat}:{role}".encode()
  value = int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")
  return value or 1


def source_old_result(primary: Path, dose: Path, arm: str, repeat: int) -> dict:
  if arm == "D":
    return read(dose / "benchmark_completion.json")["results"][f"Q{repeat}/L0"]
  primary_result = read(primary / "benchmark_completion.json")
  if arm in ("O", "P"):
    return primary_result["results"][f"Q{repeat}/{arm}"]
  reused = Path(primary_result["reused_control"]["source"])
  return read(reused)["results"][f"Q{repeat}/A"]


def freeze(root: Path) -> None:
  root = root.resolve()
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW root under outputs/")
  audit = read(DOSE_THREE_ROOT / "independent_three_block_audit.json")
  require(
      audit["status"] == "MATCHED_DIFF_RESIDUAL_THREE_BLOCK_INDEPENDENT_AUDIT_PASS",
      "three-block D source lacks its independent audit",
  )
  root.mkdir(parents=True)
  code_paths = [
      Path(__file__),
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_paired_on_suite.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "mrsnet/dataset.py",
      ROOT / "run-tfgpu.sh",
  ]
  for index in range(1, 4):
    block_id = f"block{index:02d}"
    primary = PRIMARY_ROOT / block_id
    dose = dose_block(block_id)
    primary_launch = read(primary / "launch.json")
    dose_launch = read(dose / "launch.json")
    primary_acceptance = read(primary / "suite_export_acceptance.json")
    dose_acceptance = read(dose / "suite_export_acceptance.json")
    require(
        primary_acceptance["status"] == "MATCHED_PAIRED_ON_SUITE_EXPORT_ACCEPTED",
        f"{block_id}: primary S/O/P export is not accepted",
    )
    require(
        dose_acceptance["status"] == "MATCHED_DIFF_RESIDUAL_DOSE_EXPORT_ACCEPTED",
        f"{block_id}: D/L0 export is not accepted",
    )
    require(primary_launch["block"]["id"] == block_id, f"{block_id}: primary identity")
    require(dose_launch["block"]["id"] == block_id, f"{block_id}: dose identity")

    primary_banks = primary / "banks"
    dose_banks = dose / "banks"
    source_paths = {
        "primary_launch": primary / "launch.json",
        "primary_acceptance": primary / "suite_export_acceptance.json",
        "primary_benchmark": primary / "benchmark_completion.json",
        "dose_launch": dose / "launch.json",
        "dose_acceptance": dose / "suite_export_acceptance.json",
        "dose_benchmark": dose / "benchmark_completion.json",
        "membership": primary / "membership_labels.npz",
        "benchmark_native": primary / "benchmark_native.npz",
        "S_input": primary_banks / "S_input.npy",
        "O_input": primary_banks / "O_input.npy",
        "P_input": primary_banks / "P_input.npy",
        "D_input": dose_banks / "L0_input.npy",
        "full_target": primary_banks / "full_target.npy",
        "labels": primary_banks / "labels_sum.npy",
        "three_block_audit": DOSE_THREE_ROOT / "independent_three_block_audit.json",
    }
    for path in source_paths.values():
      require(path.is_file(), f"{block_id}: missing source {path}")
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      require(
          sha(primary / name) == sha(dose / name),
          f"{block_id}: primary/dose {name} mismatch",
      )
    for name in ("S_input.npy", "O_input.npy", "full_target.npy", "labels_sum.npy"):
      require(
          sha(primary_banks / name) == sha(dose_banks / name),
          f"{block_id}: primary/dose {name} mismatch",
      )
    for name in ("S_input.npy", "O_input.npy", "P_input.npy", "full_target.npy", "labels_sum.npy"):
      require(
          sha(primary_banks / name) == primary_acceptance["artifact_sha256"][name],
          f"{block_id}: changed accepted primary bank {name}",
      )
    require(
        sha(dose_banks / "L0_input.npy") == dose_acceptance["artifact_sha256"]["L0_input.npy"],
        f"{block_id}: changed accepted D/L0 bank",
    )

    out = root / block_id
    banks = out / "banks"
    banks.mkdir(parents=True)
    link_modes = {
        "membership_labels.npz": hardlink_or_copy(source_paths["membership"], out / "membership_labels.npz"),
        "benchmark_native.npz": hardlink_or_copy(source_paths["benchmark_native"], out / "benchmark_native.npz"),
    }
    for arm in ARMS:
      link_modes[f"{arm}_input.npy"] = hardlink_or_copy(
          source_paths[f"{arm}_input"], banks / f"{arm}_input.npy"
      )
    link_modes["full_target.npy"] = hardlink_or_copy(
        source_paths["full_target"], banks / "full_target.npy"
    )
    link_modes["labels_sum.npy"] = hardlink_or_copy(
        source_paths["labels"], banks / "labels_sum.npy"
    )

    o_bank = np.load(banks / "O_input.npy", mmap_mode="r")
    d_bank = np.load(banks / "D_input.npy", mmap_mode="r")
    require(o_bank.shape == d_bank.shape == (10000, 2, 2, 2048), "unexpected bank shape")
    off_difference = 0.0
    for start in range(0, 10000, 256):
      stop = min(start + 256, 10000)
      off_difference = max(
          off_difference,
          float(np.max(np.abs(o_bank[start:stop, 0] - d_bank[start:stop, 0]))),
      )
    require(off_difference == 0.0, f"{block_id}: D changed O OFF")

    initial_seeds = list(primary_launch["block"]["quantifier_initialisation_seeds"])
    shuffle_seeds = list(primary_launch["block"]["quantifier_shuffle_seeds"])
    require(len(initial_seeds) == len(shuffle_seeds) == 2, "expected Q1/Q2 source seeds")
    require(
        initial_seeds == list(dose_launch["block"]["quantifier_initialisation_seeds"])
        and shuffle_seeds == list(dose_launch["block"]["quantifier_shuffle_seeds"]),
        f"{block_id}: existing D and S/O/P Q seeds differ",
    )
    initial_seeds.extend(derived_seed(block_id, repeat, "initialisation") for repeat in NEW_REPEATS)
    shuffle_seeds.extend(derived_seed(block_id, repeat, "shuffle") for repeat in NEW_REPEATS)
    require(len(set(initial_seeds + shuffle_seeds)) == 20, f"{block_id}: seed collision")
    block = dict(primary_launch["block"])
    block["quantifier_initialisation_seeds"] = initial_seeds
    block["quantifier_shuffle_seeds"] = shuffle_seeds

    artifact_sha = {path.name: sha(path) for path in banks.iterdir()}
    write(out / "suite_export_acceptance.json", {
        "status": "RSH_QUANTIFIER_SEED_SPREAD_BANKS_ACCEPTED",
        "rows": 10000,
        "arms": list(ARMS),
        "artifact_sha256": artifact_sha,
        "D_vs_O_OFF_max_difference": off_difference,
        "source_three_block_audit_sha256": sha(source_paths["three_block_audit"]),
    })
    cfg = {
        "status": "RSH_QUANTIFIER_SEED_SPREAD_BLOCK_FROZEN",
        "protocol_version": "rsh-quantifier-seed-spread-q1-q10-v1-20261114",
        "authorization": "2026-11-14 user: 好的开始",
        "block": block,
        "conditions": CONDITIONS,
        "new_repeats": list(NEW_REPEATS),
        "reused_repeats": [1, 2],
        "primary_endpoint": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
        "prespecified_comparisons": [f"{left}-{right}" for left, right in COMPARISONS],
        "selection": "all Q3-Q10 seeds frozen before training; no adaptive stopping or benchmark selection",
        "fixed_variables": [
            "accepted existing S/O/P/D banks; no generator training or spectral regeneration",
            "same 10000 identities, labels and 8000/2000 membership",
            "same CAEQ architecture, loss and early-stopping rule",
            "matched initialisation and shuffle seeds across arms within block and repeat",
            "same native 144-acquisition benchmark and official max analysis",
        ],
        "CAEQ": primary_launch["CAEQ"],
        "paths": {name: str(path) for name, path in source_paths.items()},
        "link_modes": link_modes,
        "source_sha256": {str(path): sha(path) for path in code_paths},
        "input_sha256": {str(path): sha(path) for path in source_paths.values()},
        "created_unix": time.time(),
    }
    write(out / "launch.json", plain(cfg))
    binding(out)
    write(out / "status.json", {
        "status": "FROZEN_NOT_STARTED",
        "new_CAEQ_fits": len(ARMS) * len(NEW_REPEATS),
        "created_unix": time.time(),
    })
  write(root / "queue_status.json", {
      "status": "THREE_BLOCKS_FROZEN_NOT_STARTED",
      "new_CAEQ_fits": 3 * len(ARMS) * len(NEW_REPEATS),
      "new_official_evaluations": 3 * len(ARMS) * len(NEW_REPEATS),
      "total_seeds_per_block_arm_after_completion": 10,
      "created_unix": time.time(),
  })
  print(f"[freeze] {root} PASS; 96 new matched CAEQ fits", flush=True)


def environment(out: Path) -> None:
  binding(out)
  matched.tf_environment(out)


def caeq(out: Path, arm: str, repeat: int) -> None:
  binding(out)
  require(arm in ARMS and repeat in NEW_REPEATS, "invalid new CAEQ cell")
  matched.caeq(out, arm, repeat)


def evaluate_cell(out: Path, arm: str, repeat: int) -> None:
  binding(out)
  require(arm in ARMS and repeat in NEW_REPEATS, "invalid evaluation cell")
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model

  folder = out / "CAEQ" / f"Q{repeat}" / arm
  done = read(folder / "completion.json")
  require(sha(folder / "model.keras") == done["model_sha256"], "changed CAEQ model")
  with np.load(out / "benchmark_native.npz") as data:
    pairs = data["pairs"]
    reference = data["reference"]
    ids = data["ids"].tolist()
  benchmark_input, _ = mi.evaluation_input(pairs, "A")
  model = AutoencoderQuantifier.load(str(folder))
  raw = model.predict(benchmark_input, verbose=0)
  require(np.isfinite(raw).all() and np.all(raw.max(axis=1) > 0), "invalid prediction")
  model.predict = lambda inp, verbose=0, values=raw: values.copy()
  analyse_model(
      model, benchmark_input, reference.copy(), str(folder), "benchmark_all_max",
      id=ids, norm="max", save_conc=True, verbose=0, image_dpi=[], create_plots=False,
  )
  official_path = folder / "benchmark_all_max_concentration_errors.json"
  official = read(official_path)
  require(official["norm"] == "max" and len(official["predicted"]) == 144, "bad official output")
  error = np.asarray(official["error"], dtype=np.float64)
  require(error.shape == (144, 5), "bad official error shape")
  total = float(np.abs(error).mean())
  require(np.isclose(total, official["total"]["abserror"]["mean"], atol=1e-15), "total mismatch")
  write(folder / "evaluation_completion.json", {
      "status": "RSH_QUANTIFIER_SEED_CELL_EVALUATED",
      "arm": arm,
      "repeat": repeat,
      "official_5met_MAE": total,
      "per_metabolite_MAE": {
          met: float(np.abs(error[:, index]).mean())
          for index, met in enumerate(METABOLITES)
      },
      "official_JSON_sha256": sha(official_path),
      "benchmark_rows": 144,
      "normalisation": "official max",
      "evaluated_unix": time.time(),
  })
  tf.keras.backend.clear_session()


def run_worker(out: Path, stage: str, arm: str | None = None, repeat: int | None = None) -> None:
  interpreter = [str(ROOT / "run-tfgpu.sh")]
  command = interpreter + [str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)]
  if arm is not None:
    command += ["--arm", arm]
  if repeat is not None:
    command += ["--repeat", str(repeat)]
  label = stage + (f"-Q{repeat}-{arm}" if arm is not None else "")
  log = out / f"{label}.log"
  with log.open("x") as stream:
    child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(out / "status.json", {
        "status": "RUNNING", "stage": stage, "arm": arm, "repeat": repeat,
        "pipeline_pid": os.getpid(), "worker_pid": child.pid,
        "command": command, "log": str(log), "updated_unix": time.time(),
    })
    code = child.wait()
  if code:
    raise RuntimeError(f"{out.name} {label} exited {code}; inspect {log}")


def run_block(out: Path) -> None:
  binding(out)
  if not (out / "tensorflow_environment.json").is_file():
    run_worker(out, "environment")
  for repeat in NEW_REPEATS:
    for arm in ARMS:
      folder = out / "CAEQ" / f"Q{repeat}" / arm
      if not (folder / "completion.json").is_file():
        run_worker(out, "caeq", arm, repeat)
      if not (folder / "evaluation_completion.json").is_file():
        run_worker(out, "evaluate-cell", arm, repeat)
  write(out / "status.json", {
      "status": "BLOCK_COMPLETE", "new_CAEQ_fits": 32,
      "new_official_evaluations": 32, "completed_unix": time.time(),
  })


def cell_result(root: Path, block_id: str, arm: str, repeat: int) -> dict:
  out = root / block_id
  cfg = read(out / "launch.json")
  if repeat <= 2:
    return source_old_result(Path(cfg["paths"]["primary_launch"]).parent,
                             Path(cfg["paths"]["dose_launch"]).parent,
                             arm, repeat)
  return read(out / "CAEQ" / f"Q{repeat}" / arm / "evaluation_completion.json")


def mean_sd(values: list[float]) -> dict:
  array = np.asarray(values, dtype=np.float64)
  return {
      "values": array.tolist(),
      "mean": float(array.mean()),
      "sample_SD": float(array.std(ddof=1)),
  }


def pooled_within_block_sd(block_rows: list[dict]) -> float:
  variances = [float(row["sample_SD"]) ** 2 for row in block_rows]
  return float(np.sqrt(np.mean(variances)))


def summarise(root: Path) -> None:
  rows = {}
  raw = {}
  for arm in ARMS:
    block_summaries = {}
    block_means = []
    met_block_means = {met: [] for met in METABOLITES}
    met_seed_rows = {met: [] for met in METABOLITES}
    for index in range(1, 4):
      block_id = f"block{index:02d}"
      results = [cell_result(root, block_id, arm, repeat) for repeat in ALL_REPEATS]
      totals = [float(item["official_5met_MAE"]) for item in results]
      met_values = {
          met: [float(item["per_metabolite_MAE"][met]) for item in results]
          for met in METABOLITES
      }
      block_summaries[block_id] = {
          "five_metabolite_MAE": mean_sd(totals),
          "per_metabolite": {met: mean_sd(values) for met, values in met_values.items()},
      }
      block_means.append(float(np.mean(totals)))
      for met in METABOLITES:
        met_block_means[met].append(float(np.mean(met_values[met])))
        met_seed_rows[met].append(block_summaries[block_id]["per_metabolite"][met])
      raw[f"{block_id}/{arm}"] = results
    five_seed_rows = [block_summaries[f"block{index:02d}"]["five_metabolite_MAE"] for index in range(1, 4)]
    rows[arm] = {
        "condition": CONDITIONS[arm],
        "blocks": block_summaries,
        "official_5met_MAE": {
            "block_means": block_means,
            "mean": float(np.mean(block_means)),
            "sample_SD_across_blocks": float(np.std(block_means, ddof=1)),
            "pooled_within_block_seed_SD": pooled_within_block_sd(five_seed_rows),
        },
        "per_metabolite": {
            met: {
                "block_means": values,
                "mean": float(np.mean(values)),
                "sample_SD_across_blocks": float(np.std(values, ddof=1)),
                "pooled_within_block_seed_SD": pooled_within_block_sd(met_seed_rows[met]),
            }
            for met, values in met_block_means.items()
        },
    }

  comparisons = {}
  for left, right in COMPARISONS:
    block_rows = []
    block_means = []
    for index in range(1, 4):
      block_id = f"block{index:02d}"
      deltas = [
          float(raw[f"{block_id}/{left}"][repeat - 1]["official_5met_MAE"])
          - float(raw[f"{block_id}/{right}"][repeat - 1]["official_5met_MAE"])
          for repeat in ALL_REPEATS
      ]
      row = mean_sd(deltas)
      block_rows.append(row)
      block_means.append(row["mean"])
    comparisons[f"{left}-{right}"] = {
        "blocks": {f"block{index + 1:02d}": row for index, row in enumerate(block_rows)},
        "block_mean_differences": block_means,
        "mean_difference": float(np.mean(block_means)),
        "sample_SD_across_block_mean_differences": float(np.std(block_means, ddof=1)),
        "pooled_within_block_paired_seed_SD": pooled_within_block_sd(block_rows),
        "same_direction_in_all_three_blocks": bool(np.all(np.asarray(block_means) > 0)
                                                    or np.all(np.asarray(block_means) < 0)),
    }
  write(root / "ten_seed_summary.json", {
      "status": "RSH_QUANTIFIER_TEN_SEED_SUMMARY_COMPLETE",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "seed_design": "Q1/Q2 reused; Q3-Q10 newly fit; seeds matched across arms within block",
      "replication": {
          "upstream_blocks": 3,
          "quantifier_seeds_per_block_arm": 10,
          "official_benchmark_rows": 144,
          "block_SD": "sample SD across the three block means after averaging ten Q seeds",
          "seed_SD": "root-mean-square of the three within-block sample seed SDs",
      },
      "rows": rows,
      "matched_comparisons": comparisons,
  })


def queue(root: Path) -> None:
  write(root / "queue_status.json", {
      "status": "RUNNING", "pid": os.getpid(), "started_unix": time.time(),
      "new_CAEQ_fits": 96, "new_official_evaluations": 96,
  })
  try:
    for index in range(1, 4):
      block_id = f"block{index:02d}"
      write(root / "queue_status.json", {
          "status": "RUNNING", "pid": os.getpid(), "block": block_id,
          "updated_unix": time.time(), "new_CAEQ_fits": 96,
      })
      run_block(root / block_id)
    summarise(root)
    write(root / "queue_status.json", {
        "status": "COMPLETE_PENDING_INDEPENDENT_AUDIT", "pid": os.getpid(),
        "summary_sha256": sha(root / "ten_seed_summary.json"),
        "completed_unix": time.time(), "new_CAEQ_fits": 96,
        "new_official_evaluations": 96,
    })
  except Exception as exc:
    write(root / "failure.json", {
        "status": "FAILED", "error": repr(exc), "traceback": traceback.format_exc(),
        "failed_unix": time.time(),
    })
    write(root / "queue_status.json", {
        "status": "FAILED", "pid": os.getpid(), "error": repr(exc),
        "failed_unix": time.time(),
    })
    raise


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=(
      "freeze", "queue", "environment", "caeq", "evaluate-cell", "summarise",
  ))
  parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--arm", choices=ARMS)
  parser.add_argument("--repeat", type=int, choices=NEW_REPEATS)
  args = parser.parse_args()
  out = args.output.resolve()
  if args.stage == "freeze":
    freeze(out)
  elif args.stage == "queue":
    queue(out)
  elif args.stage == "environment":
    environment(out)
  elif args.stage == "caeq":
    require(args.arm is not None and args.repeat is not None, "arm/repeat required")
    caeq(out, args.arm, args.repeat)
  elif args.stage == "evaluate-cell":
    require(args.arm is not None and args.repeat is not None, "arm/repeat required")
    evaluate_cell(out, args.arm, args.repeat)
  elif args.stage == "summarise":
    summarise(out)


if __name__ == "__main__":
  main()
