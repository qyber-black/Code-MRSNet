#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched CAEQ seed spread for ROI scale/texture controls.

The accepted R0/F0/FO/RO Q1/Q2 cells are reused.  Missing seeds are fit to
reach ten seeds for R0, F0, FO and the donor-free scale arm, and five seeds for
RO and the Gaussian ROI-noise arm.  No spectral bank or generator is rebuilt.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import hardlink_or_copy
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write
from models.cyclegan.GAN_check.analysis.run_roi_scale_paired_texture_factorial import finalise


FACTORIAL_ROOT = ROOT / "outputs/cycle_gan_run/roi_scale_paired_texture_factorial_20261115_v1"
OLD_ROOT = ROOT / "outputs/cycle_gan_run/matched_five_arm_20261006"
CONTROL_ROOT = ROOT / "outputs/cycle_gan_run/donor_free_roi_controls_20261116_v1"
SEED_SOURCE_ROOT = ROOT / "outputs/off_guided_on/rsh_quantifier_seed_spread_20261114_v1"
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/roi_control_quantifier_seed_spread_20261116_v1"

ARMS = ("R0", "F0", "FO", "DFScale", "RO", "DFNoise")
SEED_COUNTS = {"R0": 10, "F0": 10, "FO": 10, "DFScale": 10, "RO": 5, "DFNoise": 5}
REUSED_ARMS = frozenset(("R0", "F0", "FO", "RO"))
NEW_ARMS = frozenset(("DFScale", "DFNoise"))
METABOLITES = tuple(mi.METABOLITES)
CONDITIONS = {
    "R0": "ROI scale; no measured texture; ROI-only",
    "F0": "full-band Paste scale; no measured texture; ROI-only",
    "FO": "full-band Paste scale; measured OFF HP33 texture; ROI-only",
    "DFScale": "donor-free empirical scale draw; no measured texture; ROI-only",
    "RO": "ROI scale; measured OFF HP33 texture; ROI-only",
    "DFNoise": "full-band Paste scale; power-matched Gaussian OFF ROI noise; ROI-only",
}
SCALE_RULES = {
    "R0": "roi_restricted",
    "RO": "roi_restricted",
    "F0": "full_restricted",
    "FO": "full_restricted",
    "DFScale": "fixed_saved",
    "DFNoise": "fixed_saved",
}
COMPARISONS = (
    ("F0", "R0", 10),
    ("FO", "F0", 10),
    ("DFScale", "R0", 10),
    ("DFScale", "F0", 10),
    ("RO", "R0", 5),
    ("FO", "RO", 5),
    ("DFNoise", "F0", 5),
    ("DFNoise", "FO", 5),
)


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


def arm_binding(out: Path) -> dict:
  return matched.binding(out)


def expected_new(arm: str, repeat: int) -> bool:
  return repeat <= SEED_COUNTS[arm] and (arm in NEW_ARMS or repeat >= 3)


def source_arm(block_id: str, arm: str) -> dict[str, Path | str]:
  if arm == "R0":
    source = OLD_ROOT / block_id
    return {
        "input": source / "banks/B_input.npy",
        "target": source / "banks/restricted_target.npy",
        "labels": source / "banks/labels_sum.npy",
        "membership": source / "membership_labels.npz",
        "benchmark": source / "benchmark_native.npz",
        "source_root": source,
        "source_internal_arm": "B",
    }
  if arm in ("F0", "FO", "RO"):
    source = FACTORIAL_ROOT / block_id / arm
    return {
        "input": source / "banks/A_input.npy",
        "target": source / "banks/full_target.npy",
        "labels": source / "banks/labels_sum.npy",
        "membership": source / "membership_labels.npz",
        "benchmark": source / "benchmark_native.npz",
        "source_root": source,
        "source_internal_arm": "A",
    }
  source = CONTROL_ROOT / block_id / arm
  return {
      "input": source / "banks/A_input.npy",
      "target": source / "banks/full_target.npy",
      "labels": source / "banks/labels_sum.npy",
      "membership": source / "membership_labels.npz",
      "benchmark": source / "benchmark_native.npz",
      "benchmark_input": source / "banks/benchmark_input.npy",
      "source_root": source,
      "source_internal_arm": "A",
  }


def reused_result(block_id: str, arm: str, repeat: int) -> dict:
  require(arm in REUSED_ARMS and repeat in (1, 2), "not a reused cell")
  if arm == "R0":
    return read(OLD_ROOT / block_id / "benchmark_completion.json")["results"][f"Q{repeat}/B"]
  return read(FACTORIAL_ROOT / block_id / arm / "benchmark_completion.json")["results"][f"Q{repeat}"]


def reused_folder(block_id: str, arm: str, repeat: int) -> Path:
  require(arm in REUSED_ARMS and repeat in (1, 2), "not a reused cell")
  if arm == "R0":
    return OLD_ROOT / block_id / "CAEQ" / f"Q{repeat}" / "B"
  return FACTORIAL_ROOT / block_id / arm / "CAEQ" / f"Q{repeat}" / "A"


def source_status_checks() -> None:
  require(
      read(FACTORIAL_ROOT / "independent_audit.json")["status"]
      == "ROI_SCALE_PAIRED_TEXTURE_INDEPENDENT_AUDIT_PASS",
      "factorial independent audit is not complete",
  )
  require(
      read(CONTROL_ROOT / "completion.json")["status"]
      == "DONOR_FREE_ROI_CONTROLS_COMPLETE_AUDIT_PASS",
      "donor-free banks are not accepted",
  )
  require(
      read(SEED_SOURCE_ROOT / "independent_audit.json")["status"]
      == "RSH_QUANTIFIER_TEN_SEED_INDEPENDENT_AUDIT_PASS",
      "Q3-Q10 seed source is not independently accepted",
  )


def make_benchmark_input(block_id: str, arm: str, source: dict[str, Path | str]) -> np.ndarray:
  if arm in NEW_ARMS:
    return np.load(Path(source["benchmark_input"]))
  with np.load(Path(source["benchmark"])) as data:
    pairs = np.asarray(data["pairs"], dtype=np.float32)
  values, _ = finalise(pairs, SCALE_RULES[arm])
  return values


def freeze(root: Path) -> None:
  root = root.resolve()
  if root.exists() or not root.is_relative_to((ROOT / "outputs/cycle_gan_run").resolve()):
    raise ValueError("choose a NEW root under outputs/cycle_gan_run")
  source_status_checks()
  root.mkdir(parents=True)
  code_paths = [
      Path(__file__),
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_roi_scale_paired_texture_factorial.py",
      ROOT / "models/cyclegan/GAN_check/analysis/build_donor_free_roi_controls.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "mrsnet/dataset.py",
      ROOT / "run-tfgpu.sh",
  ]
  source_receipts = [
      FACTORIAL_ROOT / "independent_audit.json",
      CONTROL_ROOT / "completion.json",
      CONTROL_ROOT / "independent_audit.json",
      SEED_SOURCE_ROOT / "independent_audit.json",
  ]
  root_launch = {
      "status": "ROI_CONTROL_QUANTIFIER_SEED_SPREAD_FROZEN",
      "protocol_version": "roi-control-mixed-q5-q10-v1-20261116",
      "authorization": "2026-11-16 user: 继续下一阶段",
      "scope": "CAEQ seed expansion and official evaluation only; no bank, GAN, FCNN or manuscript change",
      "seed_counts": SEED_COUNTS,
      "reused": "accepted R0/F0/FO/RO Q1/Q2; no duplicate fits",
      "new_CAEQ_fits": 126,
      "new_official_evaluations": 126,
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "comparisons": [f"{left}-{right}:Q1-Q{count}" for left, right, count in COMPARISONS],
      "source_sha256": {str(path): sha(path) for path in code_paths},
      "input_sha256": {str(path): sha(path) for path in source_receipts},
      "created_unix": time.time(),
  }
  write(root / "launch.json", plain(root_launch))

  for block_index in range(1, 4):
    block_id = f"block{block_index:02d}"
    seed_cfg = read(SEED_SOURCE_ROOT / block_id / "launch.json")
    require(len(seed_cfg["block"]["quantifier_initialisation_seeds"]) == 10, "Q seed source")
    require(len(seed_cfg["block"]["quantifier_shuffle_seeds"]) == 10, "shuffle seed source")
    block = dict(seed_cfg["block"])
    expected_initial = {}
    for repeat in range(1, 11):
      if repeat <= 2:
        hashes = {
            read(reused_folder(block_id, arm, repeat).parents[2] / f"Q{repeat}_initial_weights.json")["sha256"]
            for arm in REUSED_ARMS
        }
        require(len(hashes) == 1, f"{block_id}/Q{repeat}: old initial hashes differ")
        expected_initial[f"Q{repeat}"] = hashes.pop()
      else:
        initial_path = SEED_SOURCE_ROOT / block_id / f"Q{repeat}_initial_weights.json"
        require(initial_path.is_file(), f"missing seed-source initial weights {initial_path}")
        initial = read(initial_path)
        require(initial["seed"] == block["quantifier_initialisation_seeds"][repeat - 1], "initial seed")
        require(initial["shuffle_seed"] == block["quantifier_shuffle_seeds"][repeat - 1], "shuffle seed")
        expected_initial[f"Q{repeat}"] = initial["sha256"]

    common_hashes = {}
    for arm in ARMS:
      source = source_arm(block_id, arm)
      paths = [Path(source[name]) for name in ("input", "target", "labels", "membership", "benchmark")]
      if arm in NEW_ARMS:
        paths.append(Path(source["benchmark_input"]))
      for path in paths:
        require(path.is_file(), f"{block_id}/{arm}: missing {path}")
      if not common_hashes:
        common_hashes = {
            "membership": sha(source["membership"]),
            "benchmark": sha(source["benchmark"]),
            "labels": sha(source["labels"]),
        }
      else:
        require(sha(source["membership"]) == common_hashes["membership"], f"{block_id}/{arm}: membership")
        require(sha(source["benchmark"]) == common_hashes["benchmark"], f"{block_id}/{arm}: benchmark")
        require(sha(source["labels"]) == common_hashes["labels"], f"{block_id}/{arm}: labels")

      out = root / block_id / arm
      banks = out / "banks"
      banks.mkdir(parents=True)
      links = {
          "A_input.npy": hardlink_or_copy(Path(source["input"]), banks / "A_input.npy"),
          "full_target.npy": hardlink_or_copy(Path(source["target"]), banks / "full_target.npy"),
          "labels_sum.npy": hardlink_or_copy(Path(source["labels"]), banks / "labels_sum.npy"),
          "membership_labels.npz": hardlink_or_copy(Path(source["membership"]), out / "membership_labels.npz"),
          "benchmark_native.npz": hardlink_or_copy(Path(source["benchmark"]), out / "benchmark_native.npz"),
      }
      benchmark_input = make_benchmark_input(block_id, arm, source)
      require(benchmark_input.shape == (144, 2, 2, 2048), f"{block_id}/{arm}: benchmark shape")
      require(np.isfinite(benchmark_input).all(), f"{block_id}/{arm}: benchmark finite")
      np.save(banks / "benchmark_input.npy", benchmark_input.astype(np.float32, copy=False))

      artifact_sha = {path.name: sha(path) for path in banks.iterdir()}
      write(out / "suite_export_acceptance.json", {
          "status": "ROI_CONTROL_SEED_SPREAD_BANKS_ACCEPTED",
          "block": block_id,
          "arm": arm,
          "rows": 10000,
          "benchmark_rows": 144,
          "artifact_sha256": artifact_sha,
      })
      source_paths = {f"source_{index}": str(path) for index, path in enumerate(paths)}
      cfg = {
          "status": "ROI_CONTROL_SEED_SPREAD_ARM_FROZEN",
          "protocol_version": root_launch["protocol_version"],
          "block": block,
          "arm": arm,
          "condition": CONDITIONS[arm],
          "scale_rule": SCALE_RULES[arm],
          "seed_count": SEED_COUNTS[arm],
          "new_repeats": [repeat for repeat in range(1, SEED_COUNTS[arm] + 1) if expected_new(arm, repeat)],
          "reused_repeats": [1, 2] if arm in REUSED_ARMS else [],
          "expected_initial_weight_sha256": expected_initial,
          "CAEQ": seed_cfg["CAEQ"],
          "source": {
              "root": str(source["source_root"]),
              "internal_arm": str(source["source_internal_arm"]),
          },
          "links": links,
          "paths": source_paths,
          "source_sha256": root_launch["source_sha256"],
          "input_sha256": {
              **root_launch["input_sha256"],
              **{str(path): sha(path) for path in paths},
              str(root / "launch.json"): sha(root / "launch.json"),
              **{str(path): sha(path) for path in banks.iterdir()},
              str(out / "membership_labels.npz"): sha(out / "membership_labels.npz"),
              str(out / "benchmark_native.npz"): sha(out / "benchmark_native.npz"),
          },
          "created_unix": time.time(),
      }
      write(out / "launch.json", plain(cfg))
      arm_binding(out)
      write(out / "status.json", {
          "status": "FROZEN_NOT_STARTED",
          "new_CAEQ_fits": len(cfg["new_repeats"]),
          "created_unix": time.time(),
      })

    f0_benchmark = np.load(root / block_id / "F0/banks/benchmark_input.npy")
    dfnoise_benchmark = np.load(root / block_id / "DFNoise/banks/benchmark_input.npy")
    require(np.array_equal(f0_benchmark, dfnoise_benchmark), f"{block_id}: DFNoise phantom rule differs from F0")

  write(root / "queue_status.json", {
      "status": "THREE_BLOCKS_FROZEN_NOT_STARTED",
      "new_CAEQ_fits": 126,
      "new_official_evaluations": 126,
      "reused_CAEQ_fits": 24,
      "created_unix": time.time(),
  })
  print(f"[freeze] {root} PASS; 126 new fits, 24 accepted Q1/Q2 cells reused", flush=True)


def environment(out: Path) -> None:
  arm_binding(out)
  matched.tf_environment(out)


def caeq(out: Path, repeat: int) -> None:
  cfg = arm_binding(out)
  require(expected_new(cfg["arm"], repeat), "cell is reused or outside seed budget")
  matched.caeq(out, "A", repeat)
  actual = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
  expected = cfg["expected_initial_weight_sha256"][f"Q{repeat}"]
  require(actual == expected, f"{cfg['arm']} Q{repeat}: unmatched initial weights")


def evaluate_cell(out: Path, repeat: int) -> None:
  cfg = arm_binding(out)
  require(expected_new(cfg["arm"], repeat), "cell is reused or outside seed budget")
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model

  folder = out / "CAEQ" / f"Q{repeat}" / "A"
  completion = read(folder / "completion.json")
  require(sha(folder / "model.keras") == completion["model_sha256"], "changed CAEQ model")
  benchmark_input = np.load(out / "banks/benchmark_input.npy", mmap_mode="r")
  with np.load(out / "benchmark_native.npz") as data:
    reference = np.asarray(data["reference"])
    ids = data["ids"].tolist()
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
  require(official["norm"] == "max" and len(official["predicted"]) == 144, "official output")
  error = np.asarray(official["error"], dtype=np.float64)
  require(error.shape == (144, 5), "official error shape")
  total = float(np.abs(error).mean())
  require(np.isclose(total, official["total"]["abserror"]["mean"], atol=1e-15), "total")
  write(folder / "evaluation_completion.json", {
      "status": "ROI_CONTROL_SEED_CELL_EVALUATED",
      "arm": cfg["arm"],
      "repeat": repeat,
      "official_5met_MAE": total,
      "per_metabolite_MAE": {
          met: float(np.abs(error[:, index]).mean())
          for index, met in enumerate(METABOLITES)
      },
      "official_JSON_sha256": sha(official_path),
      "benchmark_input_sha256": sha(out / "banks/benchmark_input.npy"),
      "benchmark_rows": 144,
      "normalisation": "official max",
      "evaluated_unix": time.time(),
  })
  tf.keras.backend.clear_session()


def run_worker(out: Path, stage: str, repeat: int | None = None) -> None:
  command = [str(ROOT / "run-tfgpu.sh"), str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)]
  if repeat is not None:
    command += ["--repeat", str(repeat)]
  label = stage + (f"-Q{repeat}" if repeat is not None else "")
  log = out / f"{label}.log"
  with log.open("x") as stream:
    child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(out / "status.json", {
        "status": "RUNNING", "stage": stage, "repeat": repeat,
        "pipeline_pid": os.getpid(), "worker_pid": child.pid,
        "command": command, "log": str(log), "updated_unix": time.time(),
    })
    code = child.wait()
  if code:
    raise RuntimeError(f"{out.parent.name}/{out.name} {label} exited {code}; inspect {log}")


def run_arm(out: Path) -> None:
  cfg = arm_binding(out)
  if not (out / "tensorflow_environment.json").is_file():
    run_worker(out, "environment")
  for repeat in cfg["new_repeats"]:
    folder = out / "CAEQ" / f"Q{repeat}" / "A"
    if not (folder / "completion.json").is_file():
      run_worker(out, "caeq", repeat)
    if not (folder / "evaluation_completion.json").is_file():
      run_worker(out, "evaluate-cell", repeat)
  write(out / "status.json", {
      "status": "ARM_COMPLETE",
      "new_CAEQ_fits": len(cfg["new_repeats"]),
      "new_official_evaluations": len(cfg["new_repeats"]),
      "completed_unix": time.time(),
  })


def cell_result(root: Path, block_id: str, arm: str, repeat: int) -> dict:
  if arm in REUSED_ARMS and repeat <= 2:
    return reused_result(block_id, arm, repeat)
  return read(root / block_id / arm / "CAEQ" / f"Q{repeat}" / "A/evaluation_completion.json")


def mean_sd(values: list[float]) -> dict:
  array = np.asarray(values, dtype=np.float64)
  return {
      "values": array.tolist(),
      "mean": float(array.mean()),
      "sample_SD": float(array.std(ddof=1)),
  }


def pooled_sd(rows: list[dict]) -> float:
  return float(np.sqrt(np.mean([float(row["sample_SD"]) ** 2 for row in rows])))


def summarise(root: Path) -> None:
  rows = {}
  raw = {}
  for arm in ARMS:
    block_summaries = {}
    block_means = []
    met_block_means = {met: [] for met in METABOLITES}
    met_seed_rows = {met: [] for met in METABOLITES}
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      results = [cell_result(root, block_id, arm, repeat) for repeat in range(1, SEED_COUNTS[arm] + 1)]
      raw[f"{block_id}/{arm}"] = results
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
    seed_rows = [block_summaries[f"block{index:02d}"]["five_metabolite_MAE"] for index in range(1, 4)]
    rows[arm] = {
        "condition": CONDITIONS[arm],
        "seed_count_per_block": SEED_COUNTS[arm],
        "blocks": block_summaries,
        "official_5met_MAE": {
            "block_means": block_means,
            "mean": float(np.mean(block_means)),
            "sample_SD_across_blocks": float(np.std(block_means, ddof=1)),
            "pooled_within_block_seed_SD": pooled_sd(seed_rows),
        },
        "per_metabolite": {
            met: {
                "block_means": values,
                "mean": float(np.mean(values)),
                "sample_SD_across_blocks": float(np.std(values, ddof=1)),
                "pooled_within_block_seed_SD": pooled_sd(met_seed_rows[met]),
            }
            for met, values in met_block_means.items()
        },
    }

  comparisons = {}
  for left, right, count in COMPARISONS:
    block_rows = []
    block_means = []
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      deltas = [
          float(raw[f"{block_id}/{left}"][repeat - 1]["official_5met_MAE"])
          - float(raw[f"{block_id}/{right}"][repeat - 1]["official_5met_MAE"])
          for repeat in range(1, count + 1)
      ]
      row = mean_sd(deltas)
      block_rows.append(row)
      block_means.append(row["mean"])
    comparisons[f"{left}-{right}"] = {
        "paired_seed_count": count,
        "blocks": {f"block{index + 1:02d}": row for index, row in enumerate(block_rows)},
        "block_mean_differences": block_means,
        "mean_difference": float(np.mean(block_means)),
        "sample_SD_across_block_mean_differences": float(np.std(block_means, ddof=1)),
        "pooled_within_block_paired_seed_SD": pooled_sd(block_rows),
        "same_direction_in_all_three_blocks": bool(
            np.all(np.asarray(block_means) > 0) or np.all(np.asarray(block_means) < 0)
        ),
    }
  write(root / "seed_spread_summary.json", {
      "status": "ROI_CONTROL_MIXED_SEED_SUMMARY_COMPLETE",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "seed_design": "R0/F0/FO Q1-Q2 reused then Q3-Q10 new; RO Q1-Q2 reused then Q3-Q5 new; DFScale Q1-Q10 and DFNoise Q1-Q5 new",
      "replication": {
          "upstream_blocks": 3,
          "seed_counts_per_block": SEED_COUNTS,
          "official_benchmark_rows": 144,
          "block_SD": "sample SD across three block means",
          "seed_SD": "root-mean-square of within-block sample seed SDs",
      },
      "rows": rows,
      "matched_comparisons": comparisons,
  })


def queue(root: Path) -> None:
  write(root / "queue_status.json", {
      "status": "RUNNING", "pid": os.getpid(), "started_unix": time.time(),
      "new_CAEQ_fits": 126, "new_official_evaluations": 126,
  })
  try:
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      for arm in ARMS:
        write(root / "queue_status.json", {
            "status": "RUNNING", "pid": os.getpid(), "block": block_id, "arm": arm,
            "updated_unix": time.time(), "new_CAEQ_fits": 126,
        })
        run_arm(root / block_id / arm)
    summarise(root)
    write(root / "queue_status.json", {
        "status": "COMPLETE_PENDING_INDEPENDENT_AUDIT", "pid": os.getpid(),
        "summary_sha256": sha(root / "seed_spread_summary.json"),
        "new_CAEQ_fits": 126, "new_official_evaluations": 126,
        "reused_CAEQ_fits": 24, "completed_unix": time.time(),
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
  parser.add_argument("--repeat", type=int, choices=range(1, 11))
  args = parser.parse_args()
  out = args.output.resolve()
  if args.stage == "freeze":
    freeze(out)
  elif args.stage == "queue":
    queue(out)
  elif args.stage == "environment":
    environment(out)
  elif args.stage == "caeq":
    require(args.repeat is not None, "repeat required")
    caeq(out, args.repeat)
  elif args.stage == "evaluate-cell":
    require(args.repeat is not None, "repeat required")
    evaluate_cell(out, args.repeat)
  elif args.stage == "summarise":
    summarise(out)


if __name__ == "__main__":
  main()
