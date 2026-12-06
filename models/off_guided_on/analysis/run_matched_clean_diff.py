#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched three-block clean-input same-row-DIFF experiment.

This is an export-only extension of the accepted clean-lane suite.  It reuses
the fixed clean-OFF CycleGAN checkpoints and builds one new condition:

    OFF_D = clean-input generated OFF
    ON_D  = OFF_D + (clean_SIM_ON - clean_SIM_OFF)

The unchanged noisy SIM control and the accepted clean-lane OFF-only and
independent-pair results are reused for comparison.  No GAN is retrained.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis import run_matched_clean_lane_suite as clean_suite
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import (
    _load_generator,
    hardlink_or_copy,
)
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


SOURCE_ROOT = ROOT / "outputs/cycle_gan_run/matched_clean_lane_on_20261107_v1"
DEFAULT_ROOT = ROOT / "outputs/off_guided_on/matched_clean_diff_20261114_v1"
ARM = "D"
CONDITION = "clean-input OFF transfer plus same-row clean simulated DIFF"
METABOLITES = tuple(mi.METABOLITES)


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


def binding(out: Path) -> dict:
  cfg = read(out / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in cfg[group].items():
      if sha(path) != digest:
        raise RuntimeError(f"frozen {group} changed: {path}")
  return cfg


def build_clean_diff_pair(
    clean_pair: np.ndarray,
    augmented_off: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """Return OFF_D/ON_D and its same-row clean DIFF in native units."""
  mi._pair(clean_pair)
  expected = (len(clean_pair), 2, clean_pair.shape[-1])
  if augmented_off.shape != expected or augmented_off.dtype != np.float32:
    raise ValueError("invalid augmented clean-input OFF")
  if not np.isfinite(augmented_off).all():
    raise ValueError("non-finite augmented clean-input OFF")
  clean_diff = np.ascontiguousarray(clean_pair[:, 1] - clean_pair[:, 0], dtype=np.float32)
  pair = np.empty_like(clean_pair)
  pair[:, 0] = augmented_off
  pair[:, 1] = augmented_off + clean_diff
  if not np.isfinite(pair).all():
    raise ValueError("non-finite clean-D pair")
  return pair, clean_diff


def freeze(root: Path, source_root: Path) -> None:
  root = root.resolve()
  source_root = source_root.resolve()
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW root under outputs/")

  source_audit = source_root / "independent_summary_audit.json"
  source_summary = source_root / "three_block_summary.json"
  audit = read(source_audit)
  if audit["status"] != "INDEPENDENT_AUDIT_PASS":
    raise RuntimeError("clean-lane source lacks a passing independent audit")

  code_paths = [
      Path(__file__),
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_clean_lane_suite.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_paired_on_suite.py",
      ROOT / "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "mrsnet/dataset.py",
      ROOT / "run-tfgpu.sh",
      ROOT / "mrsnet.py",
  ]
  for path in code_paths:
    if not path.is_file():
      raise FileNotFoundError(path)

  root.mkdir(parents=True)
  for index in range(1, 4):
    block_id = f"block{index:02d}"
    source = source_root / block_id
    clean_suite.binding(source)
    if read(source / "status.json")["status"] != "BLOCK_COMPLETE":
      raise RuntimeError(f"{block_id}: clean-lane source is incomplete")
    acceptance = read(source / "suite_export_acceptance.json")
    if acceptance["status"] != "MATCHED_CLEAN_LANE_SUITE_EXPORT_ACCEPTED":
      raise RuntimeError(f"{block_id}: clean-lane export is not accepted")
    benchmark = read(source / "benchmark_completion.json")
    if benchmark["status"] != "MATCHED_CLEAN_LANE_BLOCK_BENCHMARK_COMPLETE":
      raise RuntimeError(f"{block_id}: clean-lane benchmark is incomplete")
    launch = read(source / "launch.json")
    if launch["block"]["id"] != block_id:
      raise RuntimeError(f"{block_id}: source block identity mismatch")

    source_paths = {
        "launch": source / "launch.json",
        "acceptance": source / "suite_export_acceptance.json",
        "benchmark": source / "benchmark_completion.json",
        "gan_off_completion": source / "gan_off_completion.json",
        "gan_off_checkpoint": Path(read(source / "gan_off_completion.json")["checkpoint"]),
        "gan_off_config": source / "GAN_OFF/checkpoints/OFF_model_config.json",
        "clean_pair": Path(launch["paths"]["clean_pair"]),
        "clean_off_base": Path(launch["paths"]["clean_off_base"]),
        "paired_donors": source / "paired_donors.npz",
        "membership": source / "membership_labels.npz",
        "benchmark_native": source / "benchmark_native.npz",
        "O_input": source / "banks/O_input.npy",
        "P_input": source / "banks/P_input.npy",
        "S_input": source / "banks/S_input.npy",
        "full_target": source / "banks/full_target.npy",
        "labels": source / "banks/labels_sum.npy",
        "Q1_weights": source / "Q1_initial_weights.json",
        "Q2_weights": source / "Q2_initial_weights.json",
        "source_audit": source_audit,
        "source_summary": source_summary,
    }
    for path in source_paths.values():
      if not path.is_file():
        raise FileNotFoundError(path)
    for name in ("O_input.npy", "P_input.npy", "S_input.npy", "full_target.npy", "labels_sum.npy"):
      if sha(source / "banks" / name) != acceptance["artifact_sha256"][name]:
        raise RuntimeError(f"{block_id}: changed accepted source artifact {name}")

    out = root / block_id
    banks = out / "banks"
    banks.mkdir(parents=True)
    link_modes = {
        "membership_labels.npz": hardlink_or_copy(source_paths["membership"], out / "membership_labels.npz"),
        "benchmark_native.npz": hardlink_or_copy(source_paths["benchmark_native"], out / "benchmark_native.npz"),
        "full_target.npy": hardlink_or_copy(source_paths["full_target"], banks / "full_target.npy"),
        "labels_sum.npy": hardlink_or_copy(source_paths["labels"], banks / "labels_sum.npy"),
    }
    cfg = {
        "status": "MATCHED_CLEAN_DIFF_BLOCK_FROZEN",
        "protocol_version": "matched-clean-input-same-row-clean-diff-v1-20261114",
        "authorization": "2026-11-14 user: 好滴先完成第一阶段",
        "block": launch["block"],
        "arm": ARM,
        "condition": CONDITION,
        "scope": "reuse fixed clean-OFF G50; export clean same-row DIFF D; two nested CAEQ fits; official 144 benchmark",
        "construction": {
            "OFF": "accepted clean-input OFF generator output outside ROI; clean OFF + 0.5*HP33 same assigned donor OFF inside ROI",
            "DIFF": "same-row clean simulated ON minus clean simulated OFF in native units",
            "ON": "constructed OFF plus same-row clean simulated DIFF",
            "unchanged_noisy_lane": "none; D reconstructs ON rather than carrying it forward",
            "GAN_retraining": False,
        },
        "fixed_variables": [
            "10000 simulation identities and labels",
            "8000/2000 membership",
            "MEGA-PRESS paired donor split and assignment",
            "fixed clean-input OFF epoch50 checkpoint",
            "0.5*HP33 donor OFF texture inside protected windows",
            "full-band complex OFF maximum shared by final OFF/ON input",
            "CAEQ architecture, loss, Q initialisation and shuffle seeds",
            "native 144-acquisition benchmark and official max scoring",
        ],
        "paths": {name: str(path) for name, path in source_paths.items()},
        "source_clean_lane_block": str(source),
        "source_clean_lane_root": str(source_root),
        "baseline_initial_weight_sha256": {
            f"Q{repeat}": read(source / f"Q{repeat}_initial_weights.json")["sha256"]
            for repeat in (1, 2)
        },
        "baseline_benchmark_sha256": sha(source / "benchmark_completion.json"),
        "link_modes": link_modes,
        "source_sha256": {str(path): sha(path) for path in code_paths},
        "input_sha256": {str(path): sha(path) for path in source_paths.values()},
        "created_unix": time.time(),
    }
    write(out / "launch.json", plain(cfg))
    binding(out)
    write(out / "status.json", {
        "status": "FROZEN_NOT_STARTED",
        "block": block_id,
        "new_GAN_fits": 0,
        "new_CAEQ_fits": 2,
        "created_unix": time.time(),
    })
  write(root / "queue_status.json", {
      "status": "THREE_BLOCKS_FROZEN_NOT_STARTED",
      "blocks": 3,
      "new_GAN_fits": 0,
      "new_CAEQ_fits": 6,
      "created_unix": time.time(),
  })
  print(f"[freeze] {root} clean-D contract PASS", flush=True)


def export(out: Path) -> None:
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass

  cfg = binding(out)
  source = Path(cfg["source_clean_lane_block"])
  generator, done = _load_generator(source, "OFF")
  clean_pair = np.load(cfg["paths"]["clean_pair"], mmap_mode="r")
  clean_off_base = np.load(cfg["paths"]["clean_off_base"], mmap_mode="r")
  source_o = np.load(cfg["paths"]["O_input"], mmap_mode="r")
  with np.load(cfg["paths"]["paired_donors"]) as donors:
    donor_off = np.asarray(donors["scaled_off"], dtype=np.float32)
    assignment = np.asarray(donors["assignment"], dtype=np.int64)
  expected_shape = (10000, 2, 2, 2048)
  for name, array in (("clean pair", clean_pair), ("clean OFF base", clean_off_base), ("source O", source_o)):
    if array.shape != expected_shape or array.dtype != np.float32:
      raise ValueError(f"unexpected {name} array")
  if assignment.shape != (10000,) or np.any(assignment < 0) or np.any(assignment >= len(donor_off)):
    raise ValueError("invalid paired donor assignment")

  output = np.lib.format.open_memmap(
      out / "banks/D_input.npy", mode="w+", dtype="float32", shape=expected_shape
  )
  mask = mi.protected_mask(2048)
  mask_t = torch.from_numpy(mask)
  checks = {
      "source_O_replay_max_difference": 0.0,
      "D_vs_O_final_OFF_max_difference": 0.0,
      "same_row_clean_DIFF_max_error": 0.0,
      "ROI_OFF_formula_max_error": 0.0,
      "final_OFF_maximum_error": 0.0,
  }
  for start in range(0, len(clean_pair), 64):
    stop = min(start + 64, len(clean_pair))
    indices = np.arange(start, stop)
    clean_rows = np.asarray(clean_pair[indices])
    off_base = np.asarray(clean_off_base[indices])
    donor_rows = np.ascontiguousarray(donor_off[assignment[indices]], dtype=np.float32)
    scaled, scalar = mi.finalise_pair(off_base, mask, False)
    with torch.no_grad():
      generated = generator(
          torch.from_numpy(np.ascontiguousarray(scaled[:, 0])).to("cuda")
      ).cpu().numpy().astype(np.float32)
      hp_off = _highpass(torch.from_numpy(donor_rows), 33).numpy().astype(np.float32)
    generated = mi.restore_gan_acquisition(generated, scalar)
    augmented_off = np.where(
        mask[None, None],
        off_base[:, 0] + np.float32(0.5) * hp_off,
        generated,
    ).astype(np.float32, copy=False)
    pair_d, clean_diff = build_clean_diff_pair(clean_rows, augmented_off)

    pair_o = off_base.copy()
    pair_o[:, 0] = augmented_off
    final_o, _ = mi.finalise_mrsnet_pair(pair_o, mask, False)
    final_d, denominator = mi.finalise_mrsnet_pair(pair_d, mask, False)
    final_o_mrs = mi._mrsnet_order(final_o)
    final_d_mrs = mi._mrsnet_order(final_d)
    output[indices] = final_d_mrs

    checks["source_O_replay_max_difference"] = max(
        checks["source_O_replay_max_difference"],
        float(np.max(np.abs(final_o_mrs - source_o[indices]))),
    )
    checks["D_vs_O_final_OFF_max_difference"] = max(
        checks["D_vs_O_final_OFF_max_difference"],
        float(np.max(np.abs(final_d_mrs[:, 0] - source_o[indices, 0]))),
    )
    recovered_diff = pair_d[:, 1] - pair_d[:, 0]
    checks["same_row_clean_DIFF_max_error"] = max(
        checks["same_row_clean_DIFF_max_error"],
        float(np.max(np.abs(recovered_diff - clean_diff))),
    )
    expected_roi_off = off_base[:, 0][..., mask] + np.float32(0.5) * hp_off[..., mask]
    checks["ROI_OFF_formula_max_error"] = max(
        checks["ROI_OFF_formula_max_error"],
        float(np.max(np.abs(pair_d[:, 0][..., mask] - expected_roi_off))),
    )
    peak = np.hypot(final_d[:, 0, 0], final_d[:, 0, 1]).max(axis=1)
    checks["final_OFF_maximum_error"] = max(
        checks["final_OFF_maximum_error"], float(np.max(np.abs(peak - 1.0)))
    )
    if start % 2048 == 0:
      print(f"[clean-D-export] {stop}/10000", flush=True)
  output.flush()

  eps = np.finfo(np.float32).eps
  if checks["source_O_replay_max_difference"] > 8 * eps:
    raise RuntimeError(f"clean-O replay changed: {checks['source_O_replay_max_difference']}")
  if checks["D_vs_O_final_OFF_max_difference"] > 8 * eps:
    raise RuntimeError("clean-D OFF differs from accepted clean-O OFF")
  if checks["same_row_clean_DIFF_max_error"] > 16 * eps:
    raise RuntimeError("clean-D does not preserve the same-row clean DIFF")
  if checks["ROI_OFF_formula_max_error"] > 8 * eps:
    raise RuntimeError("clean-D ROI OFF formula changed")
  if checks["final_OFF_maximum_error"] > 2e-6:
    raise RuntimeError("clean-D final OFF maximum is not one")
  bank = np.load(out / "banks/D_input.npy", mmap_mode="r")
  if not np.isfinite(bank).all():
    raise RuntimeError("clean-D bank contains non-finite values")

  artifacts = {path.name: sha(path) for path in (out / "banks").iterdir()}
  write(out / "suite_export_acceptance.json", {
      "status": "MATCHED_CLEAN_DIFF_EXPORT_ACCEPTED",
      "condition": CONDITION,
      "rows": len(bank),
      "construction_checks": checks,
      "clean_input_OFF_checkpoint_sha256": done["checkpoint_sha256"],
      "same_row_clean_DIFF": True,
      "GAN_retraining": False,
      "final_normalisation": "full-band complex OFF maximum shared by OFF and ON",
      "artifact_sha256": artifacts,
  })


def environment(out: Path) -> None:
  binding(out)
  matched.tf_environment(out)


def train_caeq(out: Path, repeat: int) -> None:
  cfg = binding(out)
  accepted = read(out / "suite_export_acceptance.json")
  if accepted["status"] != "MATCHED_CLEAN_DIFF_EXPORT_ACCEPTED":
    raise RuntimeError("clean-D export must be accepted before CAEQ")
  matched.caeq(out, ARM, repeat)
  actual = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
  expected = cfg["baseline_initial_weight_sha256"][f"Q{repeat}"]
  if actual != expected:
    raise RuntimeError(f"Q{repeat}: clean-D initial weights differ from clean O/P")


def evaluate(out: Path) -> None:
  cfg = binding(out)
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
    folder = out / "CAEQ" / f"Q{repeat}" / ARM
    done = read(folder / "completion.json")
    if sha(folder / "model.keras") != done["model_sha256"]:
      raise RuntimeError(f"Q{repeat}: saved clean-D model changed")
    model = AutoencoderQuantifier.load(str(folder))
    raw = model.predict(benchmark_input, verbose=0)
    if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
      raise RuntimeError(f"Q{repeat}: invalid benchmark predictions")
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
      raise RuntimeError("wrong clean-D official benchmark output")
    results[f"Q{repeat}/{ARM}"] = {
        "condition": CONDITION,
        "official_5met_MAE": official["total"]["abserror"]["mean"],
        "per_metabolite_MAE": {
            metabolite: official[metabolite]["abserror"]["mean"]
            for metabolite in METABOLITES
        },
        "official_JSON_sha256": sha(official_path),
    }
    tf.keras.backend.clear_session()
  source = Path(cfg["source_clean_lane_block"])
  if sha(source / "benchmark_completion.json") != cfg["baseline_benchmark_sha256"]:
    raise RuntimeError("reused clean-lane benchmark changed")
  write(out / "benchmark_completion.json", {
      "status": "MATCHED_CLEAN_DIFF_BENCHMARK_COMPLETE",
      "results": results,
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream block with two nested CAEQ repeats",
      "reused_controls": {
          "source": str(source / "benchmark_completion.json"),
          "conditions": ["S", "O", "P"],
          "sha256": cfg["baseline_benchmark_sha256"],
      },
  })


def run_worker(out: Path, stage: str, repeat: int | None = None) -> None:
  interpreter = (
      [str(ROOT / "run-tfgpu.sh")]
      if stage in ("environment", "caeq", "evaluate")
      else [sys.executable]
  )
  command = interpreter + [str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)]
  if repeat is not None:
    command += ["--repeat", str(repeat)]
  label = stage + (f"-Q{repeat}" if repeat is not None else "")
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
  binding(out)
  write(out / "pipeline_launch.json", {
      "pid": os.getpid(),
      "started_unix": time.time(),
      "launch_sha256": sha(out / "launch.json"),
  })
  if not (out / "suite_export_acceptance.json").is_file():
    run_worker(out, "export")
  if not (out / "tensorflow_environment.json").is_file():
    run_worker(out, "environment")
  for repeat in (1, 2):
    if not (out / "CAEQ" / f"Q{repeat}" / ARM / "completion.json").is_file():
      run_worker(out, "caeq", repeat=repeat)
  if not (out / "benchmark_completion.json").is_file():
    run_worker(out, "evaluate")
  write(out / "status.json", {
      "status": "BLOCK_COMPLETE",
      "pipeline_pid": os.getpid(),
      "completed_unix": time.time(),
  })


def mean_sd(values: list[float]) -> dict:
  array = np.asarray(values, dtype=np.float64)
  if array.shape != (3,) or not np.isfinite(array).all():
    raise ValueError("expected three finite block means")
  return {
      "block_means": array.tolist(),
      "mean": float(array.mean()),
      "sample_SD_across_blocks": float(array.std(ddof=1)),
  }


def summarise(root: Path, source_root: Path) -> None:
  source_summary = read(source_root / "three_block_summary.json")
  source_audit = read(source_root / "independent_summary_audit.json")
  if source_audit["status"] != "INDEPENDENT_AUDIT_PASS":
    raise RuntimeError("clean-lane source audit is not passing")
  rows: dict[str, dict[str, dict]] = {}
  for index in range(1, 4):
    block_id = f"block{index:02d}"
    block = root / block_id
    binding(block)
    if read(block / "status.json")["status"] != "BLOCK_COMPLETE":
      raise RuntimeError(f"{block_id}: clean-D block is incomplete")
    results = read(block / "benchmark_completion.json")["results"]
    q_rows = [results[f"Q{repeat}/{ARM}"] for repeat in (1, 2)]
    rows[block_id] = {
        ARM: {
            "Q_values": [float(row["official_5met_MAE"]) for row in q_rows],
            "mean_5met_MAE": float(np.mean([row["official_5met_MAE"] for row in q_rows])),
            "per_metabolite": {
                metabolite: float(np.mean([
                    row["per_metabolite_MAE"][metabolite] for row in q_rows
                ]))
                for metabolite in METABOLITES
            },
        }
    }

  aggregate = {
      arm: {
          "condition": source_summary["summary"][arm]["condition"],
          "five_metabolite_MAE": {
              "block_means": source_summary["summary"][arm]["block_means"],
              "mean": source_summary["summary"][arm]["mean_5met_MAE"],
              "sample_SD_across_blocks": source_summary["summary"][arm]["sample_SD_across_blocks"],
          },
          "per_metabolite": {
              metabolite: {
                  "block_means": source_summary["summary"][arm]["per_metabolite"][metabolite]["block_means"],
                  "mean": source_summary["summary"][arm]["per_metabolite"][metabolite]["mean"],
                  "sample_SD_across_blocks": source_summary["summary"][arm]["per_metabolite"][metabolite]["sample_SD_across_blocks"],
              }
              for metabolite in METABOLITES
          },
          "source": "accepted clean-lane suite",
      }
      for arm in ("S", "O", "P")
  }
  d_block_values = [rows[f"block{index:02d}"][ARM]["mean_5met_MAE"] for index in range(1, 4)]
  aggregate[ARM] = {
      "condition": CONDITION,
      "five_metabolite_MAE": mean_sd(d_block_values),
      "per_metabolite": {
          metabolite: mean_sd([
              rows[f"block{index:02d}"][ARM]["per_metabolite"][metabolite]
              for index in range(1, 4)
          ])
          for metabolite in METABOLITES
      },
      "source": "new clean-D Q1/Q2 fits",
  }

  comparisons = {}
  for left, right in (("D", "P"), ("D", "O"), ("D", "S"), ("P", "O")):
    differences = (
        np.asarray(aggregate[left]["five_metabolite_MAE"]["block_means"], dtype=np.float64)
        - np.asarray(aggregate[right]["five_metabolite_MAE"]["block_means"], dtype=np.float64)
    )
    comparisons[f"{left}-{right}"] = mean_sd(differences.tolist())
    comparisons[f"{left}-{right}"]["per_metabolite"] = {}
    for metabolite in METABOLITES:
      met_diff = (
          np.asarray(aggregate[left]["per_metabolite"][metabolite]["block_means"], dtype=np.float64)
          - np.asarray(aggregate[right]["per_metabolite"][metabolite]["block_means"], dtype=np.float64)
      )
      comparisons[f"{left}-{right}"]["per_metabolite"][metabolite] = mean_sd(met_diff.tolist())

  write(root / "three_block_summary.json", {
      "status": "MATCHED_CLEAN_DIFF_THREE_BLOCK_SUMMARY_COMPLETE",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "replication_unit": "upstream block mean after averaging nested Q1/Q2",
      "scope": "first-stage two-seed clean-input completion; not the planned 8-10-seed ranking",
      "conditions": {
          "S": "unchanged noisy simulated OFF/ON",
          "O": "clean-input OFF transfer; noisy ON unchanged",
          "P": "independent clean-input OFF and ON transfer",
          "D": CONDITION,
      },
      "new_block_rows": rows,
      "aggregate": aggregate,
      "comparisons": comparisons,
      "source_clean_lane_summary_sha256": sha(source_root / "three_block_summary.json"),
      "source_clean_lane_audit_sha256": sha(source_root / "independent_summary_audit.json"),
  })


def queue(root: Path, source_root: Path) -> None:
  write(root / "queue_status.json", {
      "status": "RUNNING",
      "pid": os.getpid(),
      "started_unix": time.time(),
  })
  try:
    for index in range(1, 4):
      run_block(root / f"block{index:02d}")
    summarise(root, source_root)
    audit_script = ROOT / "models/off_guided_on/analysis/audit_matched_clean_diff.py"
    subprocess.run(
        [sys.executable, str(audit_script), "--root", str(root), "--source-root", str(source_root)],
        cwd=ROOT,
        check=True,
    )
    write(root / "queue_status.json", {
        "status": "COMPLETE",
        "pid": os.getpid(),
        "completed_unix": time.time(),
        "summary_sha256": sha(root / "three_block_summary.json"),
        "audit_sha256": sha(root / "independent_audit.json"),
    })
  except Exception as exc:
    write(root / "failure.json", {
        "status": "FAILED",
        "error": repr(exc),
        "traceback": traceback.format_exc(),
        "failed_unix": time.time(),
    })
    write(root / "queue_status.json", {
        "status": "FAILED",
        "pid": os.getpid(),
        "failed_unix": time.time(),
        "error": repr(exc),
    })
    raise


def self_test() -> None:
  rng = np.random.default_rng(20261114)
  clean = rng.normal(size=(4, 2, 2, 32)).astype(np.float32)
  off = rng.normal(size=(4, 2, 32)).astype(np.float32)
  pair, diff = build_clean_diff_pair(clean, off)
  np.testing.assert_array_equal(pair[:, 0], off)
  np.testing.assert_allclose(pair[:, 1] - pair[:, 0], diff, rtol=0, atol=8 * np.finfo(np.float32).eps)
  mask = np.zeros(32, dtype=bool)
  mask[3:11] = True
  np.testing.assert_array_equal(pair[:, 0][..., mask], off[..., mask])
  print("self-test PASS")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--stage", required=True, choices=(
      "self-test", "freeze", "queue", "export", "environment", "caeq", "evaluate", "summarise",
  ))
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
  parser.add_argument("--output", type=Path)
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()

  if args.stage == "self-test":
    self_test()
  elif args.stage == "freeze":
    freeze(args.root, args.source_root)
  elif args.stage == "queue":
    queue(args.root.resolve(), args.source_root.resolve())
  elif args.stage == "summarise":
    summarise(args.root.resolve(), args.source_root.resolve())
  else:
    if args.output is None:
      raise ValueError("--output is required for block stages")
    out = args.output.resolve()
    if args.stage == "export":
      export(out)
    elif args.stage == "environment":
      environment(out)
    elif args.stage == "caeq":
      if args.repeat is None:
        raise ValueError("--repeat is required for CAEQ")
      train_caeq(out, args.repeat)
    elif args.stage == "evaluate":
      evaluate(out)


if __name__ == "__main__":
  main()
