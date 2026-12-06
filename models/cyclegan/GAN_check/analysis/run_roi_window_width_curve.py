#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Five-point simulation-only ROI-width curve with frozen donor-free scaling.

The current-width DFScale Q1--Q5 cells are reused.  Four new input bands
(half, 1.5x, 2x, and full band) are fit with the same five matched quantifier
seeds in each of the three upstream blocks.  The saved empirical scale draw
and the default-width ROI OFF maximum are held fixed across all five points,
so the only changing factor is the retained input/target band.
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


FACTORIAL_ROOT = ROOT / "outputs/cycle_gan_run/roi_scale_paired_texture_factorial_20261115_v1"
CONTROL_ROOT = ROOT / "outputs/cycle_gan_run/donor_free_roi_controls_20261116_v1"
SEED_ROOT = ROOT / "outputs/cycle_gan_run/roi_control_quantifier_seed_spread_20261116_v1"
FULL_TARGET_ROOT = ROOT / "outputs/cycle_gan_run/matched_fullband_mrsnet_20261014_v1"
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/roi_window_width_curve_20261117_v1"

ARMS = ("W05", "W10", "W15", "W20", "FULL")
NEW_ARMS = ("W05", "W15", "W20", "FULL")
WIDTH_MULTIPLIERS = {"W05": 0.5, "W10": 1.0, "W15": 1.5, "W20": 2.0, "FULL": None}
SEED_COUNT = 5
METABOLITES = tuple(mi.METABOLITES)
DEFAULT_WINDOWS = ((3.95, 3.65), (3.35, 2.85), (2.55, 1.80))
COMPARISONS = (("W05", "W10"), ("W15", "W10"), ("W20", "W10"), ("FULL", "W10"))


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


def width_ranges(multiplier: float) -> tuple[tuple[float, float], ...]:
  result = []
  for upper, lower in DEFAULT_WINDOWS:
    centre = (upper + lower) / 2.0
    half_width = (upper - lower) * multiplier / 2.0
    result.append((centre + half_width, centre - half_width))
  return tuple(result)


def range_string(multiplier: float) -> str:
  return ",".join(f"{upper:.8f}:{lower:.8f}" for upper, lower in width_ranges(multiplier))


def arm_mask(arm: str) -> np.ndarray:
  multiplier = WIDTH_MULTIPLIERS[arm]
  if multiplier is None:
    return np.ones(2048, dtype=bool)
  return mi.build_roi_mask(2048, range_string(multiplier))


def source_paths(block_id: str) -> dict[str, Path]:
  factorial_launch = read(FACTORIAL_ROOT / block_id / "launch.json")
  paths = {key: Path(value) for key, value in factorial_launch["paths"].items()}
  return {
      "noisy": paths["noisy_pair"],
      "full_target": FULL_TARGET_ROOT / block_id / "banks/full_target.npy",
      "current_input": SEED_ROOT / block_id / "DFScale/banks/A_input.npy",
      "current_target": SEED_ROOT / block_id / "DFScale/banks/full_target.npy",
      "current_benchmark_input": SEED_ROOT / block_id / "DFScale/banks/benchmark_input.npy",
      "labels": SEED_ROOT / block_id / "DFScale/banks/labels_sum.npy",
      "membership": SEED_ROOT / block_id / "DFScale/membership_labels.npz",
      "benchmark": SEED_ROOT / block_id / "DFScale/benchmark_native.npz",
      "draws": CONTROL_ROOT / block_id / "draws_and_scales.npz",
      "seed_launch": SEED_ROOT / block_id / "DFScale/launch.json",
  }


def source_checks() -> None:
  require(
      read(CONTROL_ROOT / "independent_audit.json")["status"]
      == "DONOR_FREE_ROI_CONTROLS_INDEPENDENT_AUDIT_PASS",
      "donor-free control banks are not independently accepted",
  )
  require(
      read(SEED_ROOT / "independent_audit.json")["status"]
      == "ROI_CONTROL_MIXED_SEED_INDEPENDENT_AUDIT_PASS",
      "phase-3 seed experiment is not independently accepted",
  )
  require(read(SEED_ROOT / "queue_status.json")["status"] == "COMPLETE", "phase-3 queue incomplete")


def build_shared_targets(root: Path, full_target: Path) -> dict[str, Path]:
  shared = root / "shared_targets"
  shared.mkdir()
  source = np.load(full_target, mmap_mode="r")
  require(source.shape == (10000, 2, 2, 2048) and source.dtype == np.float32, "full target contract")
  result = {}
  for arm in ARMS:
    destination = shared / f"{arm}_target.npy"
    if arm == "FULL":
      hardlink_or_copy(full_target, destination)
    else:
      mask = arm_mask(arm)
      target = np.lib.format.open_memmap(destination, mode="w+", dtype="float32", shape=source.shape)
      for start in range(0, len(source), 128):
        stop = min(start + 128, len(source))
        target[start:stop] = np.where(mask[None, None, None, :], source[start:stop], np.float32(0))
      target.flush()
    result[arm] = destination
  return result


def construct_input_bank(
    noisy: np.ndarray,
    divisor: np.ndarray,
    mask: np.ndarray,
    destination: Path,
) -> None:
  output = np.lib.format.open_memmap(destination, mode="w+", dtype="float32", shape=noisy.shape)
  for start in range(0, len(noisy), 64):
    stop = min(start + 64, len(noisy))
    values = np.asarray(noisy[start:stop], dtype=np.float64) / divisor[start:stop, None, None, None]
    values[..., ~mask] = 0.0
    output[start:stop] = mi._mrsnet_order(values.astype(np.float32))
  output.flush()


def construct_benchmark_input(
    pairs: np.ndarray,
    divisor: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
  values = pairs.astype(np.float64) / divisor[:, None, None, None]
  values[..., ~mask] = 0.0
  return mi._mrsnet_order(values.astype(np.float32))


def freeze(root: Path) -> None:
  root = root.resolve()
  if root.exists() or not root.is_relative_to((ROOT / "outputs/cycle_gan_run").resolve()):
    raise ValueError("choose a NEW root under outputs/cycle_gan_run")
  source_checks()
  root.mkdir(parents=True)

  masks = {arm: arm_mask(arm) for arm in ARMS}
  require(np.array_equal(masks["W10"], mi.protected_mask(2048)), "W10 is not the current mask")
  require(all(np.count_nonzero(masks[a]) < np.count_nonzero(masks[b]) for a, b in zip(ARMS[:-1], ARMS[1:])),
          "window masks are not strictly nested")

  code_paths = [
      Path(__file__),
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_roi_control_quantifier_seed_spread.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "mrsnet/dataset.py",
      ROOT / "run-tfgpu.sh",
  ]
  source_receipts = [
      CONTROL_ROOT / "completion.json",
      CONTROL_ROOT / "independent_audit.json",
      SEED_ROOT / "queue_status.json",
      SEED_ROOT / "seed_spread_summary.json",
      SEED_ROOT / "independent_audit.json",
  ]
  root_launch = {
      "status": "ROI_WINDOW_WIDTH_CURVE_FROZEN",
      "protocol_version": "simulation-only-dfscale-width-curve-q5-v1-20261117",
      "authorization": "2026-11-17 user: 开始第四阶段",
      "scope": "simulation-only CAEQ width curve; no generator, FCNN, or manuscript change",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "arms": {
          arm: {
              "width_multiplier": WIDTH_MULTIPLIERS[arm],
              "ranges_ppm": None if arm == "FULL" else width_ranges(WIDTH_MULTIPLIERS[arm]),
              "retained_bins": int(masks[arm].sum()),
          }
          for arm in ARMS
      },
      "fixed_scale": "default-current ROI complex OFF maximum times the saved donor-free empirical factor; identical row-wise divisor across all widths",
      "input": "original noisy simulated OFF/ON; no donor and no generator",
      "target": "accepted clean full-band-normalised target masked to the same width",
      "phantom": "native benchmark divided by its default-current ROI OFF maximum times the saved factor, then masked to width",
      "reuse": "accepted W10/DFScale Q1-Q5 from phase 3; no duplicate fit",
      "new_CAEQ_fits": 60,
      "new_official_evaluations": 60,
      "reused_CAEQ_fits": 15,
      "seed_count_per_block": SEED_COUNT,
      "comparisons": [f"{left}-{right}: matched Q1-Q5" for left, right in COMPARISONS],
      "source_sha256": {str(path): sha(path) for path in code_paths},
      "input_sha256": {str(path): sha(path) for path in source_receipts},
      "created_unix": time.time(),
  }
  write(root / "launch.json", plain(root_launch))

  first_paths = source_paths("block01")
  shared_targets = build_shared_targets(root, first_paths["full_target"])
  require(np.array_equal(np.load(shared_targets["W10"], mmap_mode="r"),
                         np.load(first_paths["current_target"], mmap_mode="r")),
          "W10 target does not exactly reproduce accepted DFScale target")

  for block_index in range(1, 4):
    block_id = f"block{block_index:02d}"
    paths = source_paths(block_id)
    for path in paths.values():
      require(path.is_file(), f"{block_id}: missing source {path}")
    require(sha(paths["full_target"]) == sha(first_paths["full_target"]), f"{block_id}: target differs")

    seed_cfg = read(paths["seed_launch"])
    block = seed_cfg["block"]
    require(len(block["quantifier_initialisation_seeds"]) >= SEED_COUNT, "initialisation seed count")
    require(len(block["quantifier_shuffle_seeds"]) >= SEED_COUNT, "shuffle seed count")
    expected_initial = {
        f"Q{repeat}": seed_cfg["expected_initial_weight_sha256"][f"Q{repeat}"]
        for repeat in range(1, SEED_COUNT + 1)
    }

    noisy = np.load(paths["noisy"], mmap_mode="r")
    require(noisy.shape == (10000, 2, 2, 2048), f"{block_id}: noisy shape")
    with np.load(paths["draws"]) as draws:
      train_factor = np.asarray(draws["train_factor"], dtype=np.float64)
      phantom_factor = np.asarray(draws["phantom_factor"], dtype=np.float64)
      saved_train_divisor = np.asarray(draws["train_DFScale_divisor"], dtype=np.float64)
      saved_phantom_divisor = np.asarray(draws["phantom_DFScale_divisor"], dtype=np.float64)
    default_mask = masks["W10"]
    train_roi_max = np.empty(len(noisy), dtype=np.float64)
    for start in range(0, len(noisy), 128):
      stop = min(start + 128, len(noisy))
      z = noisy[start:stop]
      train_roi_max[start:stop] = np.hypot(z[:, 0, 0, default_mask], z[:, 0, 1, default_mask]).max(axis=-1)
    train_divisor = train_roi_max * train_factor
    require(np.array_equal(train_divisor, saved_train_divisor), f"{block_id}: saved training divisor mismatch")

    with np.load(paths["benchmark"]) as benchmark:
      benchmark_pairs = np.asarray(benchmark["pairs"], dtype=np.float32)
    phantom_roi_max = np.hypot(
        benchmark_pairs[:, 0, 0, default_mask], benchmark_pairs[:, 0, 1, default_mask]
    ).max(axis=-1)
    phantom_divisor = phantom_roi_max.astype(np.float64) * phantom_factor
    require(np.array_equal(phantom_divisor, saved_phantom_divisor), f"{block_id}: saved phantom divisor mismatch")

    for arm in ARMS:
      out = root / block_id / arm
      banks = out / "banks"
      banks.mkdir(parents=True)
      links = {}
      if arm == "W10":
        links["A_input.npy"] = hardlink_or_copy(paths["current_input"], banks / "A_input.npy")
        links["benchmark_input.npy"] = hardlink_or_copy(
            paths["current_benchmark_input"], banks / "benchmark_input.npy"
        )
      else:
        construct_input_bank(noisy, train_divisor, masks[arm], banks / "A_input.npy")
        np.save(
            banks / "benchmark_input.npy",
            construct_benchmark_input(benchmark_pairs, phantom_divisor, masks[arm]),
        )
        links["A_input.npy"] = "new"
        links["benchmark_input.npy"] = "new"
      links["full_target.npy"] = hardlink_or_copy(shared_targets[arm], banks / "full_target.npy")
      links["labels_sum.npy"] = hardlink_or_copy(paths["labels"], banks / "labels_sum.npy")
      links["membership_labels.npz"] = hardlink_or_copy(paths["membership"], out / "membership_labels.npz")
      links["benchmark_native.npz"] = hardlink_or_copy(paths["benchmark"], out / "benchmark_native.npz")

      values = np.load(banks / "A_input.npy", mmap_mode="r")
      target = np.load(banks / "full_target.npy", mmap_mode="r")
      bench = np.load(banks / "benchmark_input.npy", mmap_mode="r")
      require(values.shape == target.shape == (10000, 2, 2, 2048), f"{block_id}/{arm}: bank shape")
      require(bench.shape == (144, 2, 2, 2048), f"{block_id}/{arm}: benchmark shape")
      require(np.isfinite(values).all() and np.isfinite(target).all() and np.isfinite(bench).all(),
              f"{block_id}/{arm}: nonfinite bank")
      if arm != "FULL":
        require(np.count_nonzero(values[..., ~masks[arm]]) == 0, f"{block_id}/{arm}: input non-ROI")
        require(np.count_nonzero(target[..., ~masks[arm]]) == 0, f"{block_id}/{arm}: target non-ROI")
        require(np.count_nonzero(bench[..., ~masks[arm]]) == 0, f"{block_id}/{arm}: phantom non-ROI")
      if arm == "W10":
        require(sha(banks / "A_input.npy") == sha(paths["current_input"]), f"{block_id}: W10 input")
        require(sha(banks / "full_target.npy") == sha(paths["current_target"]), f"{block_id}: W10 target")
        require(sha(banks / "benchmark_input.npy") == sha(paths["current_benchmark_input"]),
                f"{block_id}: W10 benchmark")

      acceptance = {
          "status": "ROI_WINDOW_WIDTH_BANKS_ACCEPTED",
          "block": block_id,
          "arm": arm,
          "width_multiplier": WIDTH_MULTIPLIERS[arm],
          "ranges_ppm": None if arm == "FULL" else width_ranges(WIDTH_MULTIPLIERS[arm]),
          "retained_bins": int(masks[arm].sum()),
          "rows": 10000,
          "benchmark_rows": 144,
          "artifact_sha256": {path.name: sha(path) for path in banks.iterdir()},
      }
      write(out / "suite_export_acceptance.json", plain(acceptance))
      cfg = {
          "status": "ROI_WINDOW_WIDTH_ARM_FROZEN",
          "protocol_version": root_launch["protocol_version"],
          "block": block,
          "arm": arm,
          "width_multiplier": WIDTH_MULTIPLIERS[arm],
          "retained_bins": int(masks[arm].sum()),
          "new_repeats": [] if arm == "W10" else list(range(1, SEED_COUNT + 1)),
          "reused_repeats": list(range(1, SEED_COUNT + 1)) if arm == "W10" else [],
          "expected_initial_weight_sha256": expected_initial,
          "CAEQ": seed_cfg["CAEQ"],
          "links": links,
          "paths": {key: str(value) for key, value in paths.items()},
          "source_sha256": root_launch["source_sha256"],
          "input_sha256": {
              **root_launch["input_sha256"],
              **{str(path): sha(path) for path in paths.values()},
              str(root / "launch.json"): sha(root / "launch.json"),
              **{str(path): sha(path) for path in banks.iterdir()},
              str(out / "membership_labels.npz"): sha(out / "membership_labels.npz"),
              str(out / "benchmark_native.npz"): sha(out / "benchmark_native.npz"),
          },
          "created_unix": time.time(),
      }
      write(out / "launch.json", plain(cfg))
      matched.binding(out)
      write(out / "status.json", {
          "status": "REUSED_COMPLETE" if arm == "W10" else "FROZEN_NOT_STARTED",
          "new_CAEQ_fits": 0 if arm == "W10" else SEED_COUNT,
          "created_unix": time.time(),
      })

  write(root / "queue_status.json", {
      "status": "THREE_BLOCKS_FROZEN_NOT_STARTED",
      "new_CAEQ_fits": 60,
      "new_official_evaluations": 60,
      "reused_CAEQ_fits": 15,
      "created_unix": time.time(),
  })
  print(f"[freeze] {root} PASS; 60 new fits and 15 accepted W10 cells reused", flush=True)


def binding(out: Path) -> dict:
  cfg = read(out / "launch.json")
  require(cfg["status"] == "ROI_WINDOW_WIDTH_ARM_FROZEN", "wrong arm launch status")
  return matched.binding(out)


def environment(out: Path) -> None:
  binding(out)
  matched.tf_environment(out)


def caeq(out: Path, repeat: int) -> None:
  cfg = binding(out)
  require(cfg["arm"] in NEW_ARMS and repeat in cfg["new_repeats"], "reused or out-of-budget cell")
  matched.caeq(out, "A", repeat)
  actual = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
  require(actual == cfg["expected_initial_weight_sha256"][f"Q{repeat}"], "unmatched initial weights")


def evaluate_cell(out: Path, repeat: int) -> None:
  cfg = binding(out)
  require(cfg["arm"] in NEW_ARMS and repeat in cfg["new_repeats"], "reused or out-of-budget cell")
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
  error = np.asarray(official["error"], dtype=np.float64)
  require(official["norm"] == "max" and error.shape == (144, 5), "official output")
  total = float(np.abs(error).mean())
  require(np.isclose(total, official["total"]["abserror"]["mean"], atol=1e-15), "official total")
  write(folder / "evaluation_completion.json", {
      "status": "ROI_WINDOW_WIDTH_CELL_EVALUATED",
      "arm": cfg["arm"],
      "repeat": repeat,
      "official_5met_MAE": total,
      "per_metabolite_MAE": {
          metabolite: float(np.abs(error[:, index]).mean())
          for index, metabolite in enumerate(METABOLITES)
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
  cfg = binding(out)
  require(cfg["arm"] in NEW_ARMS, "W10 is reuse-only")
  if not (out / "tensorflow_environment.json").is_file():
    run_worker(out, "environment")
  for repeat in cfg["new_repeats"]:
    folder = out / "CAEQ" / f"Q{repeat}" / "A"
    if not (folder / "completion.json").is_file():
      run_worker(out, "caeq", repeat)
    if not (folder / "evaluation_completion.json").is_file():
      run_worker(out, "evaluate-cell", repeat)
  write(out / "status.json", {
      "status": "ARM_COMPLETE", "new_CAEQ_fits": SEED_COUNT,
      "new_official_evaluations": SEED_COUNT, "completed_unix": time.time(),
  })


def reused_folder(block_id: str, repeat: int) -> Path:
  return SEED_ROOT / block_id / "DFScale/CAEQ" / f"Q{repeat}" / "A"


def cell_result(root: Path, block_id: str, arm: str, repeat: int) -> dict:
  if arm == "W10":
    return read(reused_folder(block_id, repeat) / "evaluation_completion.json")
  return read(root / block_id / arm / "CAEQ" / f"Q{repeat}" / "A/evaluation_completion.json")


def mean_sd(values: list[float]) -> dict:
  array = np.asarray(values, dtype=np.float64)
  return {"values": array.tolist(), "mean": float(array.mean()), "sample_SD": float(array.std(ddof=1))}


def pooled_sd(rows: list[dict]) -> float:
  return float(np.sqrt(np.mean([float(row["sample_SD"]) ** 2 for row in rows])))


def summarise(root: Path) -> None:
  rows = {}
  raw = {}
  for arm in ARMS:
    block_summaries = {}
    block_means = []
    metabolite_block_means = {metabolite: [] for metabolite in METABOLITES}
    metabolite_seed_rows = {metabolite: [] for metabolite in METABOLITES}
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      results = [cell_result(root, block_id, arm, repeat) for repeat in range(1, SEED_COUNT + 1)]
      raw[f"{block_id}/{arm}"] = results
      totals = [float(item["official_5met_MAE"]) for item in results]
      metabolite_values = {
          metabolite: [float(item["per_metabolite_MAE"][metabolite]) for item in results]
          for metabolite in METABOLITES
      }
      block_summaries[block_id] = {
          "five_metabolite_MAE": mean_sd(totals),
          "per_metabolite": {metabolite: mean_sd(values) for metabolite, values in metabolite_values.items()},
      }
      block_means.append(float(np.mean(totals)))
      for metabolite in METABOLITES:
        metabolite_block_means[metabolite].append(float(np.mean(metabolite_values[metabolite])))
        metabolite_seed_rows[metabolite].append(block_summaries[block_id]["per_metabolite"][metabolite])
    seed_rows = [block_summaries[f"block{index:02d}"]["five_metabolite_MAE"] for index in range(1, 4)]
    rows[arm] = {
        "width_multiplier": WIDTH_MULTIPLIERS[arm],
        "retained_bins": int(arm_mask(arm).sum()),
        "seed_count_per_block": SEED_COUNT,
        "blocks": block_summaries,
        "official_5met_MAE": {
            "block_means": block_means,
            "mean": float(np.mean(block_means)),
            "sample_SD_across_blocks": float(np.std(block_means, ddof=1)),
            "pooled_within_block_seed_SD": pooled_sd(seed_rows),
        },
        "per_metabolite": {
            metabolite: {
                "block_means": values,
                "mean": float(np.mean(values)),
                "sample_SD_across_blocks": float(np.std(values, ddof=1)),
                "pooled_within_block_seed_SD": pooled_sd(metabolite_seed_rows[metabolite]),
            }
            for metabolite, values in metabolite_block_means.items()
        },
    }

  comparisons = {}
  for left, right in COMPARISONS:
    block_rows = []
    block_means = []
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      deltas = [
          float(raw[f"{block_id}/{left}"][repeat - 1]["official_5met_MAE"])
          - float(raw[f"{block_id}/{right}"][repeat - 1]["official_5met_MAE"])
          for repeat in range(1, SEED_COUNT + 1)
      ]
      row = mean_sd(deltas)
      block_rows.append(row)
      block_means.append(row["mean"])
    comparisons[f"{left}-{right}"] = {
        "paired_seed_count": SEED_COUNT,
        "blocks": {f"block{index + 1:02d}": row for index, row in enumerate(block_rows)},
        "block_mean_differences": block_means,
        "mean_difference": float(np.mean(block_means)),
        "sample_SD_across_block_mean_differences": float(np.std(block_means, ddof=1)),
        "pooled_within_block_paired_seed_SD": pooled_sd(block_rows),
        "same_direction_in_all_three_blocks": bool(
            np.all(np.asarray(block_means) > 0) or np.all(np.asarray(block_means) < 0)
        ),
    }
  write(root / "width_curve_summary.json", {
      "status": "ROI_WINDOW_WIDTH_CURVE_SUMMARY_COMPLETE",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "replication": {
          "upstream_blocks": 3, "seed_count_per_block": SEED_COUNT,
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
      "new_CAEQ_fits": 60, "new_official_evaluations": 60, "reused_CAEQ_fits": 15,
  })
  try:
    for block_index in range(1, 4):
      block_id = f"block{block_index:02d}"
      for arm in NEW_ARMS:
        write(root / "queue_status.json", {
            "status": "RUNNING", "pid": os.getpid(), "block": block_id, "arm": arm,
            "updated_unix": time.time(), "new_CAEQ_fits": 60,
        })
        run_arm(root / block_id / arm)
    summarise(root)
    write(root / "queue_status.json", {
        "status": "COMPLETE_PENDING_INDEPENDENT_AUDIT", "pid": os.getpid(),
        "summary_sha256": sha(root / "width_curve_summary.json"),
        "new_CAEQ_fits": 60, "new_official_evaluations": 60, "reused_CAEQ_fits": 15,
        "completed_unix": time.time(),
    })
  except Exception as error:
    write(root / "failure.json", {
        "status": "FAILED", "error": repr(error), "traceback": traceback.format_exc(),
        "failed_unix": time.time(),
    })
    write(root / "queue_status.json", {
        "status": "FAILED", "pid": os.getpid(), "error": repr(error), "failed_unix": time.time(),
    })
    raise


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=(
      "freeze", "queue", "environment", "caeq", "evaluate-cell", "summarise",
  ))
  parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--repeat", type=int, choices=range(1, SEED_COUNT + 1))
  args = parser.parse_args()
  output = args.output.resolve()
  if args.stage == "freeze":
    freeze(output)
  elif args.stage == "queue":
    queue(output)
  elif args.stage == "environment":
    environment(output)
  elif args.stage == "caeq":
    require(args.repeat is not None, "repeat required")
    caeq(output, args.repeat)
  elif args.stage == "evaluate-cell":
    require(args.repeat is not None, "repeat required")
    evaluate_cell(output, args.repeat)
  elif args.stage == "summarise":
    summarise(output)


if __name__ == "__main__":
  main()
