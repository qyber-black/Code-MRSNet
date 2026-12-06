#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fit three single-window 1.5x CAEQ controls on the frozen width-sweep data."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis import run_roi_window_width_curve as width
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


ROOT = Path(__file__).resolve().parents[4]
SOURCE = width.DEFAULT_ROOT
BLOCKS = ("block01", "block02", "block03")
ARMS = ("W15_HIGH", "W15_MID", "W15_LOW")
REPEATS = range(1, 6)
SPECTRA = ("A_input.npy", "full_target.npy", "benchmark_input.npy")
METRICS = ("5met", *mi.METABOLITES)
EXPECTED_FITS = len(BLOCKS) * len(ARMS) * len(REPEATS)


def mask_for(ranges):
  specification = ",".join(f"{hi:.8f}:{lo:.8f}" for hi, lo in ranges)
  return mi.build_roi_mask(2048, specification)


def copy_masked(source, baseline, destination, mask, reference_mask):
  wide = np.load(source, mmap_mode="r")
  current = np.load(baseline, mmap_mode="r")
  if wide.shape != current.shape or wide.shape[1:] != (2, 2, 2048) or wide.dtype != np.float32:
    raise ValueError(f"spectral bank shape or dtype: {source}")
  result = np.lib.format.open_memmap(destination, mode="w+", dtype=wide.dtype, shape=wide.shape)
  for start in range(0, len(wide), 128):
    rows = slice(start, start + 128)
    values = wide[rows]
    if not np.isfinite(values).all():
      raise ValueError(f"nonfinite values in source bank: {source}")
    np.testing.assert_array_equal(values[..., reference_mask], current[rows][..., reference_mask])
    result[rows] = np.where(mask, values, np.float32(0))
  result.flush()


def freeze(root):
  if not root.is_relative_to((ROOT / "outputs/cycle_gan_run").resolve()):
    raise ValueError("choose a new run directory under outputs/cycle_gan_run")
  queue = matched.read(SOURCE / "queue_status.json")
  audit = SOURCE / "independent_audit.json"
  if queue["status"] != "COMPLETE" or sha(audit) != queue["audit_sha256"]:
    raise ValueError("prior width experiment is not audit-accepted")
  base = mask_for(width.DEFAULT_WINDOWS)
  wide_ranges = width.width_ranges(1.5)
  wide = mask_for(wide_ranges)
  arms = {}
  masks = {}
  for index, arm in enumerate(ARMS):
    ranges = list(width.DEFAULT_WINDOWS)
    ranges[index] = wide_ranges[index]
    mask = mask_for(ranges)
    if not np.all(mask[base]) or np.any(mask & ~wide) or not np.any(mask & ~base):
      raise ValueError(f"{arm} must strictly expand the reference within the wider band")
    masks[arm] = mask
    arms[arm] = {"ranges_ppm": ranges, "expanded_window": index + 1, "retained_bins": int(mask.sum())}
  added = sum((mask & ~base).astype(int) for mask in masks.values())
  np.testing.assert_array_equal(added > 0, wide & ~base)

  root.mkdir(parents=True)
  launch = {
      "arm_settings": arms,
      "new_CAEQ_fits": EXPECTED_FITS,
      "reused_W10_baselines": 15,
      "bins_added_by_more_than_one_arm": int(np.count_nonzero(added > 1)),
      "training_and_phantom_scaling": "exact original per-row empirical divisors and random phantom draws",
      "benchmark": "144 acquisitions, official max-normalised all-five concentration MAE",
      "parent_run": str(SOURCE),
      "parent_audit_sha256": sha(audit),
      "runner_sha256": sha(Path(__file__)),
      "created_unix": time.time(),
  }
  write(root / "launch.json", launch)
  for block in BLOCKS:
    parent = SOURCE / block / "W15"
    reference = SOURCE / block / "W10"
    prior = matched.binding(parent)
    for name in (*SPECTRA, "labels_sum.npy"):
      for folder in (parent, reference):
        path = folder / "banks" / name
        accepted = matched.read(folder / "suite_export_acceptance.json")
        if sha(path) != accepted["artifact_sha256"][name]:
          raise ValueError(f"changed accepted bank: {path}")
    for relative in ("membership_labels.npz", "benchmark_native.npz", "banks/labels_sum.npy"):
      if sha(parent / relative) != sha(reference / relative):
        raise ValueError(f"{block}: W15 and W10 membership, labels or benchmark differ")
    for arm, mask in masks.items():
      out = root / block / arm
      banks = out / "banks"
      banks.mkdir(parents=True)
      for name in SPECTRA:
        copy_masked(parent / "banks" / name, reference / "banks" / name, banks / name, mask, base)
      for relative in ("membership_labels.npz", "benchmark_native.npz", "banks/labels_sum.npy"):
        width.hardlink_or_copy(parent / relative, out / relative)
      bank_hashes = {path.name: sha(path) for path in banks.iterdir()}
      write(out / "suite_export_acceptance.json", {
          "status": "SINGLE_WINDOW_BANKS_ACCEPTED",
          "artifact_sha256": bank_hashes,
          "original_W10_values_verified_exact": True,
          **arms[arm],
      })
      config = dict(prior)
      config.update({
          "status": "SINGLE_WINDOW_ARM_FROZEN", "arm": arm, **arms[arm],
          "source_sha256": {**prior["source_sha256"], str(Path(__file__)): launch["runner_sha256"]},
          "input_sha256": {
              str(root / "launch.json"): sha(root / "launch.json"),
              str(parent / "launch.json"): sha(parent / "launch.json"),
              str(out / "membership_labels.npz"): sha(out / "membership_labels.npz"),
              str(out / "benchmark_native.npz"): sha(out / "benchmark_native.npz"),
              **{str(banks / name): digest for name, digest in bank_hashes.items()},
          },
      })
      write(out / "launch.json", config)
      for repeat in REPEATS:
        initial = {
            "sha256": config["expected_initial_weight_sha256"][f"Q{repeat}"],
            "seed": config["block"]["quantifier_initialisation_seeds"][repeat - 1],
            "shuffle_seed": config["block"]["quantifier_shuffle_seeds"][repeat - 1],
        }
        write(out / f"Q{repeat}_initial_weights.json", initial)
      print(f"[freeze] {block}/{arm}: {mask.sum()} bins, W10 values identical", flush=True)
  write(root / "queue_status.json", {"status": "FROZEN", "planned": EXPECTED_FITS, "official_completed": 0})


def official_values(path):
  payload = matched.read(path)
  error = np.asarray(payload["error"], dtype=np.float64)
  if error.shape != (144, 5) or payload["norm"] != "max" or not np.isfinite(error).all():
    raise ValueError(f"invalid official 144x5 result: {path}")
  errors = np.abs(error).mean(axis=0)
  np.testing.assert_allclose(errors.mean(), payload["total"]["abserror"]["mean"], rtol=0, atol=1e-15)
  return np.r_[errors.mean(), errors]


def worker(out, repeat):
  cfg = matched.binding(out)
  folder = out / "CAEQ" / f"Q{repeat}" / "A"
  complete = folder / "completion.json"
  if not complete.exists():
    matched.caeq(out, "A", repeat)
  fitted = matched.read(complete)
  if (fitted["model_sha256"] != sha(folder / "model.keras")
          or fitted["initial_sha256"] != cfg["expected_initial_weight_sha256"][f"Q{repeat}"]):
    raise ValueError(f"invalid model or unmatched initialisation: {out}/{repeat}")
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model

  model = AutoencoderQuantifier.load(str(folder))
  phantom_input = out / "banks/benchmark_input.npy"
  phantom = np.load(phantom_input)
  with np.load(out / "benchmark_native.npz") as native:
    reference, ids = native["reference"], native["ids"].tolist()
  predictions = model.predict(phantom, verbose=0)
  if predictions.shape != (144, 5) or not np.isfinite(predictions).all() or np.any(predictions.max(axis=1) <= 0):
    raise ValueError("invalid benchmark predictions")
  model.predict = lambda inp, verbose=0: predictions.copy()
  prefix = "benchmark_all_max"
  analyse_model(model, phantom, reference, str(folder), prefix, id=ids, save_conc=True,
                norm="max", image_dpi=[], create_plots=False)
  official = folder / f"{prefix}_concentration_errors.json"
  errors = official_values(official)
  write(folder / "evaluation_completion.json", {
      "official_JSON_sha256": sha(official), "benchmark_input_sha256": sha(phantom_input),
      "official_5met_MAE": float(errors[0]),
      "per_metabolite_MAE": {name: float(value) for name, value in zip(METRICS[1:], errors[1:])},
      "evaluated_unix": time.time(),
  })
  tf.keras.backend.clear_session()


def run_cell(root, out, repeat):
  folder = out / "CAEQ" / f"Q{repeat}" / "A"
  if (folder / "evaluation_completion.json").exists():
    return
  attempts = out / "attempts"
  attempts.mkdir(exist_ok=True)
  for retry in range(2):
    log = attempts / f"Q{repeat}-{time.time_ns()}.log"
    if folder.exists() and not (folder / "completion.json").exists():
      shutil.move(folder, attempts / f"{log.stem}-partial-checkpoint")
    command = [str(ROOT / "run-tfgpu.sh"), "-m", __spec__.name, "worker", str(out), "--repeat", str(repeat)]
    with log.open("x") as stream:
      child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
      write(root / "queue_status.json", {
          "status": "RUNNING", "block": out.parent.name, "arm": out.name, "repeat": repeat,
          "pipeline_pid": os.getpid(), "worker_pid": child.pid, "log": str(log),
          "official_completed": len(list(root.glob("block*/*/CAEQ/Q*/A/evaluation_completion.json"))),
          "planned": EXPECTED_FITS, "updated_unix": time.time(),
      })
      code = child.wait()
    if code == 0 and (folder / "evaluation_completion.json").exists():
      return
    report = log.read_text(errors="replace")
    transient = code in (-15, -9) or any(message in report for message in (
        "CUDA_ERROR_LAUNCH_TIMEOUT", "CUDA_ERROR_UNKNOWN", "CUDA_ERROR_NOT_READY",
    ))
    if retry or not transient:
      raise RuntimeError(f"{out.parent.name}/{out.name}/Q{repeat} exited {code}; see {log}")
    time.sleep(10)


def summarise(root):
  def aggregate(values):
    block_means = values.mean(axis=1)
    return {key: {name: float(numbers[index]) for index, name in enumerate(METRICS)}
            for key, numbers in {
                "mean": block_means.mean(axis=0), "block_SD": block_means.std(axis=0, ddof=1),
                "pooled_within_block_seed_SD": np.sqrt(values.var(axis=1, ddof=1).mean(axis=0)),
            }.items()}

  outcomes = {}
  verified = {}
  for arm in ("W10", *ARMS):
    blocks = []
    for block in BLOCKS:
      out = root / block / arm
      cells = []
      for repeat in REPEATS:
        folder = width.reused_folder(block, repeat) if arm == "W10" else out / "CAEQ" / f"Q{repeat}" / "A"
        score = folder / "benchmark_all_max_concentration_errors.json"
        receipt = matched.read(folder / "evaluation_completion.json")
        fitted = matched.read(folder / "completion.json")
        if sha(score) != receipt["official_JSON_sha256"] or sha(folder / "model.keras") != fitted["model_sha256"]:
          raise ValueError(f"changed metric or checkpoint: {folder}")
        if arm != "W10":
          baseline = matched.read(width.reused_folder(block, repeat) / "completion.json")
          for field in ("seed", "shuffle_seed", "initial_sha256"):
            if fitted[field] != baseline[field]:
              raise ValueError(f"unmatched {field}: {folder}")
          if sha(out / "banks/benchmark_input.npy") != receipt["benchmark_input_sha256"]:
            raise ValueError(f"changed phantom input: {folder}")
        cells.append(official_values(score))
        verified[f"{block}/{arm}/Q{repeat}"] = receipt["official_JSON_sha256"]
      blocks.append(cells)
    outcomes[arm] = np.asarray(blocks)
  summary = {
      "new_CAEQ_fits": EXPECTED_FITS, "reused_W10": 15, "verified_cells": verified,
      "rows": {arm: aggregate(values) for arm, values in outcomes.items()},
      "paired_differences_from_W10": {arm: aggregate(outcomes[arm] - outcomes["W10"]) for arm in ARMS},
      "cell_metrics": {arm: values.tolist() for arm, values in outcomes.items()},
      "metric_order": METRICS,
  }
  write(root / "summary.json", summary)


def queue(root):
  with (root / "queue.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
      for block in BLOCKS:
        for arm in ARMS:
          for repeat in REPEATS:
            run_cell(root, root / block / arm, repeat)
      summarise(root)
      write(root / "queue_status.json", {
          "status": "COMPLETE", "official_completed": EXPECTED_FITS, "planned": EXPECTED_FITS,
          "summary_sha256": sha(root / "summary.json"), "completed_unix": time.time(),
      })
    except Exception as error:
      write(root / "queue_status.json", {
          "status": "FAILED", "error": str(error), "traceback": traceback.format_exc(),
          "updated_unix": time.time(),
      })
      raise


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("freeze", "queue", "worker", "summarise"))
  parser.add_argument("output", type=Path)
  parser.add_argument("--repeat", type=int, choices=REPEATS)
  args = parser.parse_args()
  target = args.output.resolve()
  if args.stage == "worker":
    if args.repeat is None:
      parser.error("worker requires --repeat")
    worker(target, args.repeat)
  else:
    {"freeze": freeze, "queue": queue, "summarise": summarise}[args.stage](target)
