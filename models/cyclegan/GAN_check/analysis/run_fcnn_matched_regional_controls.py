# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Full-band matched-divisor FCNN controls for the two OFF augmentation regions."""

from __future__ import annotations

import argparse
import csv
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as statistics
from models.cyclegan.GAN_check.analysis import run_fcnn_followup as followup


full, fcnn, mi = followup.full, followup.fcnn, followup.mi
ROOT = followup.ROOT
PREVIOUS = followup.DEFAULT_ROOT
DEFAULT_ROOT = followup.RUNS / "fcnn_matched_regional_controls_20261127_v2"
ARMS = {
    "Texture_only": "Paste inside the ROI and Simulation outside",
    "Outer_only": "Simulation inside the ROI and Paste outside",
    "Synthetic_outer": "Paste inside the ROI and RMS-matched centred Gaussian residual outside",
}
CONTROLS = ("Simulation", "Paste")
CONTRASTS = (
    ("Texture_only", "Simulation"),
    ("Paste", "Outer_only"),
    ("Outer_only", "Simulation"),
    ("Paste", "Texture_only"),
    ("Synthetic_outer", "Texture_only"),
    ("Paste", "Synthetic_outer"),
)
N_FITS = len(fcnn.BLOCKS) * len(fcnn.REPEATS) * len(ARMS)
OFFICIAL = "benchmark_all_max_concentration_errors.json"
PREDICTIONS = "benchmark_all_max_quantify.csv"
NOISE_SEED = 20261127


def rms(values):
  # Square the complex magnitude at each frequency bin, then average over the band.
  return np.sqrt(np.square(values).sum(axis=1).mean(axis=1))


def build_banks(root, block, sim_path, paste_path):
  spectrum_shape = (10000, 2, 2, 2048)
  sim, paste = (np.load(p, mmap_mode="r") for p in (sim_path, paste_path))
  full.require(sim.shape == paste.shape == spectrum_shape and sim.dtype == paste.dtype == np.float32,
               f"Unexpected input bank at {block}")
  roi = mi.protected_mask(2048)
  rng = np.random.default_rng([NOISE_SEED, int(block.removeprefix("block"))])
  paths = {arm: root / block / f"{arm}_input.npy" for arm in ARMS}
  banks = {arm: np.lib.format.open_memmap(p, mode="w+", dtype=np.float32, shape=spectrum_shape)
           for arm, p in paths.items()}
  rms_errors = []
  amplitudes = []
  for start in range(0, len(sim), 128):
    sl = slice(start, start + 128)
    sim_chunk, paste_chunk = sim[sl], paste[sl]
    np.testing.assert_array_equal(sim_chunk[:, 1], paste_chunk[:, 1])
    sim_off, paste_off = sim_chunk[:, 0], paste_chunk[:, 0]
    reference = sim_off[..., ~roi].astype(np.float64)
    power = rms(paste_off[..., ~roi].astype(np.float64) - reference)
    noise = rng.standard_normal(reference.shape, dtype=np.float64)
    noise -= noise.mean(axis=2, keepdims=True)
    noise *= (power / rms(noise))[:, None, None]
    banks["Texture_only"][sl] = sim_chunk
    banks["Texture_only"][sl, 0][..., roi] = paste_off[..., roi]
    banks["Outer_only"][sl] = sim_chunk
    banks["Outer_only"][sl, 0][..., ~roi] = paste_off[..., ~roi]
    banks["Synthetic_outer"][sl] = banks["Texture_only"][sl]
    banks["Synthetic_outer"][sl, 0][..., ~roi] = (reference + noise).astype(np.float32)
    synthetic = banks["Synthetic_outer"][sl, 0][..., ~roi].astype(np.float64) - reference
    np.testing.assert_allclose(rms(synthetic), power, atol=2e-7, rtol=1e-6)
    np.testing.assert_allclose(synthetic.mean(axis=2), 0, atol=2e-7, rtol=0)
    rms_errors.append(float(np.max(np.abs(rms(synthetic) - power))))
    amplitudes.extend(power.tolist())
    for arm in ARMS:
      full.require(np.isfinite(banks[arm][sl]).all(), f"Nonfinite input: {block}/{arm}")
      np.testing.assert_array_equal(banks[arm][sl, 1], sim_chunk[:, 1])
    for arm in ("Texture_only", "Synthetic_outer"):
      np.testing.assert_array_equal(banks[arm][sl, 0][..., roi], paste_off[..., roi])
    np.testing.assert_array_equal(banks["Texture_only"][sl, 0][..., ~roi], sim_off[..., ~roi])
    np.testing.assert_array_equal(banks["Outer_only"][sl, 0][..., roi], sim_off[..., roi])
    np.testing.assert_array_equal(banks["Outer_only"][sl, 0][..., ~roi], paste_off[..., ~roi])
  for bank in banks.values():
    bank.flush()
  return paths, {
      "maximum_per_row_RMS_error_float32": max(rms_errors),
      "real_outside_residual_RMS_min": min(amplitudes),
      "real_outside_residual_RMS_max": max(amplitudes),
  }


def freeze(root):
  full.require(root.is_relative_to((ROOT / "outputs").resolve()) and not root.exists(),
               "Choose a new output directory under outputs/")
  previous_path = PREVIOUS / "launch.json"
  previous = full.read(previous_path)
  previous_summary = statistics.FCNN / "summary.json"
  verified = full.read(statistics.FCNN / "receipt.json")
  full.require(verified["status"] == "COMPLETE", "Missing accepted FCNN results")
  bindings = {}
  followup.remember(bindings, previous_summary, verified["summary_sha256"])
  followup.remember(bindings, previous_path, full.read(previous_summary)["launch_sha256"])
  stats_root = statistics.DEFAULT_OUT
  stats_receipt = full.read(stats_root / "receipt.json")
  full.require(stats_receipt["status"] == "COMPLETE", "Missing ten-experiment analysis")
  followup.remember(bindings, stats_root / "receipt.json")
  for f in ("acquisition_experiments.csv", "experiment_block_errors.npz"):
    followup.remember(bindings, stats_root / f, stats_receipt["output_sha256"][f])
  source_hashes = dict(previous["source_sha256"])
  runner = Path(followup.__file__).resolve()
  legacy_runner = str(runner.with_name("run_midl_fcnn_followup.py"))
  if legacy_runner in source_hashes:
    source_hashes[str(runner)] = source_hashes.pop(legacy_runner)
  for script in (Path(__file__).resolve(), Path(statistics.__file__).resolve()):
    source_hashes[str(script)] = full.sha(script)
  fcnn.verify_hashes(source_hashes)
  prior, _, origins = followup.historical_cells()
  full.require(previous["fit_settings"] == fcnn.FIT_SETTINGS and
               previous["primary_endpoint"] == fcnn.METRIC and
               prior["acquisitions"] == previous["acquisitions"] and
               prior["datatypes"] == previous["datatypes"], "Archived FCNN settings changed")
  sim_root, sim_arm, sim_launch = origins["SIM_e"]
  root.mkdir(parents=True)
  env = PREVIOUS / "tensorflow_environment.json"
  shutil.copyfile(env, root / env.name)
  followup.remember(bindings, root / env.name, full.sha(env))
  cells, reused, bank_audit = {}, {}, {}
  for block in fcnn.BLOCKS:
    (root / block).mkdir()
    sim = sim_launch["cells"][f"{block}/{sim_arm}"]
    paste = previous["cells"][f"{block}/Paste_e"]
    full.require(sim["seeds"] == paste["seeds"] and all(sim["sha256"][k] == paste["sha256"][k]
                 for k in ("labels", "membership", "native", "phantom")),
                 f"Matched divisor inputs no longer line up at {block}")
    for cell in (sim, paste):
      for key, p in cell["paths"].items():
        followup.remember(bindings, p, cell["sha256"][key])
    scales = PREVIOUS / block / "training_divisors.npz"
    # This file is bound to the archived bank construction and is never redrawn.
    followup.remember(bindings, scales, previous["upstream_sha256"][str(scales.resolve())])
    with np.load(scales) as source:
      divisor = source["shared"]
      full.require(divisor.shape == (10000,) and np.isfinite(divisor).all() and (divisor > 0).all(),
                   f"Invalid common divisor: {block}")
    for q in fcnn.REPEATS:
      name = f"Q{q}_initial_weights.json"
      expected = PREVIOUS / block / name
      shutil.copyfile(expected, root / block / name)
      followup.remember(bindings, root / block / name, full.sha(expected))
      for label, folder, condition, cell in (("Simulation", sim_root, sim_arm, sim),
                                              ("Paste", PREVIOUS, "Paste_e", paste)):
        receipt = full.receipt_metrics(folder, block, condition, q, cell)
        score_dir = fcnn.cell_dir(folder, block, condition, q) / receipt["attempt"]
        initial = full.read(expected)
        full.require(receipt["initial_sha256"] == initial["sha256"] and
                     receipt["seed"] == initial["seed"] and receipt["shuffle_seed"] == initial["shuffle_seed"],
                     f"Initialisation differs at {block}/{label}/Q{q}")
        followup.remember(bindings, score_dir / OFFICIAL, receipt["official_JSON_sha256"])
        followup.remember(bindings, score_dir / PREDICTIONS)
        reused[f"{block}/{label}/Q{q}"] = {"folder": str(score_dir), "receipt": receipt}
    banks, bank_audit[block] = build_banks(
        root, block, Path(sim["paths"]["spectrum"]), Path(paste["paths"]["spectrum"]))
    for arm, path in banks.items():
      cells[f"{block}/{arm}"] = {
          "paths": sim["paths"] | {"spectrum": str(path)},
          "sha256": sim["sha256"] | {"spectrum": full.sha(path)},
          "seeds": sim["seeds"],
      }
    print(f"{block} matched bank audit passed: {bank_audit[block]}", flush=True)
  full.write(root / "launch.json", {
      "protocol": "FCNN matched-divisor ROI texture, outer-band transfer and synthetic residual controls",
      "primary_endpoint": fcnn.METRIC, "contrasts": CONTRASTS,
      "secondary_contrast": "Paste - Texture_only - Outer_only + Simulation",
      "statistical_protocol": "10 phantom experiments and 3 training blocks, 10000 frozen paired draws",
      "acquisitions": previous["acquisitions"], "datatypes": previous["datatypes"], "fit_settings": fcnn.FIT_SETTINGS,
      "arms": ARMS, "new_fits": N_FITS, "reused": reused, "cells": cells,
      "source_sha256": source_hashes, "upstream_sha256": bindings, "bank_audit": bank_audit,
      "synthetic_rng": "NumPy default_rng([20261127, block index]); centred per real/imaginary lane",
  })
  full.write(root / "queue_status.json", {"status": "FROZEN", "completed": 0, "expected": N_FITS})


def checked_error(folder, receipt, ids, truth):
  path = folder / OFFICIAL
  full.require(full.sha(path) == receipt["official_JSON_sha256"], f"Changed output: {path}")
  raw = full.read(path)
  fcnn.official_metrics(path)
  np.testing.assert_allclose(raw["true"], truth, rtol=0, atol=1e-12)
  with (folder / PREDICTIONS).open() as stream:
    csv_rows = csv.reader(stream)
    next(csv_rows)
    full.require(next(csv_rows)[1:] == list(mi.METABOLITES), f"Metabolite order changed: {folder}")
    seen = [row[0].removeprefix("Spectrum: ") for row in csv_rows if row and row[0].startswith("Spectrum: ")]
  np.testing.assert_array_equal(ids, seen)
  error = np.abs(np.asarray(raw["predicted"]) - truth)
  np.testing.assert_allclose(error, np.abs(raw["error"]), rtol=0, atol=1e-12)
  return np.column_stack((error.mean(axis=1), error))


def analyse(root):
  launch = full.read(root / "launch.json")
  fcnn.verify_hashes(launch["source_sha256"] | launch["upstream_sha256"])
  previous = full.read(PREVIOUS / "launch.json")
  ids, series, truth = statistics.fcnn.acquisition_inputs(previous)
  by_arm = dict.fromkeys((*CONTROLS, *ARMS))
  fit_records = {}
  for arm in by_arm:
    matrices = []
    for block in fcnn.BLOCKS:
      errors = []
      for q in fcnn.REPEATS:
        key = f"{block}/{arm}/Q{q}"
        if arm in ARMS:
          cell = launch["cells"][f"{block}/{arm}"]
          done = full.receipt_metrics(root, block, arm, q, cell)
          folder = fcnn.cell_dir(root, block, arm, q) / done["attempt"]
        else:
          origin = launch["reused"][key]
          folder, done = Path(origin["folder"]), origin["receipt"]
        errors.append(checked_error(folder, done, ids, truth))
        fit_records[key] = done
      matrices.append(np.stack(errors))
    by_arm[arm] = np.stack(matrices)
  mapping = {s: group for group, group_series in statistics.GROUPS.items() for s in group_series}
  experiments = np.asarray([mapping[s] for s in series])
  with np.load(statistics.DEFAULT_OUT / "experiment_block_errors.npz") as data:
    labels, block_draws, experiment_draws = (data[k] for k in ("experiments", "blocks", "draws"))
  block_weights = (block_draws[..., None] == np.arange(3)).mean(axis=1)
  experiment_weights = (experiment_draws[..., None] == np.arange(len(labels))).mean(axis=1)
  combinations = {f"{left}_minus_{right}": by_arm[left] - by_arm[right] for left, right in CONTRASTS}
  combinations["Paste_interaction"] = by_arm["Paste"] - by_arm["Texture_only"] - by_arm["Outer_only"] + by_arm["Simulation"]
  out = root / "analysis"
  out.mkdir(exist_ok=True)
  effects, rows = {}, []
  for key, d in combinations.items():
    means = np.stack([d[:, :, experiments == group].mean(axis=(1, 2)) for group in labels], axis=1)
    effects[key] = means
    draws = means[block_draws[:, :, None], experiment_draws[:, None, :]].mean(axis=(1, 2))
    np.testing.assert_allclose(draws, np.einsum("db,de,bem->dm", block_weights, experiment_weights, means),
                               atol=1e-14, rtol=0)
    lo, hi = np.quantile(draws, (0.025, 0.975), axis=0)
    per_experiment = means.mean(axis=0)
    loo = np.stack([np.delete(per_experiment, i, axis=0).mean(axis=0) for i in range(len(labels))])
    for j, endpoint in enumerate(statistics.fcnn.METRICS):
      rows.append((key, endpoint, d[..., j].mean(), per_experiment[:, j].mean(), lo[j], hi[j],
                   int((per_experiment[:, j] < 0).sum()), loo[:, j].min(), loo[:, j].max()))
  csv_path = out / "paired_contrasts.csv"
  with csv_path.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("contrast", "endpoint", "acquisition_weighted", "equal_experiment", "CI95_lower",
                     "CI95_upper", "experiments_with_negative_difference", "leave_one_min", "leave_one_max"))
    writer.writerows(rows)
  metrics = {}
  for arm, d in by_arm.items():
    block_seed = d.mean(axis=2)
    metrics[arm] = {endpoint: fcnn.aggregate({b: block_seed[i, :, j].tolist()
                                             for i, b in enumerate(fcnn.BLOCKS)})
                    for j, endpoint in enumerate(statistics.fcnn.METRICS)}
  npz = out / "experiment_block_errors.npz"
  np.savez_compressed(npz, experiments=labels, endpoints=np.array(statistics.fcnn.METRICS), **effects)
  summary = out / "summary.json"
  full.write(summary, {"status": "COMPLETE_AUDIT_PASS", "conditions": metrics, "fits": fit_records,
                       "new_fits": N_FITS, "reused_fits": len(launch["reused"]),
                       "launch_sha256": full.sha(root / "launch.json"),
                       "paired_contrasts_sha256": full.sha(csv_path), "experiment_tensors_sha256": full.sha(npz)})
  full.write(root / "queue_status.json", {"status": "COMPLETE", "completed": N_FITS, "expected": N_FITS,
                                        "summary_sha256": full.sha(summary)})
  print(f"All {N_FITS} new fits audited: {summary}", flush=True)


def queue(root):
  with (root / "queue.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    launch = full.read(root / "launch.json")
    fcnn.verify_hashes(launch["source_sha256"] | launch["upstream_sha256"])
    completed = 0
    for block in fcnn.BLOCKS:
      for q in fcnn.REPEATS:
        for arm in ARMS:
          job = fcnn.cell_dir(root, block, arm, q)
          receipt = job / "evaluation_completion.json"
          status = {"block": block, "arm": arm, "repeat": q, "completed": completed, "expected": N_FITS}
          if not receipt.is_file():
            job.mkdir(parents=True, exist_ok=True)
            index = len(list(job.glob("attempt*"))) + 1
            full.require(index <= 2, f"Retry limit: {job}")
            attempt = job / f"attempt{index:02d}"
            attempt.mkdir()
            command = [str(ROOT / "run-tfgpu.sh"), "-m", __spec__.name, "cell", "--root", str(root),
                       "--block", block, "--repeat", str(q), "--arm", arm, "--attempt", str(attempt)]
            with (attempt / "training.log").open("x") as log:
              child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
              full.write(root / "queue_status.json", status | {
                  "status": "RUNNING", "attempt": str(attempt), "worker_pid": child.pid})
              code = child.wait()
            if code or not receipt.is_file():
              full.write(root / "queue_status.json", status | {
                  "status": "FAILED", "attempt": str(attempt), "worker_exit": code})
              raise RuntimeError(f"FCNN training failed: {attempt}")
          full.receipt_metrics(root, block, arm, q, launch["cells"][f"{block}/{arm}"])
          completed += 1
          print(f"{completed}/{N_FITS} verified: {block}/{arm}/Q{q}", flush=True)
    full.write(root / "queue_status.json", {"status": "AUDITING", "completed": completed, "expected": N_FITS})
    analyse(root)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("freeze", "queue", "cell", "analyse"))
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--block", choices=fcnn.BLOCKS)
  parser.add_argument("--repeat", type=int, choices=fcnn.REPEATS)
  parser.add_argument("--arm", choices=ARMS)
  parser.add_argument("--attempt", type=Path)
  args = parser.parse_args()
  root = args.root.resolve()
  if args.stage == "cell":
    fcnn.run_cell(root, args.block, args.arm, args.repeat, args.attempt)
  else:
    {"freeze": freeze, "queue": queue, "analyse": analyse}[args.stage](root)
