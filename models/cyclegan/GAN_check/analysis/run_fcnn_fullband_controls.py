#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Append two full-band controls to the audited FCNN comparison."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
from models.cyclegan.GAN_check.analysis.run_roi_window_width_curve import read, require, sha, write


ROOT = fcnn.ROOT
PREVIOUS = fcnn.DEFAULT_ROOT.resolve()
PASTE_ROOT = ROOT / "outputs/cycle_gan_run/roi_scale_paired_texture_factorial_20261115_v1"
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/fcnn_fullband_controls_20261118_v1"
NEW_ARMS = {
    "FullPaste": "NP-RSH^M, full-band OFF-only Paste",
    "FullEmpirical": "NS-RS, full-band input with frozen empirical scaling",
}
ROI_MATCH = {"FullPaste": "FO", "FullEmpirical": "DFScale"}
COMPARISONS = (
    ("O", "FullPaste"),
    ("FullPaste", "S"),
    ("FO", "FullPaste"),
    ("DFScale", "FullEmpirical"),
    ("FullEmpirical", "S"),
)
EXPECTED = len(fcnn.BLOCKS) * len(fcnn.REPEATS) * len(NEW_ARMS)


def bind(receipts: dict, path: Path, expected_status: str) -> dict:
  receipt = read(path)
  require(receipt["status"] == expected_status, f"unaccepted source: {path}")
  receipts[str(path)] = sha(path)
  return receipt


def check_mask_only(full_path: Path, roi_path: Path, mask: np.ndarray) -> None:
  full = np.load(full_path, mmap_mode="r")
  roi = np.load(roi_path, mmap_mode="r")
  require(full.shape == roi.shape and full.dtype == roi.dtype == np.float32,
          f"full/ROI array mismatch: {full_path}")
  for start in range(0, len(full), 128):
    full_rows, roi_rows = full[start:start + 128], roi[start:start + 128]
    require(np.isfinite(full_rows).all()
            and np.array_equal(full_rows[..., mask], roi_rows[..., mask])
            and not np.any(roi_rows[..., ~mask]), f"mask-only identity failed: {full_path}")


def freeze(root: Path) -> None:
  require(not root.exists() and root.is_relative_to((ROOT / "outputs").resolve()),
          "choose a new run directory under outputs")
  previous = read(PREVIOUS / "launch.json")
  settings = {
      "architecture": fcnn.ARCH, "loss": "mse", "epoch_cap": fcnn.EPOCHS,
      "batch_size": fcnn.BATCH_SIZE, "fit_settings": fcnn.FIT_SETTINGS,
      "acquisitions": ["edit_off", "edit_on"], "datatypes": ["imaginary", "real"],
      "primary_endpoint": fcnn.METRIC,
  }
  require(all(previous[k] == v for k, v in settings.items()), "previous FCNN settings differ")
  fcnn.verify_hashes(previous["source_sha256"] | previous["upstream_sha256"])
  receipts = {}
  completion = bind(receipts, PREVIOUS / "queue_status.json", "COMPLETE")
  audit_path = PREVIOUS / "independent_audit.json"
  audit = bind(receipts, audit_path, "FCNN_INDEPENDENT_AUDIT_PASS")
  require(audit["audited_cells"] == completion["completed"] == 60
          and receipts[str(audit_path)] == completion["audit_sha256"], "previous FCNN audit")
  bind(receipts, PASTE_ROOT / "independent_audit.json",
       "ROI_SCALE_PAIRED_TEXTURE_INDEPENDENT_AUDIT_PASS")
  receipts[str(PREVIOUS / "launch.json")] = sha(PREVIOUS / "launch.json")
  environment = PREVIOUS / "tensorflow_environment.json"
  receipts[str(environment)] = sha(environment)
  cells = {}
  mask = fcnn.mi.protected_mask(2048)
  for block in fcnn.BLOCKS:
    paste_block = PASTE_ROOT / block
    paste_launch_path = paste_block / "launch.json"
    paste_launch = read(paste_launch_path)
    primary_launch_path = Path(read(fcnn.RSH_ROOT / block / "launch.json")["paths"]["primary_launch"])
    require(Path(paste_launch["paths"]["paired_donors"]).resolve()
            == (primary_launch_path.parent / "paired_donors.npz").resolve(),
            f"OFF donor assignment differs in {block}")
    receipts.update({str(p): sha(p) for p in (paste_launch_path, primary_launch_path)})

    for arm in NEW_ARMS:
      paste = arm == "FullPaste"
      source = paste_block / "Full-O" if paste else fcnn.WIDTH_ROOT / block / "FULL"
      expected_status = ("ROI_SCALE_PAIRED_TEXTURE_ARM_ACCEPTED" if paste
                         else "ROI_WINDOW_WIDTH_BANKS_ACCEPTED")
      accepted = bind(receipts, source / "suite_export_acceptance.json", expected_status)
      source_launch = source / "launch.json"
      receipts[str(source_launch)] = sha(source_launch)
      prior_roi = previous["cells"][f"{block}/{ROI_MATCH[arm]}"]
      prior_full = previous["cells"][f"{block}/S"]
      paths = {
          "spectrum": source / "banks/A_input.npy",
          "labels": source / "banks/labels_sum.npy",
          "membership": source / "membership_labels.npz",
          "native": source / "benchmark_native.npz",
          "phantom": (Path(prior_full["paths"]["phantom"]) if paste
                      else source / "banks/benchmark_input.npy"),
      }
      digests = {name: sha(path) for name, path in paths.items()}
      accepted_keys = ("spectrum", "labels") if paste else ("spectrum", "labels", "phantom")
      for key in accepted_keys:
        require(digests[key] == accepted["artifact_sha256"][paths[key].name],
                f"accepted full-band array changed: {block}/{arm}/{key}")
      for key in ("labels", "membership", "native"):
        require(digests[key] == prior_full["sha256"][key] == prior_roi["sha256"][key],
                f"labels, split or native benchmark changed: {block}/{arm}/{key}")
      seed_record = read(source_launch)["block"]
      source_seeds = {
          role: seed_record[f"quantifier_{role}_seeds"][:len(fcnn.REPEATS)]
          for role in ("initialisation", "shuffle")
      }
      seeds = prior_full["seeds"]
      # The Paste bank was previously evaluated with CAEQ Q1/Q2 only.
      source_seed_count = 2 if paste else len(fcnn.REPEATS)
      require(seeds == prior_roi["seeds"]
              and all(len(seeds[role]) == len(fcnn.REPEATS)
                      and source_seeds[role] == seeds[role][:source_seed_count]
                      for role in source_seeds),
              f"FCNN seed mismatch: {block}/{arm}")
      for key in ("spectrum", "phantom"):
        roi_path = Path(prior_roi["paths"][key])
        require(sha(roi_path) == prior_roi["sha256"][key], f"previous ROI input changed: {roi_path}")
        receipts[str(roi_path)] = prior_roi["sha256"][key]
        check_mask_only(paths[key], roi_path, mask)
      if paste:
        require(digests["phantom"] == prior_full["sha256"]["phantom"]
                == previous["cells"][f"{block}/O"]["sha256"]["phantom"],
                f"full-band Paste and GAN phantom inputs differ: {block}")
      print(f"{block}/{arm}: matched seeds, labels, split and phantom; mask-only replay PASS", flush=True)
      cells[f"{block}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                 "sha256": digests, "seeds": seeds}

  root.mkdir(parents=True)
  shutil.copyfile(environment, root / environment.name)
  for block in fcnn.BLOCKS:
    (root / block).mkdir()
    for repeat in fcnn.REPEATS:
      name = f"Q{repeat}_initial_weights.json"
      original = PREVIOUS / block / name
      original_sha = sha(original)
      receipts[str(original)] = original_sha
      shutil.copyfile(original, root / block / name)
      receipts[str(root / block / name)] = original_sha
  source_hashes = previous["source_sha256"] | {str(Path(__file__).resolve()): sha(Path(__file__))}
  write(root / "launch.json", {
      **settings, "status": "FROZEN", "arms": NEW_ARMS, "comparisons": COMPARISONS,
      "expected_fits": EXPECTED, "cells": cells, "previous_root": str(PREVIOUS),
      "source_sha256": source_hashes, "upstream_sha256": receipts,
  })
  write(root / "queue_status.json", {"status": "FROZEN_NOT_STARTED", "completed": 0, "expected": EXPECTED})


def receipt_metrics(root: Path, block: str, arm: str, repeat: int, cell: dict) -> dict:
  done_path = fcnn.cell_dir(root, block, arm, repeat) / "evaluation_completion.json"
  done = read(done_path)
  attempt = done_path.parent / done["attempt"]
  official_path = attempt / "benchmark_all_max_concentration_errors.json"
  require(done["status"] == "FCNN_EVALUATED"
          and sha(official_path) == done["official_JSON_sha256"]
          and sha(attempt / "model.keras") == done["model_sha256"],
          f"invalid completed FCNN fit: {done_path}")
  initial = read(root / block / f"Q{repeat}_initial_weights.json")
  require(done["seed"] == initial["seed"] == cell["seeds"]["initialisation"][repeat - 1]
          and done["shuffle_seed"] == initial["shuffle_seed"] == cell["seeds"]["shuffle"][repeat - 1]
          and done["initial_sha256"] == initial["sha256"]
          and done["benchmark_input_sha256"] == cell["sha256"]["phantom"],
          f"changed FCNN seed, weights or phantom input: {done_path}")
  total, per_metabolite = fcnn.official_metrics(official_path)
  require(abs(total - done["official_5met_MAE"]) < 1e-15
          and all(abs(per_metabolite[m] - done["per_metabolite_MAE"][m]) < 1e-15
                  for m in fcnn.mi.METABOLITES), f"FCNN reported MAE mismatch: {done_path}")
  return done


def audit(root: Path) -> None:
  manifest = read(root / "launch.json")
  fcnn.verify_hashes(manifest["source_sha256"] | manifest["upstream_sha256"])
  fcnn.verify_hashes({path: cell["sha256"][key] for cell in manifest["cells"].values()
                      for key, path in cell["paths"].items()})
  previous = read(PREVIOUS / "independent_audit.json")
  rows = dict(previous["rows"])
  for arm in NEW_ARMS:
    done = {b: [receipt_metrics(root, b, arm, q, manifest["cells"][f"{b}/{arm}"])
                for q in fcnn.REPEATS] for b in fcnn.BLOCKS}
    rows[arm] = {
        "condition": NEW_ARMS[arm],
        "official_5met_MAE": fcnn.aggregate({
            b: [r["official_5met_MAE"] for r in repeats] for b, repeats in done.items()}),
        "per_metabolite": {m: fcnn.aggregate({
            b: [r["per_metabolite_MAE"][m] for r in repeats] for b, repeats in done.items()})
            for m in fcnn.mi.METABOLITES},
        "train_MAE": fcnn.aggregate({
            b: [r["train"]["MAE"] for r in repeats] for b, repeats in done.items()}),
        "SIM_validation_MAE": fcnn.aggregate({
            b: [r["SIM_validation"]["MAE"] for r in repeats] for b, repeats in done.items()}),
    }
  totals = {arm: info["official_5met_MAE"]["blocks"] for arm, info in rows.items()}
  comparisons = {}
  for left, right in COMPARISONS:
    differences = {
        b: [a - c for a, c in zip(totals[left][b]["values"], totals[right][b]["values"], strict=True)]
        for b in fcnn.BLOCKS
    }
    comparisons[f"{left}-{right}"] = fcnn.aggregate(differences)
  path = root / "independent_audit.json"
  write(path, {"status": "FCNN_FULLBAND_CONTROLS_INDEPENDENT_AUDIT_PASS", "endpoint": fcnn.METRIC,
               "new_audited_cells": EXPECTED, "reused_audited_cells": previous["audited_cells"],
               "rows": rows, "matched_comparisons": comparisons})
  write(root / "queue_status.json", {"status": "COMPLETE", "completed": EXPECTED, "expected": EXPECTED,
                                     "audit_sha256": sha(path), "completed_unix": time.time()})
  print("FCNN_FULLBAND_CONTROLS_INDEPENDENT_AUDIT_PASS", flush=True)


def queue(root: Path) -> None:
  with (root / "queue.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = read(root / "launch.json")
    fcnn.verify_hashes(manifest["source_sha256"] | manifest["upstream_sha256"])
    status_path = root / "queue_status.json"
    if read(status_path)["status"] == "COMPLETE":
      return
    cells = [(b, a, q) for a in NEW_ARMS for b in fcnn.BLOCKS for q in fcnn.REPEATS]
    completed = sum((fcnn.cell_dir(root, *cell) / "evaluation_completion.json").is_file() for cell in cells)
    for block, arm, repeat in cells:
      directory = fcnn.cell_dir(root, block, arm, repeat)
      done_path = directory / "evaluation_completion.json"
      if done_path.is_file():
        continue
      directory.mkdir(parents=True, exist_ok=True)
      attempts = len(list(directory.glob("attempt*")))
      require(attempts < 2, f"FCNN retry limit reached: {directory}")
      attempt = directory / f"attempt{attempts + 1:02d}"
      attempt.mkdir()
      command = [str(ROOT / "run-tfgpu.sh"), "-m", __spec__.name, "--stage", "cell",
                 "--root", str(root), "--block", block, "--arm", arm,
                 "--repeat", str(repeat), "--attempt", str(attempt)]
      status = {"block": block, "arm": arm, "repeat": repeat, "attempt": str(attempt),
                "expected": EXPECTED, "completed": completed}
      with (attempt / "training.log").open("x") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
        write(status_path, {**status, "status": "RUNNING", "worker_pid": process.pid})
        print(f"{block}/{arm}/Q{repeat}: {completed}/{EXPECTED} previously completed", flush=True)
        code = process.wait()
      if code or not done_path.is_file():
        write(status_path, {**status, "status": "FAILED", "worker_exit": code})
        raise RuntimeError(f"FCNN fit failed: {attempt / 'training.log'}")
      completed += 1
    write(status_path, {"status": "AUDITING", "completed": completed, "expected": EXPECTED})
    subprocess.run([sys.executable, "-m", __spec__.name, "--stage", "audit", "--root", str(root)],
                   check=True, cwd=ROOT)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=("freeze", "queue", "cell", "audit"))
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--block", choices=fcnn.BLOCKS)
  parser.add_argument("--arm", choices=NEW_ARMS)
  parser.add_argument("--repeat", type=int, choices=fcnn.REPEATS)
  parser.add_argument("--attempt", type=Path)
  args = parser.parse_args()
  root = args.root.resolve()
  if args.stage == "cell":
    fcnn.run_cell(root, args.block, args.arm, args.repeat, args.attempt.resolve())
  else:
    {"freeze": freeze, "queue": queue, "audit": audit}[args.stage](root)
