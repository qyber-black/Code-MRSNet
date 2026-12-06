#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run the matched FCNN follow-up on four accepted CAEQ input banks."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_roi_window_width_curve import (
    DEFAULT_ROOT as WIDTH_ROOT, SEED_ROOT, mean_sd, pooled_sd, read, require, sha, write,
)


ROOT = Path(__file__).resolve().parents[4]
RSH_ROOT = ROOT / "outputs/off_guided_on/rsh_quantifier_seed_spread_20261114_v1"
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/roi_second_quantifier_20261118_v1"
BLOCKS = ("block01", "block02", "block03")
ARMS = {"S": "NS-RS", "DFScale": "simulation-only 1x ROI, DFScale",
        "FO": "NP-RSH^M-I^R", "O": "NG-RSH^M"}
REPEATS = range(1, 6)
COMPARISONS = (("DFScale", "S"), ("FO", "DFScale"), ("O", "DFScale"), ("O", "S"))
ARCH = "fcnn_default"
EPOCHS = 200
BATCH_SIZE = 16
FIT_SETTINGS = {
    "base_learning_rate": 1e-4, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8,
    "optimizer_clipnorm": 1.0, "optimizer_clipvalue": 0.0, "es_min_delta": 1e-8,
    "es_monitor_metric_quant": "mae", "early_stopping_patience": 25,
    "lr_monitor_metric_quant": "loss", "reduce_lr_patience": 20, "reduce_lr_min_lr": 1e-7,
    "cache_datasets": True, "deterministic_ops": False, "predict_batch_size": 32,
    "mixed_precision": False, "mixed_precision_auto_policy": False,
}
METRIC = "official max-normalised 5-met phantom MAE (Cr/GABA/Gln/Glu/NAA)"
CELL_COUNT = len(BLOCKS) * len(ARMS) * len(REPEATS)


def verify_hashes(bindings: dict[str, str]) -> None:
  for path, expected in bindings.items():
    require(sha(path) == expected, f"changed frozen file: {path}")


def source_bank(block: str, arm: str) -> tuple[Path, str]:
  if arm in ("S", "O"):
    return RSH_ROOT / block, f"{arm}_input.npy"
  if arm == "DFScale":
    return WIDTH_ROOT / block / "W10", "A_input.npy"
  return SEED_ROOT / block / "FO", "A_input.npy"


def freeze(root: Path) -> None:
  require(not root.exists() and root.is_relative_to((ROOT / "outputs").resolve()),
          "choose a new run directory under outputs")
  upstream = {
      RSH_ROOT: "RSH_QUANTIFIER_TEN_SEED_INDEPENDENT_AUDIT_PASS",
      SEED_ROOT: "ROI_CONTROL_MIXED_SEED_INDEPENDENT_AUDIT_PASS",
      WIDTH_ROOT: "ROI_WINDOW_WIDTH_CURVE_INDEPENDENT_AUDIT_PASS",
  }
  inputs = {}
  for folder, status in upstream.items():
    audit, queue = folder / "independent_audit.json", folder / "queue_status.json"
    digest = sha(audit)
    require(read(audit)["status"] == status and read(queue)["status"] == "COMPLETE"
            and read(queue)["audit_sha256"] == digest, f"upstream receipt: {folder}")
    inputs.update({str(audit): digest, str(queue): sha(queue)})
  width = read(WIDTH_ROOT / "width_curve_summary.json")
  require(sha(WIDTH_ROOT / "width_curve_summary.json") == read(WIDTH_ROOT / "queue_status.json")["summary_sha256"],
          "changed width summary")
  require(min(width["rows"], key=lambda k: width["rows"][k]["official_5met_MAE"]["mean"]) == "W10",
          "accepted best simulation-only ROI differs from W10")
  inputs[str(WIDTH_ROOT / "width_curve_summary.json")] = sha(WIDTH_ROOT / "width_curve_summary.json")

  code = [Path(__file__).resolve(), Path(mi.__file__), Path(matched.__file__), ROOT / "run-tfgpu.sh"]
  code.extend(ROOT / p for p in (
      "mrsnet/fcnn.py", "mrsnet/cnn.py", "mrsnet/train.py", "mrsnet/cfg.py", "mrsnet/analyse.py",
      "models/cyclegan/GAN_check/analysis/run_roi_window_width_curve.py",
      "models/cyclegan/GAN_check/analysis/run_roi_fixed_phase_downstream.py",
  ))
  cells = {}
  root.mkdir(parents=True)
  for block in BLOCKS:
    block_dir = root / block
    block_dir.mkdir()
    common = {}
    for arm in ARMS:
      source, bank_name = source_bank(block, arm)
      launch_path = source / "launch.json"
      accept_path = source / "suite_export_acceptance.json"
      launch = read(launch_path)
      accepted = read(accept_path)["artifact_sha256"]
      paths = {"spectrum": source / "banks" / bank_name, "labels": source / "banks/labels_sum.npy",
               "membership": source / "membership_labels.npz", "native": source / "benchmark_native.npz"}
      digests = {name: sha(path) for name, path in paths.items()}
      require(digests["spectrum"] == accepted[bank_name] and digests["labels"] == accepted["labels_sum.npy"],
              f"changed accepted bank: {block}/{arm}")
      seeds = {role: launch["block"][f"quantifier_{role}_seeds"][:len(REPEATS)]
               for role in ("initialisation", "shuffle")}
      require(all(len(set(s)) == len(REPEATS) for s in seeds.values()), f"bad seeds: {block}/{arm}")
      identity = ({k: digests[k] for k in ("labels", "membership", "native")}, seeds)
      if common:
        require(common == identity, f"split, labels, phantom, or seed mismatch: {block}/{arm}")
      common = identity
      spectrum = np.load(paths["spectrum"], mmap_mode="r")
      labels = np.load(paths["labels"], mmap_mode="r")
      require(spectrum.shape == (10000, 2, 2, 2048) and spectrum.dtype == np.float32, "bad spectrum bank")
      require(labels.shape == (10000, 5) and np.allclose(labels.sum(axis=1), 1), "bad sum labels")
      with np.load(paths["membership"]) as membership:
        train, val = membership["train"], membership["validation"]
        mi._partition(train, val, len(labels))
        require((len(train), len(val)) == (8000, 2000), "bad split size")
      if arm in ("S", "O"):
        paths["phantom"] = block_dir / "full_benchmark_input.npy"
        if arm == "S":
          with np.load(paths["native"]) as native:
            phantom, _ = mi.evaluation_input(native["pairs"], "A")
          np.save(paths["phantom"], phantom)
      else:
        paths["phantom"] = source / "banks/benchmark_input.npy"
      digests["phantom"] = sha(paths["phantom"])
      if arm not in ("S", "O"):
        require(digests["phantom"] == accepted["benchmark_input.npy"], "changed accepted phantom input")
      phantom = np.load(paths["phantom"], mmap_mode="r")
      require(phantom.shape == (144, 2, 2, 2048) and np.isfinite(phantom).all(), "bad phantom input")
      with np.load(paths["native"]) as native:
        require(native["reference"].shape == (144, 5) and len(native["ids"]) == 144, "bad phantom labels")
      inputs.update({str(launch_path): sha(launch_path), str(accept_path): sha(accept_path)})
      cells[f"{block}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                 "sha256": digests, "seeds": seeds}
  write(root / "launch.json", {
      "status": "FROZEN", "arms": ARMS, "expected_fits": CELL_COUNT,
      "architecture": ARCH, "loss": "mse", "epoch_cap": EPOCHS, "batch_size": BATCH_SIZE,
      "fit_settings": FIT_SETTINGS, "primary_endpoint": METRIC, "comparisons": COMPARISONS,
      "acquisitions": ["edit_off", "edit_on"], "datatypes": ["imaginary", "real"],
      "source_sha256": {str(p): sha(p) for p in code}, "upstream_sha256": inputs, "cells": cells,
  })
  write(root / "queue_status.json", {"status": "FROZEN_NOT_STARTED", "expected": CELL_COUNT})
  print(f"Frozen {len(cells)} audited block/arm banks, {CELL_COUNT} FCNN cells", flush=True)


def cell_dir(root: Path, block: str, arm: str, repeat: int) -> Path:
  return root / block / arm / f"Q{repeat}"


def run_cell(root: Path, block: str, arm: str, repeat: int, attempt: Path) -> None:
  launch = read(root / "launch.json")
  cell = launch["cells"][f"{block}/{arm}"]
  verify_hashes(launch["source_sha256"])
  verify_hashes({path: cell["sha256"][name] for name, path in cell["paths"].items()})
  tf, cfg = matched.tf_environment(root)
  cfg.val.update(FIT_SETTINGS)
  from mrsnet.analyse import analyse_model
  from mrsnet.fcnn import FoundationalCNN

  seed, shuffle = (cell["seeds"][role][repeat - 1] for role in ("initialisation", "shuffle"))
  tf.keras.utils.set_random_seed(seed)
  paths = cell["paths"]
  spectrum, labels = (np.load(paths[name], mmap_mode="r") for name in ("spectrum", "labels"))
  with np.load(paths["membership"]) as membership:
    train, val = membership["train"], membership["validation"]
  training, validation = ([spectrum[idx], labels[idx]] for idx in (train, val))
  model = FoundationalCNN(ARCH, list(mi.METABOLITES), "megapress", launch["acquisitions"], launch["datatypes"], "sum")
  model.seed, model.shuffle_seed = seed, shuffle
  original_fit = tf.keras.Model.fit
  captured = {}

  class Progress(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
      metrics = {key: float(value) for key, value in (logs or {}).items()}
      require(all(np.isfinite(value) for value in metrics.values()), "nonfinite FCNN epoch")
      write(attempt / "progress.json", {"epoch": epoch + 1, "cap": EPOCHS, "metrics": metrics,
                                        "updated_unix": time.time()})

  def fit(instance, *args, **kwargs):
    digest = hashlib.sha256()
    for weight in instance.weights:
      digest.update(np.ascontiguousarray(weight.numpy()))
    captured["initial_sha256"] = digest.hexdigest()
    initial = root / block / f"Q{repeat}_initial_weights.json"
    if initial.exists():
      require(read(initial)["sha256"] == digest.hexdigest(), "different FCNN initialisation across arms")
    else:
      write(initial, {"sha256": digest.hexdigest(), "seed": seed, "shuffle_seed": shuffle})
    es = next(c for c in kwargs["callbacks"] if isinstance(c, tf.keras.callbacks.EarlyStopping))
    require(es.monitor == "val_mae" and es.restore_best_weights, "FCNN validation checkpoint")
    kwargs["callbacks"].append(Progress())
    history = original_fit(instance, *args, **kwargs)
    captured.update(best_epoch=int(es.best_epoch) + 1, epochs_completed=len(history.history["loss"]))
    return history

  with patch.object(tf.keras.Model, "fit", fit):
    train_scores, val_scores = model.train(training, validation, EPOCHS, BATCH_SIZE,
                                          str(attempt), verbose=1, image_dpi=[], train_dataset_name=block)
  for scores in (train_scores, val_scores):
    require(all(np.isfinite(score) for score in scores.values()), "nonfinite restored scores")
  sample = validation[0][:16].copy()
  before = model.predict(sample)
  require(np.isfinite(before).all(), "nonfinite validation predictions")
  # Preserve the four-channel input in the native FCNN serialization config.
  # The shared implementation's get_config currently omits n_channels.
  get_config = model.fcnn_arch.get_config
  with patch.object(model.fcnn_arch, "get_config", lambda: {**get_config(), "n_channels": 4}):
    model.save(str(attempt))
  del get_config, model, training, validation
  tf.keras.backend.clear_session()
  gc.collect()
  restored = FoundationalCNN.load(str(attempt))
  after = restored.predict(sample)
  np.testing.assert_allclose(before, after, rtol=1e-6, atol=1e-6)
  phantom = np.load(paths["phantom"], mmap_mode="r")
  with np.load(paths["native"]) as native:
    reference, ids = native["reference"], native["ids"].tolist()
  raw = restored.predict(phantom)
  require(raw.shape == (144, 5) and np.isfinite(raw).all() and np.all(raw.max(axis=1) > 0),
          "invalid FCNN phantom prediction for official max normalisation")
  restored.predict = lambda inp, verbose=0: raw.copy()
  analyse_model(restored, phantom, reference.copy(), str(attempt), "benchmark_all_max", id=ids,
                norm="max", save_conc=True, image_dpi=[], create_plots=False)
  official = attempt / "benchmark_all_max_concentration_errors.json"
  total, metrics = official_metrics(official)
  write(attempt.parent / "evaluation_completion.json", {
      "status": "FCNN_EVALUATED", "attempt": attempt.name, "seed": seed, "shuffle_seed": shuffle,
      **captured, "train": train_scores, "SIM_validation": val_scores,
      "reload_max_difference": float(np.max(np.abs(before - after))), "benchmark_input_sha256": cell["sha256"]["phantom"],
      "model_sha256": sha(attempt / "model.keras"), "official_JSON_sha256": sha(official),
      "negative_prediction_count": int(np.count_nonzero(raw < 0)),
      "official_5met_MAE": total, "per_metabolite_MAE": metrics,
  })


def official_metrics(path: Path) -> tuple[float, dict[str, float]]:
  evaluated = read(path)
  error = np.asarray(evaluated["error"], dtype=np.float64)
  require(evaluated["norm"] == "max" and error.shape == (144, 5) and np.isfinite(error).all(), "official output")
  total = float(np.abs(error).mean())
  require(abs(total - evaluated["total"]["abserror"]["mean"]) < 1e-15, "official MAE mismatch")
  return total, dict(zip(mi.METABOLITES, np.abs(error).mean(axis=0).tolist(), strict=True))


def aggregate(values: dict[str, list[float]]) -> dict:
  rows = {block: mean_sd(values[block]) for block in BLOCKS}
  return {"blocks": rows, "across_block_means": mean_sd([r["mean"] for r in rows.values()]),
          "pooled_within_block_seed_SD": pooled_sd(list(rows.values()))}


def audit(root: Path) -> None:
  launch = read(root / "launch.json")
  verify_hashes(launch["source_sha256"] | launch["upstream_sha256"])
  receipts = {}
  for block in BLOCKS:
    for arm in ARMS:
      cell = launch["cells"][f"{block}/{arm}"]
      verify_hashes({path: cell["sha256"][name] for name, path in cell["paths"].items()})
      for repeat in REPEATS:
        directory = cell_dir(root, block, arm, repeat)
        done = read(directory / "evaluation_completion.json")
        require(done["status"] == "FCNN_EVALUATED", "invalid cell receipt")
        attempt = directory / done["attempt"]
        official = attempt / "benchmark_all_max_concentration_errors.json"
        require(sha(official) == done["official_JSON_sha256"] and sha(attempt / "model.keras") == done["model_sha256"],
                f"changed result artifacts: {directory}")
        require(done["seed"] == cell["seeds"]["initialisation"][repeat - 1]
                and done["shuffle_seed"] == cell["seeds"]["shuffle"][repeat - 1]
                and done["initial_sha256"] == read(root / block / f"Q{repeat}_initial_weights.json")["sha256"]
                and done["benchmark_input_sha256"] == cell["sha256"]["phantom"], f"unmatched cell: {directory}")
        total, metrics = official_metrics(official)
        require(abs(total - done["official_5met_MAE"]) < 1e-15 and all(
            abs(metrics[m] - done["per_metabolite_MAE"][m]) < 1e-15 for m in mi.METABOLITES), "receipt MAE mismatch")
        receipts[block, arm, repeat] = done
  rows = {}
  for arm in ARMS:
    rows[arm] = {"condition": ARMS[arm], "official_5met_MAE": aggregate({
        b: [receipts[b, arm, q]["official_5met_MAE"] for q in REPEATS] for b in BLOCKS}),
        "per_metabolite": {m: aggregate({b: [receipts[b, arm, q]["per_metabolite_MAE"][m] for q in REPEATS]
                                         for b in BLOCKS}) for m in mi.METABOLITES},
        "train_MAE": aggregate({b: [receipts[b, arm, q]["train"]["MAE"] for q in REPEATS] for b in BLOCKS}),
        "SIM_validation_MAE": aggregate({b: [receipts[b, arm, q]["SIM_validation"]["MAE"] for q in REPEATS] for b in BLOCKS})}
  comparisons = {f"{left}-{right}": aggregate({
      b: [receipts[b, left, q]["official_5met_MAE"] - receipts[b, right, q]["official_5met_MAE"] for q in REPEATS]
      for b in BLOCKS}) for left, right in COMPARISONS}
  report = root / "independent_audit.json"
  write(report, {"status": "FCNN_INDEPENDENT_AUDIT_PASS", "endpoint": METRIC,
                 "audited_cells": len(receipts), "rows": rows, "matched_comparisons": comparisons})
  write(root / "queue_status.json", {"status": "COMPLETE", "completed": len(receipts), "expected": CELL_COUNT,
                                     "audit_sha256": sha(report), "completed_unix": time.time()})
  print("FCNN_INDEPENDENT_AUDIT_PASS", flush=True)


def queue(root: Path) -> None:
  with (root / "queue.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    launch = read(root / "launch.json")
    verify_hashes(launch["source_sha256"] | launch["upstream_sha256"])
    if read(root / "queue_status.json")["status"] == "COMPLETE":
      return
    cells = [(b, a, q) for b in BLOCKS for a in ARMS for q in REPEATS]
    completed = sum((cell_dir(root, *args) / "evaluation_completion.json").is_file() for args in cells)
    for block, arm, repeat in cells:
      directory = cell_dir(root, block, arm, repeat)
      if (directory / "evaluation_completion.json").is_file():
        continue
      directory.mkdir(parents=True, exist_ok=True)
      attempt = directory / f"attempt{len(list(directory.glob('attempt*'))) + 1:02d}"
      attempt.mkdir()
      status = {"pid": os.getpid(), "block": block, "arm": arm, "repeat": repeat,
                "attempt": str(attempt), "completed": completed, "expected": CELL_COUNT}
      command = [str(ROOT / "run-tfgpu.sh"), "-m", __spec__.name, "--stage", "cell", "--root", str(root),
                 "--block", block, "--arm", arm, "--repeat", str(repeat), "--attempt", str(attempt)]
      with (attempt / "training.log").open("x") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
        write(root / "queue_status.json", {**status, "status": "RUNNING", "worker_pid": child.pid})
        print(f"{block}/{arm}/Q{repeat}: {completed}/{CELL_COUNT} previously completed", flush=True)
        code = child.wait()
      if code or not (directory / "evaluation_completion.json").is_file():
        write(root / "queue_status.json", {**status, "status": "FAILED", "worker_exit": code})
        raise RuntimeError(f"FCNN stopped: {attempt / 'training.log'}")
      completed += 1
    write(root / "queue_status.json", {"status": "AUDITING", "completed": completed, "expected": CELL_COUNT})
    subprocess.run([os.sys.executable, "-m", __spec__.name, "--stage", "audit", "--root", str(root)], check=True, cwd=ROOT)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=("freeze", "queue", "cell", "audit"))
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--block", choices=BLOCKS)
  parser.add_argument("--arm", choices=ARMS)
  parser.add_argument("--repeat", type=int, choices=REPEATS)
  parser.add_argument("--attempt", type=Path)
  args = parser.parse_args()
  run_root = args.root.resolve()
  if args.stage == "cell":
    run_cell(run_root, args.block, args.arm, args.repeat, args.attempt.resolve())
  else:
    {"freeze": freeze, "queue": queue, "audit": audit}[args.stage](run_root)
