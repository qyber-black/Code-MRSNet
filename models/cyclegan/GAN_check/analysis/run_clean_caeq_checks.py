#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CAEQ convergence and data-size checks on the clean 100K block01 banks (descriptive).

At 100K the CAEQ arms did not improve on their 10K counterparts, and most CAEQ fits of the
clean runs reached the trainer's 200-epoch cap. These checks ask whether the cap bound the
fits, how phantom accuracy develops during training, and how it depends on the number of
training rows at a matched number of optimiser steps. Everything is the 100K final run's CAEQ
of block01 (clean_final_100k_v1/block01/caeq): banks at the matched divisor (Simulation S,
GAN_e G), clean targets, sum-normalised labels, validation rows, initial weights (asserted
equal to the final run's Q1/Q2 files), shuffle seeds, architecture, losses and loss weights
(ae 1.0, q 0.1), optimiser, early stopping (val_q_mae, patience 25 from epoch 25, best
restored) and LR schedule (val_loss, factor 0.5, patience 30). Only these change:

* cap2000: the epoch cap is 2000 instead of 200 (80,000 training rows).
* lc10K, lc30K, lc100K: 8,000, 24,000 and 80,000 training rows (80% of 10K, 30K and 100K;
  nested seeded subsets of the 100K training rows, the 100K validation rows unchanged), each
  with the epoch cap ceil(STEP_CAP / steps per epoch), STEP_CAP the median optimiser steps to
  the restored epoch over all CAEQ fits of the 100K final run (computed at freeze).
* Every fit records the phantom predictions of the training model every CHECKPOINT_EVERY
  epochs (the matched-divisor phantom inputs of the final run, no weights saved) and the
  official benchmark evaluation of each; the restored model is evaluated as in the core.

Cells: the four checks x arms S, G x seeds Q1, Q2 (block01 only). The shared trainer
(run_matched_five_arm.caeq) asserts the 200-epoch cap and a full TRAIN/validation partition,
so this file runs the same AutoencoderQuantifier.train under the same fixed CAEQ
configuration with its own fit hook; `equivalence` builds both paths on CPU and compares the
model, compile, optimiser and callback configurations and the initial weights.

Analysis (descriptive: one block, two seeds, no tests and no Holm families): per cell the
restored model's equal-experiment GABA MAE, five-metabolite MAE and GABA slope (experiment-
weighted least squares), epochs, steps and stop reason; the paired differences against the
100K final fit of the same arm and seed; and a curve file (epoch, val_q_mae, val_loss,
phantom GABA MAE, five-metabolite MAE, GABA slope) for figures.

  freeze | equivalence | fit --cell CHECK/L/QR | analyse
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_final as final
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
CHECKS = ROOT / "outputs/cycle_gan_run/clean_caeq_checks_20261202_v1"
BLOCK = "block01"
SOURCE = final.FINAL / BLOCK / "caeq"
ARMS = {"S": "Simulation", "G": "GAN_e"}
REPEATS = (1, 2)
BATCH = 16
CAP_EPOCHS = 2000
CHECKPOINT_EVERY = 10
SIZES = {"cap2000": 80000, "lc10K": 8000, "lc30K": 24000, "lc100K": 80000}
SUBSET_ROLE = "caeq-check-learning-curve"

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [Path(__file__).resolve(), *(ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_matched_five_arm.py", "run_clean_final.py", "analyse_clean_gaba_slopes.py",
      "bootstrap_phantom_experiments.py")), ROOT / "mrsnet/ae_quantifier.py", ROOT / "mrsnet/cfg.py"]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def cells() -> list[str]:
  """Cell names CHECK/L/QR."""
  return [f"{c}/{letter}/Q{r}" for c in SIZES for letter in ARMS for r in REPEATS]


def steps_per_epoch(rows: int) -> int:
  """Optimiser steps per epoch at the trainer's batch size (one GPU per fit)."""
  return math.ceil(rows / BATCH)


def final_fits():
  """Completion records of every CAEQ fit of the 100K final run."""
  return sorted(final.FINAL.glob("block0*/caeq/CAEQ/Q*/[SG]/completion.json"))


def freeze(root: Path, again: bool = False) -> None:
  """Step cap, nested subsets and the launch; CPU only. again: rewrite the launch while no fit has started."""
  require(root == CHECKS.resolve(), "wrong root")
  if (root / "launch.json").exists():
    started = [c for c in SIZES if (root / c).exists()]
    require(again and not started, f"CAEQ checks already frozen (fits started: {started})")
  record = read(final.FINAL / "launch.json")
  acc = read(SOURCE / "suite_export_acceptance.json")["artifact_sha256"]
  banks = SOURCE / "banks"
  for name in ("S_input.npy", "G_input.npy", "full_target.npy", "labels_sum.npy"):
    require(sha(banks / name) == acc[name], f"final {name} changed")
  block = read(SOURCE / "launch.json")["block"]
  with np.load(SOURCE / "membership_labels.npz") as m:
    train, validation = np.asarray(m["train"]), np.asarray(m["validation"])
  require(len(train) == SIZES["lc100K"], f"expected {SIZES['lc100K']} training rows, found {len(train)}")
  fits, best_steps = [], []
  for f in final_fits():
    c = read(f)
    s = c["actual_restored_epoch"] * steps_per_epoch(len(train))
    fits.append({"fit": str(f.parent.relative_to(final.FINAL)), "restored_epoch": c["actual_restored_epoch"],
                 "epochs_completed": c["epochs_completed"], "steps_to_restored": s})
    best_steps.append(s)
  require(len(best_steps) == 30, f"expected 30 final CAEQ fits, found {len(best_steps)}")
  step_cap = int(np.median(best_steps))
  rng = np.random.default_rng(core.derived_seed(block["split_seed"], SUBSET_ROLE))
  order = rng.permutation(np.sort(train))
  subsets = {}
  for check, rows in SIZES.items():
    subsets[check] = np.sort(order[:rows]) if rows < len(train) else np.sort(train)
  for a, b in (("lc10K", "lc30K"), ("lc30K", "lc100K")):
    require(np.isin(subsets[a], subsets[b]).all(), "subsets not nested")
  require(not np.intersect1d(subsets["lc100K"], validation).size, "training subset overlaps validation")
  CHECKS.mkdir(parents=True, exist_ok=again)
  if (CHECKS / "subsets.npz").exists():
    with np.load(CHECKS / "subsets.npz") as old:
      require(all(np.array_equal(old[k], v) for k, v in subsets.items()), "re-freeze changed the subsets")
  np.savez(CHECKS / "subsets.npz", validation=validation, **subsets)
  epochs = {c: (CAP_EPOCHS if c == "cap2000" else math.ceil(step_cap / steps_per_epoch(r))) for c, r in SIZES.items()}
  inputs = {str(banks / n): acc[n] for n in ("S_input.npy", "G_input.npy", "full_target.npy", "labels_sum.npy")}
  for name in ("membership_labels.npz", "benchmark_native.npz", "Q1_initial_weights.json", "Q2_initial_weights.json",
               "tensorflow_environment.json"):
    inputs[str(SOURCE / name)] = sha(SOURCE / name)
  phantom = final.FINAL / BLOCK / "phantom_full.npy"
  inputs[str(phantom)] = sha(phantom)
  inputs[str(CHECKS / "subsets.npz")] = sha(CHECKS / "subsets.npz")
  write(CHECKS / "launch.json", {
      "status": "CLEAN_CAEQ_CHECKS_FROZEN", "final_launch_sha256": sha(final.FINAL / "launch.json"),
      "final_selection": record.get("selection_sha256"), "block": block, "arms": ARMS, "repeats": list(REPEATS),
      "batch_size": BATCH, "checkpoint_every": CHECKPOINT_EVERY, "subset_seed_role": SUBSET_ROLE,
      "step_cap": step_cap, "step_cap_rule": "median optimiser steps to the restored epoch over the 30 CAEQ fits of "
                                             "the 100K final run (restored epoch x ceil(80000 / 16))",
      "final_fits": fits, "training_rows": SIZES, "epoch_caps": epochs,
      "steps_per_epoch": {c: steps_per_epoch(r) for c, r in SIZES.items()},
      "cells": cells(), "source_sha256": code_hashes(), "input_sha256": inputs})
  print(f"[caeq-checks] step cap {step_cap}, epoch caps {epochs}", flush=True)


def binding() -> dict:
  """The launch, with every bound source and input file unchanged."""
  cfg = read(CHECKS / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in cfg[group].items():
      require(sha(Path(path)) == digest, f"frozen file changed: {path}")
  return cfg


def experiment_index():
  """Series of the 144 phantoms mapped to the ten experiments, and the experiment labels."""
  from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as groups
  with np.load(SOURCE / "benchmark_native.npz") as native:
    ids, series, reference = native["ids"].tolist(), native["series"], native["reference"]
  experiment_of = {s: g for g, members in groups.GROUPS.items() for s in members}
  exps = np.array([experiment_of[s] for s in series])
  labels = sorted(set(exps.tolist()))
  return ids, reference, exps, labels


def endpoints(folder: Path, ids, truth, exps, labels) -> dict:
  """Equal-experiment GABA and five-metabolite MAE and the GABA slope of one official output."""
  from models.cyclegan.GAN_check.analysis import analyse_clean_gaba_slopes as slopes
  err = core.errors(folder, ids, truth)  # 144 x 6: 5-met mean, Cr, GABA, Gln, Glu, NAA
  per = np.stack([err[exps == e].mean(axis=0) for e in labels])
  pred = slopes.predictions(folder, truth)
  return {"GABA_MAE": float(per[:, 2].mean()), "fivemet_MAE": float(per[:, 0].mean()),
          "GABA_slope_wls": float(slopes.slope_of(slopes.stats(pred, truth[:, 1], exps, labels, True).sum(axis=0))),
          "GABA_slope_ols": float(slopes.slope_of(slopes.stats(pred, truth[:, 1], exps, labels, False).sum(axis=0)))}



def official(model, raw, phantom, reference, ids, folder: Path) -> None:
  """The official benchmark files for given raw predictions (as run_clean_core.caeq_cell)."""
  from mrsnet.analyse import analyse_model
  require(raw.shape == (144, 5) and np.isfinite(raw).all() and np.all(raw.max(axis=1) > 0), "invalid predictions")
  original = model.predict
  model.predict = lambda inp, verbose=0: raw.copy()
  try:
    analyse_model(model, phantom, reference.copy(), str(folder), "benchmark_all_max", id=ids, save_conc=True,
                  norm="max", image_dpi=[], create_plots=False)
  finally:
    model.predict = original


def load_training(check: str, letter: str):
  """Training and validation arrays of one cell (the trainer's [input, clean target, labels])."""
  banks = SOURCE / "banks"
  arrays = [np.load(banks / n, mmap_mode="r") for n in (f"{letter}_input.npy", "full_target.npy", "labels_sum.npy")]
  with np.load(CHECKS / "subsets.npz") as s:
    train, validation = np.asarray(s[check]), np.asarray(s["validation"])
  require(not np.intersect1d(train, validation).size, "train/validation overlap")
  return [np.asarray(a[train]) for a in arrays], [np.asarray(a[validation]) for a in arrays]


def train_cell(cell: str, tf_env=None, data=None, epochs_override=None, capture_only=False, folder=None,
               every: int = CHECKPOINT_EVERY) -> dict:
  """One CAEQ fit and its evaluations; the keyword arguments serve the CPU equivalence and smoke checks only."""
  check, letter, rep = cell.split("/")
  repeat = int(rep[1:])
  cfg = binding()
  tf, _ = tf_env() if tf_env else final_tf_environment()
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched  # noqa: F401
  training, validation = data if data is not None else load_training(check, letter)
  epochs = epochs_override or cfg["epoch_caps"][check]
  seed = cfg["block"]["quantifier_initialisation_seeds"][repeat - 1]
  shuffle_seed = cfg["block"]["quantifier_shuffle_seeds"][repeat - 1]
  tf.keras.utils.set_random_seed(seed)
  folder = folder or CHECKS / check / letter / rep
  folder.mkdir(parents=True)
  model = AutoencoderQuantifier(mi.CAEQ_ARCH, list(mi.METABOLITES), "megapress", ["edit_off", "edit_on"],
                                ["imaginary", "real"], "sum")
  model.seed, model.shuffle_seed = seed, shuffle_seed
  phantom = np.load(final.FINAL / BLOCK / "phantom_full.npy")
  original_fit = tf.keras.Model.fit
  captured, curve = {}, []

  class Checkpoints(tf.keras.callbacks.Callback):
    """Phantom predictions of the training model every CHECKPOINT_EVERY epochs (no weights saved)."""

    def on_epoch_end(self, epoch, logs=None):
      logs = {k: float(v) for k, v in (logs or {}).items()}
      if not all(np.isfinite(v) for v in logs.values()):
        raise RuntimeError("nonfinite CAEQ epoch metric")
      if (epoch + 1) % every == 0:
        raw = model.predict(phantom, verbose=0)  # the official evaluation's predict path, on the training weights
        curve.append({"epoch": epoch + 1, "logs": logs, "raw": raw})
      write(folder / "progress.json", {"cell": cell, "epoch": epoch + 1, "budget": epochs, "metrics": logs,
                                       "pid": os.getpid(), "updated_unix": time.time()})

  class Capture(BaseException):
    pass

  def fit(instance, *args, **kwargs):
    weights = instance.get_weights()
    initial = hashlib.sha256(b"".join(np.ascontiguousarray(w).tobytes() for w in weights)).hexdigest()
    compile_cfg = instance.get_compile_config()
    require(compile_cfg["loss_weights"] == {"ae": 1.0, "q": 0.1}, "CAEQ loss weights changed")
    require(abs(float(instance.optimizer.learning_rate.numpy()) - 1e-4) < 1e-10, "CAEQ learning rate changed")
    es = next(c for c in kwargs["callbacks"] if isinstance(c, tf.keras.callbacks.EarlyStopping))
    lr = next(c for c in kwargs["callbacks"] if isinstance(c, tf.keras.callbacks.ReduceLROnPlateau))
    require(es.monitor == "val_q_mae" and es.patience == 25 and es.start_from_epoch == 25 and es.restore_best_weights,
            "early stopping changed")
    require(lr.monitor == "val_loss" and lr.patience == 30, "LR schedule changed")
    captured.update(configuration(instance, kwargs, initial))
    if capture_only:
      raise Capture
    if data is None:
      ref = read(SOURCE / f"Q{repeat}_initial_weights.json")["sha256"]
      require(initial == ref, f"initial weights differ from the final run's Q{repeat}")
    kwargs["callbacks"].append(Checkpoints())
    history = original_fit(instance, *args, **kwargs)
    captured["history"] = {k: [float(x) for x in v] for k, v in history.history.items()}
    captured["actual_restored_epoch"] = int(es.best_epoch) + 1
    captured["epochs_completed"] = len(history.history["loss"])
    captured["stop_reason"] = "early_stopping" if es.stopped_epoch > 0 else "epoch_cap"
    return history

  with mi.fixed_caeq_config(), patch.object(tf.keras.Model, "fit", fit):
    try:
      train_scores, val_scores = model.train(training, validation, epochs=epochs, batch_size=BATCH, folder=str(folder),
                                             verbose=0, image_dpi=[], train_dataset_name=cfg["block"]["id"])
    except Capture:
      return captured
  require(all(np.isfinite(w).all() for w in model.caeq.get_weights()), "nonfinite CAEQ weights")
  model.save(str(folder))
  spe = steps_per_epoch(len(training[0]))
  write(folder / "completion.json", {
      "status": "CLEAN_CAEQ_CHECK_COMPLETE", "cell": cell, "seed": seed, "shuffle_seed": shuffle_seed,
      "epoch_cap": epochs, "training_rows": len(training[0]), "steps_per_epoch": spe,
      "steps_completed": captured["epochs_completed"] * spe, "steps_to_restored": captured["actual_restored_epoch"] * spe,
      **{k: v for k, v in captured.items() if k not in ("model_json",)}, "model_sha256": sha(folder / "model.keras"),
      "train_scores": mi_plain(train_scores), "validation_scores": mi_plain(val_scores)})
  # official evaluation of the restored model and of every checkpoint
  with np.load(SOURCE / "benchmark_native.npz") as native:
    reference, ids = native["reference"], native["ids"].tolist()
  raw = model.predict(phantom, verbose=0)
  official(model, raw, phantom, reference, ids, folder)
  for point in curve:
    sub = folder / "checkpoints" / f"epoch{point['epoch']:04d}"
    sub.mkdir(parents=True)
    official(model, point["raw"], phantom, reference, ids, sub)
    write(sub / "logs.json", {"epoch": point["epoch"], "logs": point["logs"]})
  np.savez(folder / "checkpoint_predictions.npz", epochs=np.array([p["epoch"] for p in curve]),
           raw=np.array([p["raw"] for p in curve]) if curve else np.zeros((0, 144, 5)))
  write(folder / "evaluation_completion.json", {"official_JSON_sha256": sha(folder / core.OFFICIAL),
                                                "checkpoints": len(curve)})
  tf.keras.backend.clear_session()
  return captured


def mi_plain(value):
  """JSON-safe copy of trainer scores."""
  return json.loads(json.dumps(value, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def configuration(instance, kwargs, initial: str) -> dict:
  """Everything the equivalence check compares: model, compile, optimiser, callbacks, initial weights."""
  import tensorflow as tf
  cbs = []
  for c in kwargs["callbacks"]:
    if type(c).__name__ in ("Progress", "Checkpoints"):  # logging callbacks of the two trainers, not training
      continue
    item = {"type": type(c).__name__}
    if isinstance(c, tf.keras.callbacks.EarlyStopping):
      item |= {k: getattr(c, k) for k in ("monitor", "min_delta", "patience", "start_from_epoch", "restore_best_weights")}
      item["mode"] = getattr(c, "mode", None)
    if isinstance(c, tf.keras.callbacks.ReduceLROnPlateau):
      item |= {k: float(getattr(c, k)) if isinstance(getattr(c, k), float) else getattr(c, k)
               for k in ("monitor", "factor", "patience", "min_lr", "mode")}
    cbs.append(item)
  opt = instance.optimizer.get_config()
  return {"model_json": instance.to_json(), "compile": instance.get_compile_config(),
          "optimizer": {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in opt.items()},
          "callbacks": cbs, "epochs": kwargs.get("epochs"), "initial_sha256": initial}


def final_tf_environment():
  """The final run's TF environment check (GPU required), with the final run's versions."""
  from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
  tf, cfg = matched.tf_environment(CHECKS)
  frozen, mine = read(SOURCE / "tensorflow_environment.json"), read(CHECKS / "tensorflow_environment.json")
  for k in ("tensorflow", "keras", "numpy"):
    require(frozen[k] == mine[k], f"TF environment differs from the final run: {k}")
  return tf, cfg


def cpu_environment():
  """CPU stand-in for the GPU environment check (equivalence and smoke checks only)."""
  import tensorflow as tf
  from mrsnet.cfg import Cfg
  tf.keras.mixed_precision.set_global_policy("float32")
  Cfg.init(str(ROOT / "mrsnet.py"))
  Cfg.val["mixed_precision"] = Cfg.val["mixed_precision_auto_policy"] = False
  return tf, Cfg


def canonical(config: dict) -> dict:
  """Configurations with Keras's automatic object names (dense_11, adam_1, ...) replaced by order of appearance."""
  names: dict = {}

  def collect(o):
    if isinstance(o, dict):
      for k, v in o.items():
        if k == "name" and isinstance(v, str):
          names.setdefault(v, f"name{len(names)}")
        collect(v)
    elif isinstance(o, list):
      for v in o:
        collect(v)

  def rename(o):
    if isinstance(o, dict):
      return {k: rename(v) for k, v in o.items()}
    if isinstance(o, list):
      return [rename(v) for v in o]
    return names.get(o, o) if isinstance(o, str) else o

  out = dict(config)
  out["model_json"] = json.loads(config["model_json"])
  collect(out)
  return rename(out)


def equivalence(rows: int = 64) -> dict:
  """CPU: the shared trainer and this trainer build the same model, compile, optimiser and callbacks."""
  import shutil
  import tempfile

  from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
  banks = SOURCE / "banks"
  arrays = [np.asarray(np.load(banks / n, mmap_mode="r")[:rows]) for n in ("S_input.npy", "full_target.npy",
                                                                             "labels_sum.npy")]
  train, validation = np.arange(rows - 16), np.arange(rows - 16, rows)
  tmp = Path(tempfile.mkdtemp(prefix="caeq-equivalence-"))
  try:
    (tmp / "banks").mkdir()
    for n, a in zip(("S_input.npy", "full_target.npy", "labels_sum.npy"), arrays, strict=True):
      np.save(tmp / "banks" / n, a)
    np.savez(tmp / "membership_labels.npz", train=train, validation=validation)
    block = read(SOURCE / "launch.json")["block"]
    write(tmp / "launch.json", {"block": block, "source_sha256": {}, "input_sha256": {}})
    write(tmp / "suite_export_acceptance.json", {"artifact_sha256": {n: sha(tmp / "banks" / n) for n in
                                                                    ("S_input.npy", "full_target.npy", "labels_sum.npy")}})
    shared = {}

    class Grabbed(BaseException):
      pass

    def grab(instance, *args, **kwargs):
      shared.update(configuration(instance, kwargs, "n/a"))
      raise Grabbed

    with patch.object(matched, "tf_environment", lambda out: cpu_environment()), \
         patch.object(__import__("tensorflow").keras.Model, "fit", grab):
      try:
        matched.caeq(tmp, "S", 1)
      except Grabbed:
        pass
    # the shared trainer computed the initial weights inside its own fit hook; take them from its record
    shared["initial_sha256"] = read(tmp / "Q1_initial_weights.json")["sha256"]
    ours = train_cell("cap2000/S/Q1", tf_env=cpu_environment,
                      data=([a[train] for a in arrays], [a[validation] for a in arrays]),
                      epochs_override=None, capture_only=True, folder=tmp / "check")
  finally:
    shutil.rmtree(tmp)
  write(CHECKS / "equivalence_raw.json", {"shared": shared, "check": ours})
  a, b = canonical(shared), canonical(ours)
  diff = {k: (a[k] != b[k]) for k in a}
  report = {"differs": {k: v for k, v in diff.items() if v}, "shared_epochs": shared["epochs"], "check_epochs": ours["epochs"],
            "initial_sha256_equal": shared["initial_sha256"] == ours["initial_sha256"],
            "initial_equal_to_final_Q1": ours["initial_sha256"] == read(SOURCE / "Q1_initial_weights.json")["sha256"],
            "callbacks_shared": shared["callbacks"], "callbacks_check": ours["callbacks"]}
  require(set(report["differs"]) <= {"epochs"}, f"unexpected differences: {sorted(report['differs'])}")
  require(report["initial_sha256_equal"], "initial weights differ between the trainers")
  write(CHECKS / "equivalence.json", report)
  print(json.dumps({k: v for k, v in report.items() if not k.startswith("callbacks")}, indent=1), flush=True)
  return report


def smoke(rows: int = 96, epochs: int = 2) -> None:
  """CPU: a short real fit on a few rows with a checkpoint each epoch and all evaluations, in a temporary folder."""
  import shutil
  import tempfile
  banks = SOURCE / "banks"
  arrays = [np.asarray(np.load(banks / n, mmap_mode="r")[:rows]) for n in ("G_input.npy", "full_target.npy",
                                                                             "labels_sum.npy")]
  tmp = Path(tempfile.mkdtemp(prefix="caeq-smoke-"))
  try:
    folder = tmp / "fit"
    cap = train_cell("cap2000/G/Q1", tf_env=cpu_environment, data=([a[:rows - 32] for a in arrays],
                     [a[rows - 32:] for a in arrays]), epochs_override=epochs, folder=folder, every=1)
    ids, reference, exps, labels = experiment_index()
    truth = reference / reference.max(axis=1, keepdims=True)
    report = {"epochs_completed": cap["epochs_completed"], "stop_reason": cap["stop_reason"],
              "restored": endpoints(folder, ids, truth, exps, labels),
              "checkpoints": {p.name: endpoints(p, ids, truth, exps, labels) for p in sorted((folder / "checkpoints").glob("epoch*"))},
              "files": sorted(p.name for p in folder.iterdir())}
    write(CHECKS / "smoke.json", report)
    print(json.dumps(report, indent=1), flush=True)
  finally:
    shutil.rmtree(tmp)


def analyse() -> None:
  """Descriptive tables and curves of all cells; paired differences against the 100K final fits."""
  binding()
  ids, reference, exps, labels = experiment_index()
  truth = reference / reference.max(axis=1, keepdims=True)
  rows, curves = [], []
  for cell in cells():
    check, letter, rep = cell.split("/")
    folder = CHECKS / check / letter / rep
    done = read(folder / "completion.json")
    mine = endpoints(folder, ids, truth, exps, labels)
    ref_folder = SOURCE / "CAEQ" / rep / letter
    ref = endpoints(ref_folder, ids, truth, exps, labels)
    ref_done = read(ref_folder / "completion.json")
    rows.append({"cell": cell, "check": check, "arm": ARMS[letter], "seed": rep, "training_rows": done["training_rows"],
                 "epoch_cap": done["epoch_cap"], "epochs_completed": done["epochs_completed"],
                 "restored_epoch": done["actual_restored_epoch"], "stop_reason": done["stop_reason"],
                 "steps_to_restored": done["steps_to_restored"], "best_val_q_mae": min(done["history"]["val_q_mae"]),
                 **mine, "final100K_restored_epoch": ref_done["actual_restored_epoch"],
                 "final100K_best_val_q_mae": min(ref_done["history"]["val_q_mae"]),
                 **{f"final100K_{k}": v for k, v in ref.items()},
                 **{f"minus_final100K_{k}": mine[k] - ref[k] for k in mine}})
    for sub in sorted((folder / "checkpoints").glob("epoch*")):
      logs = read(sub / "logs.json")
      curves.append({"cell": cell, "check": check, "arm": ARMS[letter], "seed": rep, "epoch": logs["epoch"],
                     "val_q_mae": logs["logs"].get("val_q_mae"), "val_loss": logs["logs"].get("val_loss"),
                     "q_mae": logs["logs"].get("q_mae"), "learning_rate": logs["logs"].get("learning_rate"),
                     **endpoints(sub, ids, truth, exps, labels)})
  out = CHECKS / "analysis"
  out.mkdir(exist_ok=True)
  for name, data in (("restored.csv", rows), ("curves.csv", curves)):
    with (out / name).open("w", newline="") as f:
      w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
      w.writeheader()
      w.writerows(data)
  write(out / "receipt.json", {"status": "CLEAN_CAEQ_CHECKS_ANALYSIS", "descriptive": "one block, two seeds; no tests, "
                               "no Holm families", "cells": len(rows), "curve_points": len(curves),
                               "outputs_sha256": {n: sha(out / n) for n in ("restored.csv", "curves.csv")},
                               "analysis_code_sha256": code_hashes()})
  for r in rows:
    print(f"{r['cell']:16s} rows {r['training_rows']:6d} ep {r['epochs_completed']:4d}/{r['epoch_cap']:4d} best "
          f"{r['restored_epoch']:4d} GABA {r['GABA_MAE']:.4f} ({r['minus_final100K_GABA_MAE']:+.4f}) slope "
          f"{r['GABA_slope_wls']:.3f} 5met {r['fivemet_MAE']:.4f}", flush=True)


def steps():
  """Scheduler steps: the 16 fits (GPU), then the analysis (CPU); freeze and equivalence by hand."""
  base = "outputs/cycle_gan_run/clean_caeq_checks_20261202_v1"
  me = A + "run_clean_caeq_checks"
  s = [whole("caeqcheck-freeze", (), None, ((f"{base}/launch.json", None), (f"{base}/equivalence.json", None)),
             gpu=False, note="run by hand: run_clean_caeq_checks freeze, then equivalence")]
  for cell in cells():
    s.append(whole(f"caeqcheck-fit:{cell}", ("caeqcheck-freeze",), py(me, "fit", "--cell", cell),
                   ((f"{base}/{cell}/evaluation_completion.json", None),)))
  fits = [st.name for st in s if st.name != "caeqcheck-freeze"]
  s.append(whole("caeqcheck-analyse", tuple(fits), py(me, "analyse"), ((f"{base}/analysis/receipt.json", None),),
                 gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "equivalence", "smoke", "fit", "analyse"))
  parser.add_argument("--cell", choices=cells())
  parser.add_argument("--again", action="store_true", help="re-freeze while no fit has started")
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze(CHECKS.resolve(), args.again)
  elif args.stage == "equivalence":
    equivalence()
  elif args.stage == "smoke":
    smoke()
  elif args.stage == "fit":
    folder = CHECKS / args.cell
    if folder.exists() and not (folder / "evaluation_completion.json").is_file():
      folder.rename(folder.with_name(f"{folder.name}-partial-{len(list(folder.parent.glob(folder.name + '-partial-*')))}"))
    train_cell(args.cell)
  elif args.stage == "analyse":
    analyse()
