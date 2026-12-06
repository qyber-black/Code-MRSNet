#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""QNet-basis as a third quantifier in the clean core comparison.

QNet-basis (mrsnet/qnet.py, QNetBasis; Chen et al., IEEE Trans Biomed Eng 71(6):1841-1852, 2024,
doi 10.1109/TBME.2024.3354123) predicts imperfection factors (zero-order phase, frequency shift,
additional Lorentzian width) per metabolite with a convolutional network, modulates the real FID-A
basis spectra with them and solves a linear least-squares fit of the real input spectrum; the
coefficients are sum-normalised. It is the only sim2real network with a lower phantom GABA MAE than
LCModel on the difference spectrum (equal-experiment GABA 0.1344 against 0.1502).

Design (fixed in launch.json before any result):

* Data: the clean core 10K design (clean_core_20261130_v1): 3 blocks x 5 seeds (the core
  quantifier initialisation and shuffle seeds), the core splits (8,000 training rows), the core
  sum-normalised labels, the core banks at the matched divisor and the core matched phantom inputs.
  QNet-basis takes the real lane of the OFF and ON channels, so the inputs are the real lanes of
  the core banks ([row, OFF/ON, 1, 2048]). Its output depends on OFF only: the least-squares fit
  uses the OFF spectrum and the OFF imperfection factors; the ON branch's factors do not reach the
  output (mrsnet/qnet.py, QNetBasis._create_training_model). Arms: Simulation (S), Paste_e (P) and
  GAN_e (G) from the core banks, and the Gaussian outer-band control (Synthetic_outer, X) from
  clean_core_controls_20261130_v1. GAN_e_simDIFF is not run: its OFF equals GAN_e's byte for byte,
  so for an OFF-only quantifier it repeats GAN_e. All arms of a block and seed start from the same
  initial weights (hash asserted across arms).
* Numerical guard (the one change to the sim2real model, active only inside these fits): the fit
  normalises the coefficients by their sum and the released layer asserts the sum is positive. An
  unmodulated fit gives a non-positive OFF sum for 2-4 of 8,000 training rows in every bank
  (Simulation included), and a CPU smoke fit of the Gaussian arm stopped on that assertion. For rows
  whose sum is not positive the denominator is the sum of the absolute coefficients; every other row
  is unchanged. The calibration replay runs the released layer without the guard.
* Normalisation: the matched divisor of the core banks for training and the core matched phantom
  inputs, not the per-row max|OFF| normalisation of the sim2real instance: the paired comparison
  needs one numerical divisor per row across arms. The least-squares fit is invariant to the input
  scale (coefficients are sum-normalised); only the imperfection-factor network sees the scale.
* Settings of the sim2real instance (its protocol.json): qnet_basis_default, FID-A 2D basis at
  2 Hz (Siemens, 123.23 MHz, 2000 Hz, 4096 samples), solver version 2 with the real basis required,
  MSE loss on sum-normalised concentrations, Adam 1e-4 (betas 0.9/0.999, eps 1e-8, clipnorm 1),
  batch 16, mixed_float16, epoch cap 2000, early stopping on the training loss (patience 25,
  min_delta 1e-8, best weights restored), learning-rate halving on the training loss (patience 20,
  minimum 1e-7), no validation data in the fit. The core validation rows are predicted after the
  fit and recorded, never used for stopping.
* Calibration before any fit (CPU): the saved sim2real checkpoint, loaded with this code, must
  reproduce its saved raw phantom predictions (max abs difference <= CALIBRATION_ATOL) and its
  equal-experiment GABA MAE 0.1344 (within 1e-3), confirming the model and evaluation path.
* Evaluation: the official max-normalised benchmark of the core (analyse_model, benchmark_all_max)
  on the core matched phantom inputs.
* Analysis: the core ten-experiment x three-block bootstrap and exact Wilcoxon with Holm within
  families of at most three: Table 1 (GAN_e - Simulation, Paste_e - Simulation, GAN_e - Paste_e),
  Gaussian (GAN_e - Gaussian, Gaussian - Simulation); the training-free references via compare_clean_references.py and the
  GABA slopes via analyse_clean_gaba_slopes.py. GABA MAE and slope lead, the five-metabolite MAE is
  secondary.
* Reduced design option, recorded at freeze: --repeats 1 2 runs two seeds per block instead of five
  (for use only if the measured fit time makes five seeds infeasible); the slope script needs five
  seeds, so a reduced run reports slopes per fit only.

  freeze [--repeats ...] | calibrate | fit --block B --arm A --repeat Q | smoke | analyse
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
QNET = ROOT / "outputs/cycle_gan_run/clean_core_qnet_20261202_v1"
CONTROLS = ROOT / "outputs/cycle_gan_run/clean_core_controls_20261130_v1"
INPUTS = ROOT.parent / "inputs"
BASIS = INPUTS / "basis-fida2d"
S2R = INPUTS / "sim2real/qnet_basis_2Hz"
S2R_PHANTOM = INPUTS / "sim2real/phantom_inputs/fcnn_2Hz_phantom_inputs.npz"
S2R_REFERENCES = INPUTS / "sim2real/lcmodel_fida_basis_phantom_predictions.csv"
ARMS = {"Simulation": (core.CORE, "S"), "Paste_e": (core.CORE, "P"), "GAN_e": (core.CORE, "G"),
        "Gaussian_outer": (CONTROLS, "X")}
FAMILIES = {"QNET_Table1": (("GAN_e", "Simulation"), ("Paste_e", "Simulation"), ("GAN_e", "Paste_e")),
            "QNET_Gaussian": (("GAN_e", "Gaussian_outer"), ("Gaussian_outer", "Simulation"))}
S2R_GABA = 0.1344
CALIBRATION_ATOL = 2e-3
MAX_EPOCHS = 2000
BATCH = 16
SETTINGS = dict(basis_lls_require_real=True, base_learning_rate=1e-4, beta1=0.9, beta2=0.999, epsilon=1e-8,
                optimizer_clipnorm=1.0, optimizer_clipvalue=0.0, mixed_precision=True,
                mixed_precision_auto_policy=False, mixed_precision_policy="mixed_float16",
                early_stopping_patience=25, es_min_delta=1e-8, reduce_lr_patience=20, reduce_lr_min_lr=1e-7,
                es_monitor_metric_quant="loss", lr_monitor_metric_quant="loss", deterministic_ops=False,
                cache_datasets=True)
REAL = 1  # bank lanes are [imaginary, real]

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code and basis files bound by every launch of this run."""
  files = [Path(__file__).resolve(), *(ROOT / "mrsnet" / f for f in (
      "qnet.py", "basis_lls.py", "basis.py", "cfg.py", "train.py", "analyse.py", "spectrum.py")),
      *(ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
          "compare_clean_references.py", "analyse_clean_gaba_slopes.py", "run_caeq_matched_regional_controls.py"))]
  out = core.code_hashes() | {str(p): sha(p) for p in files}
  for p in sorted((BASIS / "fid-a-2d/basis_files").glob("FIDA2D_*_MEGAPRESS_EDIT*_2.00_2000_4096_123.23.mat")):
    out[str(p)] = sha(p)
  return out


def setup_mrsnet(require_gpu: bool):
  """Cfg with the sim2real settings and the 2 Hz FID-A basis; TF GPU memory growth."""
  import tensorflow as tf
  from mrsnet.cfg import Cfg
  gpus = tf.config.list_physical_devices("GPU")
  require(gpus or not require_gpu, "TensorFlow GPU required")
  for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)
  Cfg.init(str(ROOT / "mrsnet.py"))
  Cfg.val.update(SETTINGS)
  Cfg.val["path_basis"] = str(BASIS)
  return tf, Cfg


def make_model(init_record: Path | None):
  """A QNetBasis whose construction records (or checks) the initial-weight hash."""
  from mrsnet.qnet import QNetBasis

  class Recorded(QNetBasis):
    def _construct(self, input_shape, output_shape):
      super()._construct(input_shape, output_shape)
      h = hashlib.sha256(b"".join(np.ascontiguousarray(w).tobytes() for w in self.training_model.get_weights()))
      digest = h.hexdigest()
      self.initial_sha256 = digest
      if init_record is not None:
        if init_record.is_file():
          require(read(init_record)["sha256"] == digest, f"{init_record}: different initial weights across arms")
        else:
          write(init_record, {"sha256": digest, "seed": int(self.seed), "shuffle_seed": int(self.shuffle_seed)})

  return Recorded("qnet_basis_default", ["Cr", "GABA", "Gln", "Glu", "NAA"], "megapress", ["edit_off", "edit_on"],
                  ["real"], "sum", basis_source="fid-a-2d", manufacturer="siemens", omega=123.23, linewidth=2.0)


@contextlib.contextmanager
def guarded_lls():
  """Guard the sum normalisation of the basis fit (see the module docstring) for the duration."""
  import tensorflow as tf
  from unittest.mock import patch

  from mrsnet.basis_lls import BasisLLSModule
  original = BasisLLSModule.call

  def call(self, if_factors, observed_spectrum, acquisition):
    norm = self.target_norm
    if norm != "sum":
      return original(self, if_factors, observed_spectrum, acquisition)
    self.target_norm = "none"
    try:
      coefficients = original(self, if_factors, observed_spectrum, acquisition)
    finally:
      self.target_norm = norm
    total = tf.reduce_sum(coefficients, axis=-1, keepdims=True)
    absolute = tf.maximum(tf.reduce_sum(tf.abs(coefficients), axis=-1, keepdims=True), 1e-12)
    return coefficients / tf.where(total > 0, total, absolute)

  with patch.object(BasisLLSModule, "call", call):
    yield


def real_lane(bank) -> np.ndarray:
  """[row, OFF/ON, imag/real, F] bank rows -> [row, OFF/ON, 1, F] float32 real lane."""
  return np.ascontiguousarray(np.asarray(bank)[:, :, REAL:REAL + 1, :], dtype=np.float32)


def experiment_gaba(pred, truth, series):
  """Equal-experiment GABA MAE of max-normalised predictions (official evaluation rule)."""
  from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as groups
  experiment_of = {s: g for g, members in groups.GROUPS.items() for s in members}
  p = pred / pred.max(axis=1, keepdims=True)
  t = truth / truth.max(axis=1, keepdims=True)
  err = np.abs(p - t)
  exps = np.array([experiment_of[s] for s in series])
  per = {e: err[exps == e].mean(axis=0) for e in sorted(set(exps))}
  return float(np.mean([v[1] for v in per.values()])), float(np.mean([v.mean() for v in per.values()]))


def freeze(root: Path, repeats: list[int]) -> None:
  """Cells for every block, arm and seed; CPU only."""
  require(root == QNET.resolve() and not (root / "launch.json").exists(), "QNet run already frozen")
  core_launch = read(core.CORE / "launch.json")
  cells = {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
    for arm, (src, letter) in ARMS.items():
      caeq = src / bid / "caeq"
      accepted_sha = read(caeq / "suite_export_acceptance.json")["artifact_sha256"]
      paths = {"spectrum": caeq / "banks" / f"{letter}_input.npy", "labels": core.CORE / bid / "caeq/banks/labels_sum.npy",
               "membership": core.CORE / bid / "caeq/membership_labels.npz",
               "native": core.CORE / bid / "caeq/benchmark_native.npz", "phantom": core.CORE / bid / "phantom_full.npy"}
      require(sha(paths["spectrum"]) == accepted_sha[f"{letter}_input.npy"], f"{bid}/{arm}: bank changed")
      require(sha(paths["labels"]) == read(core.CORE / bid / "caeq/suite_export_acceptance.json")["artifact_sha256"][
          "labels_sum.npy"], f"{bid}: core labels changed")
      cells[f"{bid}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                               "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
    (root / "qnet" / bid).mkdir(parents=True, exist_ok=True)
  write(root / "launch.json", {
      "status": "CLEAN_CORE_QNET_FROZEN", "core_launch_sha256": sha(core.CORE / "launch.json"),
      "arms": {a: {"root": str(s), "letter": l} for a, (s, l) in ARMS.items()}, "repeats": repeats,
      "design": "full (five seeds per block)" if repeats == list(core.REPEATS) else f"reduced (seeds {repeats})",
      "families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in FAMILIES.items()},
      "settings": SETTINGS | {"max_epochs": MAX_EPOCHS, "batch_size": BATCH, "loss": "mse", "validation_in_fit": False,
                              "inputs": "real lanes of the core matched-divisor banks, OFF and ON",
                              "output_depends_on": "OFF only (basis fit of the OFF spectrum)",
                              "not_run": "GAN_e_simDIFF (OFF identical to GAN_e)",
                              "numerical_guard": "rows with a non-positive coefficient sum are divided by the sum of "
                                                 "absolute coefficients; all other rows unchanged; fits only"},
      "calibration_rule": f"sim2real checkpoint replay: raw phantom predictions within {CALIBRATION_ATOL} and "
                          f"equal-experiment GABA MAE within 1e-3 of {S2R_GABA}; fits run only after it passes",
      "s2r_inputs_sha256": {str(p): sha(p) for p in (S2R / "model.keras", S2R / "mrsnet.json", S2R / "basis_config.json",
                                                     S2R / "evaluation/phantom/raw_predictions.npz", S2R_PHANTOM)},
      "source_sha256": code_hashes(), "cells": cells})


def calibrate() -> None:
  """Replay the sim2real checkpoint on its own phantom inputs and on ours (CPU is enough)."""
  launch = read(QNET / "launch.json")
  for p, h in launch["s2r_inputs_sha256"].items():
    require(sha(Path(p)) == h, f"{p} changed")
  tf, _ = setup_mrsnet(False)
  from mrsnet.qnet import QNetBasis
  model = QNetBasis.load(str(S2R))
  with np.load(S2R_PHANTOM) as d:
    ids_s2r, x_s2r = [str(i).rstrip("/") for i in d["id"]], np.asarray(d["input"], dtype=np.float32)
  with np.load(S2R / "evaluation/phantom/raw_predictions.npz") as d:
    require([str(i).rstrip("/") for i in d["id"]] == ids_s2r, "sim2real prediction ids differ from its inputs")
    saved = d["prediction_raw"]
  pred = model.predict(x_s2r)
  diff = float(np.abs(pred - saved).max())
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as nat:
    ids, series, reference = [str(i) for i in nat["ids"]], [str(s) for s in nat["series"]], nat["reference"]
  index = {i: k for k, i in enumerate(ids_s2r)}
  require(sorted(index) == sorted(ids), "sim2real phantom ids differ from the core benchmark ids")
  order = [index[i] for i in ids]
  gaba, fivemet = experiment_gaba(pred[order], reference, series)
  gaba_saved, _ = experiment_gaba(saved[order], reference, series)
  # our matched phantom inputs (real lane) against theirs, after per-row max|OFF| normalisation
  ours = {}
  for bid in core.BLOCKS:
    ph = np.load(core.CORE / bid / "phantom_full.npy")
    norm = np.hypot(ph[:, 0, 0], ph[:, 0, 1]).max(axis=1)
    rel = real_lane(ph)[:, :, 0, :] / norm[:, None, None]
    ref_in = x_s2r[order][:, :, 0, :]
    p_ours = model.predict(real_lane(ph))
    g_ours, f_ours = experiment_gaba(p_ours, reference, series)
    ours[bid] = {"input_max_abs_difference_after_max_norm": float(np.abs(rel - ref_in).max()),
                 "equal_experiment_GABA_MAE_on_matched_inputs": g_ours, "equal_experiment_5met_MAE": f_ours}
  ok = diff <= CALIBRATION_ATOL and abs(gaba - S2R_GABA) <= 1e-3
  write(QNET / "calibration.json", {
      "status": "PASS" if ok else "FAIL", "raw_prediction_max_abs_difference": diff,
      "equal_experiment_GABA_MAE_replayed": gaba, "equal_experiment_GABA_MAE_saved": gaba_saved,
      "equal_experiment_5met_MAE_replayed": fivemet, "target": S2R_GABA, "tolerance": {"raw": CALIBRATION_ATOL, "GABA": 1e-3},
      "sim2real_checkpoint_on_core_matched_inputs": ours, "tensorflow": tf.__version__})
  print(json.dumps(read(QNET / "calibration.json"), indent=1), flush=True)
  require(ok, "calibration failed")


def fit(bid: str, arm: str, repeat: int, smoke: bool = False) -> None:
  """One QNet-basis fit and its official phantom evaluation."""
  launch = read(QNET / "launch.json")
  if not smoke:
    require(read(QNET / "calibration.json")["status"] == "PASS", "calibration has not passed")
    for p, h in launch["source_sha256"].items():
      require(sha(Path(p)) == h, f"frozen source changed: {p}")
  cell = launch["cells"][f"{bid}/{arm}"]
  for name, p in cell["paths"].items():
    require(sha(Path(p)) == cell["sha256"][name], f"{p} changed")
  tf, _ = setup_mrsnet(not smoke)
  from mrsnet.analyse import analyse_model
  from mrsnet.qnet import QNetBasis
  seed = int(cell["seeds"]["initialisation"][repeat - 1])
  shuffle = int(cell["seeds"]["shuffle"][repeat - 1])
  bank = np.load(cell["paths"]["spectrum"], mmap_mode="r")
  labels = np.load(cell["paths"]["labels"]).astype(np.float32)
  with np.load(cell["paths"]["membership"]) as m:
    train, val = m["train"], m["validation"]
  if smoke:
    train, val = train[:256], val[:64]
    base = QNET / "smoke" / f"{bid}_{arm}_Q{repeat}"
    base.mkdir(parents=True, exist_ok=True)
    folder, init_record, epochs = base / f"attempt{len(list(base.glob('attempt*'))) + 1:02d}", base / "initial.json", 2
  else:
    base = QNET / "qnet" / bid / arm / f"Q{repeat}"
    base.mkdir(parents=True, exist_ok=True)
    folder = base / f"attempt{len(list(base.glob('attempt*'))) + 1:02d}"
    init_record, epochs = QNET / "qnet" / bid / f"Q{repeat}_initial_weights.json", MAX_EPOCHS
  folder.mkdir()
  with guarded_lls():
    record = _fit_guarded(tf, analyse_model, QNetBasis, cell, bank, labels, train, val, folder, init_record, epochs,
                          seed, shuffle, smoke)
  write((folder if smoke else base) / ("smoke.json" if smoke else "evaluation_completion.json"), record)
  print(json.dumps(record, indent=1), flush=True)


def _fit_guarded(tf, analyse_model, QNetBasis, cell, bank, labels, train, val, folder, init_record, epochs, seed,
                 shuffle, smoke):
  """Train, save, reload, validate and evaluate one fit (inside guarded_lls)."""
  x, y = real_lane(bank[np.sort(train)]), labels[np.sort(train)]
  tf.keras.utils.set_random_seed(seed)
  model = make_model(init_record)
  model.seed, model.shuffle_seed = seed, shuffle
  import time
  t0 = time.time()
  model.train([x, y], None, epochs, BATCH, str(folder), verbose=1, image_dpi=[], train_dataset_name="clean core 10K")
  seconds = time.time() - t0
  model.save(str(folder))
  restored = QNetBasis.load(str(folder))
  probe = x[:16]
  reload_diff = float(np.abs(restored.predict(probe) - model.predict(probe)).max())
  require(reload_diff <= CALIBRATION_ATOL, f"reloaded predictions differ by {reload_diff}")
  vpred = restored.predict(real_lane(bank[np.sort(val)]))
  val_mae = float(np.abs(vpred - labels[np.sort(val)]).mean())
  phantom = real_lane(np.load(cell["paths"]["phantom"]))
  with np.load(cell["paths"]["native"]) as nat:
    reference, ids = nat["reference"], nat["ids"].tolist()
  raw = restored.predict(phantom)
  require(raw.shape == (144, 5) and np.isfinite(raw).all() and np.all(raw.max(axis=1) > 0), "invalid predictions")
  analyse_model(restored, phantom, reference.copy(), str(folder), "benchmark_all_max", id=ids, save_conc=True,
                norm="max", image_dpi=[], create_plots=False, predictions=raw)
  official = read(folder / core.OFFICIAL)
  progress = {"epochs_completed": None}
  hist_file = folder / "history.csv"
  if hist_file.is_file():
    lines = hist_file.read_text().splitlines()
    start = next((k for k, l in enumerate(lines) if l.startswith("learning_rate,")), None)
    progress["epochs_completed"] = None if start is None else len(lines) - start - 1
  record = {"attempt": folder.name, "model_sha256": sha(folder / "model.keras"), "initial_sha256": model.initial_sha256,
            "seed": seed, "shuffle_seed": shuffle, "train_rows": int(len(train)), "seconds": seconds,
            "epochs_completed": progress["epochs_completed"], "validation_MAE_sum_normalised": val_mae,
            "reload_max_abs_difference": reload_diff, "official_JSON_sha256": sha(folder / core.OFFICIAL),
            "official_5met_MAE": float(official["total"]["abserror"]["mean"]),
            "GABA_MAE": float(official["GABA"]["abserror"]["mean"]), "smoke": smoke}
  return record


def analyse() -> None:
  """Bootstrap, Wilcoxon/Holm, references and slopes; writes analysis_complete.json last."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  launch = read(QNET / "launch.json")
  repeats = launch["repeats"]
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  files, by = {}, {}
  for arm in ARMS:
    rows = []
    for b in core.BLOCKS:
      row = []
      for q in repeats:
        c = QNET / "qnet" / b / arm / f"Q{q}"
        f = c / read(c / "evaluation_completion.json")["attempt"]
        files[str(f / core.OFFICIAL)] = sha(f / core.OFFICIAL)
        row.append(core.errors(f, ids, truth))
      rows.append(np.stack(row))
    by[arm] = np.stack(rows)
  weights = {f"{b}/Q{q}": read(QNET / "qnet" / b / f"Q{q}_initial_weights.json")["sha256"]
             for b in core.BLOCKS for q in repeats}
  tensors = {f"QNET_{a}_minus_QNET_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in FAMILIES.values() for a, c in pairs}
  out = QNET / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_QNET_ANALYSIS",
                        {"arms_mean_5met": {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()},
                         "arms_mean_GABA": {k: float(v.mean(axis=(0, 1, 2))[2]) for k, v in by.items()},
                         "initial_weights": weights, "holm_families": launch["families"],
                         "analysis_code_sha256": code_hashes(), "official_error_files_sha256": files})
  tests = {}
  for family, pairs in FAMILIES.items():
    names = [f"QNET_{a}_minus_QNET_{c}" for a, c in pairs]
    for j, endpoint in enumerate(boot.METRICS):
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      holm, running = np.empty(len(p)), 0.0
      for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        holm[i] = running
      for n, raw_p, adj in zip(names, p, holm, strict=True):
        tests[f"{n}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  write(out / "wilcoxon_holm.json", {"method": "exact two-sided Wilcoxon on the ten experiment means; Holm within "
                                               "family and endpoint", "tests": tests})
  glob = str(QNET / "qnet" / "{block}" / "{arm}" / "Q{repeat}" / "attempt*" / core.OFFICIAL)
  ref_args = [a for arm in ARMS for a in ("--arm", f"QNET:{arm}:" + glob.replace("{arm}", arm))]
  subprocess.run([sys.executable, "-m", A + "compare_clean_references", "--set", "none", "--s2r", str(S2R_REFERENCES),
                  "--out", str(out / "references"), *ref_args], check=True)
  slope_files = {}
  if repeats == list(core.REPEATS):
    s_args = [a for arm in ARMS for a in ("--arm", f"QNET_{arm}:QNET:" + glob.replace("{arm}", arm))]
    for family, pairs in FAMILIES.items():
      s_args += [a for x, c in pairs for a in ("--contrast", f"{family}:QNET_{x}:QNET_{c}")]
    for r in ("Constant", "LCModel-DIFF-FIDA", "LCModel-DIFF-Purdue", "LCModel-OFF-FIDA", "LCModel-OFF-Purdue"):
      s_args += [a for x in ("Simulation", "Paste_e", "GAN_e") for a in ("--contrast", f"QNET_vs_{r}:QNET_{x}:{r}")]
    subprocess.run([sys.executable, "-m", A + "analyse_clean_gaba_slopes", "--out", str(out / "gaba_slopes"),
                    "--s2r", str(S2R_REFERENCES), *s_args], check=True)
    slope_files = {str(p): sha(p) for p in sorted((out / "gaba_slopes").glob("*.csv"))}
  write(out / "analysis_complete.json", {
      "status": "CLEAN_CORE_QNET_ANALYSIS_COMPLETE", "references": {str(p): sha(p) for p in sorted((out / "references").glob("*.csv"))},
      "slopes": slope_files or "not run (reduced design: the slope script needs five seeds per block)"})
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def steps():
  """Scheduler steps: calibration (CPU), the fits (GPU), then the analysis (CPU)."""
  base = "outputs/cycle_gan_run/clean_core_qnet_20261202_v1"
  me = A + "run_clean_core_qnet"
  launch = QNET / "launch.json"
  repeats = read(launch)["repeats"] if launch.is_file() else list(core.REPEATS)
  s = [whole("qnet-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_qnet freeze"),
       whole("qnet-calibrate", ("qnet-freeze",), py(me, "calibrate"), ((f"{base}/calibration.json", ("PASS",)),),
             gpu=False)]
  for b in core.BLOCKS:
    for q in repeats:
      for arm in ARMS:
        s.append(whole(f"qnet-fit:{b}/{arm}/Q{q}", ("qnet-calibrate",),
                       py(me, "fit", "--block", b, "--arm", arm, "--repeat", q),
                       ((f"{base}/qnet/{b}/{arm}/Q{q}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name.startswith("qnet-fit:")]
  s.append(whole("qnet-analyse", tuple(cells), py(me, "analyse"),
                 ((f"{base}/analysis/analysis_complete.json", None),), gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "calibrate", "fit", "smoke", "analyse"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm", choices=tuple(ARMS))
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  parser.add_argument("--repeats", type=int, nargs="+", default=list(core.REPEATS))
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze(QNET.resolve(), sorted(args.repeats))
  elif args.stage == "calibrate":
    calibrate()
  elif args.stage == "fit":
    fit(args.block, args.arm, args.repeat)
  elif args.stage == "smoke":
    fit(args.block or "block01", args.arm or "Simulation", args.repeat or 1, smoke=True)
  else:
    analyse()
