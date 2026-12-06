#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Augmentation under the sim2real training setup: like-for-like with the sim2real 100K networks.

The clean-rerun quantifiers differ from the sim2real 100K networks in input, normalisation and
fitting (OFF/ON complex input, matched divisor, 200-epoch cap with a simulated holdout). This run
trains our Simulation and augmented arms with the sim2real setup instead, so that augmentation is
compared within that setup and against the published instances of the same architecture.

Setup (from the 2 Hz instances' mrsnet.json and protocol.json and the MRSNet trainers):

* CAEQ caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0: acquisitions difference, edit_off,
  edit_on; datatypes imaginary, real; FCNN fcnn_default: edit_off, edit_on; real. Labels sum-normalised.
* Training through the same MRSNet code path as the sim2real NoValidation trainer
  (AutoencoderQuantifier.train / FoundationalCNN.train with v_data None, then save): no holdout, early
  stopping on the training loss with best-weight restore, epoch cap 2000, batch 16, Adam 1e-4,
  betas 0.9/0.999, eps 1e-8, clipnorm 1, ReduceLROnPlateau on the training loss (factor 0.5; patience
  20, for CAEQ max(20, 25) + 5 = 30 as the trainer computes it; min 1e-7), mixed_float16, cached
  datasets, non-deterministic ops (S2R_SETTINGS; the CAEQ protocol records exactly these values; the
  FCNN instance records no settings, so the same MRSNet defaults are used and this is recorded).
* CAEQ loss weights: the trainer's ramp callback assigns model.loss_weights after compile. In Keras
  3.15.1 that assignment does not change the compiled loss (checked with and without jit: the loss
  stays ae + 0.1 q), so the sim2real CAEQ trained with ae 1.0 and q 0.1 throughout, which is what its
  saved compile config shows. The same code path is called here, so the behaviour is the same; every
  fit records the compiled weights at the start and end of training.
* Inputs: per-row max|OFF| normalisation, as MRSNet's export does. The Simulation arm is MRSNet's own
  export (Dataset.load + export, the CAEQ settings above) of the public 2 Hz 100000-1 set the sim2real
  instances used, with the clean export as the CAEQ reconstruction target; the FCNN Simulation input
  is the real OFF/ON part of the same export. The augmented arms use the clean_final_100k_v1 banks of
  each block: the increment D = (A - S) / max|S_OFF| of the matched-divisor bank A over the block's
  Simulation bank S (S / max|S_OFF| equals the export OFF/ON, checked at freeze) is added to the
  export (OFF + D_OFF, ON + D_ON, DIFF + D_ON - D_OFF) and the row is renormalised to its own
  max|OFF|. The reconstruction target and labels are the Simulation row's (as in the core runs).
  Arms: CAEQ GAN_e (G), GAN_e_simDIFF (K) and Guided_H (H); FCNN GAN_e_simDIFF (K) and Guided_H (H).
  H is the configuration the 100K selection chose for FCNN and (by slope) for CAEQ, K the CAEQ choice
  by GABA MAE; G and K are the arms of the first selection. K is also the CAEQ control for G: with a
  DIFF input the OFF-only GAN_e row carries the negative OFF increment in DIFF (D_ON = 0), while K
  keeps DIFF equal to the simulated DIFF. Every arm needs its bank in clean_final_100k_v1.
* Phantom inputs: the sim2real instances' own evaluation inputs (inputs.npz of the CAEQ and FCNN
  2 Hz instances, DIFF formed by the benchmark loader), reordered to our ids; their OFF and ON equal
  our phantom inputs renormalised to max|OFF| (checked at freeze, max difference 1.6e-7). Evaluation
  as in the core: official max-normalised errors against our reference.
* Data and seeds: all 100,000 rows (no holdout), 3 blocks x 2 seeds (the block's first two
  quantifier initialisation and shuffle seeds); within block and seed every arm of a quantifier
  starts from the same initial weights (asserted).
* Calibration, fixed before any result: per quantifier, the six Simulation fits' equal-experiment
  GABA MAE; the calibration passes when the sim2real 2 Hz instance's equal-experiment GABA MAE lies
  within [min - 0.01, max + 0.01] of the six. The augmented arms of a quantifier run only when its
  calibration passes (calibration.json).
* Analysis: the core ten-experiment x three-block bootstrap, exact Wilcoxon, Holm per family.
  Primary, per quantifier: each augmented arm minus this run's Simulation. Secondary, per
  quantifier: every arm minus the sim2real 2 Hz instance of the same architecture (single model).
  GABA MAE and the GABA slope lead; the five-metabolite MAE is secondary.

  freeze | fit --q Q --arm A --block B --repeat R [--smoke] | calibrate | analyse

--smoke trains one epoch on the first 256 rows (CPU allowed) into a separate _smoke folder.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
RUN = ROOT / "outputs/cycle_gan_run/clean_s2r_like_20261202_v1"
FINAL = ROOT / "outputs/cycle_gan_run/clean_final_100k_v1"
S2R_INPUTS = ROOT.parent / "inputs/sim2real"
DATASET = ("data/sim-spectra-megapress/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/sobol/"
           "1.0-adc_normal-0.0-0.03/100000-1")
DATASET_SHA256 = {  # the sim2real CAEQ 2 Hz protocol's source hashes
    "info.joblib": "97757dfa1791e639a917750ac4eeadd24d2c2a6ad409ec3969e9d1f21acfdb36",
    "spectra_clean.joblib": "ea66eba12c6b0dae276300ee23908305994c128f598be35f57dd96385ac371ec",
    "spectra_noisy.joblib": "b15d16e7ab6f827d85ea2f31bfda41f4f21482857d26dbfc049cb42b948dfd5b"}
CAEQ_ARCH, FCNN_ARCH = mi.CAEQ_ARCH, "fcnn_default"
ACQ = {"CAEQ": ["difference", "edit_off", "edit_on"], "FCNN": ["edit_off", "edit_on"]}
DT = {"CAEQ": ["imaginary", "real"], "FCNN": ["real"]}
ARMS = {"CAEQ": {"Simulation": None, "GAN_e": "G", "GAN_e_simDIFF": "K", "Guided_H": "H"},
        "FCNN": {"Simulation": None, "GAN_e_simDIFF": "K", "Guided_H": "H"}}
S2R_INSTANCE = {"CAEQ": "s2r_caeq_2Hz", "FCNN": "s2r_fcnn_default_2Hz"}
REPEATS = (1, 2)
EPOCHS, BATCH = 2000, 16
CAL_MARGIN = 0.01
S2R_SETTINGS = {
    "base_learning_rate": 1e-4, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "optimizer_clipnorm": 1.0,
    "optimizer_clipvalue": 0.0, "early_stopping_patience": 25, "es_min_delta": 1e-8, "reduce_lr_patience": 20,
    "reduce_lr_min_lr": 1e-7, "lr_monitor_metric_caeq": "loss", "lr_monitor_metric_quant": "loss",
    "es_monitor_metric_quant": "mae", "caeq_weight_ae": 1.0, "caeq_weight_q": 1.0, "caeq_weight_q_start": 0.1,
    "caeq_weight_ramp": True, "caeq_weight_ramp_warmup_epochs": 25, "caeq_weight_ramp_cooldown": 5,
    "use_adaptive_huber": False, "cache_datasets": True, "mixed_precision": True,
    "mixed_precision_auto_policy": False, "mixed_precision_policy": "mixed_float16", "deterministic_ops": False}

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  files = [Path(__file__).resolve(), *(ROOT / f for f in (
      "mrsnet/ae_quantifier.py", "mrsnet/fcnn.py", "mrsnet/train.py", "mrsnet/dataset.py", "mrsnet/normalisation.py",
      "mrsnet/spectrum.py", "mrsnet/cfg.py", "mrsnet/analyse.py", "models/cyclegan/matched_inputs.py",
      "models/cyclegan/GAN_check/analysis/run_clean_core.py",
      "models/cyclegan/GAN_check/analysis/analyse_clean_final_extra.py",
      "models/cyclegan/GAN_check/analysis/analyse_clean_gaba_slopes.py",
      "models/cyclegan/GAN_check/analysis/run_caeq_matched_regional_controls.py"))]
  return {str(p): sha(p) for p in files}


def verify(hashes: dict) -> None:
  """Require every bound file to be unchanged."""
  for path, digest in hashes.items():
    require(sha(Path(path)) == digest, f"bound file changed: {path}")


def complexify(a: np.ndarray) -> np.ndarray:
  """[..., imaginary/real lanes, F] -> complex real + i imaginary."""
  return a[..., 1, :].astype(np.float64) + 1j * a[..., 0, :].astype(np.float64)


def lanes(c: np.ndarray) -> np.ndarray:
  """complex [..., F] -> [..., (imaginary, real), F] float32."""
  return np.stack([c.imag, c.real], axis=-2).astype(np.float32)


# ---------------------------------------------------------------------------------------------- freeze
def export_simulation(out: Path) -> dict:
  """MRSNet export of the public 2 Hz 100K set: CAEQ input, clean target and sum labels."""
  import mrsnet.dataset as dataset
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.cfg import Cfg
  Cfg.init(str(ROOT / "mrsnet.py"))
  source = ROOT / DATASET
  hashes = {n: sha(source / n) for n in DATASET_SHA256}
  require(hashes == DATASET_SHA256, f"dataset differs from the sim2real protocol: {hashes}")
  model = AutoencoderQuantifier(CAEQ_ARCH, list(mi.METABOLITES), "megapress", ACQ["CAEQ"], DT["CAEQ"], "sum")
  kw = dict(metabolites=list(mi.METABOLITES), norm="sum", acquisitions=ACQ["CAEQ"], datatype=DT["CAEQ"],
            high_ppm=model.high_ppm, low_ppm=model.low_ppm, n_fft_pts=model.fft_samples, verbose=0,
            free_spectra=True)
  ds = dataset.Dataset.load(str(source))
  noisy, labels = ds.export(export_concentrations=True, **kw)
  del ds
  gc.collect()
  np.save(out / "sim_input.npy", noisy.astype(np.float32))
  np.save(out / "labels_sum.npy", labels.astype(np.float32))
  rows = len(noisy)
  del noisy
  gc.collect()
  ds = dataset.Dataset.load(str(source), force_clean=True)
  clean, _ = ds.export(export_concentrations=False, **kw)
  del ds
  gc.collect()
  np.save(out / "sim_target.npy", clean.astype(np.float32))
  del clean
  gc.collect()
  return {"rows": rows, "dataset": DATASET, "dataset_sha256": hashes,
          "export": {k: v for k, v in kw.items() if k not in ("free_spectra", "verbose")}}


def check_against_banks(out: Path, bid: str, rows: int) -> dict:
  """S / max|S_OFF| of the block's final Simulation bank must equal the export OFF/ON; labels equal."""
  sim = np.load(out / "sim_input.npy", mmap_mode="r")
  bank = np.load(FINAL / bid / "caeq/banks/S_input.npy", mmap_mode="r")
  lab = np.load(out / "labels_sum.npy")
  flab = np.load(FINAL / bid / "caeq/banks/labels_sum.npy")[:rows]
  worst = 0.0
  for a in range(0, rows, 2000):
    sl = slice(a, min(a + 2000, rows))
    s = complexify(np.asarray(bank[sl]))
    s = s / np.abs(s[:, 0]).max(axis=1)[:, None, None]
    e = complexify(np.asarray(sim[sl])[:, 1:])
    worst = max(worst, float(np.abs(s - e).max()))
  lgap = float(np.abs(lab - flab).max())
  require(worst < 1e-5, f"{bid}: final Simulation bank / max|OFF| differs from the MRSNet export by {worst}")
  require(lgap < 1e-6, f"{bid}: labels differ from the final banks by {lgap}")
  return {"max_abs_OFF_ON_difference": worst, "max_label_difference": lgap}


def build_arm(out: Path, bid: str, letter: str, rows: int, caeq: bool, fcnn: bool) -> dict:
  """Augmented inputs: export + bank increment, renormalised per row to max|OFF|."""
  sim = np.load(out / "sim_input.npy", mmap_mode="r")
  s_bank = np.load(FINAL / bid / "caeq/banks/S_input.npy", mmap_mode="r")
  a_bank = np.load(FINAL / bid / "caeq/banks" / f"{letter}_input.npy", mmap_mode="r")
  dest = out / bid
  dest.mkdir(parents=True, exist_ok=True)
  c_out = np.lib.format.open_memmap(dest / f"CAEQ_{letter}.tmp.npy", "w+", np.float32, (rows, 3, 2, 2048)) if caeq else None
  f_out = np.lib.format.open_memmap(dest / f"FCNN_{letter}.tmp.npy", "w+", np.float32, (rows, 2, 1, 2048)) if fcnn else None
  stats = {"increment_rms_OFF": [], "increment_rms_ON": [], "renormalisation_factor": []}
  for a in range(0, rows, 2000):
    sl = slice(a, min(a + 2000, rows))
    s = complexify(np.asarray(s_bank[sl]))
    d = (complexify(np.asarray(a_bank[sl])) - s) / np.abs(s[:, 0]).max(axis=1)[:, None, None]
    e = complexify(np.asarray(sim[sl]))  # difference, edit_off, edit_on
    off, on = e[:, 1] + d[:, 0], e[:, 2] + d[:, 1]
    diff = e[:, 0] + d[:, 1] - d[:, 0]
    g = np.abs(off).max(axis=1)
    full = np.stack([diff, off, on], axis=1) / g[:, None, None]
    require(np.isfinite(full).all(), f"{bid}/{letter}: nonfinite input")
    if c_out is not None:
      c_out[sl] = lanes(full)
    if f_out is not None:
      f_out[sl] = full[:, 1:, None, :].real.astype(np.float32)
    stats["increment_rms_OFF"].append(np.sqrt((np.abs(d[:, 0]) ** 2).mean(axis=1)))
    stats["increment_rms_ON"].append(np.sqrt((np.abs(d[:, 1]) ** 2).mean(axis=1)))
    stats["renormalisation_factor"].append(g)
  for arr, name in ((c_out, "CAEQ"), (f_out, "FCNN")):
    if arr is not None:
      arr.flush()
      del arr
      (dest / f"{name}_{letter}.tmp.npy").rename(dest / f"{name}_{letter}.npy")
  return {k: {"median": float(np.median(np.concatenate(v))), "p95": float(np.percentile(np.concatenate(v), 95))}
          for k, v in stats.items()}


def phantoms(out: Path) -> dict:
  """The sim2real 2 Hz instances' phantom inputs in our id order, checked against our phantom inputs."""
  with np.load(FINAL / "block01/caeq/benchmark_native.npz") as b:
    ids = [str(x) for x in b["ids"]]
  ours = complexify(np.load(FINAL / "block01/phantom_full.npy"))
  ours = ours / np.abs(ours[:, 0]).max(axis=1)[:, None, None]
  report = {}
  for q, name in (("CAEQ", "caeq_2Hz_phantom_inputs.npz"), ("FCNN", "fcnn_2Hz_phantom_inputs.npz")):
    src = S2R_INPUTS / "phantom_inputs" / name
    with np.load(src) as z:
      theirs, tid = z["input"], [str(x).rstrip("/") for x in z["id"]]
    require(sorted(tid) == sorted(ids), f"{q}: sim2real phantom ids differ from ours")
    theirs = theirs[[tid.index(i) for i in ids]]
    if q == "CAEQ":
      tc = complexify(theirs)
      gap = float(np.abs(tc[:, 1:] - ours).max())
      dgap = float(np.abs(tc[:, 0] - (ours[:, 1] - ours[:, 0])).max())
    else:
      gap = float(np.abs(theirs[:, :, 0] - ours.real).max())
      dgap = None
    require(gap < 1e-6, f"{q}: sim2real phantom OFF/ON differ from ours by {gap}")
    np.save(out / f"phantom_{q}.npy", theirs.astype(np.float32))
    report[q] = {"source": f"inputs/sim2real/phantom_inputs/{name}", "source_sha256": sha(src),
                 "max_OFF_ON_difference_from_ours": gap, "max_DIFF_difference_from_ours_ON_minus_OFF": dgap}
  return report


def freeze() -> None:
  """All inputs and the launch record; CPU only."""
  out = RUN
  require(not (out / "launch.json").exists(), f"{out} already frozen")
  out.mkdir(parents=True, exist_ok=True)
  core_launch = read(core.CORE / "launch.json")
  t0 = time.time()
  report = {"phantoms": phantoms(out)}
  if not (out / "sim_target.npy").is_file():
    report["simulation"] = export_simulation(out)
  rows = len(np.load(out / "labels_sum.npy", mmap_mode="r"))
  sim = np.load(out / "sim_input.npy", mmap_mode="r")
  fsim = np.lib.format.open_memmap(out / "FCNN_Simulation.npy", "w+", np.float32, (rows, 2, 1, 2048))
  for a in range(0, rows, 5000):
    fsim[a:a + 5000] = np.asarray(sim[a:a + 5000])[:, 1:, 1:2, :]  # edit_off, edit_on; real
  fsim.flush()
  del fsim
  blocks = {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    blocks[bid] = {"check": check_against_banks(out, bid, rows), "seeds": {
        "initialisation": record["quantifier_initialisation_seeds"][:len(REPEATS)],
        "shuffle": record["quantifier_shuffle_seeds"][:len(REPEATS)]}}
    for letter in sorted({v for arms in ARMS.values() for v in arms.values() if v}):
      caeq, fcnn = letter in ARMS["CAEQ"].values(), letter in ARMS["FCNN"].values()
      blocks[bid][letter] = build_arm(out, bid, letter, rows, caeq, fcnn)
    print(f"[s2r-like freeze] {bid} {blocks[bid]['check']} ({time.time() - t0:.0f} s)", flush=True)
  inputs = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*.npy"))}
  write(out / "launch.json", {
      "status": "CLEAN_S2R_LIKE_FROZEN", "settings": S2R_SETTINGS, "epochs": EPOCHS, "batch_size": BATCH,
      "architectures": {"CAEQ": CAEQ_ARCH, "FCNN": FCNN_ARCH}, "acquisitions": ACQ, "datatypes": DT, "arms": ARMS,
      "repeats": list(REPEATS), "blocks": blocks, "report": report, "rows": rows,
      "calibration_rule": (f"per quantifier: pass when the sim2real 2 Hz instance's equal-experiment GABA MAE lies "
                           f"within [min - {CAL_MARGIN}, max + {CAL_MARGIN}] of the six Simulation fits' "
                           f"equal-experiment GABA MAE; augmented arms of a quantifier run only after it passes"),
      "loss_weight_ramp": ("MRSNet's CAEQ ramp assigns model.loss_weights after compile; in Keras 3.15.1 the compiled "
                           "loss keeps ae 1.0, q 0.1 (checked); recorded per fit"),
      "input_sha256": inputs, "source_sha256": code_hashes(), "core_launch_sha256": sha(core.CORE / "launch.json")})


# ------------------------------------------------------------------------------------------------ fits
def calibration_passed(q: str) -> bool:
  """Whether the quantifier's calibration has passed."""
  path = RUN / "calibration.json"
  return path.is_file() and bool(read(path)["quantifiers"].get(q, {}).get("pass"))


def environment(smoke: bool):
  """TensorFlow, a GPU unless smoke, and the sim2real settings in Cfg."""
  import tensorflow as tf
  from mrsnet.cfg import Cfg
  gpus = tf.config.list_physical_devices("GPU")
  require(gpus or smoke, "TensorFlow GPU required")
  for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
  Cfg.init(str(ROOT / "mrsnet.py"))
  Cfg.val.update(S2R_SETTINGS)
  return tf, Cfg


def fit(q: str, arm: str, bid: str, repeat: int, smoke: bool) -> None:
  """One fit and its official phantom evaluation."""
  root = RUN
  dest = RUN.with_name(RUN.name + "_smoke") if smoke else RUN
  launch = read(root / "launch.json")
  verify(launch["source_sha256"])
  require(arm == "Simulation" or smoke or calibration_passed(q), f"{q}: calibration has not passed")
  letter = ARMS[q][arm]
  name = f"{q}_Simulation.npy" if (letter is None and q == "FCNN") else (
      "sim_input.npy" if letter is None else f"{bid}/{q}_{letter}.npy")
  paths = {"input": root / name, "labels": root / "labels_sum.npy", "phantom": root / f"phantom_{q}.npy"}
  if q == "CAEQ":
    paths["target"] = root / "sim_target.npy"
  for key, path in paths.items():
    require(sha(path) == launch["input_sha256"][path.relative_to(root).as_posix()], f"{key} input changed")
  tf, cfg = environment(smoke)
  from mrsnet.analyse import analyse_model
  seed = launch["blocks"][bid]["seeds"]["initialisation"][repeat - 1]
  shuffle = launch["blocks"][bid]["seeds"]["shuffle"][repeat - 1]
  folder = dest / bid / q / arm / f"Q{repeat}"
  if folder.exists():
    folder.rename(folder.with_name(f"Q{repeat}-partial-{time.time_ns()}"))
  folder.mkdir(parents=True)
  rows = slice(None) if not smoke else slice(0, 256)
  x = np.load(paths["input"], mmap_mode="r")[rows]
  labels = np.load(paths["labels"])[rows]
  if q == "CAEQ":
    from mrsnet.ae_quantifier import AutoencoderQuantifier as Model
    model = Model(CAEQ_ARCH, list(mi.METABOLITES), "megapress", ACQ[q], DT[q], "sum")
    data = [x, np.load(paths["target"], mmap_mode="r")[rows], labels]
  else:
    from mrsnet.fcnn import FoundationalCNN as Model
    model = Model(FCNN_ARCH, list(mi.METABOLITES), "megapress", ACQ[q], DT[q], "sum")
    data = [x, labels]
  model.seed, model.shuffle_seed = seed, shuffle
  tf.keras.utils.set_random_seed(seed)
  original_fit = tf.keras.Model.fit
  captured = {}
  epochs = 1 if smoke else EPOCHS

  class Progress(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
      metrics = {k: float(v) for k, v in (logs or {}).items()}
      require(all(np.isfinite(v) for v in metrics.values()), "nonfinite epoch")
      write(folder / "progress.json", {"epoch": epoch + 1, "cap": epochs, "metrics": metrics, "updated_unix": time.time()})

  def weights_of(instance):
    loss = getattr(instance, "_compile_loss", None)
    w = getattr(loss, "_user_loss_weights", None)
    return {k: float(v) for k, v in w.items()} if isinstance(w, dict) else w

  def patched(instance, *args, **kwargs):
    digest = hashlib.sha256()
    for weight in instance.weights:
      digest.update(np.ascontiguousarray(weight.numpy()))
    captured["initial_sha256"] = digest.hexdigest()
    initial = dest / bid / f"{q}_Q{repeat}_initial_weights.json"
    if initial.exists():
      require(read(initial)["sha256"] == digest.hexdigest(), f"{q}: different initial weights across arms")
    else:
      write(initial, {"sha256": digest.hexdigest(), "seed": seed, "shuffle_seed": shuffle})
    es = next(c for c in kwargs["callbacks"] if isinstance(c, tf.keras.callbacks.EarlyStopping))
    lr = next(c for c in kwargs["callbacks"] if isinstance(c, tf.keras.callbacks.ReduceLROnPlateau))
    require(kwargs.get("validation_data") is None and es.restore_best_weights, "sim2real setup: no holdout, restore")
    captured.update(es_monitor=es.monitor, es_patience=es.patience, es_start_from_epoch=getattr(es, "start_from_epoch", 0),
                    lr_monitor=lr.monitor, lr_patience=lr.patience, lr_min=float(lr.min_lr),
                    compiled_loss_weights_start=weights_of(instance),
                    dtype_policy=str(tf.keras.mixed_precision.global_policy().name))
    kwargs["callbacks"].append(Progress())
    history = original_fit(instance, *args, **kwargs)
    captured.update(best_epoch=int(es.best_epoch) + 1, epochs_completed=len(history.history["loss"]),
                    compiled_loss_weights_end=weights_of(instance),
                    model_loss_weights_attribute_end=getattr(instance, "loss_weights", None),
                    final_learning_rate=float(history.history.get("learning_rate", [np.nan])[-1]))
    return history

  with patch.object(tf.keras.Model, "fit", patched):
    model.train(data, None, epochs, BATCH, str(folder), verbose=1, image_dpi=[],
                train_dataset_name=DATASET.split("sim-spectra-megapress/")[1])
  sample = np.asarray(x[:16])
  before = model.predict(sample) if q == "FCNN" else model.predict(sample, verbose=0)
  if q == "FCNN":
    get_config = model.fcnn_arch.get_config
    with patch.object(model.fcnn_arch, "get_config", lambda: {**get_config(), "n_channels": 2}):
      model.save(str(folder))
  else:
    model.save(str(folder))
  del model, data, x
  tf.keras.backend.clear_session()
  gc.collect()
  restored = Model.load(str(folder))
  after = restored.predict(sample) if q == "FCNN" else restored.predict(sample, verbose=0)
  # the in-memory FCNN predicts through the mixed_float16 policy, the reloaded FCNN in float32 (as the sim2real
  # FCNN evaluation did); the reloaded CAEQ keeps float16 outputs (as the sim2real CAEQ evaluation did)
  tol = 2e-3 if q == "FCNN" else 1e-5
  np.testing.assert_allclose(np.asarray(before, np.float64), np.asarray(after, np.float64), rtol=0, atol=tol)
  phantom = np.load(paths["phantom"])
  with np.load(FINAL / "block01/caeq/benchmark_native.npz") as native:
    reference, ids = native["reference"], native["ids"].tolist()
  raw = restored.predict(phantom) if q == "FCNN" else restored.predict(phantom, verbose=0)
  raw_dtype = str(getattr(raw, "dtype", type(raw)))
  raw = np.asarray(raw, dtype=np.float64)
  require(raw.shape == (144, 5) and np.isfinite(raw).all() and np.all(raw.max(axis=1) > 0), "invalid phantom prediction")
  restored.predict = lambda inp, verbose=0: raw.copy()
  analyse_model(restored, phantom, reference.copy(), str(folder), "benchmark_all_max", id=ids, norm="max",
                save_conc=True, image_dpi=[], create_plots=False)
  official = read(folder / core.OFFICIAL)
  write(folder / "evaluation_completion.json", {
      "status": "S2R_LIKE_EVALUATED", "quantifier": q, "arm": arm, "block": bid, "repeat": repeat, "seed": seed,
      "shuffle_seed": shuffle, **captured,
      "reload_max_difference": float(np.max(np.abs(np.asarray(before, np.float64) - np.asarray(after, np.float64)))),
      "phantom_prediction_dtype": raw_dtype,
      "model_sha256": sha(folder / "model.keras"), "official_JSON_sha256": sha(folder / core.OFFICIAL),
      "official_5met_MAE": float(official["total"]["abserror"]["mean"]),
      "per_metabolite_MAE": {m: float(official[m]["abserror"]["mean"]) for m in mi.METABOLITES},
      "effective_settings": {k: cfg.val[k] for k in S2R_SETTINGS}, "smoke": smoke})


# ---------------------------------------------------------------------------------------- calibration
def folders(q: str, arm: str) -> list[list[Path]]:
  """(3, 2) fit folders of an arm."""
  return [[RUN / b / q / arm / f"Q{r}" for r in REPEATS] for b in core.BLOCKS]


def sim2real_reference():
  """Our ids, truth, experiments, and the sim2real instance predictions."""
  from models.cyclegan.GAN_check.analysis import analyse_clean_final_extra as extra
  ids, series, truth, exps = extra.benchmark()
  runs, check = extra.load_sim2real(ids, truth)
  named = {extra.short(k): v for k, v in runs.items()}
  return ids, series, truth, exps, named, check


def equal_experiment(err: np.ndarray, exps: np.ndarray) -> float:
  """Mean over experiments of the within-experiment mean."""
  return float(np.mean([err[exps == e].mean() for e in np.unique(exps)]))


def calibrate() -> None:
  """Apply the pre-stated calibration rule to the Simulation fits."""
  ids, _series, truth, exps, named, _check = sim2real_reference()
  out = {}
  for q in ARMS:
    per_fit = []
    for row in folders(q, "Simulation"):
      for f in row:
        require((f / "evaluation_completion.json").is_file(), f"{f}: not evaluated")
        per_fit.append(equal_experiment(core.errors(f, ids, truth)[:, 2], exps))
    theirs = equal_experiment(np.abs(named[S2R_INSTANCE[q]] - truth)[:, 1], exps)
    lo, hi = min(per_fit) - CAL_MARGIN, max(per_fit) + CAL_MARGIN
    out[q] = {"sim2real_instance": S2R_INSTANCE[q], "sim2real_GABA_MAE": theirs, "ours_GABA_MAE_per_fit": per_fit,
              "ours_mean": float(np.mean(per_fit)), "interval": [lo, hi], "pass": bool(lo <= theirs <= hi)}
  write(RUN / "calibration.json", {"status": "CLEAN_S2R_LIKE_CALIBRATION", "rule": read(RUN / "launch.json")["calibration_rule"],
                                   "quantifiers": out})
  print(json.dumps(out, indent=1), flush=True)


# -------------------------------------------------------------------------------------------- analysis
def analyse() -> None:
  """Bootstrap, Wilcoxon/Holm and GABA slopes for the quantifiers whose calibration passed."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import analyse_clean_final_extra as extra
  from models.cyclegan.GAN_check.analysis import analyse_clean_gaba_slopes as slopes
  from models.cyclegan.GAN_check.analysis import compare_clean_references as refs
  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  ids, series, truth, exps, named, check = sim2real_reference()
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  labels = [str(e) for e in data["experiments"]]
  require(sorted(labels) == sorted(set(exps)), "experiments differ from the draws")
  errs, stats, files, families = {}, {}, {}, {}
  for q, arms in ARMS.items():
    if not calibration_passed(q):
      continue
    for arm in arms:
      fl = folders(q, arm)
      errs[f"{q}_{arm}"] = np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in fl])
      files |= {str(f / core.OFFICIAL): sha(f / core.OFFICIAL) for row in fl for f in row}
      stats[f"{q}_{arm}"] = extra.gaba_stats(fl, truth, exps, labels)
    inst = S2R_INSTANCE[q]
    st = slopes.stats(named[inst][:, 1], truth[:, 1], exps, labels, True)
    stats[inst] = np.stack([st] * len(core.BLOCKS))
    errs[inst] = np.broadcast_to(extra.error_tensor(named[inst], truth), (len(core.BLOCKS), len(REPEATS), 144, 6))
    aug = [a for a in arms if a != "Simulation"]
    families[f"{q}_augmentation"] = [(f"{q}_{a}", f"{q}_Simulation") for a in aug]
    families[f"{q}_vs_sim2real"] = [(f"{q}_{a}", inst) for a in arms]
  require(families, "no quantifier passed calibration")
  tensors = {f"{a}_minus_{b}": boot.experiment_means(errs[a] - errs[b], series, data["experiments"])
             for pairs in families.values() for a, b in pairs}
  out = RUN / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_S2R_LIKE_ANALYSIS",
                        {"holm_families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in families.items()},
                         "arms_equal_experiment_GABA_MAE": {k: equal_experiment(v.mean(axis=(0, 1))[:, 2], exps)
                                                           for k, v in errs.items()},
                         "calibration": read(RUN / "calibration.json"), "sim2real_check": check,
                         "analysis_code_sha256": code_hashes(), "official_error_files_sha256": files})
  tests = {}
  for family, pairs in families.items():
    names = [f"{a}_minus_{b}" for a, b in pairs]
    for j, endpoint in enumerate(boot.METRICS):
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      for n, raw_p, adj in zip(names, p, refs.holm(np.array(p)), strict=True):
        tests[f"{n}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  point = {n: float(slopes.slope_of(st.sum(axis=(0, 1)))) for n, st in stats.items()}
  slope_rows = []
  for family, pairs in families.items():
    diffs = {f"{a}_minus_{b}": extra.slope_draws(stats[a], data) - extra.slope_draws(stats[b], data) for a, b in pairs}
    ps = [min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (1 + len(d))) for d in diffs.values()]
    for (n, d), p, adj in zip(diffs.items(), ps, refs.holm(np.array(ps)), strict=True):
      a, b = n.split("_minus_")
      lo, hi = np.quantile(d, (0.025, 0.975))
      slope_rows.append({"family": family, "contrast": n, "slope_a": point[a], "slope_b": point[b],
                         "slope_difference": point[a] - point[b], "CI95_lower": float(lo), "CI95_upper": float(hi),
                         "bootstrap_p": p, "holm_p": float(adj)})
  with (out / "gaba_slopes.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(slope_rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(slope_rows)
  write(out / "wilcoxon_holm.json", {"families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in families.items()},
                                     "tests": tests, "slopes": point})
  write(out / "analysis_complete.json", {"status": "COMPLETE", "sha256": {p.name: sha(p) for p in sorted(out.iterdir())
                                                                          if p.is_file()}})
  for r in rows:
    if r[1] in ("GABA", "5met"):
      print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}",
            flush=True)


# --------------------------------------------------------------------------------------------- steps
def steps():
  """Scheduler steps: Simulation fits, calibration, then the augmented fits of passing quantifiers and the analysis."""
  base = "outputs/cycle_gan_run/clean_s2r_like_20261202_v1"
  me = A + "run_clean_s2r_like"
  s = [whole("s2rlike-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_s2r_like freeze")]
  sim_cells, aug_cells = [], []
  for q, arms in ARMS.items():
    for arm in arms:
      for b in core.BLOCKS:
        for r in REPEATS:
          name = f"s2rlike-{q.lower()}:{b}/{arm}/Q{r}"
          done = ((f"{base}/{b}/{q}/{arm}/Q{r}/evaluation_completion.json", None),)
          if arm == "Simulation":
            s.append(whole(name, ("s2rlike-freeze",), py(me, "fit", "--q", q, "--arm", arm, "--block", b, "--repeat", r), done))
            sim_cells.append(name)
          else:
            cmd = py(me, "fit", "--q", q, "--arm", arm, "--block", b, "--repeat", r) if calibration_passed(q) else None
            aug_cells.append(whole(name, ("s2rlike-calibrate",), cmd, done,
                                   note="runs only after the quantifier's calibration passed"))
  s.append(whole("s2rlike-calibrate", tuple(sim_cells), py(me, "calibrate"), ((f"{base}/calibration.json", None),),
                 gpu=False))
  s += aug_cells
  any_pass = any(calibration_passed(q) for q in ARMS)
  needed = tuple(st.name for st in aug_cells if st.command is not None)
  s.append(whole("s2rlike-analyse", ("s2rlike-calibrate", *needed), py(me, "analyse") if any_pass else None,
                 ((f"{base}/analysis/analysis_complete.json", None),), gpu=False))
  return s


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("stage", choices=("freeze", "fit", "calibrate", "analyse"))
  ap.add_argument("--q", choices=tuple(ARMS))
  ap.add_argument("--arm")
  ap.add_argument("--block", choices=core.BLOCKS)
  ap.add_argument("--repeat", type=int, choices=REPEATS)
  ap.add_argument("--smoke", action="store_true")
  args = ap.parse_args()
  if args.stage == "freeze":
    freeze()
  elif args.stage == "fit":
    fit(args.q, args.arm, args.block, args.repeat, args.smoke)
  elif args.stage == "calibrate":
    calibrate()
  else:
    analyse()
  sys.exit(0)
