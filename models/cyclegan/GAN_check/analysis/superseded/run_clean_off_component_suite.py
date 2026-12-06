#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched clean-OFF component suite (conditions 3--13).

The input source is clean simulated OFF paired with the original noisy simulated
ON.  Every intervention changes OFF only.  Three frozen upstream replicates and
two nested CAEQ initialisations are reused from the primary matched protocol.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write
from models.cfm.analysis import run_matched_fullband_f as cfm


CONDITIONS = (
    "T",  # clean Non-ROI; 0.5*HP33 ROI
    "M",  # fixed-mean Non-ROI; 0.5*HP33 ROI
    "C",  # empirical Paste; 0.5*HP33 ROI
    "E",  # same built pair as C; ROI-only final input
    "D",  # CycleGAN Non-ROI; 0.5*HP33 ROI
    "F",  # CFM Non-ROI; 0.5*HP33 ROI
    "N",  # CycleGAN Non-ROI; no added ROI texture
    "W",  # CycleGAN Non-ROI; RMS-matched white ROI texture
    "P",  # CycleGAN Non-ROI; PSD-matched ROI texture
    "X",  # clean Non-ROI; RMS-matched white ROI texture
    "Y",  # clean Non-ROI; PSD-matched ROI texture
)

CONDITION_NAMES = {
    "T": "Texture-Only",
    "M": "Fixed-Mean",
    "C": "Paste-Full",
    "E": "Paste-ROI",
    "D": "GAN-Full",
    "F": "CFM-Full",
    "N": "ROI-None",
    "W": "ROI-White",
    "P": "ROI-PSD",
    "X": "White-Only",
    "Y": "PSD-Only",
}


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def plain(value):
  if isinstance(value, dict):
    return {str(k): plain(v) for k, v in value.items()}
  if isinstance(value, (tuple, list)):
    return [plain(v) for v in value]
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, np.generic):
    return value.item()
  return value


def derived_seed(seed: int, role: str) -> int:
  payload = f"clean-off-component-suite:{int(seed)}:{role}".encode()
  return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def hardlink_or_copy(source: Path, destination: Path) -> str:
  try:
    os.link(source, destination)
    return "hardlink"
  except OSError:
    shutil.copyfile(source, destination)
    return "copy"


def binding(out: Path) -> dict:
  cfg = read(out / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in cfg[group].items():
      if sha(path) != digest:
        raise RuntimeError(f"frozen {group} changed: {path}")
  return cfg


def freeze(out: Path, primary_block: Path) -> None:
  import torch

  out = out.resolve()
  primary_block = primary_block.resolve()
  if out.exists() or not out.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW block directory under outputs/")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required")
  primary_cfg = read(primary_block / "launch.json")
  primary_acceptance = read(primary_block / "export_acceptance.json")
  if primary_acceptance["status"] != "FULL_FIVE_ARM_EXPORT_ACCEPTED":
    raise RuntimeError("primary full-band block is not accepted")
  for path, digest in primary_cfg["input_sha256"].items():
    if sha(path) != digest:
      raise RuntimeError(f"primary frozen input changed: {path}")

  block = copy.deepcopy(primary_cfg["block"])
  prep = Path(primary_cfg["paths"]["prep"])
  source_block = Path(primary_cfg["reuse_primary_block"])
  construction = prep / block["id"] / "construction.npz"
  donor_pool = prep / "donor_pool_engineering.npz"
  clean_pair = source_block / "clean_native.npy"
  noisy_pair = prep / "noisy_native.npy"
  required = [
      primary_block / "launch.json",
      primary_block / "export_acceptance.json",
      primary_block / "membership_labels.npz",
      primary_block / "benchmark_native.npz",
      primary_block / "banks/full_target.npy",
      primary_block / "banks/restricted_target.npy",
      primary_block / "banks/labels_sum.npy",
      source_block / "launch.json",
      clean_pair,
      noisy_pair,
      construction,
      donor_pool,
      ROOT / block["SIM_manifest"],
      ROOT / block["donor_split_manifest"],
  ]
  missing = [str(path) for path in required if not path.is_file()]
  if missing:
    raise FileNotFoundError("missing frozen input: " + ", ".join(missing))

  out.mkdir(parents=True)
  base_path = out / "base_cleanOFF_noisyON.npy"
  clean = np.load(clean_pair, mmap_mode="r")
  noisy = np.load(noisy_pair, mmap_mode="r")
  if clean.shape != noisy.shape or clean.shape != (10000, 2, 2, 2048):
    raise RuntimeError("unexpected source pair shapes")
  base = np.lib.format.open_memmap(base_path, mode="w+", dtype="float32", shape=clean.shape)
  for start in range(0, len(clean), 128):
    stop = min(start + 128, len(clean))
    base[start:stop, 0] = clean[start:stop, 0]
    base[start:stop, 1] = noisy[start:stop, 1]
  base.flush()
  if not np.array_equal(np.load(base_path, mmap_mode="r")[:, 0], clean[:, 0]):
    raise AssertionError("base OFF is not clean OFF")
  if not np.array_equal(np.load(base_path, mmap_mode="r")[:, 1], noisy[:, 1]):
    raise AssertionError("base ON is not original noisy ON")

  shutil.copyfile(primary_block / "membership_labels.npz", out / "membership_labels.npz")
  shutil.copyfile(primary_block / "benchmark_native.npz", out / "benchmark_native.npz")
  with np.load(out / "membership_labels.npz") as membership:
    train_idx = membership["train"]
    labels = membership["labels_raw"]
  with np.load(construction) as c:
    dti = c["donor_train_indices"]
    dvi = c["donor_validation_indices"]
    assignment = c["donor_assignment"]
  mean_clean_off = np.mean(clean[train_idx, 0], axis=0, dtype=np.float64).astype(np.float32)
  clean_construction = out / "clean_construction.npz"
  np.savez(clean_construction, donor_train_indices=dti, donor_validation_indices=dvi,
           donor_assignment=assignment, mean_sim_off=mean_clean_off)
  with np.load(donor_pool) as d:
    donors = d["scaled_off"]
    donor_mean = np.mean(donors[dti], axis=0, dtype=np.float64).astype(np.float32)
    _, standardized, residual_scale = cfm.matched_training_arrays(donors, mean_clean_off, dti)
  if abs(float(np.sqrt(np.mean(np.square(standardized, dtype=np.float64)))) - 1.0) > 1e-5:
    raise AssertionError("CFM residual standardisation failed")
  np.save(out / "train_donor_mean_off.npy", donor_mean)

  for name in ("full_target.npy", "restricted_target.npy", "labels_sum.npy"):
    hardlink_or_copy(primary_block / "banks" / name, out / name)
  np.testing.assert_allclose(
      np.load(out / "labels_sum.npy"),
      (labels / labels.sum(axis=1, keepdims=True)).astype(np.float32), rtol=0, atol=0)

  gan_options = copy.deepcopy(read(source_block / "launch.json")["GAN_options"])
  gan_options.update({
        # The matched_off entry requires the legacy loader tag to remain
        # "noisy".  It does not load that source: matched.gan supplies the
        # hash-bound base_pair explicitly, whose OFF channel is clean.
      "sim_data": "noisy",
      "seed": int(block["generator_seed"]),
      "n_epochs": 50,
      "batch_size": 8,
      "train_result": str(out / "GAN"),
      "ckpt_dir": "",
      "plot_history_after_train": False,
      "resume": False,
      "save_epoch_freq": 10,
      "phantom_benchmark_path": "",
      "biggaba_root": "",
      "val_every": 1,
  })
  if (gan_options.get("cyc_g_sim_to_exp_arch") != "resnet"
          or not gan_options.get("cyc_d_spectral_norm")
          or not gan_options.get("cyc_d_no_norm")
          or gan_options.get("cyc_g_sim_to_exp_noise_cond")):
    raise RuntimeError("GAN architecture differs from adopted matched recipe")

  code = [
      Path(__file__),
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cfm/analysis/run_matched_fullband_f.py",
      ROOT / "models/cfm/models.py",
      ROOT / "models/cyclegan/cyclegan_train_torch.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "mrsnet/dataset.py",
      ROOT / "mrsnet.py",
      ROOT / "run-tfgpu.sh",
  ]
  inputs = {str(path): sha(path) for path in required}
  for path in (base_path, out / "membership_labels.npz", out / "benchmark_native.npz",
               clean_construction, out / "train_donor_mean_off.npy", out / "full_target.npy",
               out / "restricted_target.npy", out / "labels_sum.npy"):
    inputs[str(path)] = sha(path)
  launch = {
      "status": "CLEAN_OFF_COMPONENT_BLOCK_FROZEN",
      "protocol_version": "clean-off-component-suite-v1-20261027",
      "authorization": "2026-10-27 user: skip experiments 1/2; run conditions 3-13",
      "block": block,
      "conditions": CONDITION_NAMES,
      "condition_order": list(CONDITIONS),
      "restricted_conditions": ["E"],
      "scope": "one clean-OFF/noisy-ON upstream replicate; locked CycleGAN and CFM; eleven conditions; two nested CAEQ repeats",
      "base_pair": "clean simulated OFF plus the exact original noisy simulated ON",
      "GAN_options": gan_options,
      "CFM": {
          "architecture": "VectorField1D(in_channels=2,cond_channels=2,base=64,n_blocks=6)",
          "training_seed": int(block["generator_seed"]),
          "sampling_seed": cfm._derive_sampling_seed(int(block["generator_seed"])),
          "steps": 6000,
          "batch_size": 64,
          "learning_rate": 2e-4,
          "checkpoint_selection": "fixed final step 6000; no benchmark selection",
          "target": "production donor OFF minus block TRAIN clean-SIM OFF mean; hard-masked to Non-ROI",
          "condition": "production 0.5*HP33 donor OFF; hard-masked to ROI",
          "sampler": "Heun",
          "sampling_steps": 32,
          "sampling_chunk": 64,
          "residual_scale": residual_scale,
      },
      "CAEQ": {
          "architecture": mi.CAEQ_ARCH,
          "epochs": 200,
          "batch_size": 16,
          "initialisation_seeds": block["quantifier_initialisation_seeds"],
          "shuffle_seeds": block["quantifier_shuffle_seeds"],
          "overrides": mi.CAEQ_OVERRIDES,
          "dtype": "float32",
          "AMP": False,
      },
      "surrogate_seeds": {
          "white": derived_seed(block["donor_assignment_seed"], "white"),
          "psd": derived_seed(block["donor_assignment_seed"], "psd"),
      },
      "paths": {
          "prep": str(prep),
          "base_pair": str(base_path),
          "clean_pair": str(clean_pair),
          "construction": str(clean_construction),
          "donor_pool": str(donor_pool),
          "source_manifest": primary_cfg["paths"]["source_manifest"],
          "donor_split": primary_cfg["paths"]["donor_split"],
          "full_target": str(out / "full_target.npy"),
          "restricted_target": str(out / "restricted_target.npy"),
          "labels_sum": str(out / "labels_sum.npy"),
          "donor_mean": str(out / "train_donor_mean_off.npy"),
      },
      "fixed_variables": [
          "10000 simulation identities and labels",
          "clean simulated OFF and original noisy simulated ON",
          "8000/2000 membership",
          "block donor split and donor assignment",
          "0.5*HP33 donor texture shared by T/M/C/E/D/F",
          "paired white and PSD draws reused across Non-ROI contexts",
          "full-band complex OFF maximum before optional final mask",
          "CAEQ initialisation and shuffle seeds",
          "native 144 benchmark identities and references",
      ],
      "source_sha256": {str(path): sha(path) for path in code},
      "input_sha256": inputs,
      "torch_environment": {
          "python": sys.version,
          "torch": torch.__version__,
          "numpy": np.__version__,
          "cuda": torch.version.cuda,
          "cudnn": torch.backends.cudnn.version(),
          "gpu": torch.cuda.get_device_name(0),
      },
      "created_unix": time.time(),
  }
  write(out / "launch.json", plain(launch))
  print(f"[freeze] {block['id']} clean-OFF component contract PASS", flush=True)


def train_gan(out: Path) -> None:
  matched.gan(out)


def train_cfm(out: Path) -> None:
  cfm.train(out)


def export_cfm(out: Path) -> None:
  cfm.export(out)


def export_suite(out: Path) -> None:
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import (
      _build_g_sim_to_exp, _highpass, _load_model_config, _roi_noise_for,
  )

  cfg = binding(out)
  gan_done = read(out / "gan_completion.json")
  checkpoint = Path(gan_done["checkpoint"])
  if sha(checkpoint) != gan_done["checkpoint_sha256"]:
    raise RuntimeError("GAN checkpoint changed")
  ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
  if int(ckpt["epoch"]) != 50:
    raise RuntimeError("wrong fixed GAN checkpoint")
  spec = _load_model_config(out / "GAN", "OFF")
  generator = _build_g_sim_to_exp(spec).to("cuda")
  generator.load_state_dict(ckpt["model_state"]["G_sim_to_exp"])
  generator.eval()

  base = np.load(cfg["paths"]["base_pair"], mmap_mode="r")
  clean = np.load(cfg["paths"]["clean_pair"], mmap_mode="r")
  donor_mean = np.load(cfg["paths"]["donor_mean"], mmap_mode="r")
  with np.load(cfg["paths"]["donor_pool"]) as d, np.load(cfg["paths"]["construction"]) as c:
    donors = d["scaled_off"]
    assignment = c["donor_assignment"]
    mean_clean = c["mean_sim_off"]
  with np.load(out / "membership_labels.npz") as d:
    labels = d["labels_raw"]
  cfm_residual = np.load(out / "banks/F_nonroi_residual_native.npy", mmap_mode="r")
  existing_f = np.load(out / "banks/F_input.npy", mmap_mode="r")
  mask = mi.protected_mask(base.shape[-1])
  mask_t = torch.from_numpy(mask)
  arrays = {
      arm: np.lib.format.open_memmap(out / "banks" / f"{arm}_input.npy", mode="w+",
                                    dtype="float32", shape=base.shape)
      for arm in CONDITIONS if arm != "F"
  }
  white_rng = np.random.default_rng(int(cfg["surrogate_seeds"]["white"]))
  psd_rng = np.random.default_rng(int(cfg["surrogate_seeds"]["psd"]))
  max_f_replay = 0.0
  max_on_delta = 0.0
  max_shared_roi = 0.0
  max_shared_nonroi = 0.0
  dose_differences = []
  for start in range(0, len(base), 64):
    stop = min(start + 64, len(base))
    ix = np.arange(start, stop)
    z = np.asarray(base[ix]).copy()
    donor_rows = np.ascontiguousarray(donors[assignment[ix]], dtype=np.float32)
    donor_t = torch.from_numpy(donor_rows)
    with torch.no_grad():
      hp = _highpass(donor_t, 33).numpy().astype(np.float32)
      white = _roi_noise_for(donor_t, "gauss_white", 33, mask_t, white_rng).numpy().astype(np.float32)
      psd = _roi_noise_for(donor_t, "gauss_psd", 33, mask_t, psd_rng).numpy().astype(np.float32)
    hp_roi_rms = np.sqrt(np.mean(np.square(hp[..., mask], dtype=np.float64), axis=(1, 2)))
    white_roi_rms = np.sqrt(np.mean(np.square(white[..., mask], dtype=np.float64), axis=(1, 2)))
    psd_roi_rms = np.sqrt(np.mean(np.square(psd[..., mask], dtype=np.float64), axis=(1, 2)))
    dose_differences.extend(np.maximum(np.abs(white_roi_rms - hp_roi_rms),
                                       np.abs(psd_roi_rms - hp_roi_rms)).tolist())

    scaled, scalar = mi.finalise_pair(z, mask, False)
    with torch.no_grad():
      generated = generator(torch.from_numpy(scaled[:, 0]).to("cuda")).cpu().numpy().astype(np.float32)
    generated = mi.restore_gan_off(generated, scalar)
    roi_hp = z[:, 0] + np.float32(0.5) * hp
    roi_white = z[:, 0] + np.float32(0.5) * white
    roi_psd = z[:, 0] + np.float32(0.5) * psd
    paste_nonroi = z[:, 0] + donor_rows - mean_clean[None]
    fixed_nonroi = z[:, 0] + donor_mean[None] - mean_clean[None]
    f_nonroi = z[:, 0] + np.asarray(cfm_residual[ix])

    off = {
        "T": np.where(mask[None, None], roi_hp, z[:, 0]),
        "M": np.where(mask[None, None], roi_hp, fixed_nonroi),
        "C": np.where(mask[None, None], roi_hp, paste_nonroi),
        "E": np.where(mask[None, None], roi_hp, paste_nonroi),
        "D": np.where(mask[None, None], roi_hp, generated),
        "F": np.where(mask[None, None], roi_hp, f_nonroi),
        "N": np.where(mask[None, None], z[:, 0], generated),
        "W": np.where(mask[None, None], roi_white, generated),
        "P": np.where(mask[None, None], roi_psd, generated),
        "X": np.where(mask[None, None], roi_white, z[:, 0]),
        "Y": np.where(mask[None, None], roi_psd, z[:, 0]),
    }
    pairs = {}
    for arm, off_values in off.items():
      pair = z.copy()
      pair[:, 0] = off_values
      np.testing.assert_array_equal(pair[:, 1], z[:, 1])
      pairs[arm] = pair
    for arm in ("T", "M", "C", "E", "D", "F"):
      max_shared_roi = max(max_shared_roi, float(np.max(np.abs(
          pairs[arm][:, 0, :, mask] - pairs["T"][:, 0, :, mask]))))
    for arm in ("N", "W", "P", "D"):
      max_shared_nonroi = max(max_shared_nonroi, float(np.max(np.abs(
          pairs[arm][:, 0, :, ~mask] - pairs["D"][:, 0, :, ~mask]))))
    np.testing.assert_array_equal(pairs["C"], pairs["E"])
    np.testing.assert_array_equal(pairs["W"][:, 0, :, mask], pairs["X"][:, 0, :, mask])
    np.testing.assert_array_equal(pairs["P"][:, 0, :, mask], pairs["Y"][:, 0, :, mask])
    for arm in CONDITIONS:
      final, _ = mi.finalise_mrsnet_pair(pairs[arm], mask, arm == "E")
      final = mi._mrsnet_order(final)
      if arm == "F":
        max_f_replay = max(max_f_replay, float(np.max(np.abs(final - existing_f[ix]))))
      else:
        arrays[arm][ix] = final
      max_on_delta = max(max_on_delta, float(np.max(np.abs(pairs[arm][:, 1] - z[:, 1]))))
  for array in arrays.values():
    array.flush()
  if max_f_replay != 0.0 or max_on_delta != 0.0 or max_shared_roi != 0.0 or max_shared_nonroi != 0.0:
    raise AssertionError("matched construction identity check failed")
  artifact_hashes = {path.name: sha(path) for path in (out / "banks").iterdir()}
  write(out / "suite_export_acceptance.json", {
      "status": "CLEAN_OFF_COMPONENT_SUITE_EXPORT_ACCEPTED",
      "rows": len(base),
      "conditions": CONDITION_NAMES,
      "base_OFF": "clean simulated OFF",
      "base_ON": "original noisy simulated ON; unchanged before final scaling/masking",
      "full_band_complex_OFF_normalisation": True,
      "Paste_ROI_mask_after_scaling": True,
      "CFM_export_exact_replay_max_difference": max_f_replay,
      "raw_ON_max_difference": max_on_delta,
      "T_M_C_E_D_F_shared_ROI_max_difference": max_shared_roi,
      "N_W_P_D_shared_NonROI_max_difference": max_shared_nonroi,
      "maximum_white_or_PSD_RMS_match_difference": float(max(dose_differences)),
      "GAN_checkpoint_sha256": gan_done["checkpoint_sha256"],
      "CFM_checkpoint_sha256": read(out / "cfm_completion.json")["checkpoint_sha256"],
      "artifact_sha256": artifact_hashes,
  })


def train_caeq(out: Path, arm: str, repeat: int) -> None:
  if arm not in CONDITIONS:
    raise ValueError(arm)
  matched.caeq(out, arm, repeat)


def evaluate(out: Path) -> None:
  cfg = binding(out)
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model

  with np.load(out / "benchmark_native.npz") as d:
    pairs, reference, ids = d["pairs"], d["reference"], d["ids"].tolist()
  results = {}
  for repeat in (1, 2):
    for arm in CONDITIONS:
      folder = out / "CAEQ" / f"Q{repeat}" / arm
      done = read(folder / "completion.json")
      if sha(folder / "model.keras") != done["model_sha256"]:
        raise RuntimeError(f"saved model changed: {arm} Q{repeat}")
      model = AutoencoderQuantifier.load(str(folder))
      benchmark_arm = "E" if arm == "E" else "A"
      data, _ = mi.evaluation_input(pairs, benchmark_arm)
      raw = model.predict(data, verbose=0)
      if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
        raise RuntimeError(f"invalid benchmark predictions: {arm} Q{repeat}")
      model.predict = lambda inp, verbose=0, values=raw: values.copy()
      analyse_model(model, data, reference.copy(), str(folder), "benchmark_all_max",
                    id=ids, norm="max", save_conc=True, verbose=0,
                    image_dpi=[], create_plots=False)
      official_path = folder / "benchmark_all_max_concentration_errors.json"
      official = read(official_path)
      if official["norm"] != "max" or len(official["predicted"]) != 144:
        raise RuntimeError("wrong official benchmark output")
      results[f"Q{repeat}/{arm}"] = {
          "condition": CONDITION_NAMES[arm],
          "official_5met_MAE": official["total"]["abserror"]["mean"],
          "per_metabolite_MAE": {
              met: official[met]["abserror"]["mean"] for met in mi.METABOLITES
          },
          "official_JSON_sha256": sha(official_path),
      }
      tf.keras.backend.clear_session()
  write(out / "benchmark_completion.json", {
      "status": "CLEAN_OFF_COMPONENT_BLOCK_BENCHMARK_COMPLETE",
      "results": results,
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream replicate with two nested CAEQ repeats",
  })


def run_worker(out: Path, stage: str, arm: str | None = None, repeat: int | None = None) -> None:
  interpreter = [str(ROOT / "run-tfgpu.sh")] if stage in ("environment", "caeq", "evaluate") else [sys.executable]
  command = interpreter + [str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)]
  if arm is not None:
    command += ["--arm", arm]
  if repeat is not None:
    command += ["--repeat", str(repeat)]
  label = stage + (f"-Q{repeat}-{arm}" if arm else "")
  log_path = out / f"{label}.log"
  if log_path.exists():
    log_path = out / f"{label}-retry-{int(time.time())}.log"
  with log_path.open("x") as stream:
    child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(out / "status.json", {
        "status": "RUNNING", "stage": stage, "arm": arm, "repeat": repeat,
        "pipeline_pid": os.getpid(), "worker_pid": child.pid,
        "updated_unix": time.time(), "command": command, "log": str(log_path),
    })
    code = child.wait()
  if code:
    raise RuntimeError(f"{label} exited {code}; inspect {log_path}")


def run_block(out: Path) -> None:
  binding(out)
  write(out / "pipeline_launch.json", {
      "pid": os.getpid(), "started_unix": time.time(),
      "launch_sha256": sha(out / "launch.json"),
  })
  if not (out / "gan_completion.json").exists():
    run_worker(out, "gan")
  if not (out / "cfm_completion.json").exists():
    run_worker(out, "cfm-train")
  if not (out / "export_acceptance.json").exists():
    run_worker(out, "cfm-export")
  if not (out / "suite_export_acceptance.json").exists():
    run_worker(out, "export")
  if not (out / "tensorflow_environment.json").exists():
    run_worker(out, "environment")
  for repeat in (1, 2):
    for arm in CONDITIONS:
      if not (out / "CAEQ" / f"Q{repeat}" / arm / "completion.json").exists():
        run_worker(out, "caeq", arm, repeat)
  if not (out / "benchmark_completion.json").exists():
    run_worker(out, "evaluate")
  write(out / "status.json", {
      "status": "BLOCK_COMPLETE", "pipeline_pid": os.getpid(),
      "completed_unix": time.time(),
  })


def summarise(root: Path) -> None:
  rows = []
  for block_id in ("block01", "block02", "block03"):
    results = read(root / block_id / "benchmark_completion.json")["results"]
    for repeat in (1, 2):
      for arm in CONDITIONS:
        rows.append({"block": block_id, "repeat": repeat, "arm": arm,
                     **results[f"Q{repeat}/{arm}"]})
  conditions = {}
  for arm in CONDITIONS:
    block_values = []
    per_met = {met: [] for met in mi.METABOLITES}
    for block_id in ("block01", "block02", "block03"):
      selected = [row for row in rows if row["arm"] == arm and row["block"] == block_id]
      block_values.append(float(np.mean([row["official_5met_MAE"] for row in selected])))
      for met in mi.METABOLITES:
        per_met[met].append(float(np.mean([row["per_metabolite_MAE"][met] for row in selected])))
    conditions[arm] = {
        "name": CONDITION_NAMES[arm],
        "5met_MAE": {"block_means": block_values, "mean": float(np.mean(block_values)),
                      "sample_SD_ddof1": float(np.std(block_values, ddof=1))},
        "per_metabolite": {
            met: {"block_means": values, "mean": float(np.mean(values)),
                  "sample_SD_ddof1": float(np.std(values, ddof=1))}
            for met, values in per_met.items()
        },
    }
  write(root / "three_block_summary.json", {
      "status": "PASS",
      "protocol": "clean-OFF plus original noisy-ON; conditions 3-13",
      "training_blocks": 3,
      "independent_CycleGAN_trainings": 3,
      "independent_CFM_trainings": 3,
      "Q_repeats_per_block": 2,
      "benchmark_rows": 144,
      "replication_unit": "block mean after averaging two nested Q repeats",
      "conditions": conditions,
      "raw_results": rows,
  })


def queue(root: Path) -> None:
  for block_id in ("block01", "block02", "block03"):
    out = root / block_id
    complete = ((out / "status.json").is_file()
                and read(out / "status.json").get("status") == "BLOCK_COMPLETE")
    if complete:
      continue
    command = [sys.executable, str(Path(__file__).resolve()), "--stage", "run", "--output", str(out)]
    log_path = out / "pipeline.log"
    if log_path.exists():
      log_path = out / f"pipeline-retry-{int(time.time())}.log"
    with log_path.open("x") as stream:
      child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
      write(root / "queue_status.json", {"status": "RUNNING", "block": block_id,
            "queue_pid": os.getpid(), "worker_pid": child.pid, "log": str(log_path)})
      code = child.wait()
    if code:
      write(root / "queue_status.json", {"status": "FAILED", "block": block_id,
            "queue_pid": os.getpid(), "failed_unix": time.time(), "log": str(log_path)})
      raise RuntimeError(f"{block_id} failed; inspect {log_path}")
  summarise(root)
  write(root / "queue_status.json", {"status": "COMPLETE", "completed_unix": time.time()})


def self_test() -> None:
  assert len(CONDITIONS) == 11 and len(set(CONDITIONS)) == 11
  assert set(CONDITION_NAMES) == set(CONDITIONS)
  assert derived_seed(123, "white") == derived_seed(123, "white")
  assert derived_seed(123, "white") != derived_seed(123, "psd")
  print("clean-OFF component suite self-test PASS")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True,
                      choices=("freeze", "gan", "cfm-train", "cfm-export", "export",
                               "environment", "caeq", "evaluate", "run", "queue",
                               "summarise", "self-test"))
  parser.add_argument("--output", type=Path, default=ROOT / "outputs/cycle_gan_run/clean_off_component_suite_20261027_v2")
  parser.add_argument("--primary-block", type=Path)
  parser.add_argument("--arm", choices=CONDITIONS)
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()
  output = args.output.resolve()
  try:
    if args.stage == "freeze":
      if args.primary_block is None:
        raise ValueError("--primary-block is required")
      freeze(output, args.primary_block)
    elif args.stage == "gan":
      train_gan(output)
    elif args.stage == "cfm-train":
      train_cfm(output)
    elif args.stage == "cfm-export":
      export_cfm(output)
    elif args.stage == "export":
      export_suite(output)
    elif args.stage == "environment":
      matched.tf_environment(output)
    elif args.stage == "caeq":
      if args.arm is None or args.repeat is None:
        raise ValueError("--arm and --repeat are required")
      train_caeq(output, args.arm, args.repeat)
    elif args.stage == "evaluate":
      evaluate(output)
    elif args.stage == "run":
      run_block(output)
    elif args.stage == "queue":
      queue(output)
    elif args.stage == "summarise":
      summarise(output)
    elif args.stage == "self-test":
      self_test()
  except Exception:
    if output.exists():
      write(output / f"failure_{args.stage}.json", {
          "stage": args.stage, "pid": os.getpid(),
          "traceback": traceback.format_exc(), "failed_unix": time.time(),
      })
    raise
