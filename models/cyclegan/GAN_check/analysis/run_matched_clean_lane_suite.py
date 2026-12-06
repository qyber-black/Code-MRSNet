#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched clean-lane OFF/ON CycleGAN suite.

The unchanged acquisition remains the production noisy SIM lane:

* O: clean OFF is augmented; noisy ON is unchanged.
* N: noisy OFF is unchanged; clean ON is augmented.
* P: O's native augmented OFF and N's native augmented ON are composed.
* J: one four-channel model augments a clean OFF/ON pair jointly.

The completed noisy/noisy SIM control S is reused exactly.  All final CAEQ
inputs use one full-band complex-OFF maximum shared by OFF and ON.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_matched_joint_paired_suite import (
    pack_pair,
    source_joint_config,
    unpack_pair,
)
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import (
    _content_overlap,
    _load_generator,
    _paired_donor_pool,
    hardlink_or_copy,
)
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


SOURCE_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/matched_clean_lane_on_20261107_v1"
ARMS = ("O", "N", "P", "J")
CONDITION_NAMES = {
    "S": "Noisy SIM OFF/ON",
    "O": "Clean-lane OFF transfer; noisy ON unchanged",
    "N": "Clean-lane ON transfer; noisy OFF unchanged",
    "P": "Independent clean-lane OFF+ON transfer",
    "J": "Joint four-channel clean-pair OFF/ON transfer",
}


def plain(value):
  if isinstance(value, dict):
    return {str(key): plain(item) for key, item in value.items()}
  if isinstance(value, (tuple, list)):
    return [plain(item) for item in value]
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, np.generic):
    return value.item()
  return value


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def binding(out: Path) -> dict:
  cfg = read(out / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in cfg[group].items():
      if sha(path) != digest:
        raise RuntimeError(f"frozen {group} changed: {path}")
  return cfg


def _write_mixed_base(destination: Path, off: np.ndarray, on: np.ndarray) -> None:
  if off.shape != on.shape or off.shape != (10000, 2, 2, 2048):
    raise ValueError("unexpected clean/noisy pair shapes")
  base = np.lib.format.open_memmap(
      destination, mode="w+", dtype="float32", shape=off.shape
  )
  for start in range(0, len(off), 128):
    stop = min(start + 128, len(off))
    base[start:stop, 0] = off[start:stop, 0]
    base[start:stop, 1] = on[start:stop, 1]
  base.flush()


def freeze_block(out: Path, source_block: Path) -> None:
  import csv
  import torch

  out = out.resolve()
  source_block = source_block.resolve()
  if out.exists() or not out.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW block directory under outputs/")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required before freezing formal block")

  source_launch_path = source_block / "launch.json"
  source_acceptance_path = source_block / "suite_export_acceptance.json"
  source_benchmark_path = source_block / "benchmark_completion.json"
  source_launch = read(source_launch_path)
  source_acceptance = read(source_acceptance_path)
  if source_acceptance["status"] != "MATCHED_PAIRED_ON_SUITE_EXPORT_ACCEPTED":
    raise RuntimeError("completed paired ON source suite is not accepted")
  if not source_benchmark_path.is_file():
    raise RuntimeError("completed paired ON benchmark is required")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in source_launch[group].items():
      if sha(path) != digest:
        raise RuntimeError(f"source paired suite binding changed: {path}")

  noisy_pair = Path(source_launch["paths"]["noisy_pair"])
  clean_pair = Path(source_launch["paths"]["clean_pair"])
  required = [
      source_launch_path,
      source_acceptance_path,
      source_benchmark_path,
      source_block / "membership_labels.npz",
      source_block / "benchmark_native.npz",
      source_block / "paired_donors.npz",
      source_block / "paired_donor_manifest.csv",
      source_block / "banks/S_input.npy",
      source_block / "banks/full_target.npy",
      source_block / "banks/labels_sum.npy",
      noisy_pair,
      clean_pair,
  ]
  missing = [str(path) for path in required if not path.is_file()]
  if missing:
    raise FileNotFoundError("missing frozen input: " + ", ".join(missing))

  out.mkdir(parents=True)
  banks = out / "banks"
  banks.mkdir()
  link_modes = {}
  for name in (
      "membership_labels.npz",
      "benchmark_native.npz",
      "paired_donors.npz",
      "paired_donor_manifest.csv",
  ):
    link_modes[name] = hardlink_or_copy(source_block / name, out / name)
  for name in ("S_input.npy", "full_target.npy", "labels_sum.npy"):
    link_modes[name] = hardlink_or_copy(source_block / "banks" / name, banks / name)

  clean = np.load(clean_pair, mmap_mode="r")
  noisy = np.load(noisy_pair, mmap_mode="r")
  if clean.shape != noisy.shape or clean.dtype != noisy.dtype or clean.dtype != np.float32:
    raise RuntimeError("clean/noisy source pair mismatch")
  clean_off_base = out / "base_cleanOFF_noisyON.npy"
  clean_on_base = out / "base_noisyOFF_cleanON.npy"
  _write_mixed_base(clean_off_base, clean, noisy)
  _write_mixed_base(clean_on_base, noisy, clean)
  off_base = np.load(clean_off_base, mmap_mode="r")
  on_base = np.load(clean_on_base, mmap_mode="r")
  np.testing.assert_array_equal(off_base[:, 0], clean[:, 0])
  np.testing.assert_array_equal(off_base[:, 1], noisy[:, 1])
  np.testing.assert_array_equal(on_base[:, 0], noisy[:, 0])
  np.testing.assert_array_equal(on_base[:, 1], clean[:, 1])

  with np.load(out / "paired_donors.npz") as donors:
    dti = np.asarray(donors["train_indices"], dtype=np.int64)
    dvi = np.asarray(donors["validation_indices"], dtype=np.int64)
    if len(dti) + len(dvi) != 420:
      raise RuntimeError("expected the same 420 paired MEGA-PRESS donors")
    if _content_overlap(donors["scaled_off"][dti], donors["scaled_off"][dvi]):
      raise RuntimeError("paired OFF donor content crosses train/validation")
    if _content_overlap(donors["scaled_on"][dti], donors["scaled_on"][dvi]):
      raise RuntimeError("paired ON donor content crosses train/validation")
  with (out / "paired_donor_manifest.csv").open(newline="") as stream:
    manifest_rows = list(csv.DictReader(stream))
  if len(manifest_rows) != 420:
    raise RuntimeError("paired donor manifest row count changed")

  gan_options = copy.deepcopy(source_launch["GAN_options"])
  for lane in ("OFF", "ON"):
    gan_options[lane]["train_result"] = str(out / f"GAN_{lane}")
    gan_options[lane]["seed"] = int(source_launch["block"]["generator_seed"])
    gan_options[lane]["n_epochs"] = 50
    gan_options[lane]["batch_size"] = 8
    gan_options[lane]["resume"] = False
    gan_options[lane]["phantom_benchmark_path"] = ""
    gan_options[lane]["biggaba_root"] = ""
  joint_config, source_config_hashes = source_joint_config(source_block)

  code = [
      Path(__file__),
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_paired_on_suite.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_joint_paired_suite.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
      ROOT / "models/cyclegan/cyclegan_train_torch.py",
      ROOT / "mrsnet/gan_torch/cyclegan_1d.py",
      ROOT / "mrsnet/generative_data.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "run-tfgpu.sh",
  ]
  input_paths = [
      *required,
      out / "membership_labels.npz",
      out / "benchmark_native.npz",
      out / "paired_donors.npz",
      out / "paired_donor_manifest.csv",
      banks / "S_input.npy",
      banks / "full_target.npy",
      banks / "labels_sum.npy",
      clean_off_base,
      clean_on_base,
  ]
  launch = {
      "status": "MATCHED_CLEAN_LANE_BLOCK_FROZEN",
      "protocol_version": "matched-clean-lane-off-on-v1-20261107",
      "authorization": "2026-11-07 user: 好的开始",
      "block": source_launch["block"],
      "conditions": CONDITION_NAMES,
      "new_CAEQ_conditions": list(ARMS),
      "reused_control": "S is the exact completed noisy/noisy SIM control",
      "base_matrix": {
          "S": "noisy OFF + noisy ON; unchanged",
          "O": "clean OFF + noisy ON before OFF augmentation",
          "N": "noisy OFF + clean ON before ON augmentation",
          "P": "O native augmented OFF + N native augmented ON",
          "J": "clean OFF + clean ON before joint four-channel augmentation",
      },
      "primary_endpoint": (
          "official max-normalised 5-met MAE on the fixed 144-acquisition phantom; "
          "report Cr/GABA/Gln/Glu/NAA"
      ),
      "prespecified_comparisons": [
          "O-S", "N-S", "P-S", "J-S", "P-O", "P-N", "J-O", "J-P",
          "P-O-N+S",
      ],
      "selection": "fixed generator epoch50; no phantom-based selection",
      "GAN_options": gan_options,
      "joint_config": joint_config,
      "CAEQ": source_launch["CAEQ"],
      "baseline_initial_weight_sha256": source_launch["baseline_initial_weight_sha256"],
      "baseline_benchmark_sha256": sha(source_benchmark_path),
      "fixed_variables": [
          "same 10000 SIM identities and concentration labels",
          "same 8000/2000 membership",
          "same 420 paired MEGA-PRESS donor pool, split and row assignment",
          "same generator seed and fixed epoch50 recipe",
          "same 0.5*HP33 paired donor ROI texture",
          "generated output used only outside the fixed windows",
          "same full-band complex OFF maximum shared by final OFF/ON input",
          "same CAEQ architecture, initialisation and shuffle seeds",
          "same native 144-acquisition benchmark and official max analysis",
      ],
      "interpretation_boundaries": [
          "clean is lane-specific for O and N, not an all-clean control",
          "P composes the exact native O OFF and N ON before final shared scaling",
          "fixed windows are OFF-derived and retain only 26.859% of NAA ON-basis energy",
      ],
      "paths": {
          "noisy_pair": str(noisy_pair),
          "clean_pair": str(clean_pair),
          "clean_off_base": str(clean_off_base),
          "clean_on_base": str(clean_on_base),
          "joint_clean_base": str(clean_pair),
          "paired_donors": str(out / "paired_donors.npz"),
          "paired_donor_manifest": str(out / "paired_donor_manifest.csv"),
          "primary_control_block": source_launch["paths"]["primary_control_block"],
          "source_paired_block": str(source_block),
      },
      "source_result_sha256": {
          str(source_launch_path): sha(source_launch_path),
          str(source_acceptance_path): sha(source_acceptance_path),
          str(source_benchmark_path): sha(source_benchmark_path),
          **source_config_hashes,
      },
      "link_modes": link_modes,
      "source_sha256": {str(path): sha(path) for path in code},
      "input_sha256": {str(path): sha(path) for path in dict.fromkeys(input_paths)},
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
  binding(out)
  print(
      f"[freeze] {out.name} clean-lane contract PASS: donors {len(dti)}/{len(dvi)}",
      flush=True,
  )


def freeze_all(root: Path, source_root: Path) -> None:
  root = root.resolve()
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW root under outputs/")
  root.mkdir(parents=True)
  try:
    for index in range(1, 4):
      freeze_block(root / f"block{index:02d}", source_root / f"block{index:02d}")
  except Exception:
    write(root / "freeze_failure.json", {
        "status": "FAILED_DURING_FREEZE",
        "traceback": traceback.format_exc(),
        "failed_unix": time.time(),
    })
    raise
  write(root / "queue_status.json", {
      "status": "FROZEN_NOT_STARTED",
      "blocks": 3,
      "conditions": CONDITION_NAMES,
      "created_unix": time.time(),
  })


def train_lane(out: Path, lane: str) -> None:
  import torch
  from mrsnet.gan_torch.cyclegan_1d import CycleGANTorch
  from models.cyclegan.cyclegan_train_torch import train_with_args

  lane = lane.upper()
  if lane not in ("OFF", "ON"):
    raise ValueError(lane)
  cfg = binding(out)
  torch.set_num_threads(2)
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False
  torch.backends.cudnn.benchmark = False
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required")
  base_path = cfg["paths"]["clean_off_base" if lane == "OFF" else "clean_on_base"]
  base = np.load(base_path, mmap_mode="r")
  with np.load(out / "membership_labels.npz") as membership:
    ti = np.asarray(membership["train"], dtype=np.int64)
    vi = np.asarray(membership["validation"], dtype=np.int64)
  with np.load(cfg["paths"]["paired_donors"]) as donors:
    dti = np.asarray(donors["train_indices"], dtype=np.int64)
    dvi = np.asarray(donors["validation_indices"], dtype=np.int64)
    ledger = {
        "paired_donor_manifest": cfg["paths"]["paired_donor_manifest"],
        "paired_donor_manifest_sha256": sha(cfg["paths"]["paired_donor_manifest"]),
        "base_path": base_path,
        "base_sha256": sha(base_path),
        "block": cfg["block"]["id"],
        "lane": lane,
        "manifest_sha256": sha(out / "membership_labels.npz"),
    }
    if lane == "OFF":
      data = mi.prepare_gan_off(
          base, ti, vi, donors["scaled_off"][dti], donors["scaled_off"][dvi], ledger
      )
      kwargs = {"matched_off": data}
    else:
      data = mi.prepare_gan_on(
          base,
          ti,
          vi,
          donors["scaled_on"][dti],
          donors["scaled_off"][dti],
          donors["scaled_on"][dvi],
          donors["scaled_off"][dvi],
          ledger,
      )
      kwargs = {"matched_on": data}
  write(out / f"gan_{lane.lower()}_entry.json", {
      "status": f"FORMAL_CLEAN_LANE_{lane}_GAN_RUNNING",
      "pid": os.getpid(),
      "base": base_path,
      "TRAIN": len(ti),
      "SIM_VALIDATION": len(vi),
      "donor_TRAIN": len(dti),
      "donor_VALIDATION": len(dvi),
      "seed": cfg["block"]["generator_seed"],
      "epochs": 50,
      "GPU": torch.cuda.get_device_name(0),
  })
  original = CycleGANTorch.train_step
  steps = [0]

  def audited_step(model, *args, **kwargs_step):
    losses = original(model, *args, **kwargs_step)
    if not all(np.isfinite(float(value)) for value in losses.values()):
      raise RuntimeError(f"nonfinite clean-lane {lane} GAN minibatch loss")
    steps[0] += 1
    if steps[0] == 1 or steps[0] % 50 == 0:
      write(out / "progress.json", {
          "stage": f"GAN_{lane}",
          "epoch": int(model.current_epoch),
          "minibatches_completed": steps[0],
          "minibatches_per_epoch": 1000,
          "epoch_budget": 50,
          "losses": {key: float(value) for key, value in losses.items()},
          "pid": os.getpid(),
          "updated_unix": time.time(),
      })
    return losses

  with patch.object(CycleGANTorch, "train_step", audited_step):
    train_with_args(SimpleNamespace(**cfg["GAN_options"][lane]), **kwargs)
  if steps[0] != 50000:
    raise RuntimeError(f"unexpected {lane} minibatch count: {steps[0]}")
  folder = out / f"GAN_{lane}"
  epoch50 = folder / "checkpoints" / f"{lane}_epoch050.pt"
  history = folder / f"{lane}_history.json"
  unified = folder / f"{lane}_EXP_G.pth"
  for path in (epoch50, history, unified):
    if not path.is_file():
      raise FileNotFoundError(path)
  write(out / f"gan_{lane.lower()}_completion.json", {
      "status": f"FORMAL_CLEAN_LANE_{lane}_G50_COMPLETE",
      "epochs": 50,
      "minibatches": steps[0],
      "checkpoint": str(epoch50),
      "checkpoint_sha256": sha(epoch50),
      "unified_G_sha256": sha(unified),
      "history_sha256": sha(history),
      "selection": "fixed epoch50; no benchmark-based selection",
  })


def joint_training_arrays(out: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  from mrsnet.generative_data import tile_to_target_np

  cfg = binding(out)
  base = np.load(cfg["paths"]["joint_clean_base"], mmap_mode="r")
  scaled, _ = mi.finalise_pair(np.asarray(base), mi.protected_mask(base.shape[-1]), False)
  sim = pack_pair(scaled)
  with np.load(out / "membership_labels.npz") as split:
    ti = np.asarray(split["train"], dtype=np.int64)
    vi = np.asarray(split["validation"], dtype=np.int64)
  with np.load(out / "paired_donors.npz") as donors:
    donor_pair = np.concatenate((donors["scaled_off"], donors["scaled_on"]), axis=1)
    dti = np.asarray(donors["train_indices"], dtype=np.int64)
    dvi = np.asarray(donors["validation_indices"], dtype=np.int64)
    real_train = tile_to_target_np(
        np.asarray(donor_pair[dti], dtype=np.float32), len(ti)
    )
    real_validation = np.asarray(donor_pair[dvi], dtype=np.float32)
  arrays = (sim[ti], real_train, sim[vi], real_validation)
  for array in arrays:
    if array.dtype != np.float32 or array.shape[1:] != (4, 2048):
      raise ValueError("invalid clean joint training array")
    if not np.isfinite(array).all():
      raise ValueError("nonfinite clean joint training array")
  return arrays


def train_joint(out: Path) -> None:
  import torch
  from mrsnet.gan_torch.cyclegan_1d import CycleGANConfig, CycleGANTorch, train_cyclegan_torch
  from mrsnet.generative_data import save_lane_weights_unified

  cfg = binding(out)
  torch.set_num_threads(2)
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False
  torch.backends.cudnn.benchmark = False
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required")
  sim_train, real_train, sim_validation, real_validation = joint_training_arrays(out)
  gan_dir = out / "GAN_PAIR"
  checkpoint_dir = gan_dir / "checkpoints"
  checkpoint_dir.mkdir(parents=True)
  write(out / "gan_pair_entry.json", {
      "status": "FORMAL_CLEAN_JOINT_PAIR_GAN_RUNNING",
      "pid": os.getpid(),
      "sim_train_shape": list(sim_train.shape),
      "real_train_shape": list(real_train.shape),
      "sim_validation_shape": list(sim_validation.shape),
      "real_validation_shape": list(real_validation.shape),
      "seed": cfg["block"]["generator_seed"],
      "epochs": 50,
      "selection": "fixed epoch50",
      "GPU": torch.cuda.get_device_name(0),
  })
  original = CycleGANTorch.train_step
  steps = [0]

  def audited_step(model, *args, **kwargs_step):
    losses = original(model, *args, **kwargs_step)
    if not all(np.isfinite(float(value)) for value in losses.values()):
      raise RuntimeError("nonfinite clean joint GAN minibatch loss")
    steps[0] += 1
    if steps[0] == 1 or steps[0] % 50 == 0:
      write(out / "progress.json", {
          "stage": "GAN_PAIR",
          "epoch": int(model.current_epoch),
          "minibatches_completed": steps[0],
          "minibatches_per_epoch": 1000,
          "epoch_budget": 50,
          "losses": {key: float(value) for key, value in losses.items()},
          "pid": os.getpid(),
          "updated_unix": time.time(),
      })
    return losses

  with patch.object(CycleGANTorch, "train_step", audited_step):
    model, history = train_cyclegan_torch(
        sim_train,
        real_train,
        epochs=50,
        batch_size=8,
        cfg=CycleGANConfig(**cfg["joint_config"]),
        out_dir=str(checkpoint_dir),
        checkpoint_prefix="PAIR",
        save_every=10,
        val_sim=sim_validation,
        val_exp=real_validation,
        val_every=1,
        val_batch_size=8,
        verbose=1,
        seed=int(cfg["block"]["generator_seed"]),
    )
  if steps[0] != 50000:
    raise RuntimeError(f"unexpected joint minibatch count: {steps[0]}")
  save_lane_weights_unified(model, str(gan_dir), "PAIR")
  history_path = gan_dir / "PAIR_history.json"
  history_path.write_text(json.dumps(history, indent=2) + "\n")
  epoch50 = checkpoint_dir / "PAIR_epoch050.pt"
  model_config = checkpoint_dir / "PAIR_model_config.json"
  for path in (epoch50, model_config, history_path, gan_dir / "PAIR_EXP_G.pth"):
    if not path.is_file():
      raise FileNotFoundError(path)
  write(out / "gan_pair_completion.json", {
      "status": "FORMAL_CLEAN_JOINT_PAIR_G50_COMPLETE",
      "epochs": 50,
      "minibatches": steps[0],
      "checkpoint": str(epoch50),
      "checkpoint_sha256": sha(epoch50),
      "model_config_sha256": sha(model_config),
      "history_sha256": sha(history_path),
      "unified_G_sha256": sha(gan_dir / "PAIR_EXP_G.pth"),
      "selection": "fixed epoch50; no benchmark-based selection",
  })


def load_joint_generator(out: Path):
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _build_g_sim_to_exp

  done = read(out / "gan_pair_completion.json")
  checkpoint = Path(done["checkpoint"])
  if sha(checkpoint) != done["checkpoint_sha256"]:
    raise RuntimeError("changed clean joint checkpoint")
  payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
  if int(payload["epoch"]) != 50:
    raise RuntimeError("clean joint export must use fixed epoch50")
  spec = payload["cfg"]
  if int(spec["in_channels"]) != 4 or int(spec["out_channels"]) != 4:
    raise RuntimeError("clean joint checkpoint is not four-channel")
  generator = _build_g_sim_to_exp(spec).to("cuda")
  generator.load_state_dict(payload["model_state"]["G_sim_to_exp"])
  generator.eval()
  return generator, done


def build_clean_lane_pairs(
    off_base: np.ndarray,
    on_base: np.ndarray,
    joint_base: np.ndarray,
    donor_on: np.ndarray,
    donor_off: np.ndarray,
    generated_on: np.ndarray,
    generated_off: np.ndarray,
    generated_joint: np.ndarray,
) -> dict[str, np.ndarray]:
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass

  for pair in (off_base, on_base, joint_base, generated_joint):
    mi._pair(pair)
  expected = (len(off_base), 2, off_base.shape[-1])
  for name, array in (
      ("donor ON", donor_on),
      ("donor OFF", donor_off),
      ("generated ON", generated_on),
      ("generated OFF", generated_off),
  ):
    if array.shape != expected or array.dtype != np.float32 or not np.isfinite(array).all():
      raise ValueError(f"invalid {name}")
  if on_base.shape != off_base.shape or joint_base.shape != off_base.shape:
    raise ValueError("clean-lane base shape mismatch")
  mask = mi.protected_mask(off_base.shape[-1])
  with torch.no_grad():
    hp_on = _highpass(torch.from_numpy(np.ascontiguousarray(donor_on)), 33).numpy()
    hp_off = _highpass(torch.from_numpy(np.ascontiguousarray(donor_off)), 33).numpy()
  augmented_off = np.where(
      mask[None, None], off_base[:, 0] + np.float32(0.5) * hp_off, generated_off
  )
  augmented_on = np.where(
      mask[None, None], on_base[:, 1] + np.float32(0.5) * hp_on, generated_on
  )
  joint_off = np.where(
      mask[None, None], joint_base[:, 0] + np.float32(0.5) * hp_off, generated_joint[:, 0]
  )
  joint_on = np.where(
      mask[None, None], joint_base[:, 1] + np.float32(0.5) * hp_on, generated_joint[:, 1]
  )
  pairs = {
      "O": off_base.copy(),
      "N": on_base.copy(),
      "P": joint_base.copy(),
      "J": joint_base.copy(),
  }
  pairs["O"][:, 0] = augmented_off
  pairs["N"][:, 1] = augmented_on
  pairs["P"][:, 0] = augmented_off
  pairs["P"][:, 1] = augmented_on
  pairs["J"][:, 0] = joint_off
  pairs["J"][:, 1] = joint_on
  np.testing.assert_array_equal(pairs["O"][:, 1], off_base[:, 1])
  np.testing.assert_array_equal(pairs["N"][:, 0], on_base[:, 0])
  np.testing.assert_array_equal(pairs["P"][:, 0], pairs["O"][:, 0])
  np.testing.assert_array_equal(pairs["P"][:, 1], pairs["N"][:, 1])
  return pairs


def export_suite(out: Path) -> None:
  import torch

  cfg = binding(out)
  generator_off, done_off = _load_generator(out, "OFF")
  generator_on, done_on = _load_generator(out, "ON")
  generator_joint, done_joint = load_joint_generator(out)
  off_base_all = np.load(cfg["paths"]["clean_off_base"], mmap_mode="r")
  on_base_all = np.load(cfg["paths"]["clean_on_base"], mmap_mode="r")
  joint_base_all = np.load(cfg["paths"]["joint_clean_base"], mmap_mode="r")
  if off_base_all.shape != on_base_all.shape or off_base_all.shape != joint_base_all.shape:
    raise RuntimeError("clean-lane export base mismatch")
  arrays = {
      arm: np.lib.format.open_memmap(
          out / "banks" / f"{arm}_input.npy",
          mode="w+",
          dtype="float32",
          shape=off_base_all.shape,
      )
      for arm in ARMS
  }
  raw_checks = {
      "O_noisy_ON_max_difference": 0.0,
      "N_noisy_OFF_max_difference": 0.0,
      "P_O_OFF_max_difference": 0.0,
      "P_N_ON_max_difference": 0.0,
      "J_ROI_formula_max_difference": 0.0,
  }
  mask = mi.protected_mask(off_base_all.shape[-1])
  with np.load(out / "paired_donors.npz") as donors:
    donor_on = np.asarray(donors["scaled_on"], dtype=np.float32)
    donor_off = np.asarray(donors["scaled_off"], dtype=np.float32)
    assignment = np.asarray(donors["assignment"], dtype=np.int64)
    for start in range(0, len(off_base_all), 64):
      stop = min(start + 64, len(off_base_all))
      indices = np.arange(start, stop)
      off_base = np.asarray(off_base_all[indices])
      on_base = np.asarray(on_base_all[indices])
      joint_base = np.asarray(joint_base_all[indices])
      scaled_off, scalar_off = mi.finalise_pair(off_base, mask, False)
      scaled_on, scalar_on = mi.finalise_pair(on_base, mask, False)
      scaled_joint, scalar_joint = mi.finalise_pair(joint_base, mask, False)
      with torch.no_grad():
        generated_off = generator_off(
            torch.from_numpy(scaled_off[:, 0]).to("cuda")
        ).cpu().numpy().astype(np.float32)
        generated_on = generator_on(
            torch.from_numpy(scaled_on[:, 1]).to("cuda")
        ).cpu().numpy().astype(np.float32)
        generated_joint_flat = generator_joint(
            torch.from_numpy(pack_pair(scaled_joint)).to("cuda")
        ).cpu().numpy().astype(np.float32)
      generated_off = mi.restore_gan_acquisition(generated_off, scalar_off)
      generated_on = mi.restore_gan_acquisition(generated_on, scalar_on)
      generated_joint = unpack_pair(generated_joint_flat) * scalar_joint[:, None, None, None]
      donor_on_rows = np.ascontiguousarray(donor_on[assignment[indices]])
      donor_off_rows = np.ascontiguousarray(donor_off[assignment[indices]])
      pairs = build_clean_lane_pairs(
          off_base,
          on_base,
          joint_base,
          donor_on_rows,
          donor_off_rows,
          generated_on,
          generated_off,
          generated_joint,
      )
      raw_checks["O_noisy_ON_max_difference"] = max(
          raw_checks["O_noisy_ON_max_difference"],
          float(np.max(np.abs(pairs["O"][:, 1] - off_base[:, 1]))),
      )
      raw_checks["N_noisy_OFF_max_difference"] = max(
          raw_checks["N_noisy_OFF_max_difference"],
          float(np.max(np.abs(pairs["N"][:, 0] - on_base[:, 0]))),
      )
      raw_checks["P_O_OFF_max_difference"] = max(
          raw_checks["P_O_OFF_max_difference"],
          float(np.max(np.abs(pairs["P"][:, 0] - pairs["O"][:, 0]))),
      )
      raw_checks["P_N_ON_max_difference"] = max(
          raw_checks["P_N_ON_max_difference"],
          float(np.max(np.abs(pairs["P"][:, 1] - pairs["N"][:, 1]))),
      )
      expected_joint_roi = joint_base.copy()
      from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass
      hp_off = _highpass(torch.from_numpy(donor_off_rows), 33).numpy()
      hp_on = _highpass(torch.from_numpy(donor_on_rows), 33).numpy()
      expected_joint_roi[:, 0] += np.float32(0.5) * hp_off
      expected_joint_roi[:, 1] += np.float32(0.5) * hp_on
      raw_checks["J_ROI_formula_max_difference"] = max(
          raw_checks["J_ROI_formula_max_difference"],
          float(np.max(np.abs(pairs["J"][..., mask] - expected_joint_roi[..., mask]))),
      )
      for arm in ARMS:
        final, _ = mi.finalise_mrsnet_pair(pairs[arm], mask, False)
        arrays[arm][indices] = mi._mrsnet_order(final)
      if start % 2048 == 0:
        print(f"[clean-lane-export] {stop}/10000", flush=True)
  for array in arrays.values():
    array.flush()
  if any(value != 0.0 for value in raw_checks.values()):
    raise AssertionError(f"clean-lane construction identity failed: {raw_checks}")
  final_off_max_error = {}
  for arm in ARMS:
    bank = np.load(out / "banks" / f"{arm}_input.npy", mmap_mode="r")
    canonical = np.asarray(bank[:, :, [1, 0], :])
    peak = np.hypot(canonical[:, 0, 0], canonical[:, 0, 1]).max(axis=1)
    final_off_max_error[arm] = float(np.max(np.abs(peak - 1.0)))
    if not np.allclose(peak, 1.0, rtol=2e-6, atol=2e-6):
      raise AssertionError(f"{arm} final OFF maximum is not one")
  artifacts = {path.name: sha(path) for path in (out / "banks").iterdir()}
  write(out / "suite_export_acceptance.json", {
      "status": "MATCHED_CLEAN_LANE_SUITE_EXPORT_ACCEPTED",
      "rows": len(off_base_all),
      "conditions": CONDITION_NAMES,
      "base_matrix": cfg["base_matrix"],
      "raw_identity_checks": raw_checks,
      "final_OFF_maximum_error": final_off_max_error,
      "same_paired_donor_assignment": True,
      "ROI_texture": "0.5*HP33 of assigned paired donor OFF/ON",
      "generated_region": "Non-ROI only",
      "final_normalisation": "full-band complex OFF maximum shared by OFF and ON",
      "OFF_checkpoint_sha256": done_off["checkpoint_sha256"],
      "ON_checkpoint_sha256": done_on["checkpoint_sha256"],
      "PAIR_checkpoint_sha256": done_joint["checkpoint_sha256"],
      "artifact_sha256": artifacts,
  })


def train_caeq(out: Path, arm: str, repeat: int) -> None:
  if arm not in ARMS:
    raise ValueError(arm)
  cfg = binding(out)
  matched.caeq(out, arm, repeat)
  actual = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
  expected = cfg["baseline_initial_weight_sha256"][f"Q{repeat}"]
  if actual != expected:
    raise RuntimeError(f"Q{repeat} initial weights differ from reused SIM control")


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
    for arm in ARMS:
      folder = out / "CAEQ" / f"Q{repeat}" / arm
      done = read(folder / "completion.json")
      if sha(folder / "model.keras") != done["model_sha256"]:
        raise RuntimeError(f"saved model changed: {arm} Q{repeat}")
      model = AutoencoderQuantifier.load(str(folder))
      raw = model.predict(benchmark_input, verbose=0)
      if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
        raise RuntimeError(f"invalid benchmark predictions: {arm} Q{repeat}")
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
        raise RuntimeError("wrong official benchmark output")
      results[f"Q{repeat}/{arm}"] = {
          "condition": CONDITION_NAMES[arm],
          "official_5met_MAE": official["total"]["abserror"]["mean"],
          "per_metabolite_MAE": {
              metabolite: official[metabolite]["abserror"]["mean"]
              for metabolite in mi.METABOLITES
          },
          "official_JSON_sha256": sha(official_path),
      }
      tf.keras.backend.clear_session()
  source = Path(cfg["paths"]["source_paired_block"])
  if sha(source / "benchmark_completion.json") != cfg["baseline_benchmark_sha256"]:
    raise RuntimeError("reused noisy SIM control benchmark changed")
  write(out / "benchmark_completion.json", {
      "status": "MATCHED_CLEAN_LANE_BLOCK_BENCHMARK_COMPLETE",
      "results": results,
      "reused_control": {
          "source": str(source / "benchmark_completion.json"),
          "condition": "S",
          "sha256": cfg["baseline_benchmark_sha256"],
      },
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream block with two nested CAEQ repeats",
  })


def run_worker(
    out: Path,
    stage: str,
    lane: str | None = None,
    arm: str | None = None,
    repeat: int | None = None,
) -> None:
  interpreter = (
      [str(ROOT / "run-tfgpu.sh")]
      if stage in ("environment", "caeq", "evaluate")
      else [sys.executable]
  )
  command = interpreter + [str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)]
  if lane is not None:
    command += ["--lane", lane]
  if arm is not None:
    command += ["--arm", arm]
  if repeat is not None:
    command += ["--repeat", str(repeat)]
  label = stage + (f"-{lane}" if lane else "") + (f"-Q{repeat}-{arm}" if arm else "")
  log_path = out / f"{label}.log"
  if log_path.exists():
    log_path = out / f"{label}-retry-{int(time.time())}.log"
  with log_path.open("x") as stream:
    child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(out / "status.json", {
        "status": "RUNNING",
        "stage": stage,
        "lane": lane,
        "arm": arm,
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
  for lane in ("OFF", "ON"):
    if not (out / f"gan_{lane.lower()}_completion.json").is_file():
      run_worker(out, "gan", lane=lane)
  if not (out / "gan_pair_completion.json").is_file():
    run_worker(out, "joint")
  if not (out / "suite_export_acceptance.json").is_file():
    run_worker(out, "export")
  if not (out / "tensorflow_environment.json").is_file():
    run_worker(out, "environment")
  for repeat in (1, 2):
    for arm in ARMS:
      if not (out / "CAEQ" / f"Q{repeat}" / arm / "completion.json").is_file():
        run_worker(out, "caeq", arm=arm, repeat=repeat)
  if not (out / "benchmark_completion.json").is_file():
    run_worker(out, "evaluate")
  write(out / "status.json", {
      "status": "BLOCK_COMPLETE",
      "pipeline_pid": os.getpid(),
      "completed_unix": time.time(),
  })


def _source_s_block(source_root: Path, block_id: str) -> tuple[float, dict[str, float]]:
  source_results = read(source_root / block_id / "benchmark_completion.json")["results"]
  values = []
  per_met = {metabolite: [] for metabolite in mi.METABOLITES}
  for repeat in (1, 2):
    row = source_results[f"Q{repeat}/S"]
    values.append(float(row["official_5met_MAE"]))
    for metabolite in mi.METABOLITES:
      per_met[metabolite].append(float(row["per_metabolite_MAE"][metabolite]))
  return float(np.mean(values)), {
      metabolite: float(np.mean(met_values)) for metabolite, met_values in per_met.items()
  }


def summarise(root: Path, source_root: Path) -> None:
  block_rows = []
  for index in range(1, 4):
    block_id = f"block{index:02d}"
    block = root / block_id
    binding(block)
    results = read(block / "benchmark_completion.json")["results"]
    s_value, s_met = _source_s_block(source_root, block_id)
    block_rows.append({
        "block": block_id,
        "arm": "S",
        "condition": CONDITION_NAMES["S"],
        "Q_values": "reused source block mean",
        "block_mean_5met_MAE": s_value,
        "per_metabolite_block_mean": s_met,
    })
    for arm in ARMS:
      values = [float(results[f"Q{repeat}/{arm}"]["official_5met_MAE"]) for repeat in (1, 2)]
      per_met = {
          metabolite: [
              float(results[f"Q{repeat}/{arm}"]["per_metabolite_MAE"][metabolite])
              for repeat in (1, 2)
          ]
          for metabolite in mi.METABOLITES
      }
      block_rows.append({
          "block": block_id,
          "arm": arm,
          "condition": CONDITION_NAMES[arm],
          "Q_values": values,
          "block_mean_5met_MAE": float(np.mean(values)),
          "per_metabolite_block_mean": {
              metabolite: float(np.mean(met_values))
              for metabolite, met_values in per_met.items()
          },
      })
  summary = {}
  for arm in ("S", *ARMS):
    rows = [row for row in block_rows if row["arm"] == arm]
    values = np.asarray([row["block_mean_5met_MAE"] for row in rows])
    summary[arm] = {
        "condition": CONDITION_NAMES[arm],
        "block_means": values.tolist(),
        "mean_5met_MAE": float(values.mean()),
        "sample_SD_across_blocks": float(values.std(ddof=1)),
        "per_metabolite": {},
    }
    for metabolite in mi.METABOLITES:
      met_values = np.asarray([
          row["per_metabolite_block_mean"][metabolite] for row in rows
      ])
      summary[arm]["per_metabolite"][metabolite] = {
          "block_means": met_values.tolist(),
          "mean": float(met_values.mean()),
          "sample_SD_across_blocks": float(met_values.std(ddof=1)),
      }

  def contrast(name: str, weights: dict[str, float]) -> dict:
    arm_values = {
        arm: np.asarray(summary[arm]["block_means"], dtype=np.float64) for arm in weights
    }
    values = sum(weight * arm_values[arm] for arm, weight in weights.items())
    result = {
        "weights": weights,
        "block_values": values.tolist(),
        "mean": float(values.mean()),
        "sample_SD_across_blocks": float(values.std(ddof=1)),
        "per_metabolite": {},
    }
    for metabolite in mi.METABOLITES:
      met_values = sum(
          weight * np.asarray(
              summary[arm]["per_metabolite"][metabolite]["block_means"],
              dtype=np.float64,
          )
          for arm, weight in weights.items()
      )
      result["per_metabolite"][metabolite] = {
          "block_values": met_values.tolist(),
          "mean": float(met_values.mean()),
          "sample_SD_across_blocks": float(met_values.std(ddof=1)),
      }
    return result

  comparisons = {
      "O-S": contrast("O-S", {"O": 1.0, "S": -1.0}),
      "N-S": contrast("N-S", {"N": 1.0, "S": -1.0}),
      "P-S": contrast("P-S", {"P": 1.0, "S": -1.0}),
      "J-S": contrast("J-S", {"J": 1.0, "S": -1.0}),
      "P-O": contrast("P-O", {"P": 1.0, "O": -1.0}),
      "P-N": contrast("P-N", {"P": 1.0, "N": -1.0}),
      "J-O": contrast("J-O", {"J": 1.0, "O": -1.0}),
      "J-P": contrast("J-P", {"J": 1.0, "P": -1.0}),
      "P-O-N+S": contrast(
          "P-O-N+S", {"P": 1.0, "O": -1.0, "N": -1.0, "S": 1.0}
      ),
  }
  write(root / "three_block_summary.json", {
      "status": "MATCHED_CLEAN_LANE_THREE_BLOCK_SUMMARY_COMPLETE",
      "headline": "official 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "normalisation": "official max",
      "replication_unit": "upstream block mean after two nested CAEQ repeats",
      "base_matrix": read(root / "block01" / "launch.json")["base_matrix"],
      "block_rows": block_rows,
      "summary": summary,
      "comparisons": comparisons,
      "interpretation_boundary": (
          "descriptive three-block comparisons; S is the exact reused noisy/noisy control"
      ),
  })
  write(root / "queue_status.json", {
      "status": "COMPLETE",
      "summary_sha256": sha(root / "three_block_summary.json"),
      "completed_unix": time.time(),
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
  except Exception as error:
    write(root / "failure.json", {
        "status": "FAILED",
        "error": repr(error),
        "traceback": traceback.format_exc(),
        "failed_unix": time.time(),
    })
    write(root / "queue_status.json", {
        "status": "FAILED",
        "error": repr(error),
        "failed_unix": time.time(),
    })
    raise


def self_test() -> None:
  rng = np.random.default_rng(20261107)
  noisy = rng.normal(size=(4, 2, 2, 2048)).astype(np.float32)
  clean = rng.normal(size=(4, 2, 2, 2048)).astype(np.float32)
  donor_on = rng.normal(size=(4, 2, 2048)).astype(np.float32)
  donor_off = rng.normal(size=(4, 2, 2048)).astype(np.float32)
  generated_on = rng.normal(size=(4, 2, 2048)).astype(np.float32)
  generated_off = rng.normal(size=(4, 2, 2048)).astype(np.float32)
  generated_joint = rng.normal(size=(4, 2, 2, 2048)).astype(np.float32)
  off_base = clean.copy()
  off_base[:, 1] = noisy[:, 1]
  on_base = clean.copy()
  on_base[:, 0] = noisy[:, 0]
  pairs = build_clean_lane_pairs(
      off_base,
      on_base,
      clean,
      donor_on,
      donor_off,
      generated_on,
      generated_off,
      generated_joint,
  )
  np.testing.assert_array_equal(pairs["O"][:, 1], noisy[:, 1])
  np.testing.assert_array_equal(pairs["N"][:, 0], noisy[:, 0])
  np.testing.assert_array_equal(pairs["P"][:, 0], pairs["O"][:, 0])
  np.testing.assert_array_equal(pairs["P"][:, 1], pairs["N"][:, 1])
  for pair in pairs.values():
    final, _ = mi.finalise_mrsnet_pair(pair, mi.protected_mask(), False)
    if not np.isfinite(final).all():
      raise AssertionError("nonfinite clean-lane self-test output")
  print("matched clean-lane suite self-test PASS")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--stage",
      required=True,
      choices=(
          "self-test", "freeze", "queue", "gan", "joint", "export",
          "environment", "caeq", "evaluate", "summary",
      ),
  )
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
  parser.add_argument("--output", type=Path)
  parser.add_argument("--lane", choices=("OFF", "ON"))
  parser.add_argument("--arm", choices=ARMS)
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()
  if args.stage == "self-test":
    self_test()
  elif args.stage == "freeze":
    freeze_all(args.root, args.source_root)
  elif args.stage == "queue":
    queue(args.root, args.source_root)
  elif args.stage == "summary":
    summarise(args.root, args.source_root)
  else:
    if args.output is None:
      parser.error("--output is required for worker stages")
    out = args.output.resolve()
    if args.stage == "gan":
      if args.lane is None:
        parser.error("--lane is required for gan")
      train_lane(out, args.lane)
    elif args.stage == "joint":
      train_joint(out)
    elif args.stage == "export":
      export_suite(out)
    elif args.stage == "environment":
      matched.tf_environment(out)
    elif args.stage == "caeq":
      if args.arm is None or args.repeat is None:
        parser.error("--arm and --repeat are required for caeq")
      train_caeq(out, args.arm, args.repeat)
    elif args.stage == "evaluate":
      evaluate(out)


if __name__ == "__main__":
  main()
