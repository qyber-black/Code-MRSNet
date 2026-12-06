#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched 2x2 OFF/ON CycleGAN augmentation on paired MEGA-PRESS donors.

The four conditions are the existing noisy SIM control (S), OFF transfer only
(O), ON transfer only (N), and paired OFF+ON transfer (P).  Each block uses the
same 10,000 SIM identities, 8,000/2,000 membership, paired donor assignment,
CAEQ seeds and 144-acquisition benchmark as the frozen matched protocol.
Only O/N/P require new CAEQ fits; S reuses the exact completed A control.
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
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


PRIMARY_ROOT = ROOT / "outputs/cycle_gan_run/matched_fullband_mrsnet_20261014_v1"
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
ARMS = ("O", "N", "P")
CONDITION_NAMES = {
    "S": "SIM noisy OFF/ON",
    "O": "CycleGAN OFF transfer only",
    "N": "CycleGAN ON transfer only",
    "P": "CycleGAN paired OFF+ON transfer",
}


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


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def hardlink_or_copy(source: Path, destination: Path) -> str:
  destination.parent.mkdir(parents=True, exist_ok=True)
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


def _content_overlap(train: np.ndarray, validation: np.ndarray) -> int:
  train_ids = {hashlib.sha256(row.tobytes()).digest() for row in train}
  return sum(hashlib.sha256(row.tobytes()).digest() in train_ids for row in validation)


def _paired_donor_pool(donor_rows: list[dict]) -> tuple[dict[str, np.ndarray], list[dict]]:
  from mrsnet.generative_data import preprocess_csv_to_2ch

  from models.cyclegan import donor_convention, donor_pool

  paired_rows = [row for row in donor_rows if donor_pool.is_megapress(row)]
  donor_pool.check_paired(paired_rows)
  raw_on = np.empty((len(paired_rows), 2, 2048), dtype=np.float32)
  raw_off = np.empty_like(raw_on)
  phase = np.empty(len(paired_rows))
  inventory = []
  for position, row in enumerate(paired_rows):
    off_path = Path(row["source_path"])
    on_path = off_path.with_name("MP_EDIT_ON.csv")
    if not on_path.is_file() or sha(off_path) != row["OFF_file_sha256"]:
      raise RuntimeError(f"changed or incomplete paired donor: {off_path}")
    off = preprocess_csv_to_2ch(str(off_path), 2048, remove_water_peak=False)
    on = preprocess_csv_to_2ch(str(on_path), 2048, remove_water_peak=False)
    if off is None or on is None or off.shape != on.shape or off.shape != (2, 2048):
      raise RuntimeError(f"invalid paired donor spectra: {off_path.parent}")
    # The only donor phasing step: one zero-order phase per acquisition, from the OFF NAA and Cr singlets,
    # applied to OFF and ON alike (donor_convention.zero_order_phase; gated by donor_convention.phase_check).
    off, on, phase[position] = donor_convention.phase_pair(off, on)
    raw_off[position] = off
    raw_on[position] = on
    inventory.append({
        "paired_position": position,
        "mixed_inventory_index": int(row["inventory_index"]),
        "group": row["named_site_subject_group_candidate"],
        "role": row["role"],
        "OFF_path": str(off_path.resolve()),
        "ON_path": str(on_path.resolve()),
        "OFF_sha256": sha(off_path),
        "ON_sha256": sha(on_path),
        "zero_order_phase_deg": round(float(np.degrees(phase[position])), 4),
    })
  scaled_on, scaled_off, scale = mi.normalise_donor_pair(raw_on, raw_off)
  return {
      "raw_on": raw_on,
      "raw_off": raw_off,
      "scaled_on": scaled_on,
      "scaled_off": scaled_off,
      "input_scale": scale,
      "zero_order_phase_rad": phase,
  }, inventory


def freeze(out: Path, primary_block: Path) -> None:
  import torch

  out = out.resolve()
  primary_block = primary_block.resolve()
  if out.exists() or not out.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW block directory under outputs/")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required")
  primary_cfg = read(primary_block / "launch.json")
  for path, digest in primary_cfg["input_sha256"].items():
    if sha(path) != digest:
      raise RuntimeError(f"primary frozen input changed: {path}")
  if not (primary_block / "benchmark_completion.json").is_file():
    raise RuntimeError("completed noisy/noisy primary benchmark is required")

  block = copy.deepcopy(primary_cfg["block"])
  prep = Path(primary_cfg["paths"]["prep"])
  source_block = Path(primary_cfg["reuse_primary_block"])
  noisy_pair = prep / "noisy_native.npy"
  clean_pair = source_block / "clean_native.npy"
  donor_split = Path(primary_cfg["paths"]["donor_split"])
  donor_pool = prep / "donor_pool_engineering.npz"
  required = [
      primary_block / "launch.json",
      primary_block / "benchmark_completion.json",
      primary_block / "membership_labels.npz",
      primary_block / "benchmark_native.npz",
      primary_block / "banks/A_input.npy",
      primary_block / "banks/full_target.npy",
      primary_block / "banks/labels_sum.npy",
      primary_block / "Q1_initial_weights.json",
      primary_block / "Q2_initial_weights.json",
      noisy_pair,
      clean_pair,
      donor_split,
      donor_pool,
  ]
  missing = [str(path) for path in required if not path.is_file()]
  if missing:
    raise FileNotFoundError("missing frozen input: " + ", ".join(missing))

  out.mkdir(parents=True)
  banks = out / "banks"
  banks.mkdir()
  shutil.copyfile(primary_block / "membership_labels.npz", out / "membership_labels.npz")
  shutil.copyfile(primary_block / "benchmark_native.npz", out / "benchmark_native.npz")
  link_modes = {
      "S_input.npy": hardlink_or_copy(primary_block / "banks/A_input.npy", banks / "S_input.npy"),
      "full_target.npy": hardlink_or_copy(primary_block / "banks/full_target.npy", banks / "full_target.npy"),
      "labels_sum.npy": hardlink_or_copy(primary_block / "banks/labels_sum.npy", banks / "labels_sum.npy"),
  }

  donor_rows = list(csv.DictReader(donor_split.open(newline="")))
  donor, inventory = _paired_donor_pool(donor_rows)
  dti = np.array([i for i, row in enumerate(inventory) if row["role"] == "DONOR_TRAIN"], dtype=np.int64)
  dvi = np.array([i for i, row in enumerate(inventory) if row["role"] == "DONOR_VALIDATION"], dtype=np.int64)
  if not len(dti) or not len(dvi):
    raise RuntimeError("paired donor split is empty")
  train_groups = {inventory[i]["group"] for i in dti}
  validation_groups = {inventory[i]["group"] for i in dvi}
  if train_groups & validation_groups:
    raise RuntimeError("paired donor source group crosses train/validation")
  for lane in ("scaled_off", "scaled_on"):
    if _content_overlap(donor[lane][dti], donor[lane][dvi]):
      raise RuntimeError(f"paired donor {lane} content crosses train/validation")
  assignment = np.random.default_rng(int(block["donor_assignment_seed"])).choice(dti, size=10000)
  donor_path = out / "paired_donors.npz"
  np.savez(donor_path, **donor, train_indices=dti, validation_indices=dvi,
           assignment=assignment,
           mixed_inventory_indices=np.array([row["mixed_inventory_index"] for row in inventory]))
  manifest_path = out / "paired_donor_manifest.csv"
  with manifest_path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(inventory[0]))
    writer.writeheader()
    writer.writerows(inventory)

  with np.load(donor_pool) as mixed:
    np.testing.assert_array_equal(
        donor["raw_off"], mixed["raw_off"][[row["mixed_inventory_index"] for row in inventory]])
    np.testing.assert_allclose(
        donor["scaled_off"], mixed["scaled_off"][[row["mixed_inventory_index"] for row in inventory]],
        rtol=8*np.finfo(np.float32).eps, atol=8*np.finfo(np.float32).eps)

  base_options = copy.deepcopy(primary_cfg["GAN_options"])
  base_options.update({
      "sim_data": "noise",
      "seed": int(block["generator_seed"]),
      "n_epochs": 50,
      "batch_size": 8,
      "ckpt_dir": "",
      "plot_history_after_train": False,
      "resume": False,
      "save_epoch_freq": 10,
      "phantom_benchmark_path": "",
      "biggaba_root": "",
      "val_every": 1,
  })
  if (base_options.get("cyc_g_sim_to_exp_arch") != "resnet"
          or not base_options.get("cyc_d_spectral_norm")
          or not base_options.get("cyc_d_no_norm")
          or base_options.get("cyc_g_sim_to_exp_noise_cond")):
    raise RuntimeError("GAN architecture differs from adopted matched recipe")
  gan_options = {}
  for lane in ("OFF", "ON"):
    options = copy.deepcopy(base_options)
    options["mode"] = lane.lower()
    options["train_result"] = str(out / f"GAN_{lane}")
    gan_options[lane] = options

  code = [
      Path(__file__),
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/cyclegan_train_torch.py",
      ROOT / "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "mrsnet/gan_torch/cyclegan_1d.py",
      ROOT / "mrsnet/generative_data.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "mrsnet.py",
      ROOT / "run-tfgpu.sh",
  ]
  inputs = {str(path): sha(path) for path in required}
  for path in (out / "membership_labels.npz", out / "benchmark_native.npz",
               donor_path, manifest_path, banks / "S_input.npy",
               banks / "full_target.npy", banks / "labels_sum.npy"):
    inputs[str(path)] = sha(path)
  launch = {
      "status": "MATCHED_PAIRED_ON_BLOCK_FROZEN",
      "protocol_version": "matched-paired-on-2x2-v1-20261103",
      "authorization": "2026-11-03 user: 好的开始",
      "block": block,
      "conditions": CONDITION_NAMES,
      "new_CAEQ_conditions": list(ARMS),
      "reused_control": "S is the exact completed noisy/noisy A control from the primary block",
      "scope": "paired MEGA-PRESS donor OFF/ON; fixed-window augmentation effect; three new full-input arms; two nested CAEQ repeats",
      "interpretation_boundary": "fixed OFF-derived windows retain only 26.859% of NAA ON-basis energy; do not claim complete five-metabolite ON protection",
      "GAN_options": gan_options,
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
      "paired_donors": {
          "raw": len(inventory),
          "train": len(dti),
          "validation": len(dvi),
          "train_groups": len(train_groups),
          "validation_groups": len(validation_groups),
          "group_overlap": 0,
          "OFF_content_overlap": 0,
          "ON_content_overlap": 0,
          "normalisation": "one protected-region complex OFF maximum per measured ON/OFF pair",
          "same_assignment_for_OFF_and_ON": True,
      },
      "paths": {
          "prep": str(prep),
          "noisy_pair": str(noisy_pair),
          "clean_pair": str(clean_pair),
          "paired_donors": str(donor_path),
          "paired_donor_manifest": str(manifest_path),
          "source_manifest": primary_cfg["paths"]["source_manifest"],
          "donor_split": str(donor_split),
          "primary_control_block": str(primary_block),
      },
      "fixed_variables": [
          "10000 noisy simulated OFF/ON identities and labels",
          "8000/2000 membership",
          "source-group donor split filtered to paired MEGA-PRESS donors",
          "same paired donor assignment for OFF and ON",
          "0.5*HP33 donor texture within the fixed windows",
          "fixed epoch50 OFF and ON generators; no benchmark selection",
          "full-band complex OFF maximum for final CAEQ input",
          "CAEQ initialisation and shuffle seeds",
          "native 144 benchmark identities and references",
      ],
      "baseline_initial_weight_sha256": {
          f"Q{repeat}": read(primary_block / f"Q{repeat}_initial_weights.json")["sha256"]
          for repeat in (1, 2)
      },
      "baseline_benchmark_sha256": sha(primary_block / "benchmark_completion.json"),
      "link_modes": link_modes,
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
  print(f"[freeze] {block['id']} paired OFF/ON contract PASS: "
        f"donors {len(dti)}/{len(dvi)}", flush=True)


def train_gan(out: Path, lane: str) -> None:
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
  noisy = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
  with np.load(out / "membership_labels.npz") as membership:
    ti, vi = membership["train"], membership["validation"]
  with np.load(cfg["paths"]["paired_donors"]) as donors:
    dti, dvi = donors["train_indices"], donors["validation_indices"]
    ledger = {
        "manifest": cfg["paths"]["source_manifest"],
        "manifest_sha256": sha(cfg["paths"]["source_manifest"]),
        "paired_donor_manifest": cfg["paths"]["paired_donor_manifest"],
        "paired_donor_manifest_sha256": sha(cfg["paths"]["paired_donor_manifest"]),
        "block": cfg["block"]["id"],
        "lane": lane,
    }
    if lane == "OFF":
      data = mi.prepare_gan_off(
          noisy, ti, vi, donors["scaled_off"][dti], donors["scaled_off"][dvi], ledger)
    else:
      data = mi.prepare_gan_on(
          noisy, ti, vi,
          donors["scaled_on"][dti], donors["scaled_off"][dti],
          donors["scaled_on"][dvi], donors["scaled_off"][dvi], ledger)
  write(out / f"gan_{lane.lower()}_entry.json", {
      "status": f"FORMAL_GAN_{lane}_RUNNING",
      "pid": os.getpid(),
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

  def audited_step(model, *args, **kwargs):
    losses = original(model, *args, **kwargs)
    if not all(np.isfinite(float(value)) for value in losses.values()):
      raise RuntimeError(f"nonfinite {lane} GAN minibatch loss")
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
      print(f"[GAN-{lane}] epoch={model.current_epoch}/50 minibatches={steps[0]}", flush=True)
    return losses

  kwargs = {"matched_off": data} if lane == "OFF" else {"matched_on": data}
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
      "status": f"FORMAL_{lane}_G50_COMPLETE",
      "epochs": 50,
      "minibatches": steps[0],
      "checkpoint": str(epoch50),
      "checkpoint_sha256": sha(epoch50),
      "unified_G_sha256": sha(unified),
      "history_sha256": sha(history),
      "selection": "fixed epoch50; no benchmark-based selection",
  })


def _load_generator(out: Path, lane: str):
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import (
      _build_g_sim_to_exp, _load_model_config,
  )

  done = read(out / f"gan_{lane.lower()}_completion.json")
  checkpoint = Path(done["checkpoint"])
  if sha(checkpoint) != done["checkpoint_sha256"]:
    raise RuntimeError(f"changed {lane} checkpoint")
  payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
  if int(payload["epoch"]) != 50:
    raise RuntimeError(f"wrong fixed {lane} checkpoint epoch")
  spec = _load_model_config(out / f"GAN_{lane}", lane)
  generator = _build_g_sim_to_exp(spec).to("cuda")
  generator.load_state_dict(payload["model_state"]["G_sim_to_exp"])
  generator.eval()
  return generator, done


def build_pairs(base: np.ndarray, donor_on: np.ndarray, donor_off: np.ndarray,
                generated_on: np.ndarray, generated_off: np.ndarray) -> dict[str, np.ndarray]:
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass

  mi._pair(base)
  expected = (len(base), 2, base.shape[-1])
  for name, value in (("donor ON", donor_on), ("donor OFF", donor_off),
                      ("generated ON", generated_on), ("generated OFF", generated_off)):
    if value.shape != expected or value.dtype != np.float32 or not np.isfinite(value).all():
      raise ValueError(f"invalid {name}")
  mask = mi.protected_mask(base.shape[-1])
  with torch.no_grad():
    hp_on = _highpass(torch.from_numpy(np.ascontiguousarray(donor_on)), 33).numpy()
    hp_off = _highpass(torch.from_numpy(np.ascontiguousarray(donor_off)), 33).numpy()
  augmented_off = np.where(
      mask[None, None], base[:, 0] + np.float32(.5) * hp_off, generated_off)
  augmented_on = np.where(
      mask[None, None], base[:, 1] + np.float32(.5) * hp_on, generated_on)
  pairs = {arm: base.copy() for arm in ARMS}
  pairs["O"][:, 0] = augmented_off
  pairs["N"][:, 1] = augmented_on
  pairs["P"][:, 0] = augmented_off
  pairs["P"][:, 1] = augmented_on
  np.testing.assert_array_equal(pairs["O"][:, 0], pairs["P"][:, 0])
  np.testing.assert_array_equal(pairs["N"][:, 1], pairs["P"][:, 1])
  np.testing.assert_array_equal(pairs["O"][:, 1], base[:, 1])
  np.testing.assert_array_equal(pairs["N"][:, 0], base[:, 0])
  return pairs


def export_suite(out: Path) -> None:
  import torch

  cfg = binding(out)
  generator_off, done_off = _load_generator(out, "OFF")
  generator_on, done_on = _load_generator(out, "ON")
  base = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
  control = np.load(out / "banks/S_input.npy", mmap_mode="r")
  with np.load(cfg["paths"]["paired_donors"]) as donors:
    donor_on = donors["scaled_on"]
    donor_off = donors["scaled_off"]
    assignment = donors["assignment"]
    arrays = {
        arm: np.lib.format.open_memmap(
            out / "banks" / f"{arm}_input.npy", mode="w+", dtype="float32", shape=base.shape)
        for arm in ARMS
    }
    mask = mi.protected_mask(base.shape[-1])
    max_control_delta = 0.0
    max_off_identity = 0.0
    max_on_identity = 0.0
    for start in range(0, len(base), 64):
      stop = min(start + 64, len(base))
      ix = np.arange(start, stop)
      z = np.asarray(base[ix])
      scaled, scalar = mi.finalise_pair(z, mask, False)
      with torch.no_grad():
        generated_off = generator_off(
            torch.from_numpy(scaled[:, 0]).to("cuda")).cpu().numpy().astype(np.float32)
        generated_on = generator_on(
            torch.from_numpy(scaled[:, 1]).to("cuda")).cpu().numpy().astype(np.float32)
      generated_off = mi.restore_gan_acquisition(generated_off, scalar)
      generated_on = mi.restore_gan_acquisition(generated_on, scalar)
      pairs = build_pairs(
          z,
          np.ascontiguousarray(donor_on[assignment[ix]], dtype=np.float32),
          np.ascontiguousarray(donor_off[assignment[ix]], dtype=np.float32),
          generated_on, generated_off,
      )
      control_replay, _ = mi.finalise_mrsnet_pair(z, mask, False)
      control_replay = mi._mrsnet_order(control_replay)
      max_control_delta = max(max_control_delta,
                              float(np.max(np.abs(control_replay - control[ix]))))
      for arm in ARMS:
        final, _ = mi.finalise_mrsnet_pair(pairs[arm], mask, False)
        arrays[arm][ix] = mi._mrsnet_order(final)
      max_off_identity = max(max_off_identity, float(np.max(np.abs(
          pairs["O"][:, 0] - pairs["P"][:, 0]))))
      max_on_identity = max(max_on_identity, float(np.max(np.abs(
          pairs["N"][:, 1] - pairs["P"][:, 1]))))
      if start % 2048 == 0:
        print(f"[paired-export] {stop}/10000", flush=True)
  for array in arrays.values():
    array.flush()
  if max_control_delta != 0.0 or max_off_identity != 0.0 or max_on_identity != 0.0:
    raise AssertionError("paired construction identity check failed")
  artifact_hashes = {path.name: sha(path) for path in (out / "banks").iterdir()}
  write(out / "suite_export_acceptance.json", {
      "status": "MATCHED_PAIRED_ON_SUITE_EXPORT_ACCEPTED",
      "rows": len(base),
      "conditions": CONDITION_NAMES,
      "control_replay_max_difference": max_control_delta,
      "O_P_raw_OFF_max_difference": max_off_identity,
      "N_P_raw_ON_max_difference": max_on_identity,
      "same_paired_donor_assignment": True,
      "ROI_texture": "0.5*HP33 of the assigned paired donor acquisition",
      "final_normalisation": "full-band complex OFF maximum shared by OFF and ON",
      "OFF_checkpoint_sha256": done_off["checkpoint_sha256"],
      "ON_checkpoint_sha256": done_on["checkpoint_sha256"],
      "artifact_sha256": artifact_hashes,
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
      analyse_model(model, benchmark_input, reference.copy(), str(folder),
                    "benchmark_all_max", id=ids, norm="max", save_conc=True,
                    verbose=0, image_dpi=[], create_plots=False)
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
  primary = Path(cfg["paths"]["primary_control_block"])
  if sha(primary / "benchmark_completion.json") != cfg["baseline_benchmark_sha256"]:
    raise RuntimeError("reused SIM control benchmark changed")
  write(out / "benchmark_completion.json", {
      "status": "MATCHED_PAIRED_ON_BLOCK_BENCHMARK_COMPLETE",
      "results": results,
      "reused_control": {
          "source": str(primary / "benchmark_completion.json"),
          "condition": "Q1/A and Q2/A",
          "sha256": cfg["baseline_benchmark_sha256"],
      },
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream block with two nested CAEQ repeats",
  })


def run_worker(out: Path, stage: str, lane: str | None = None,
               arm: str | None = None, repeat: int | None = None) -> None:
  interpreter = [str(ROOT / "run-tfgpu.sh")] if stage in ("environment", "caeq", "evaluate") else [sys.executable]
  command = interpreter + [str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)]
  if lane is not None:
    command += ["--lane", lane]
  if arm is not None:
    command += ["--arm", arm]
  if repeat is not None:
    command += ["--repeat", str(repeat)]
  label = stage + (f"-{lane}" if lane else "") + (f"-Q{repeat}-{arm}" if arm else "")
  log_path = out / f"{label}.log"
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
  stages = [("gan", "OFF", None, None), ("gan", "ON", None, None),
            ("export", None, None, None)]
  stages += [("caeq", None, arm, repeat) for repeat in (1, 2) for arm in ARMS]
  stages += [("evaluate", None, None, None)]
  for stage, lane, arm, repeat in stages:
    run_worker(out, stage, lane=lane, arm=arm, repeat=repeat)
  write(out / "status.json", {
      "status": "BLOCK_COMPLETE",
      "pipeline_pid": os.getpid(),
      "completed_unix": time.time(),
  })


def summarise(root: Path) -> None:
  block_rows = []
  for block_id in ("block01", "block02", "block03"):
    out = root / block_id
    cfg = binding(out)
    current = read(out / "benchmark_completion.json")["results"]
    primary = read(Path(cfg["paths"]["primary_control_block"]) / "benchmark_completion.json")["results"]
    for arm in ("S", *ARMS):
      source_arm = "A" if arm == "S" else arm
      values = []
      per_metabolite = {metabolite: [] for metabolite in mi.METABOLITES}
      source = primary if arm == "S" else current
      for repeat in (1, 2):
        row = source[f"Q{repeat}/{source_arm}"]
        values.append(float(row["official_5met_MAE"]))
        for metabolite in mi.METABOLITES:
          per_metabolite[metabolite].append(float(row["per_metabolite_MAE"][metabolite]))
      block_rows.append({
          "block": block_id,
          "arm": arm,
          "condition": CONDITION_NAMES[arm],
          "Q_values": values,
          "block_mean_5met_MAE": float(np.mean(values)),
          "per_metabolite_block_mean": {
              metabolite: float(np.mean(values_met))
              for metabolite, values_met in per_metabolite.items()
          },
      })
  summary = {}
  for arm in ("S", *ARMS):
    rows = [row for row in block_rows if row["arm"] == arm]
    values = np.array([row["block_mean_5met_MAE"] for row in rows])
    summary[arm] = {
        "condition": CONDITION_NAMES[arm],
        "block_means": values.tolist(),
        "mean_5met_MAE": float(values.mean()),
        "sample_SD_across_blocks": float(values.std(ddof=1)),
        "per_metabolite": {},
    }
    for metabolite in mi.METABOLITES:
      met_values = np.array([
          row["per_metabolite_block_mean"][metabolite] for row in rows])
      summary[arm]["per_metabolite"][metabolite] = {
          "mean": float(met_values.mean()),
          "sample_SD_across_blocks": float(met_values.std(ddof=1)),
      }
  write(root / "three_block_summary.json", {
      "status": "MATCHED_PAIRED_ON_THREE_BLOCK_SUMMARY_COMPLETE",
      "headline": "official 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "replication_unit": "upstream block mean after averaging its two nested Q repeats",
      "normalisation": "official max",
      "block_rows": block_rows,
      "summary": summary,
      "interpretation_boundary": "fixed windows retain only 26.859% of NAA ON-basis energy",
  })
  write(root / "queue_status.json", {
      "status": "COMPLETE",
      "summary_sha256": sha(root / "three_block_summary.json"),
      "completed_unix": time.time(),
  })


def queue(root: Path) -> None:
  write(root / "queue_status.json", {
      "status": "RUNNING",
      "pid": os.getpid(),
      "started_unix": time.time(),
  })
  for block_id in ("block01", "block02", "block03"):
    out = root / block_id
    run_worker(out, "environment")
    run_block(out)
  summarise(root)


def self_test() -> None:
  rng = np.random.default_rng(20261103)
  base = rng.normal(size=(5, 2, 2, 2048)).astype(np.float32)
  donor_on = rng.normal(size=(5, 2, 2048)).astype(np.float32)
  donor_off = rng.normal(size=(5, 2, 2048)).astype(np.float32)
  generated_on = rng.normal(size=(5, 2, 2048)).astype(np.float32)
  generated_off = rng.normal(size=(5, 2, 2048)).astype(np.float32)
  pairs = build_pairs(base, donor_on, donor_off, generated_on, generated_off)
  np.testing.assert_array_equal(pairs["O"][:, 1], base[:, 1])
  np.testing.assert_array_equal(pairs["N"][:, 0], base[:, 0])
  np.testing.assert_array_equal(pairs["O"][:, 0], pairs["P"][:, 0])
  np.testing.assert_array_equal(pairs["N"][:, 1], pairs["P"][:, 1])
  for pair in pairs.values():
    final, scale = mi.finalise_mrsnet_pair(pair, mi.protected_mask(), False)
    if not np.isfinite(final).all() or not np.isfinite(scale).all():
      raise AssertionError("nonfinite self-test construction")
  print("[self-test] paired OFF/ON construction PASS")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=(
      "self-test", "freeze", "environment", "gan", "export", "caeq",
      "evaluate", "run", "queue", "summarise"))
  parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--primary-block", type=Path)
  parser.add_argument("--lane", choices=("OFF", "ON"))
  parser.add_argument("--arm", choices=ARMS)
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()
  output = args.output.resolve()
  try:
    if args.stage == "self-test":
      self_test()
    elif args.stage == "freeze":
      if args.primary_block is None:
        raise ValueError("--primary-block is required")
      freeze(output, args.primary_block)
    elif args.stage == "environment":
      matched.tf_environment(output)
    elif args.stage == "gan":
      if args.lane is None:
        raise ValueError("--lane is required")
      train_gan(output, args.lane)
    elif args.stage == "export":
      export_suite(output)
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
  except Exception:
    target = output if output.exists() and output.is_dir() else output.parent
    if target.exists():
      write(target / f"failure_{args.stage}_{int(time.time())}.json", {
          "stage": args.stage,
          "pid": os.getpid(),
          "traceback": traceback.format_exc(),
          "failed_unix": time.time(),
      })
    raise
