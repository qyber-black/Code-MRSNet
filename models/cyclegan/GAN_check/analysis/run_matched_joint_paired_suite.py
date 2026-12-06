#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched joint OFF/ON CycleGAN follow-up to the completed S/O/N/P suite.

One four-channel CycleGAN receives and generates a complete paired acquisition
in channel order [OFF real, OFF imaginary, ON real, ON imaginary].  Everything
else is inherited from the accepted paired-ON experiment: SIM identities,
memberships, paired MEGA-PRESS donors and assignments, ROI texture, fixed epoch
50, CAEQ seeds, full-band complex-OFF final scaling and the 144-acquisition
benchmark.  The only new downstream condition is Joint-Pair (J).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import (
    build_pairs,
    hardlink_or_copy,
)
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import (
    sha,
    write,
)


SOURCE_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/matched_joint_paired_on_20261106_v1"
ARM = "J"
CONDITION = "Joint four-channel OFF/ON CycleGAN transfer"


def read(path: str | Path) -> dict:
  return json.loads(Path(path).read_text())


def plain(value):
  if isinstance(value, dict):
    return {str(key): plain(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [plain(item) for item in value]
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, np.generic):
    return value.item()
  return value


def binding(out: Path) -> dict:
  cfg = read(out / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in cfg[group].items():
      if sha(path) != digest:
        raise RuntimeError(f"frozen {group} changed: {path}")
  return cfg


def pack_pair(pair: np.ndarray) -> np.ndarray:
  """[N, OFF/ON, real/imag, L] -> [N, 4, L]."""
  mi._pair(pair)
  return np.ascontiguousarray(pair.reshape(len(pair), 4, pair.shape[-1]))


def unpack_pair(array: np.ndarray) -> np.ndarray:
  """[N, 4, L] -> [N, OFF/ON, real/imag, L]."""
  if (not isinstance(array, np.ndarray) or array.ndim != 3 or array.shape[1] != 4
          or array.dtype != np.float32 or not np.isfinite(array).all()):
    raise ValueError("invalid joint generator array")
  pair = np.ascontiguousarray(array.reshape(len(array), 2, 2, array.shape[-1]))
  mi._pair(pair)
  return pair


def source_joint_config(source_block: Path) -> tuple[dict, dict[str, str]]:
  off_path = source_block / "GAN_OFF/checkpoints/OFF_model_config.json"
  on_path = source_block / "GAN_ON/checkpoints/ON_model_config.json"
  off = read(off_path)
  on = read(on_path)
  if off != on:
    raise RuntimeError("source OFF and ON CycleGAN configurations differ")
  joint = copy.deepcopy(off)
  joint["in_channels"] = 4
  joint["out_channels"] = 4
  if (joint["g_sim_to_exp_arch"] != "resnet"
          or joint["exp_discriminator_view"] != "roi_mask"
          or not joint["roi_noise_inject"]
          or float(joint["roi_noise_alpha"]) != 0.5
          or int(joint["g_steps"]) != 2):
    raise RuntimeError("source configuration is not the accepted paired recipe")
  return joint, {str(off_path): sha(off_path), str(on_path): sha(on_path)}


def _assert_source_file(source_launch: dict, path: Path) -> None:
  expected = source_launch["input_sha256"].get(str(path))
  if expected is None:
    expected = source_launch["input_sha256"].get(str(path.resolve()))
  if expected is None or sha(path) != expected:
    raise RuntimeError(f"source input is absent from or differs from frozen launch: {path}")


def freeze_block(out: Path, source_block: Path) -> None:
  import torch

  out = out.resolve()
  source_block = source_block.resolve()
  if out.exists() or not out.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW block directory under outputs/")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required before freezing formal block")
  source_launch_path = source_block / "launch.json"
  source_acceptance_path = source_block / "suite_export_acceptance.json"
  source_launch = read(source_launch_path)
  source_acceptance = read(source_acceptance_path)
  if source_acceptance["status"] != "MATCHED_PAIRED_ON_SUITE_EXPORT_ACCEPTED":
    raise RuntimeError("source paired suite is not accepted")

  source_required = [
      source_block / "membership_labels.npz",
      source_block / "benchmark_native.npz",
      source_block / "paired_donors.npz",
      source_block / "paired_donor_manifest.csv",
      source_block / "banks/full_target.npy",
      source_block / "banks/labels_sum.npy",
      source_block / "Q1_initial_weights.json",
      source_block / "Q2_initial_weights.json",
      Path(source_launch["paths"]["noisy_pair"]),
      Path(source_launch["paths"]["clean_pair"]),
  ]
  for path in source_required[:4]:
    _assert_source_file(source_launch, path)
  for path in source_required[4:6]:
    expected = source_acceptance["artifact_sha256"].get(path.name)
    if expected is None or sha(path) != expected:
      raise RuntimeError(f"changed source bank: {path}")
  for path in source_required[6:]:
    if not path.is_file():
      raise FileNotFoundError(path)

  joint_config, source_config_hashes = source_joint_config(source_block)
  out.mkdir(parents=True)
  banks = out / "banks"
  banks.mkdir()
  link_modes = {}
  for name in ("membership_labels.npz", "benchmark_native.npz",
               "paired_donors.npz", "paired_donor_manifest.csv"):
    link_modes[name] = hardlink_or_copy(source_block / name, out / name)
  for name in ("full_target.npy", "labels_sum.npy"):
    link_modes[name] = hardlink_or_copy(source_block / "banks" / name, banks / name)

  code = [
      Path(__file__),
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_paired_on_suite.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
      ROOT / "mrsnet/gan_torch/cyclegan_1d.py",
      ROOT / "mrsnet/generative_data.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "run-tfgpu.sh",
  ]
  input_paths = [
      source_launch_path,
      source_acceptance_path,
      *source_required,
      out / "membership_labels.npz",
      out / "benchmark_native.npz",
      out / "paired_donors.npz",
      out / "paired_donor_manifest.csv",
      banks / "full_target.npy",
      banks / "labels_sum.npy",
  ]
  launch = {
      "status": "MATCHED_JOINT_PAIRED_BLOCK_FROZEN",
      "protocol_version": "matched-joint-paired-off-on-v1-20261106",
      "authorization": "2026-11-06 user: 好的开始",
      "block": source_launch["block"],
      "condition": {ARM: CONDITION},
      "source_paired_block": str(source_block),
      "scope": (
          "one joint four-channel CycleGAN; paired MEGA-PRESS donors; "
          "same protected construction and full-spectrum CAEQ input"
      ),
      "primary_endpoint": (
          "official max-normalised 5-met MAE on the fixed 144-acquisition phantom; "
          "report Cr/GABA/Gln/Glu/NAA"
      ),
      "prespecified_comparisons": ["J-O", "J-P", "J-S"],
      "selection": "fixed epoch50; no phantom or paired-diagnostic checkpoint selection",
      "joint_representation": (
          "direct four channels [OFF real, OFF imaginary, ON real, ON imaginary]"
      ),
      "joint_config": joint_config,
      "fixed_variables": [
          "10000 noisy simulated paired identities and labels",
          "8000/2000 SIM membership",
          "same paired MEGA-PRESS donor pool, source-group split and assignment",
          "same generator seed and accepted G50 hyperparameters",
          "same 0.5*HP33 paired donor ROI texture",
          "generated output used only outside the fixed windows",
          "same full-band complex OFF maximum shared by final OFF/ON input",
          "same CAEQ architecture, initialisation and shuffle seeds",
          "same native 144-acquisition benchmark and official max analysis",
      ],
      "changed_variable": (
          "one four-channel generator/discriminator replaces separate two-channel OFF and ON models"
      ),
      "interpretation_boundaries": [
          "fixed windows are OFF-derived and retain only 26.859% of NAA ON-basis energy",
          "paired spectral diagnostics are mechanism checks, not downstream efficacy",
          "the joint architecture is direct paired-channel generation, not shared/difference coordinates",
      ],
      "paths": {
          "noisy_pair": source_launch["paths"]["noisy_pair"],
          "clean_pair": source_launch["paths"]["clean_pair"],
          "paired_donors": str(out / "paired_donors.npz"),
          "paired_donor_manifest": str(out / "paired_donor_manifest.csv"),
          "source_manifest": source_launch["paths"]["source_manifest"],
          "primary_control_block": source_launch["paths"]["primary_control_block"],
      },
      "CAEQ": source_launch["CAEQ"],
      "baseline_initial_weight_sha256": source_launch["baseline_initial_weight_sha256"],
      "source_result_sha256": {
          str(source_launch_path): sha(source_launch_path),
          str(source_acceptance_path): sha(source_acceptance_path),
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
  print(f"[freeze] {out.name} joint-pair contract PASS", flush=True)


def freeze_all(root: Path, source_root: Path) -> None:
  root = root.resolve()
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW root under outputs/")
  root.mkdir(parents=True)
  for index in range(1, 4):
    freeze_block(root / f"block{index:02d}", source_root / f"block{index:02d}")
  write(root / "queue_status.json", {
      "status": "FROZEN_NOT_STARTED",
      "blocks": 3,
      "condition": CONDITION,
      "created_unix": time.time(),
  })


def training_arrays(out: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  from mrsnet.generative_data import tile_to_target_np

  cfg = binding(out)
  base = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
  scaled, _ = mi.finalise_pair(np.asarray(base), mi.protected_mask(base.shape[-1]), False)
  sim = pack_pair(scaled)
  with np.load(out / "membership_labels.npz") as split:
    train_indices = np.asarray(split["train"], dtype=np.int64)
    validation_indices = np.asarray(split["validation"], dtype=np.int64)
  with np.load(out / "paired_donors.npz") as donors:
    donor_pair = np.concatenate((donors["scaled_off"], donors["scaled_on"]), axis=1)
    donor_train = np.asarray(donors["train_indices"], dtype=np.int64)
    donor_validation = np.asarray(donors["validation_indices"], dtype=np.int64)
    real_train = tile_to_target_np(
        np.asarray(donor_pair[donor_train], dtype=np.float32), len(train_indices)
    )
    real_validation = np.asarray(donor_pair[donor_validation], dtype=np.float32)
  arrays = (sim[train_indices], real_train, sim[validation_indices], real_validation)
  for array in arrays:
    if array.dtype != np.float32 or array.shape[1:] != (4, 2048) or not np.isfinite(array).all():
      raise ValueError("invalid formal joint training array")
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
  sim_train, real_train, sim_validation, real_validation = training_arrays(out)
  gan_dir = out / "GAN_PAIR"
  checkpoint_dir = gan_dir / "checkpoints"
  checkpoint_dir.mkdir(parents=True)
  write(out / "gan_pair_entry.json", {
      "status": "FORMAL_JOINT_PAIR_GAN_RUNNING",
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

  def audited_step(model, *args, **kwargs):
    losses = original(model, *args, **kwargs)
    if not all(np.isfinite(float(value)) for value in losses.values()):
      raise RuntimeError("nonfinite joint GAN minibatch loss")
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

  joint_config = CycleGANConfig(**cfg["joint_config"])
  with patch.object(CycleGANTorch, "train_step", audited_step):
    model, history = train_cyclegan_torch(
        sim_train,
        real_train,
        epochs=50,
        batch_size=8,
        cfg=joint_config,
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
      "status": "FORMAL_JOINT_PAIR_G50_COMPLETE",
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
    raise RuntimeError("changed joint checkpoint")
  payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
  if int(payload["epoch"]) != 50:
    raise RuntimeError("joint export must use fixed epoch50")
  model_config = payload["cfg"]
  if int(model_config["in_channels"]) != 4 or int(model_config["out_channels"]) != 4:
    raise RuntimeError("joint checkpoint is not four-channel")
  generator = _build_g_sim_to_exp(model_config).to("cuda")
  generator.load_state_dict(payload["model_state"]["G_sim_to_exp"])
  generator.eval()
  return generator, done


def export_joint(out: Path) -> None:
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass

  cfg = binding(out)
  generator, done = load_joint_generator(out)
  base = np.load(cfg["paths"]["noisy_pair"], mmap_mode="r")
  mask = mi.protected_mask(base.shape[-1])
  output = np.lib.format.open_memmap(
      out / "banks/J_input.npy", mode="w+", dtype="float32", shape=base.shape
  )
  max_roi_formula_error = 0.0
  with np.load(out / "paired_donors.npz") as donors:
    donor_off = np.asarray(donors["scaled_off"], dtype=np.float32)
    donor_on = np.asarray(donors["scaled_on"], dtype=np.float32)
    assignment = np.asarray(donors["assignment"], dtype=np.int64)
    for start in range(0, len(base), 64):
      stop = min(start + 64, len(base))
      indices = np.arange(start, stop)
      native = np.asarray(base[indices])
      scaled, scalar = mi.finalise_pair(native, mask, False)
      with torch.no_grad():
        generated = generator(
            torch.from_numpy(pack_pair(scaled)).to("cuda")
        ).cpu().numpy().astype(np.float32)
      generated_pair = unpack_pair(generated) * scalar[:, None, None, None]
      built = build_pairs(
          native,
          np.ascontiguousarray(donor_on[assignment[indices]]),
          np.ascontiguousarray(donor_off[assignment[indices]]),
          generated_pair[:, 1],
          generated_pair[:, 0],
      )["P"]
      with torch.no_grad():
        hp_off = _highpass(
            torch.from_numpy(np.ascontiguousarray(donor_off[assignment[indices]])), 33
        ).numpy()
        hp_on = _highpass(
            torch.from_numpy(np.ascontiguousarray(donor_on[assignment[indices]])), 33
        ).numpy()
      expected_roi = native.copy()
      expected_roi[:, 0] += np.float32(0.5) * hp_off
      expected_roi[:, 1] += np.float32(0.5) * hp_on
      max_roi_formula_error = max(
          max_roi_formula_error,
          float(np.max(np.abs(built[..., mask] - expected_roi[..., mask]))),
      )
      final, _ = mi.finalise_mrsnet_pair(built, mask, False)
      output[indices] = mi._mrsnet_order(final)
      if start % 2048 == 0:
        print(f"[joint-export] {stop}/10000", flush=True)
  output.flush()
  if max_roi_formula_error != 0.0:
    raise AssertionError(f"joint ROI construction mismatch: {max_roi_formula_error}")
  final_bank = np.load(out / "banks/J_input.npy", mmap_mode="r")
  canonical = np.asarray(final_bank[:, :, [1, 0], :])
  off_peak = np.hypot(canonical[:, 0, 0], canonical[:, 0, 1]).max(axis=1)
  if not np.allclose(off_peak, 1.0, rtol=2e-6, atol=2e-6):
    raise AssertionError("joint final OFF maximum is not one")
  artifacts = {path.name: sha(path) for path in (out / "banks").iterdir()}
  write(out / "suite_export_acceptance.json", {
      "status": "MATCHED_JOINT_PAIRED_EXPORT_ACCEPTED",
      "condition": CONDITION,
      "rows": len(base),
      "joint_channel_order": ["OFF real", "OFF imaginary", "ON real", "ON imaginary"],
      "same_paired_donor_assignment": True,
      "ROI_texture": "0.5*HP33 of assigned paired donor OFF/ON",
      "ROI_formula_max_difference": max_roi_formula_error,
      "generated_region": "Non-ROI only",
      "final_normalisation": "full-band complex OFF maximum shared by OFF and ON",
      "checkpoint_sha256": done["checkpoint_sha256"],
      "artifact_sha256": artifacts,
  })


def _canonical_bank(path: Path, indices: np.ndarray) -> np.ndarray:
  bank = np.load(path, mmap_mode="r")
  return np.asarray(bank[indices][:, :, [1, 0], :])


def _paired_metrics(pair: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
  z = pair[:, :, 0] + 1j * pair[:, :, 1]
  off, on = z[:, 0, mask], z[:, 1, mask]
  dot = np.sum(np.conj(off) * on, axis=1)
  off_energy = np.sum(np.abs(off) ** 2, axis=1)
  on_energy = np.sum(np.abs(on) ** 2, axis=1)
  diff_energy = np.mean(np.abs(on - off) ** 2, axis=1)
  eps = np.finfo(np.float64).eps
  return {
      "complex_coherence": np.abs(dot) / np.sqrt(np.maximum(off_energy * on_energy, eps)),
      "edit_fraction": np.sqrt(
          diff_energy / np.maximum(0.5 * (off_energy + on_energy) / int(mask.sum()), eps)
      ),
      "difference_RMS": np.sqrt(diff_energy),
      "absolute_relative_phase_deg": np.abs(np.rad2deg(np.angle(dot))),
  }


def _summary(values: np.ndarray) -> dict:
  values = np.asarray(values, dtype=np.float64)
  if not np.isfinite(values).all():
    raise ValueError("nonfinite paired diagnostic")
  return {
      "n": int(len(values)),
      "mean": float(values.mean()),
      "median": float(np.median(values)),
      "q25": float(np.quantile(values, 0.25)),
      "q75": float(np.quantile(values, 0.75)),
  }


def paired_diagnostic(out: Path) -> None:
  cfg = binding(out)
  accepted = read(out / "suite_export_acceptance.json")
  for name, digest in accepted["artifact_sha256"].items():
    if sha(out / "banks" / name) != digest:
      raise RuntimeError(f"changed joint bank artifact: {name}")
  with np.load(out / "membership_labels.npz") as split:
    validation = np.asarray(split["validation"], dtype=np.int64)
  source = Path(cfg["source_paired_block"])
  pair_banks = {
      "O": _canonical_bank(source / "banks/O_input.npy", validation),
      "P": _canonical_bank(source / "banks/P_input.npy", validation),
      "J": _canonical_bank(out / "banks/J_input.npy", validation),
  }
  with np.load(out / "paired_donors.npz") as donors:
    donor_validation = np.asarray(donors["validation_indices"], dtype=np.int64)
    donor_off = np.asarray(donors["scaled_off"][donor_validation])
    donor_on = np.asarray(donors["scaled_on"][donor_validation])
  donor_scale = np.hypot(donor_off[:, 0], donor_off[:, 1]).max(axis=1)
  real_pair = np.stack((donor_off, donor_on), axis=1) / donor_scale[:, None, None, None]
  masks = {
      "full": np.ones(2048, dtype=bool),
      "roi": mi.protected_mask(2048),
      "nonroi": ~mi.protected_mask(2048),
  }
  result = {}
  for name, pair in {**pair_banks, "real_validation_donors": real_pair}.items():
    result[name] = {
        region: {metric: _summary(values) for metric, values in _paired_metrics(pair, mask).items()}
        for region, mask in masks.items()
    }
  write(out / "pair_diagnostic.json", {
      "status": "MATCHED_JOINT_PAIR_DIAGNOSTIC_COMPLETE",
      "selection_role": "reported only; not used to select checkpoint or stop CAEQ",
      "simulation_validation_rows": int(len(validation)),
      "real_validation_donors": int(len(donor_validation)),
      "metrics": result,
      "boundaries": [
          "marginal paired-spectrum diagnostics do not establish downstream efficacy",
          "real-reference rows are GAN validation donors, not the official phantom",
      ],
  })


def train_caeq(out: Path, repeat: int) -> None:
  cfg = binding(out)
  if not (out / "pair_diagnostic.json").is_file():
    raise RuntimeError("paired diagnostic must be completed before CAEQ")
  matched.caeq(out, ARM, repeat)
  actual = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
  expected = cfg["baseline_initial_weight_sha256"][f"Q{repeat}"]
  if actual != expected:
    raise RuntimeError("joint CAEQ initial weights differ from matched controls")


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
    folder = out / "CAEQ" / f"Q{repeat}" / ARM
    done = read(folder / "completion.json")
    if sha(folder / "model.keras") != done["model_sha256"]:
      raise RuntimeError("changed joint CAEQ model")
    model = AutoencoderQuantifier.load(str(folder))
    raw = model.predict(benchmark_input, verbose=0)
    if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
      raise RuntimeError("invalid joint benchmark prediction")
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
      raise RuntimeError("wrong official joint benchmark output")
    results[f"Q{repeat}/{ARM}"] = {
        "condition": CONDITION,
        "official_5met_MAE": official["total"]["abserror"]["mean"],
        "per_metabolite_MAE": {
            metabolite: official[metabolite]["abserror"]["mean"]
            for metabolite in mi.METABOLITES
        },
        "official_JSON_sha256": sha(official_path),
    }
    tf.keras.backend.clear_session()
  write(out / "benchmark_completion.json", {
      "status": "MATCHED_JOINT_PAIR_BLOCK_BENCHMARK_COMPLETE",
      "results": results,
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream block with two nested CAEQ repeats",
  })


def run_worker(out: Path, stage: str, repeat: int | None = None) -> None:
  interpreter = (
      [str(ROOT / "run-tfgpu.sh")]
      if stage in ("environment", "caeq", "evaluate")
      else [sys.executable]
  )
  command = interpreter + [str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)]
  if repeat is not None:
    command += ["--repeat", str(repeat)]
  label = stage + (f"-Q{repeat}-{ARM}" if repeat is not None else "")
  log_path = out / f"{label}.log"
  if log_path.exists():
    log_path = out / f"{label}-retry-{int(time.time())}.log"
  with log_path.open("x") as stream:
    child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(out / "status.json", {
        "status": "RUNNING",
        "stage": stage,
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
  if not (out / "gan_pair_completion.json").is_file():
    run_worker(out, "gan")
  if not (out / "suite_export_acceptance.json").is_file():
    run_worker(out, "export")
  if not (out / "pair_diagnostic.json").is_file():
    run_worker(out, "diagnostic")
  if not (out / "tensorflow_environment.json").is_file():
    run_worker(out, "environment")
  for repeat in (1, 2):
    if not (out / "CAEQ" / f"Q{repeat}" / ARM / "completion.json").is_file():
      run_worker(out, "caeq", repeat)
  if not (out / "benchmark_completion.json").is_file():
    run_worker(out, "evaluate")
  write(out / "status.json", {
      "status": "BLOCK_COMPLETE",
      "pipeline_pid": os.getpid(),
      "completed_unix": time.time(),
  })


def _arm_from_source_summary(source: dict, arm: str) -> dict:
  return source["summary"][arm]


def summarise(root: Path, source_root: Path) -> None:
  block_rows = []
  for index in range(1, 4):
    block = root / f"block{index:02d}"
    binding(block)
    results = read(block / "benchmark_completion.json")["results"]
    values = [float(results[f"Q{repeat}/{ARM}"]["official_5met_MAE"]) for repeat in (1, 2)]
    per_metabolite = {
        metabolite: [
            float(results[f"Q{repeat}/{ARM}"]["per_metabolite_MAE"][metabolite])
            for repeat in (1, 2)
        ]
        for metabolite in mi.METABOLITES
    }
    block_rows.append({
        "block": block.name,
        "Q_values": values,
        "block_mean_5met_MAE": float(np.mean(values)),
        "per_metabolite_block_mean": {
            metabolite: float(np.mean(met_values))
            for metabolite, met_values in per_metabolite.items()
        },
    })
  values = np.asarray([row["block_mean_5met_MAE"] for row in block_rows])
  joint_summary = {
      "condition": CONDITION,
      "block_means": values.tolist(),
      "mean_5met_MAE": float(values.mean()),
      "sample_SD_across_blocks": float(values.std(ddof=1)),
      "per_metabolite": {},
  }
  for metabolite in mi.METABOLITES:
    met_values = np.asarray([
        row["per_metabolite_block_mean"][metabolite] for row in block_rows
    ])
    joint_summary["per_metabolite"][metabolite] = {
        "block_means": met_values.tolist(),
        "mean": float(met_values.mean()),
        "sample_SD_across_blocks": float(met_values.std(ddof=1)),
    }

  source = read(source_root / "three_block_summary.json")
  comparisons = {}
  for source_arm in ("S", "O", "P"):
    source_values = np.asarray(_arm_from_source_summary(source, source_arm)["block_means"])
    difference = values - source_values
    comparisons[f"J-{source_arm}"] = {
        "block_differences": difference.tolist(),
        "mean_difference": float(difference.mean()),
        "sample_SD_across_blocks": float(difference.std(ddof=1)),
        "per_metabolite": {},
    }
    for metabolite in mi.METABOLITES:
      source_met = np.asarray([
          row["per_metabolite_block_mean"][metabolite]
          for row in source["block_rows"] if row["arm"] == source_arm
      ])
      joint_met = np.asarray([
          row["per_metabolite_block_mean"][metabolite] for row in block_rows
      ])
      met_difference = joint_met - source_met
      comparisons[f"J-{source_arm}"]["per_metabolite"][metabolite] = {
          "block_differences": met_difference.tolist(),
          "mean_difference": float(met_difference.mean()),
          "sample_SD_across_blocks": float(met_difference.std(ddof=1)),
      }
  diagnostics = {
      f"block{index:02d}": read(root / f"block{index:02d}" / "pair_diagnostic.json")
      for index in range(1, 4)
  }
  payload = {
      "status": "MATCHED_JOINT_PAIR_THREE_BLOCK_SUMMARY_COMPLETE",
      "headline": "official 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "normalisation": "official max",
      "replication_unit": "upstream block mean after two nested CAEQ repeats",
      "joint": joint_summary,
      "source_reference": {
          arm: _arm_from_source_summary(source, arm) for arm in ("S", "O", "P")
      },
      "comparisons": comparisons,
      "block_rows": block_rows,
      "pair_diagnostics": diagnostics,
      "interpretation_boundary": (
          "descriptive three-block comparisons; paired metrics do not prove downstream cause"
      ),
  }
  write(root / "three_block_summary.json", plain(payload))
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
  import torch
  from mrsnet.gan_torch.cyclegan_1d import CycleGANConfig, CycleGANTorch

  rng = np.random.default_rng(20261106)
  pair = rng.normal(size=(7, 2, 2, 64)).astype(np.float32)
  np.testing.assert_array_equal(unpack_pair(pack_pair(pair)), pair)
  cfg = CycleGANConfig(
      in_channels=4,
      out_channels=4,
      g_base=4,
      d_base=4,
      g_blocks=1,
      d_spectral_norm=True,
      d_no_norm=True,
      exp_discriminator_view="roi_mask",
      roi_noise_inject=True,
      roi_noise_alpha=0.5,
      roi_noise_kernel=5,
      keep_roi_ppm_ranges=mi.ROI_RANGES,
      fcae_length=64,
  )
  model = CycleGANTorch(cfg)
  output = model._g_sim_to_exp(torch.from_numpy(pack_pair(pair)))
  if tuple(output.shape) != (7, 4, 64) or not torch.isfinite(output).all():
    raise AssertionError("four-channel generator self-test failed")
  print("joint paired suite self-test PASS")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--stage",
      required=True,
      choices=(
          "self-test", "freeze-all", "gan", "export", "diagnostic",
          "environment", "caeq", "evaluate", "block", "queue", "summarise",
      ),
  )
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
  parser.add_argument("--output", type=Path)
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()
  if args.stage == "self-test":
    self_test()
  elif args.stage == "freeze-all":
    freeze_all(args.root, args.source_root)
  elif args.stage == "queue":
    queue(args.root.resolve(), args.source_root.resolve())
  elif args.stage == "summarise":
    summarise(args.root.resolve(), args.source_root.resolve())
  else:
    if args.output is None:
      parser.error(f"--output is required for stage {args.stage}")
    out = args.output.resolve()
    if args.stage == "gan":
      train_joint(out)
    elif args.stage == "export":
      export_joint(out)
    elif args.stage == "diagnostic":
      paired_diagnostic(out)
    elif args.stage == "environment":
      matched.tf_environment(out)
    elif args.stage == "caeq":
      if args.repeat is None:
        parser.error("--repeat is required for caeq")
      train_caeq(out, args.repeat)
    elif args.stage == "evaluate":
      evaluate(out)
    elif args.stage == "block":
      run_block(out)


if __name__ == "__main__":
  main()
