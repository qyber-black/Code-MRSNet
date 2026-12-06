#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Build donor-free scale and Gaussian-ROI-noise control banks.

No neural model is fit.  The script consumes the audited current paired-donor
factorial and its scale-ratio arrays, creates two frozen ROI-only CAEQ input
banks per upstream block, fixes their 144-phantom inputs, and independently
reconstructs every output during the audit stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
FACTORIAL_ROOT = ROOT / "outputs/cycle_gan_run/roi_scale_paired_texture_factorial_20261115_v1"
SCALE_AUDIT_ROOT = ROOT / "outputs/analysis/roi_scale_audit_20261116_v1"
DEFAULT_OUTPUT = ROOT / "outputs/cycle_gan_run/donor_free_roi_controls_20261116_v1"
ARMS = ("DFScale", "DFNoise")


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


def write(path: Path, payload: dict) -> None:
  temporary = path.with_suffix(path.suffix + ".tmp")
  temporary.write_text(json.dumps(plain(payload), indent=2) + "\n")
  temporary.replace(path)


def sha256(path: str | Path) -> str:
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def require(condition: bool, message: str) -> None:
  if not condition:
    raise RuntimeError(message)


def derived_seed(seed: int, role: str) -> int:
  payload = f"donor-free-roi-controls-v1:{int(seed)}:{role}".encode()
  return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def hardlink_or_copy(source: Path, destination: Path) -> str:
  try:
    os.link(source, destination)
    return "hardlink"
  except OSError:
    shutil.copyfile(source, destination)
    return "copy"


def distribution(values: np.ndarray) -> dict:
  values = np.asarray(values, dtype=np.float64)
  return {
      "n": int(values.size),
      "mean": float(values.mean()),
      "sample_SD": float(values.std(ddof=1)),
      "minimum": float(values.min()),
      "q05": float(np.quantile(values, 0.05)),
      "q25": float(np.quantile(values, 0.25)),
      "median": float(np.median(values)),
      "q75": float(np.quantile(values, 0.75)),
      "q95": float(np.quantile(values, 0.95)),
      "maximum": float(values.max()),
  }


def freeze(output: Path) -> None:
  output = output.resolve()
  if output.exists() or not output.is_relative_to((ROOT / "outputs/cycle_gan_run").resolve()):
    raise ValueError("choose a NEW directory under outputs/cycle_gan_run")
  require(read(SCALE_AUDIT_ROOT / "completion.json")["status"] == "ROI_SCALE_AUDIT_COMPLETE_PASS",
          "scale audit is not complete")
  output.mkdir(parents=True)
  sources = [
      Path(__file__),
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_roi_scale_paired_texture_factorial.py",
  ]
  inputs = [
      SCALE_AUDIT_ROOT / "completion.json",
      SCALE_AUDIT_ROOT / "scale_audit.json",
  ]
  blocks = {}
  for block_index in range(1, 4):
    block_id = f"block{block_index:02d}"
    source = FACTORIAL_ROOT / block_id
    cfg = read(source / "launch.json")
    paths = {name: Path(path) for name, path in cfg["paths"].items()}
    block_inputs = [
        source / "launch.json",
        source / "export_acceptance.json",
        source / "mean_sim_on_train.npy",
        paths["noisy_pair"],
        paths["paired_donors"],
        paths["construction"],
        paths["benchmark"],
        source / "F0/banks/full_target.npy",
        source / "F0/banks/labels_sum.npy",
        source / "F0/membership_labels.npz",
        SCALE_AUDIT_ROOT / f"{block_id}_training_scales.npz",
    ]
    for path in block_inputs:
      require(path.is_file(), f"missing frozen input: {path}")
    inputs.extend(block_inputs)
    seeds = {
        "scale_train": derived_seed(cfg["block"]["split_seed"], "scale-train-permutation"),
        "scale_phantom": derived_seed(cfg["block"]["challenge_seed"], "scale-phantom-sample"),
        "gaussian_noise": derived_seed(cfg["block"]["donor_assignment_seed"], "gaussian-roi-noise"),
    }
    blocks[block_id] = {"block": cfg["block"], "seeds": seeds}
  write(output / "launch.json", {
      "status": "DONOR_FREE_ROI_CONTROLS_FROZEN",
      "protocol_version": "donor-free-scale-and-gaussian-roi-noise-v1-20261116",
      "authorization": "2026-11-16 user: 开始第二阶段",
      "scope": "bank construction and independent audit only; no CAEQ/FCNN/GAN fitting; no manuscript change",
      "arms": {
          "DFScale": {
              "input": "original noisy simulated OFF/ON restricted to ROI",
              "divisor": "original noisy ROI complex-OFF maximum times a random factor from the audited block-specific pair0 empirical full/ROI ratio distribution",
              "factor_draw": "random permutation without replacement for 10000 training rows; fixed with-replacement draw for 144 phantoms",
              "target": "exact F0 full-band-scaled restricted clean target",
          },
          "DFNoise": {
              "input": "F0 pair0 plus 0.5 times a per-row ROI-RMS-matched high-passed Gaussian surrogate in simulated OFF ROI",
              "nonroi": "same assigned-donor Paste Non-ROI as F0; removed after full-band scaling",
              "divisor": "full-band complex-OFF maximum of the Gaussian-noise construction",
              "phantom": "native measured pair with full-band complex-OFF scaling then ROI restriction; no synthetic noise added to measured spectra",
              "target": "exact F0 full-band-scaled restricted clean target",
          },
      },
      "blocks": blocks,
      "source_sha256": {str(path): sha256(path) for path in sources},
      "input_sha256": {str(path): sha256(path) for path in inputs},
      "created_unix": time.time(),
  })
  write(output / "status.json", {"status": "FROZEN_NOT_EXPORTED", "created_unix": time.time()})
  print(f"[freeze] {output}")


def binding(output: Path) -> dict:
  launch = read(output / "launch.json")
  require(launch["status"] == "DONOR_FREE_ROI_CONTROLS_FROZEN", "wrong launch status")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in launch[group].items():
      require(sha256(path) == digest, f"changed {group}: {path}")
  return launch


def build_block(output: Path, block_id: str) -> None:
  launch = binding(output)
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass, _roi_noise_for
  import torch

  source = FACTORIAL_ROOT / block_id
  cfg = read(source / "launch.json")
  paths = {name: Path(path) for name, path in cfg["paths"].items()}
  out = output / block_id
  out.mkdir()
  banks = out / "banks"
  banks.mkdir()
  noisy = np.load(paths["noisy_pair"], mmap_mode="r")
  with np.load(paths["paired_donors"]) as donors:
    donor_off = np.asarray(donors["scaled_off"], dtype=np.float32)
    assignment = np.asarray(donors["assignment"], dtype=np.int64)
  with np.load(paths["construction"]) as construction:
    mean_off = np.asarray(construction["mean_sim_off"], dtype=np.float32)
  with np.load(SCALE_AUDIT_ROOT / f"{block_id}_training_scales.npz") as scales:
    empirical_ratio = np.asarray(scales["pair0_ratio"], dtype=np.float64)
  with np.load(paths["benchmark"]) as benchmark:
    phantom = np.asarray(benchmark["pairs"], dtype=np.float32)
  mask = mi.protected_mask(2048)
  mask_t = torch.from_numpy(mask)
  seeds = launch["blocks"][block_id]["seeds"]
  train_rng = np.random.default_rng(int(seeds["scale_train"]))
  phantom_rng = np.random.default_rng(int(seeds["scale_phantom"]))
  noise_rng = np.random.default_rng(int(seeds["gaussian_noise"]))
  train_factor = train_rng.permutation(empirical_ratio)
  phantom_factor = phantom_rng.choice(empirical_ratio, size=len(phantom), replace=True)
  require(np.array_equal(np.sort(train_factor), np.sort(empirical_ratio)), "empirical factor permutation")

  dfscale = np.lib.format.open_memmap(
      banks / "DFScale_input.npy", mode="w+", dtype="float32", shape=noisy.shape
  )
  dfnoise = np.lib.format.open_memmap(
      banks / "DFNoise_input.npy", mode="w+", dtype="float32", shape=noisy.shape
  )
  scale_divisor = np.empty(len(noisy), dtype=np.float64)
  noise_full_divisor = np.empty(len(noisy), dtype=np.float64)
  base_full_divisor = np.empty(len(noisy), dtype=np.float64)
  target_hp_rms = np.empty(len(noisy), dtype=np.float64)
  gaussian_rms = np.empty(len(noisy), dtype=np.float64)
  checks = {
      "DFScale_nonROI_absolute_max": 0.0,
      "DFNoise_nonROI_absolute_max": 0.0,
      "DFScale_formula_max_difference": 0.0,
      "DFNoise_ON_native_max_difference": 0.0,
      "Gaussian_vs_HP33_ROI_RMS_max_difference": 0.0,
  }

  for start in range(0, len(noisy), 64):
    stop = min(start + 64, len(noisy))
    z = np.asarray(noisy[start:stop])
    donor_rows = np.ascontiguousarray(donor_off[assignment[start:stop]])

    roi_scale = np.hypot(z[:, 0, 0, mask], z[:, 0, 1, mask]).max(axis=-1)
    divisor = roi_scale.astype(np.float64) * train_factor[start:stop]
    numerator = z.copy()
    numerator[..., ~mask] = 0
    scale_input = numerator / divisor[:, None, None, None]
    scale_input = mi._mrsnet_order(scale_input.astype(np.float32))
    expected = mi._mrsnet_order(numerator.astype(np.float64) / divisor[:, None, None, None])
    checks["DFScale_formula_max_difference"] = max(
        checks["DFScale_formula_max_difference"],
        float(np.max(np.abs(scale_input.astype(np.float64) - expected))),
    )
    checks["DFScale_nonROI_absolute_max"] = max(
        checks["DFScale_nonROI_absolute_max"], float(np.max(np.abs(scale_input[..., ~mask])))
    )
    dfscale[start:stop] = scale_input
    scale_divisor[start:stop] = divisor

    with torch.no_grad():
      donor_t = torch.from_numpy(donor_rows)
      hp = _highpass(donor_t, 33).numpy().astype(np.float32)
      gaussian = _roi_noise_for(donor_t, "gauss_white", 33, mask_t, noise_rng).numpy().astype(np.float32)
    hp_rms = np.sqrt(np.mean(np.square(hp[..., mask], dtype=np.float64), axis=(1, 2)))
    gauss_rms = np.sqrt(np.mean(np.square(gaussian[..., mask], dtype=np.float64), axis=(1, 2)))
    checks["Gaussian_vs_HP33_ROI_RMS_max_difference"] = max(
        checks["Gaussian_vs_HP33_ROI_RMS_max_difference"], float(np.max(np.abs(hp_rms - gauss_rms)))
    )
    target_hp_rms[start:stop] = np.float64(0.5) * hp_rms
    gaussian_rms[start:stop] = np.float64(0.5) * gauss_rms

    paste_off = z[:, 0] + donor_rows - mean_off[None]
    pair0 = z.copy()
    pair0[:, 0] = np.where(mask[None, None], z[:, 0], paste_off)
    pair_noise = z.copy()
    pair_noise[:, 0] = np.where(
        mask[None, None], z[:, 0] + np.float32(0.5) * gaussian, paste_off
    )
    checks["DFNoise_ON_native_max_difference"] = max(
        checks["DFNoise_ON_native_max_difference"], float(np.max(np.abs(pair_noise[:, 1] - z[:, 1])))
    )
    base_full_divisor[start:stop] = np.hypot(pair0[:, 0, 0], pair0[:, 0, 1]).max(axis=-1)
    noise_input, full_divisor = mi.finalise_mrsnet_pair(pair_noise, mask, True)
    noise_input = mi._mrsnet_order(noise_input)
    checks["DFNoise_nonROI_absolute_max"] = max(
        checks["DFNoise_nonROI_absolute_max"], float(np.max(np.abs(noise_input[..., ~mask])))
    )
    dfnoise[start:stop] = noise_input
    noise_full_divisor[start:stop] = full_divisor

  dfscale.flush()
  dfnoise.flush()
  require(checks["DFScale_nonROI_absolute_max"] == 0.0, "DFScale non-ROI")
  require(checks["DFNoise_nonROI_absolute_max"] == 0.0, "DFNoise non-ROI")
  require(checks["DFNoise_ON_native_max_difference"] == 0.0, "DFNoise changed native ON")
  require(checks["DFScale_formula_max_difference"] <= 8 * np.finfo(np.float32).eps,
          "DFScale formula replay")
  require(checks["Gaussian_vs_HP33_ROI_RMS_max_difference"] <= 5e-7,
          "Gaussian noise power mismatch")

  phantom_roi = np.hypot(phantom[:, 0, 0, mask], phantom[:, 0, 1, mask]).max(axis=-1)
  phantom_scale_divisor = phantom_roi.astype(np.float64) * phantom_factor
  phantom_scale_numerator = phantom.copy()
  phantom_scale_numerator[..., ~mask] = 0
  phantom_scale_input = mi._mrsnet_order(
      (phantom_scale_numerator / phantom_scale_divisor[:, None, None, None]).astype(np.float32)
  )
  phantom_noise_input, phantom_full_divisor = mi.finalise_mrsnet_pair(phantom, mask, True)
  phantom_noise_input = mi._mrsnet_order(phantom_noise_input)
  np.save(banks / "DFScale_benchmark_input.npy", phantom_scale_input)
  np.save(banks / "DFNoise_benchmark_input.npy", phantom_noise_input)
  np.savez_compressed(
      out / "draws_and_scales.npz",
      empirical_ratio=empirical_ratio,
      train_factor=train_factor,
      phantom_factor=phantom_factor,
      train_DFScale_divisor=scale_divisor,
      phantom_DFScale_divisor=phantom_scale_divisor,
      train_pair0_full_divisor=base_full_divisor,
      train_DFNoise_full_divisor=noise_full_divisor,
      phantom_DFNoise_full_divisor=phantom_full_divisor,
      target_half_HP33_ROI_RMS=target_hp_rms,
      gaussian_half_HP33_ROI_RMS=gaussian_rms,
  )

  links = {
      "target": hardlink_or_copy(source / "F0/banks/full_target.npy", banks / "full_target.npy"),
      "labels": hardlink_or_copy(source / "F0/banks/labels_sum.npy", banks / "labels_sum.npy"),
      "membership": hardlink_or_copy(source / "F0/membership_labels.npz", out / "membership_labels.npz"),
      "benchmark": hardlink_or_copy(paths["benchmark"], out / "benchmark_native.npz"),
  }
  for arm in ARMS:
    arm_out = out / arm
    arm_banks = arm_out / "banks"
    arm_banks.mkdir(parents=True)
    hardlink_or_copy(banks / f"{arm}_input.npy", arm_banks / "A_input.npy")
    hardlink_or_copy(banks / "full_target.npy", arm_banks / "full_target.npy")
    hardlink_or_copy(banks / "labels_sum.npy", arm_banks / "labels_sum.npy")
    hardlink_or_copy(banks / f"{arm}_benchmark_input.npy", arm_banks / "benchmark_input.npy")
    hardlink_or_copy(out / "membership_labels.npz", arm_out / "membership_labels.npz")
    hardlink_or_copy(out / "benchmark_native.npz", arm_out / "benchmark_native.npz")

  acceptance = {
      "status": "DONOR_FREE_ROI_CONTROLS_BLOCK_EXPORTED",
      "block": block_id,
      "checks": checks,
      "links": links,
      "seeds": seeds,
      "factor_distribution": distribution(train_factor),
      "phantom_factor_distribution": distribution(phantom_factor),
      "DFScale_divisor": distribution(scale_divisor),
      "pair0_full_divisor": distribution(base_full_divisor),
      "DFNoise_full_divisor": distribution(noise_full_divisor),
      "half_HP33_ROI_RMS": distribution(target_hp_rms),
      "Gaussian_ROI_RMS": distribution(gaussian_rms),
      "artifact_sha256": {
          str(path.relative_to(out)): sha256(path)
          for path in sorted(out.rglob("*")) if path.is_file() and path.name != "acceptance.json"
      },
      "completed_unix": time.time(),
  }
  write(out / "acceptance.json", acceptance)
  write(out / "status.json", {"status": "EXPORTED_PENDING_INDEPENDENT_AUDIT", "completed_unix": time.time()})
  print(f"[export] {block_id} PASS", flush=True)


def export(output: Path) -> None:
  binding(output)
  for block_index in range(1, 4):
    build_block(output, f"block{block_index:02d}")
  write(output / "status.json", {"status": "THREE_BLOCKS_EXPORTED_PENDING_AUDIT", "completed_unix": time.time()})


def reconstruct_block(output: Path, block_id: str) -> dict:
  binding(output)
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass, _roi_noise_for
  import torch

  source = FACTORIAL_ROOT / block_id
  cfg = read(source / "launch.json")
  paths = {name: Path(path) for name, path in cfg["paths"].items()}
  out = output / block_id
  acceptance = read(out / "acceptance.json")
  require(acceptance["status"] == "DONOR_FREE_ROI_CONTROLS_BLOCK_EXPORTED", "block not exported")
  for relative, digest in acceptance["artifact_sha256"].items():
    require(sha256(out / relative) == digest, f"{block_id}: changed artifact {relative}")
  noisy = np.load(paths["noisy_pair"], mmap_mode="r")
  with np.load(paths["paired_donors"]) as donors:
    donor_off = np.asarray(donors["scaled_off"], dtype=np.float32)
    assignment = np.asarray(donors["assignment"], dtype=np.int64)
  with np.load(paths["construction"]) as construction:
    mean_off = np.asarray(construction["mean_sim_off"], dtype=np.float32)
  with np.load(out / "draws_and_scales.npz") as saved:
    train_factor = np.asarray(saved["train_factor"], dtype=np.float64)
    phantom_factor = np.asarray(saved["phantom_factor"], dtype=np.float64)
    target_rms = np.asarray(saved["target_half_HP33_ROI_RMS"], dtype=np.float64)
    saved_gaussian_rms = np.asarray(saved["gaussian_half_HP33_ROI_RMS"], dtype=np.float64)
  mask = mi.protected_mask(2048)
  mask_t = torch.from_numpy(mask)
  noise_rng = np.random.default_rng(int(acceptance["seeds"]["gaussian_noise"]))
  dfscale = np.load(out / "banks/DFScale_input.npy", mmap_mode="r")
  dfnoise = np.load(out / "banks/DFNoise_input.npy", mmap_mode="r")
  max_scale_difference = 0.0
  max_noise_difference = 0.0
  max_rms_difference = 0.0

  for start in range(0, len(noisy), 64):
    stop = min(start + 64, len(noisy))
    z = np.asarray(noisy[start:stop])
    donor_rows = np.ascontiguousarray(donor_off[assignment[start:stop]])
    roi_scale = np.hypot(z[:, 0, 0, mask], z[:, 0, 1, mask]).max(axis=-1)
    divisor = roi_scale.astype(np.float64) * train_factor[start:stop]
    numerator = z.copy()
    numerator[..., ~mask] = 0
    replay_scale = mi._mrsnet_order((numerator / divisor[:, None, None, None]).astype(np.float32))
    max_scale_difference = max(max_scale_difference, float(np.max(np.abs(replay_scale - dfscale[start:stop]))))

    donor_t = torch.from_numpy(donor_rows)
    with torch.no_grad():
      hp = _highpass(donor_t, 33).numpy().astype(np.float32)
      gaussian = _roi_noise_for(donor_t, "gauss_white", 33, mask_t, noise_rng).numpy().astype(np.float32)
    hp_rms = np.float64(0.5) * np.sqrt(np.mean(np.square(hp[..., mask], dtype=np.float64), axis=(1, 2)))
    gaussian_rms = np.float64(0.5) * np.sqrt(np.mean(np.square(gaussian[..., mask], dtype=np.float64), axis=(1, 2)))
    max_rms_difference = max(
        max_rms_difference,
        float(np.max(np.abs(hp_rms - target_rms[start:stop]))),
        float(np.max(np.abs(gaussian_rms - saved_gaussian_rms[start:stop]))),
    )
    paste_off = z[:, 0] + donor_rows - mean_off[None]
    pair_noise = z.copy()
    pair_noise[:, 0] = np.where(mask[None, None], z[:, 0] + np.float32(0.5) * gaussian, paste_off)
    replay_noise, _ = mi.finalise_mrsnet_pair(pair_noise, mask, True)
    replay_noise = mi._mrsnet_order(replay_noise)
    max_noise_difference = max(max_noise_difference, float(np.max(np.abs(replay_noise - dfnoise[start:stop]))))

  require(max_scale_difference == 0.0, f"{block_id}: DFScale replay {max_scale_difference}")
  require(max_noise_difference == 0.0, f"{block_id}: DFNoise replay {max_noise_difference}")
  require(max_rms_difference == 0.0, f"{block_id}: saved RMS replay {max_rms_difference}")

  with np.load(out / "benchmark_native.npz") as benchmark:
    phantom = np.asarray(benchmark["pairs"], dtype=np.float32)
  phantom_roi = np.hypot(phantom[:, 0, 0, mask], phantom[:, 0, 1, mask]).max(axis=-1)
  numerator = phantom.copy()
  numerator[..., ~mask] = 0
  replay_scale_phantom = mi._mrsnet_order(
      (numerator / (phantom_roi.astype(np.float64) * phantom_factor)[:, None, None, None]).astype(np.float32)
  )
  replay_noise_phantom, _ = mi.finalise_mrsnet_pair(phantom, mask, True)
  replay_noise_phantom = mi._mrsnet_order(replay_noise_phantom)
  scale_phantom_difference = float(np.max(np.abs(
      replay_scale_phantom - np.load(out / "banks/DFScale_benchmark_input.npy")
  )))
  noise_phantom_difference = float(np.max(np.abs(
      replay_noise_phantom - np.load(out / "banks/DFNoise_benchmark_input.npy")
  )))
  require(scale_phantom_difference == 0.0 and noise_phantom_difference == 0.0,
          f"{block_id}: phantom replay")
  require(sha256(out / "banks/full_target.npy") == sha256(source / "F0/banks/full_target.npy"), "target")
  require(sha256(out / "banks/labels_sum.npy") == sha256(source / "F0/banks/labels_sum.npy"), "labels")
  require(sha256(out / "membership_labels.npz") == sha256(source / "F0/membership_labels.npz"), "membership")
  require(sha256(out / "benchmark_native.npz") == sha256(paths["benchmark"]), "benchmark")
  return {
      "block": block_id,
      "DFScale_training_replay_max_difference": max_scale_difference,
      "DFNoise_training_replay_max_difference": max_noise_difference,
      "saved_RMS_replay_max_difference": max_rms_difference,
      "DFScale_phantom_replay_max_difference": scale_phantom_difference,
      "DFNoise_phantom_replay_max_difference": noise_phantom_difference,
      "train_factor_distribution": distribution(train_factor),
      "phantom_factor_distribution": distribution(phantom_factor),
      "status": "PASS",
  }


def audit(output: Path) -> None:
  binding(output)
  reports = [reconstruct_block(output, f"block{index:02d}") for index in range(1, 4)]
  report = {
      "status": "DONOR_FREE_ROI_CONTROLS_INDEPENDENT_AUDIT_PASS",
      "blocks": reports,
      "no_model_fitting": True,
      "new_training_banks": 6,
      "fixed_phantom_inputs": 6,
      "reuse": "F0 targets, labels, memberships and native benchmark are hash-identical hardlinks/copies",
      "completed_unix": time.time(),
  }
  write(output / "independent_audit.json", report)
  write(output / "completion.json", {
      "status": "DONOR_FREE_ROI_CONTROLS_COMPLETE_AUDIT_PASS",
      "blocks": 3,
      "arms": list(ARMS),
      "CAEQ_fits": 0,
      "FCNN_fits": 0,
      "GAN_fits": 0,
      "independent_audit_sha256": sha256(output / "independent_audit.json"),
      "completed_unix": time.time(),
  })
  write(output / "status.json", {
      "status": "COMPLETE_INDEPENDENT_AUDIT_PASS",
      "completion_sha256": sha256(output / "completion.json"),
      "completed_unix": time.time(),
  })
  print("[audit] PASS", flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", choices=("freeze", "export", "audit", "all"), default="all")
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  args = parser.parse_args()
  output = args.output.resolve()
  if args.stage in ("freeze", "all"):
    freeze(output)
  if args.stage in ("export", "all"):
    export(output)
  if args.stage in ("audit", "all"):
    audit(output)


if __name__ == "__main__":
  main()
