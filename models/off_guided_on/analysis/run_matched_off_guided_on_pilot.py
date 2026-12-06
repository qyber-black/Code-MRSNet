#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched block01/Q1 pilot for OFF-guided conditional ON generation.

The accepted OFF-only bank is the deployment-domain condition.  OFF remains
bitwise fixed; a complex conditional generator predicts DIFF and reconstructs
ON as OFF + DIFF.  Paired experimental donors provide real ON/DIFF critics and
sample-wise supervision.  The original same-identity SIM ON supplies content
and protected-ROI preservation.  No benchmark value is read before the fixed
epoch-50 model, accepted 10,000-row bank, and diagnostics are complete.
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

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_matched_paired_on_suite import (
    binding as source_binding,
    hardlink_or_copy,
)
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write
from models.off_guided_on.model import OffGuidedOnConfig, OffGuidedOnGAN


SOURCE_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
DIRECT_ROOT = ROOT / "outputs/cycle_gan_run/matched_joint_paired_on_20261106_v1"
OFFDIFF_ROOT = ROOT / "outputs/cycle_gan_run/matched_joint_offdiff_pilot_20261109_v1"
DEFAULT_ROOT = ROOT / "outputs/off_guided_on/matched_off_guided_on_pilot_20261110_v1"
ARM = "H"
CONDITION = "OFF-guided conditional ON generation"
EPOCHS = 50
BATCH_SIZE = 8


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


def _canonical_rows(bank: np.ndarray, indices: np.ndarray) -> np.ndarray:
  rows = np.asarray(bank[indices], dtype=np.float32)
  pair = np.ascontiguousarray(rows[:, :, [1, 0], :])
  mi._pair(pair)
  return pair


def _full_scale_donor_pairs(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  with np.load(path) as donors:
    raw_pair = np.stack(
        (
            np.asarray(donors["raw_off"], dtype=np.float32),
            np.asarray(donors["raw_on"], dtype=np.float32),
        ),
        axis=1,
    )
    train = np.asarray(donors["train_indices"], dtype=np.int64)
    validation = np.asarray(donors["validation_indices"], dtype=np.int64)
  scaled, _ = mi.finalise_mrsnet_pair(raw_pair, mi.protected_mask(raw_pair.shape[-1]), False)
  return scaled[train], scaled[validation], train, validation


def freeze(root: Path, source_root: Path) -> None:
  import torch

  root = root.resolve()
  source_block = (source_root / "block01").resolve()
  out = root / "block01"
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW root under outputs/")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required before freezing the formal pilot")
  source_cfg = source_binding(source_block)
  source_acceptance = read(source_block / "suite_export_acceptance.json")
  if source_acceptance["status"] != "MATCHED_PAIRED_ON_SUITE_EXPORT_ACCEPTED":
    raise RuntimeError("source paired suite is not accepted")

  source_paths = {
      "launch": source_block / "launch.json",
      "acceptance": source_block / "suite_export_acceptance.json",
      "benchmark": source_block / "benchmark_completion.json",
      "membership": source_block / "membership_labels.npz",
      "benchmark_native": source_block / "benchmark_native.npz",
      "paired_donors": source_block / "paired_donors.npz",
      "paired_manifest": source_block / "paired_donor_manifest.csv",
      "O_input": source_block / "banks/O_input.npy",
      "full_target": source_block / "banks/full_target.npy",
      "labels": source_block / "banks/labels_sum.npy",
      "Q1_weights": source_block / "Q1_initial_weights.json",
  }
  for path in source_paths.values():
    if not path.is_file():
      raise FileNotFoundError(path)
  for name in ("O_input.npy", "full_target.npy", "labels_sum.npy"):
    expected = source_acceptance["artifact_sha256"].get(name)
    if expected is None or sha(source_block / "banks" / name) != expected:
      raise RuntimeError(f"changed source bank: {name}")

  out.mkdir(parents=True)
  banks = out / "banks"
  banks.mkdir()
  link_modes = {}
  for source_name, destination_name in (
      ("membership", "membership_labels.npz"),
      ("benchmark_native", "benchmark_native.npz"),
      ("paired_donors", "paired_donors.npz"),
      ("paired_manifest", "paired_donor_manifest.csv"),
  ):
    link_modes[destination_name] = hardlink_or_copy(
        source_paths[source_name], out / destination_name
    )
  for source_name, destination_name in (
      ("O_input", "O_input.npy"),
      ("full_target", "full_target.npy"),
      ("labels", "labels_sum.npy"),
  ):
    link_modes[destination_name] = hardlink_or_copy(
        source_paths[source_name], banks / destination_name
    )

  model_cfg = OffGuidedOnConfig()
  code = [
      Path(__file__).resolve(),
      ROOT / "models/off_guided_on/model.py",
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_paired_on_suite.py",
      ROOT / "mrsnet/gan_torch/cyclegan_1d.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "run-tfgpu.sh",
  ]
  input_paths = list(source_paths.values()) + [
      out / "membership_labels.npz",
      out / "benchmark_native.npz",
      out / "paired_donors.npz",
      out / "paired_donor_manifest.csv",
      banks / "O_input.npy",
      banks / "full_target.npy",
      banks / "labels_sum.npy",
  ]
  launch = {
      "status": "MATCHED_OFF_GUIDED_ON_PILOT_BLOCK_FROZEN",
      "protocol_version": "matched-off-guided-on-v1-20261110",
      "authorization": "2026-11-10 user: 好的按照这个计划执行",
      "block": copy.deepcopy(source_cfg["block"]),
      "condition": {ARM: CONDITION},
      "scope": "block01, fixed G50, one Q1 CAEQ repeat, official 144-acquisition benchmark",
      "primary_endpoint": (
          "official max-normalised 5-met MAE on the fixed 144-acquisition phantom; "
          "report Cr/GABA/Gln/Glu/NAA"
      ),
      "selection": "fixed epoch50; no phantom-based generator or CAEQ selection",
      "prespecified_comparisons": ["H-O", "H-P", "H-J", "H-K"],
      "expansion_gate": (
          "stop unchanged recipe if H >= matched block01/Q1 P; add Q2 only if H < P; "
          "three-block expansion requires Q1/Q2 evidence close to or below O"
      ),
      "model": model_cfg.to_dict(),
      "training": {
          "epochs": EPOCHS,
          "batch_size": BATCH_SIZE,
          "minibatches_per_epoch": 1000,
          "generator_seed": source_cfg["block"]["generator_seed"],
          "deployment_input": "accepted O bank OFF, kept bitwise fixed",
          "real_pair_branch": "full-scale paired experimental OFF->ON L1",
          "sim_content_branch": "same-row O ON lowpass-DIFF and protected-ROI L1",
          "real_critics": "paired experimental ON and ON-OFF",
      },
      "donor_gate": (
          "fixed-epoch50 held-out donor ON/DIFF L1 must improve over OFF-copy and "
          "TRAIN-mean-DIFF baselines before export"
      ),
      "fixed_variables": [
          "accepted block01 O bank and 8000/2000 membership",
          "same 334/86 source-group-disjoint paired donor split",
          "same generator seed and 2048-point complex representation",
          "same full-band complex OFF maximum",
          "same Q1 CAEQ initialisation and shuffle seed",
          "same clean target, labels and native 144-acquisition benchmark",
      ],
      "interpretation_boundaries": [
          "one block and one Q repeat are screening evidence only",
          "conditional objective, latent path and two critics are tested together",
          "paired donor reconstruction and SIM-content validation are necessary checks, not final evidence",
      ],
      "paths": {
          "source_block": str(source_block),
          "source_O_bank": str(banks / "O_input.npy"),
          "paired_donors": str(out / "paired_donors.npz"),
          "paired_donor_manifest": str(out / "paired_donor_manifest.csv"),
          "source_manifest": source_cfg["paths"]["source_manifest"],
      },
      "CAEQ": source_cfg["CAEQ"],
      "baseline_initial_weight_sha256": {
          "Q1": read(source_paths["Q1_weights"])["sha256"]
      },
      "source_result_sha256": {
          str(path): sha(path)
          for path in (
              source_paths["launch"],
              source_paths["acceptance"],
              source_paths["benchmark"],
          )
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
  write(root / "queue_status.json", {
      "status": "FROZEN_NOT_STARTED",
      "blocks": 1,
      "caeq_repeats": 1,
      "condition": CONDITION,
      "created_unix": time.time(),
  })
  print(f"[freeze] {out} OFF-guided ON contract PASS", flush=True)


def training_arrays(out: Path) -> dict[str, np.ndarray]:
  cfg = binding(out)
  bank = np.load(cfg["paths"]["source_O_bank"], mmap_mode="r")
  with np.load(out / "membership_labels.npz") as membership:
    train = np.asarray(membership["train"], dtype=np.int64)
    validation = np.asarray(membership["validation"], dtype=np.int64)
  sim_train = _canonical_rows(bank, train)
  sim_validation = _canonical_rows(bank, validation)
  exp_train, exp_validation, donor_train, donor_validation = _full_scale_donor_pairs(
      out / "paired_donors.npz"
  )
  arrays = {
      "sim_train_off": sim_train[:, 0],
      "sim_train_on": sim_train[:, 1],
      "sim_validation_off": sim_validation[:, 0],
      "sim_validation_on": sim_validation[:, 1],
      "exp_train_off": exp_train[:, 0],
      "exp_train_on": exp_train[:, 1],
      "exp_validation_off": exp_validation[:, 0],
      "exp_validation_on": exp_validation[:, 1],
      "donor_train_indices": donor_train,
      "donor_validation_indices": donor_validation,
  }
  for name, array in arrays.items():
    if name.startswith("donor_"):
      continue
    if (array.dtype != np.float32 or array.ndim != 3
            or array.shape[1:] != (2, 2048) or not np.isfinite(array).all()):
      raise ValueError(f"invalid formal training array: {name}")
  return arrays


def _mean_losses(rows: list[dict[str, float]]) -> dict[str, float]:
  if not rows:
    raise ValueError("no minibatch losses")
  return {
      key: float(np.mean([row[key] for row in rows]))
      for key in rows[0]
  }


def _validation_metrics(
    model: OffGuidedOnGAN,
    arrays: dict[str, np.ndarray],
    mean_train_diff: np.ndarray,
    device,
) -> dict[str, float]:
  import torch

  model.eval()
  metrics = {
      "donor_model_on_l1": [],
      "donor_model_diff_l1": [],
      "sim_lowpass_diff_l1": [],
      "sim_roi_on_l1": [],
  }
  with torch.no_grad():
    for prefix in ("exp_validation", "sim_validation"):
      off_array = arrays[f"{prefix}_off"]
      on_array = arrays[f"{prefix}_on"]
      for start in range(0, len(off_array), 32):
        stop = min(start + 32, len(off_array))
        off = torch.from_numpy(off_array[start:stop]).to(device)
        on = torch.from_numpy(on_array[start:stop]).to(device)
        z = torch.zeros(len(off), model.cfg.latent_dim, device=device)
        predicted_on, predicted_diff = model.generate(off, z)
        if prefix.startswith("exp"):
          metrics["donor_model_on_l1"].append(
              (float(torch.sum(torch.abs(predicted_on - on)).item()), int(on.numel()))
          )
          target_diff = on - off
          metrics["donor_model_diff_l1"].append(
              (float(torch.sum(torch.abs(predicted_diff - target_diff)).item()), int(target_diff.numel()))
          )
        else:
          target_diff = on - off
          low_pred = model._lowpass(predicted_diff)
          low_target = model._lowpass(target_diff)
          metrics["sim_lowpass_diff_l1"].append(
              (float(torch.sum(torch.abs(low_pred - low_target)).item()), int(low_target.numel()))
          )
          mask = model.roi_mask
          metrics["sim_roi_on_l1"].append(
              (
                  float(torch.sum(torch.abs(predicted_on[..., mask] - on[..., mask])).item()),
                  int(on[..., mask].numel()),
              )
          )

    exp_off = torch.from_numpy(arrays["exp_validation_off"][:64]).to(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(20261110)
    z1 = torch.randn(len(exp_off), model.cfg.latent_dim, generator=gen, device=device)
    z2 = torch.randn(len(exp_off), model.cfg.latent_dim, generator=gen, device=device)
    on1, _ = model.generate(exp_off, z1)
    on2, _ = model.generate(exp_off, z2)
    z_sensitivity = float(torch.mean(torch.abs(on1 - on2)).item())

  donor_off = arrays["exp_validation_off"]
  donor_on = arrays["exp_validation_on"]
  copy_l1 = float(np.mean(np.abs(donor_off - donor_on)))
  mean_on = donor_off + mean_train_diff[None]
  mean_diff_l1 = float(np.mean(np.abs(mean_on - donor_on)))
  result = {
      key: float(sum(total for total, _ in values) / sum(count for _, count in values))
      for key, values in metrics.items()
  }
  result.update({
      "donor_copy_on_l1": copy_l1,
      "donor_copy_diff_l1": copy_l1,
      "donor_mean_diff_on_l1": mean_diff_l1,
      "donor_mean_diff_diff_l1": mean_diff_l1,
      "latent_on_sensitivity": z_sensitivity,
  })
  return result


def train(out: Path) -> None:
  import torch

  cfg = binding(out)
  torch.set_num_threads(2)
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False
  torch.backends.cudnn.benchmark = False
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required")
  device = torch.device("cuda")
  seed = int(cfg["block"]["generator_seed"])
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  arrays = training_arrays(out)
  model_cfg = OffGuidedOnConfig(**cfg["model"])
  roi_mask = torch.from_numpy(mi.protected_mask(model_cfg.spectral_length))
  model = OffGuidedOnGAN(model_cfg, roi_mask).to(device)
  train_dir = out / "OFF_GUIDED_ON"
  checkpoints = train_dir / "checkpoints"
  checkpoints.mkdir(parents=True)
  mean_train_diff = np.mean(
      arrays["exp_train_on"] - arrays["exp_train_off"], axis=0, dtype=np.float64
  ).astype(np.float32)
  np.save(train_dir / "mean_train_diff.npy", mean_train_diff)
  history: dict[str, list] = {"train": [], "validation": []}
  rng = np.random.default_rng(seed)
  total_steps = 0
  write(out / "training_entry.json", {
      "status": "FORMAL_OFF_GUIDED_ON_G50_RUNNING",
      "pid": os.getpid(),
      "sim_train": len(arrays["sim_train_off"]),
      "sim_validation": len(arrays["sim_validation_off"]),
      "donor_train": len(arrays["exp_train_off"]),
      "donor_validation": len(arrays["exp_validation_off"]),
      "seed": seed,
      "epochs": EPOCHS,
      "batch_size": BATCH_SIZE,
      "GPU": torch.cuda.get_device_name(0),
  })

  best_value = float("inf")
  best_epoch = 0
  for epoch in range(1, EPOCHS + 1):
    sim_order = rng.permutation(len(arrays["sim_train_off"]))
    donor_order = rng.choice(
        len(arrays["exp_train_off"]), size=len(sim_order), replace=True
    )
    epoch_rows = []
    for start in range(0, len(sim_order), BATCH_SIZE):
      sim_idx = sim_order[start:start + BATCH_SIZE]
      donor_idx = donor_order[start:start + BATCH_SIZE]
      sim_off = torch.from_numpy(arrays["sim_train_off"][sim_idx]).to(device)
      sim_on = torch.from_numpy(arrays["sim_train_on"][sim_idx]).to(device)
      exp_off = torch.from_numpy(arrays["exp_train_off"][donor_idx]).to(device)
      exp_on = torch.from_numpy(arrays["exp_train_on"][donor_idx]).to(device)
      z_sim = torch.randn(len(sim_idx), model_cfg.latent_dim, device=device)
      z_exp = torch.randn(len(donor_idx), model_cfg.latent_dim, device=device)
      losses = model.train_step(sim_off, sim_on, exp_off, exp_on, z_sim, z_exp)
      if not all(np.isfinite(value) for value in losses.values()):
        raise RuntimeError("non-finite formal minibatch loss")
      epoch_rows.append(losses)
      total_steps += 1
      if total_steps == 1 or total_steps % 50 == 0:
        write(out / "progress.json", {
            "stage": "OFF_GUIDED_ON_GAN",
            "epoch": epoch,
            "minibatches_completed": total_steps,
            "minibatches_per_epoch": len(sim_order) // BATCH_SIZE,
            "epoch_budget": EPOCHS,
            "losses": losses,
            "pid": os.getpid(),
            "updated_unix": time.time(),
        })
    train_metrics = _mean_losses(epoch_rows)
    validation = _validation_metrics(model, arrays, mean_train_diff, device)
    history["train"].append(train_metrics)
    history["validation"].append(validation)
    payload = model.checkpoint(epoch, history)
    payload["mean_train_diff"] = mean_train_diff
    latest = checkpoints / "OFF_GUIDED_ON_latest.pt"
    torch.save(payload, latest)
    if validation["donor_model_on_l1"] < best_value:
      best_value = validation["donor_model_on_l1"]
      best_epoch = epoch
      torch.save(payload, checkpoints / "OFF_GUIDED_ON_best.pt")
    print(
        f"[off-guided] epoch={epoch}/{EPOCHS} "
        f"G={train_metrics['G_total']:.4f} "
        f"val_pair={validation['donor_model_on_l1']:.6f} "
        f"val_sim={validation['sim_lowpass_diff_l1']:.6f}",
        flush=True,
    )

  if total_steps != EPOCHS * 1000:
    raise RuntimeError(f"unexpected minibatch count: {total_steps}")
  epoch50 = checkpoints / "OFF_GUIDED_ON_epoch050.pt"
  torch.save(model.checkpoint(EPOCHS, history) | {"mean_train_diff": mean_train_diff}, epoch50)
  history_path = train_dir / "history.json"
  history_path.write_text(json.dumps(plain(history), indent=2) + "\n")
  final_validation = history["validation"][-1]
  gate_pass = (
      final_validation["donor_model_on_l1"] < final_validation["donor_copy_on_l1"]
      and final_validation["donor_model_on_l1"] < final_validation["donor_mean_diff_on_l1"]
      and final_validation["donor_model_diff_l1"] < final_validation["donor_copy_diff_l1"]
      and final_validation["donor_model_diff_l1"] < final_validation["donor_mean_diff_diff_l1"]
  )
  write(out / "training_completion.json", {
      "status": (
          "FORMAL_OFF_GUIDED_ON_G50_DONOR_GATE_PASS"
          if gate_pass else "FORMAL_OFF_GUIDED_ON_G50_DONOR_GATE_FAIL"
      ),
      "epochs": EPOCHS,
      "minibatches": total_steps,
      "selection": "fixed epoch50; best epoch reported diagnostically only",
      "best_donor_validation_epoch": best_epoch,
      "best_donor_validation_on_l1": best_value,
      "final_validation": final_validation,
      "donor_gate_pass": gate_pass,
      "checkpoint": str(epoch50),
      "checkpoint_sha256": sha(epoch50),
      "history_sha256": sha(history_path),
      "mean_train_diff_sha256": sha(train_dir / "mean_train_diff.npy"),
  })
  if not gate_pass:
    raise RuntimeError("held-out paired-donor necessary gate failed; do not export or run CAEQ")


def _load_model(out: Path, device):
  import torch

  done = read(out / "training_completion.json")
  if not done["donor_gate_pass"]:
    raise RuntimeError("donor gate did not pass")
  checkpoint = Path(done["checkpoint"])
  if sha(checkpoint) != done["checkpoint_sha256"]:
    raise RuntimeError("changed OFF-guided checkpoint")
  payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
  if int(payload["epoch"]) != EPOCHS:
    raise RuntimeError("formal export requires fixed epoch50")
  model = OffGuidedOnGAN.from_checkpoint(payload, device)
  model.eval()
  return model, done


def export(out: Path) -> None:
  import torch

  cfg = binding(out)
  device = torch.device("cuda")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required")
  model, done = _load_model(out, device)
  source = np.load(cfg["paths"]["source_O_bank"], mmap_mode="r")
  if source.shape != (10000, 2, 2, 2048) or source.dtype != np.float32:
    raise ValueError("unexpected source O bank")
  output = np.lib.format.open_memmap(
      out / "banks" / f"{ARM}_input.npy",
      mode="w+",
      dtype="float32",
      shape=source.shape,
  )
  latent = np.lib.format.open_memmap(
      out / "export_latent.npy",
      mode="w+",
      dtype="float32",
      shape=(len(source), model.cfg.latent_dim),
  )
  latent_seed = int(cfg["block"]["generator_seed"]) ^ 20261110
  rng = np.random.default_rng(latent_seed)
  max_off_difference = 0.0
  max_identity_error = 0.0
  on_abs_max = 0.0
  with torch.no_grad():
    for start in range(0, len(source), 64):
      stop = min(start + 64, len(source))
      indices = np.arange(start, stop)
      canonical = _canonical_rows(source, indices)
      z = rng.normal(size=(len(indices), model.cfg.latent_dim)).astype(np.float32)
      off = torch.from_numpy(canonical[:, 0]).to(device)
      on, diff = model.generate(off, torch.from_numpy(z).to(device))
      on_np = on.cpu().numpy().astype(np.float32)
      diff_np = diff.cpu().numpy().astype(np.float32)
      max_identity_error = max(
          max_identity_error,
          float(np.max(np.abs((on_np - canonical[:, 0]) - diff_np))),
      )
      on_abs_max = max(on_abs_max, float(np.max(np.abs(on_np))))
      generated = canonical.copy()
      generated[:, 1] = on_np
      exported = mi._mrsnet_order(generated)
      output[indices] = exported
      latent[indices] = z
      max_off_difference = max(
          max_off_difference,
          float(np.max(np.abs(exported[:, 0] - source[indices, 0]))),
      )
      if start % 2048 == 0:
        print(f"[off-guided-export] {stop}/10000", flush=True)
  output.flush()
  latent.flush()
  if max_off_difference != 0.0:
    raise AssertionError(f"conditional export changed OFF: {max_off_difference}")
  if max_identity_error > 4 * np.finfo(np.float32).eps:
    raise AssertionError(f"ON-OFF differs from generated DIFF: {max_identity_error}")
  final = np.load(out / "banks" / f"{ARM}_input.npy", mmap_mode="r")
  off_peak = np.hypot(final[:, 0, 1], final[:, 0, 0]).max(axis=1)
  if not np.allclose(off_peak, 1.0, rtol=2e-6, atol=2e-6):
    raise AssertionError("conditional export OFF maximum is not one")
  if not np.isfinite(final).all() or on_abs_max > 4.0:
    raise RuntimeError("conditional ON export has an unsafe numeric range")
  artifacts = {path.name: sha(path) for path in (out / "banks").iterdir()}
  write(out / "suite_export_acceptance.json", {
      "status": "MATCHED_OFF_GUIDED_ON_PILOT_EXPORT_ACCEPTED",
      "condition": CONDITION,
      "rows": len(source),
      "OFF_source": "accepted O bank, bitwise unchanged",
      "OFF_max_difference": max_off_difference,
      "ON_minus_OFF_vs_DIFF_max_difference": max_identity_error,
      "ON_absolute_max": on_abs_max,
      "final_normalisation": "inherited full-band complex OFF maximum; no ON rescaling",
      "latent_seed": latent_seed,
      "latent_sha256": sha(out / "export_latent.npy"),
      "checkpoint_sha256": done["checkpoint_sha256"],
      "artifact_sha256": artifacts,
  })


def _canonical_bank(path: Path, indices: np.ndarray) -> np.ndarray:
  bank = np.load(path, mmap_mode="r")
  return _canonical_rows(bank, indices)


def _paired_metrics(pair: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
  z = pair[:, :, 0] + 1j * pair[:, :, 1]
  off = z[:, 0, mask]
  on = z[:, 1, mask]
  dot = np.sum(np.conj(off) * on, axis=1)
  off_energy = np.sum(np.abs(off) ** 2, axis=1)
  on_energy = np.sum(np.abs(on) ** 2, axis=1)
  diff_energy = np.mean(np.abs(on - off) ** 2, axis=1)
  eps = np.finfo(np.float64).eps
  return {
      "complex_coherence": np.abs(dot) / np.sqrt(np.maximum(off_energy * on_energy, eps)),
      "difference_RMS": np.sqrt(diff_energy),
      "absolute_relative_phase_deg": np.abs(np.rad2deg(np.angle(dot))),
  }


def _summary(values: np.ndarray) -> dict:
  values = np.asarray(values, dtype=np.float64)
  if not np.isfinite(values).all():
    raise ValueError("non-finite paired diagnostic")
  return {
      "n": int(len(values)),
      "mean": float(values.mean()),
      "median": float(np.median(values)),
      "q25": float(np.quantile(values, 0.25)),
      "q75": float(np.quantile(values, 0.75)),
  }


def diagnostic(out: Path) -> None:
  cfg = binding(out)
  accepted = read(out / "suite_export_acceptance.json")
  for name, digest in accepted["artifact_sha256"].items():
    if sha(out / "banks" / name) != digest:
      raise RuntimeError(f"changed conditional bank artifact: {name}")
  with np.load(out / "membership_labels.npz") as membership:
    validation = np.asarray(membership["validation"], dtype=np.int64)
  source = Path(cfg["paths"]["source_block"])
  pairs = {
      "O": _canonical_bank(source / "banks/O_input.npy", validation),
      "P": _canonical_bank(source / "banks/P_input.npy", validation),
      ARM: _canonical_bank(out / "banks" / f"{ARM}_input.npy", validation),
  }
  exp_train, exp_validation, _, donor_validation = _full_scale_donor_pairs(
      out / "paired_donors.npz"
  )
  del exp_train
  masks = {
      "full": np.ones(2048, dtype=bool),
      "roi": mi.protected_mask(2048),
      "nonroi": ~mi.protected_mask(2048),
  }
  result = {}
  for name, pair in {**pairs, "real_validation_donors": exp_validation}.items():
    result[name] = {
        region: {
            metric: _summary(values)
            for metric, values in _paired_metrics(pair, mask).items()
        }
        for region, mask in masks.items()
    }
  sim_on_change = pairs[ARM][:, 1] - pairs["O"][:, 1]
  write(out / "pair_diagnostic.json", {
      "status": "MATCHED_OFF_GUIDED_ON_PILOT_DIAGNOSTIC_COMPLETE",
      "selection_role": "reported only; not used to select checkpoint or inspect benchmark",
      "simulation_validation_rows": int(len(validation)),
      "real_validation_donors": int(len(donor_validation)),
      "OFF_H_vs_O_max_difference": float(np.max(np.abs(pairs[ARM][:, 0] - pairs["O"][:, 0]))),
      "ON_H_vs_O_change_RMS": float(np.sqrt(np.mean(sim_on_change ** 2))),
      "metrics": result,
  })


def train_caeq(out: Path) -> None:
  cfg = binding(out)
  if not (out / "pair_diagnostic.json").is_file():
    raise RuntimeError("pair diagnostic must precede CAEQ")
  matched.caeq(out, ARM, 1)
  actual = read(out / "Q1_initial_weights.json")["sha256"]
  expected = cfg["baseline_initial_weight_sha256"]["Q1"]
  if actual != expected:
    raise RuntimeError("conditional Q1 initial weights differ from matched controls")


def evaluate(out: Path, direct_root: Path, offdiff_root: Path) -> None:
  cfg = binding(out)
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model

  with np.load(out / "benchmark_native.npz") as data:
    pairs = data["pairs"]
    reference = data["reference"]
    ids = data["ids"].tolist()
  benchmark_input, _ = mi.evaluation_input(pairs, "A")
  folder = out / "CAEQ/Q1" / ARM
  done = read(folder / "completion.json")
  if sha(folder / "model.keras") != done["model_sha256"]:
    raise RuntimeError("changed conditional CAEQ model")
  model = AutoencoderQuantifier.load(str(folder))
  raw = model.predict(benchmark_input, verbose=0)
  if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
    raise RuntimeError("invalid conditional benchmark prediction")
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
    raise RuntimeError("wrong conditional official benchmark output")
  result = {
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
      "status": "MATCHED_OFF_GUIDED_ON_PILOT_BENCHMARK_COMPLETE",
      "results": {f"Q1/{ARM}": result},
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream block with one nested CAEQ repeat",
  })

  source_results = read(Path(cfg["paths"]["source_block"]) / "benchmark_completion.json")["results"]
  direct_results = read(direct_root.resolve() / "block01/benchmark_completion.json")["results"]
  offdiff_results = read(offdiff_root.resolve() / "block01/benchmark_completion.json")["results"]
  controls = {
      "OFF_only_O": source_results["Q1/O"],
      "independent_pair_P": source_results["Q1/P"],
      "direct_joint_J": direct_results["Q1/J"],
      "joint_OFFDIFF_K": offdiff_results["Q1/K"],
  }
  pilot_value = float(result["official_5met_MAE"])
  comparisons = {
      name: {
          "control_5met_MAE": float(value["official_5met_MAE"]),
          "pilot_minus_control": pilot_value - float(value["official_5met_MAE"]),
      }
      for name, value in controls.items()
  }
  expansion_gate_pass = pilot_value < float(controls["independent_pair_P"]["official_5met_MAE"])
  write(out.parent / "pilot_summary.json", {
      "status": "MATCHED_OFF_GUIDED_ON_SINGLE_BLOCK_SCREEN_COMPLETE",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "pilot": result,
      "controls": controls,
      "comparisons": comparisons,
      "expansion_gate": "H < same-block/Q1 independent P",
      "expansion_gate_pass": expansion_gate_pass,
      "next_step": (
          "run Q2 before any block expansion"
          if expansion_gate_pass else "stop unchanged recipe; do not add Q2 or blocks"
      ),
      "interpretation_boundary": (
          "one block and one Q repeat; a screening result, not a replicated method conclusion"
      ),
  })


def run_worker(out: Path, stage: str) -> None:
  interpreter = (
      [str(ROOT / "run-tfgpu.sh")]
      if stage in ("environment", "caeq", "evaluate")
      else [sys.executable]
  )
  command = interpreter + [
      str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)
  ]
  log_path = out / f"{stage}.log"
  if log_path.exists():
    log_path = out / f"{stage}-retry-{int(time.time())}.log"
  with log_path.open("x") as stream:
    child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write(out / "status.json", {
        "status": "RUNNING",
        "stage": stage,
        "pipeline_pid": os.getpid(),
        "worker_pid": child.pid,
        "updated_unix": time.time(),
        "command": command,
        "log": str(log_path),
    })
    code = child.wait()
  if code:
    raise RuntimeError(f"{stage} exited {code}; inspect {log_path}")


def run_block(out: Path) -> None:
  binding(out)
  write(out / "pipeline_launch.json", {
      "pid": os.getpid(),
      "started_unix": time.time(),
      "launch_sha256": sha(out / "launch.json"),
  })
  stages = (
      ("train", out / "training_completion.json"),
      ("export", out / "suite_export_acceptance.json"),
      ("diagnostic", out / "pair_diagnostic.json"),
      ("environment", out / "tensorflow_environment.json"),
      ("caeq", out / "CAEQ/Q1" / ARM / "completion.json"),
      ("evaluate", out / "benchmark_completion.json"),
  )
  for stage, completion in stages:
    if not completion.is_file():
      run_worker(out, stage)
  write(out / "status.json", {
      "status": "BLOCK_COMPLETE",
      "pipeline_pid": os.getpid(),
      "completed_unix": time.time(),
  })
  write(out.parent / "queue_status.json", {
      "status": "COMPLETE",
      "summary_sha256": sha(out.parent / "pilot_summary.json"),
      "completed_unix": time.time(),
  })


def queue(root: Path) -> None:
  write(root / "queue_status.json", {
      "status": "RUNNING",
      "pid": os.getpid(),
      "started_unix": time.time(),
  })
  try:
    run_block(root / "block01")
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

  rng = np.random.default_rng(20261110)
  pair = rng.normal(scale=0.1, size=(5, 2, 2, 64)).astype(np.float32)
  mrsnet_order = mi._mrsnet_order(pair)
  recovered = np.ascontiguousarray(mrsnet_order[:, :, [1, 0], :])
  np.testing.assert_array_equal(recovered, pair)
  cfg = OffGuidedOnConfig(
      spectral_length=64,
      latent_dim=4,
      g_base=4,
      d_base=4,
      g_blocks=1,
      lowpass_kernel=5,
  )
  mask = torch.zeros(64, dtype=torch.bool)
  mask[16:32] = True
  model = OffGuidedOnGAN(cfg, mask)
  off = torch.from_numpy(pair[:, 0])
  z = torch.from_numpy(rng.normal(size=(5, 4)).astype(np.float32))
  on, diff = model.generate(off, z)
  torch.testing.assert_close(on - off, diff, rtol=0, atol=2e-7)
  print("OFF-guided ON pilot self-test PASS")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--stage",
      required=True,
      choices=(
          "self-test", "freeze", "train", "export", "diagnostic", "environment",
          "caeq", "evaluate", "block", "queue",
      ),
  )
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
  parser.add_argument("--direct-root", type=Path, default=DIRECT_ROOT)
  parser.add_argument("--offdiff-root", type=Path, default=OFFDIFF_ROOT)
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  if args.stage == "self-test":
    self_test()
  elif args.stage == "freeze":
    freeze(args.root, args.source_root)
  elif args.stage == "queue":
    queue(args.root.resolve())
  else:
    if args.output is None:
      parser.error(f"--output is required for stage {args.stage}")
    out = args.output.resolve()
    if args.stage == "train":
      train(out)
    elif args.stage == "export":
      export(out)
    elif args.stage == "diagnostic":
      diagnostic(out)
    elif args.stage == "environment":
      matched.tf_environment(out)
    elif args.stage == "caeq":
      train_caeq(out)
    elif args.stage == "evaluate":
      evaluate(out, args.direct_root, args.offdiff_root)
    elif args.stage == "block":
      run_block(out)


if __name__ == "__main__":
  main()
