#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched block01 pilot for label-preserving residual ON generation.

The completed H experiment predicted the whole DIFF from OFF. This version
keeps the accepted O-bank OFF lane, restores the original same-row S-bank DIFF
in the O normalisation, and lets a GAN add only a bounded non-ROI nuisance
residual. The old H code and artifacts are never modified.
"""

from __future__ import annotations

import argparse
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


SOURCE_ROOT = ROOT / "outputs/cycle_gan_run/matched_paired_on_20261103_v1"
DEFAULT_ROOT = (
    ROOT / "outputs/off_guided_on/matched_diff_preserving_on_pilot_20261110_v1"
)
ARM = "L"
CONDITION = "label-preserving DIFF plus bounded OFF-guided nuisance residual"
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


def _scaled_source_diff_rows(
    source_bank: np.ndarray,
    reference_bank: np.ndarray,
    indices: np.ndarray,
    *,
    chunk_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
  from models.off_guided_on.diff_preserving import (
      source_diff_in_reference_off_scale,
  )

  indices = np.asarray(indices, dtype=np.int64)
  output = np.empty((len(indices), 2, source_bank.shape[-1]), dtype=np.float32)
  ratios = np.empty(len(indices), dtype=np.float32)
  maximum_error = 0.0
  for start in range(0, len(indices), chunk_size):
    stop = min(start + chunk_size, len(indices))
    rows = indices[start:stop]
    source = _canonical_rows(source_bank, rows)
    reference = _canonical_rows(reference_bank, rows)
    diff, ratio, error = source_diff_in_reference_off_scale(source, reference)
    output[start:stop] = diff
    ratios[start:stop] = ratio
    maximum_error = max(maximum_error, error)
  return output, ratios, maximum_error


def _full_scale_donor_pairs(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
  scaled, _ = mi.finalise_mrsnet_pair(
      raw_pair, mi.protected_mask(raw_pair.shape[-1]), False
  )
  return scaled[train], scaled[validation], train, validation


def freeze(root: Path, source_root: Path) -> None:
  import torch
  from models.off_guided_on.diff_preserving import DiffPreservingConfig

  root = root.resolve()
  source_block = (source_root / "block01").resolve()
  out = root / "block01"
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW root under outputs/")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required before freezing the formal pilot")
  source_cfg = source_binding(source_block)
  accepted = read(source_block / "suite_export_acceptance.json")
  if accepted["status"] != "MATCHED_PAIRED_ON_SUITE_EXPORT_ACCEPTED":
    raise RuntimeError("source paired suite is not accepted")

  source_paths = {
      "launch": source_block / "launch.json",
      "acceptance": source_block / "suite_export_acceptance.json",
      "benchmark": source_block / "benchmark_completion.json",
      "membership": source_block / "membership_labels.npz",
      "benchmark_native": source_block / "benchmark_native.npz",
      "paired_donors": source_block / "paired_donors.npz",
      "paired_manifest": source_block / "paired_donor_manifest.csv",
      "S_input": source_block / "banks/S_input.npy",
      "O_input": source_block / "banks/O_input.npy",
      "P_input": source_block / "banks/P_input.npy",
      "full_target": source_block / "banks/full_target.npy",
      "labels": source_block / "banks/labels_sum.npy",
      "Q1_weights": source_block / "Q1_initial_weights.json",
      "Q2_weights": source_block / "Q2_initial_weights.json",
  }
  for path in source_paths.values():
    if not path.is_file():
      raise FileNotFoundError(path)
  for name in ("S_input.npy", "O_input.npy", "P_input.npy", "full_target.npy", "labels_sum.npy"):
    expected = accepted["artifact_sha256"].get(name)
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
      ("S_input", "S_input.npy"),
      ("O_input", "O_input.npy"),
      ("full_target", "full_target.npy"),
      ("labels", "labels_sum.npy"),
  ):
    link_modes[destination_name] = hardlink_or_copy(
        source_paths[source_name], banks / destination_name
    )

  model_cfg = DiffPreservingConfig()
  code = [
      Path(__file__).resolve(),
      ROOT / "models/off_guided_on/diff_preserving.py",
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
      banks / "S_input.npy",
      banks / "O_input.npy",
      banks / "full_target.npy",
      banks / "labels_sum.npy",
  ]
  launch = {
      "status": "MATCHED_DIFF_PRESERVING_ON_PILOT_BLOCK_FROZEN",
      "protocol_version": "matched-diff-preserving-on-v1-20261110",
      "authorization": "2026-11-10 user: 请你修改",
      "block": source_cfg["block"],
      "condition": {ARM: CONDITION},
      "scope": "block01, fixed G50, Q1/Q2 CAEQ, official 144-acquisition benchmark",
      "primary_endpoint": (
          "official max-normalised 5-met MAE on the fixed 144-acquisition phantom; "
          "report Cr/GABA/Gln/Glu/NAA"
      ),
      "selection": "fixed epoch50; no phantom-based generator or CAEQ selection",
      "prespecified_comparisons": ["L-O", "L-P"],
      "model": model_cfg.to_dict(),
      "construction": {
          "OFF": "accepted O bank OFF, kept bitwise fixed",
          "base_DIFF": (
              "same-row S ON-S OFF multiplied by the verified row scalar that maps "
              "S ON to O ON"
          ),
          "generated_DIFF": "base_DIFF + bounded residual(OFF,z)",
          "generated_ON": "O OFF + generated_DIFF",
          "protected_ROI": "residual exactly zero by construction",
      },
      "training": {
          "epochs": EPOCHS,
          "batch_size": BATCH_SIZE,
          "minibatches_per_epoch": 1000,
          "generator_seed": source_cfg["block"]["generator_seed"],
          "real_identity_branch": "paired experimental DIFF is an identity anchor",
          "real_critics": "paired experimental ON and ON-OFF",
          "sim_preservation": "global residual L1 plus low-pass residual L1",
      },
      "export_gate": (
          "finite outputs; O OFF bitwise unchanged; protected base DIFF unchanged to "
          "float32 tolerance; residual absolute maximum <= residual_scale"
      ),
      "baseline_initial_weight_sha256": {
          "Q1": read(source_paths["Q1_weights"])["sha256"],
          "Q2": read(source_paths["Q2_weights"])["sha256"],
      },
      "baseline_benchmark_sha256": sha(source_paths["benchmark"]),
      "paths": {
          "source_block": str(source_block),
          "source_S_bank": str(banks / "S_input.npy"),
          "source_O_bank": str(banks / "O_input.npy"),
          "source_P_bank": str(source_paths["P_input"]),
          "source_benchmark": str(source_paths["benchmark"]),
      },
      "link_modes": link_modes,
      "source_sha256": {str(path): sha(path) for path in code},
      "input_sha256": {str(path): sha(path) for path in input_paths},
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
      "caeq_repeats": 2,
      "condition": CONDITION,
      "created_unix": time.time(),
  })
  print(f"[freeze] {out} DIFF-preserving contract PASS", flush=True)


def training_arrays(out: Path) -> dict[str, np.ndarray]:
  cfg = binding(out)
  source_bank = np.load(cfg["paths"]["source_S_bank"], mmap_mode="r")
  reference_bank = np.load(cfg["paths"]["source_O_bank"], mmap_mode="r")
  with np.load(out / "membership_labels.npz") as membership:
    train = np.asarray(membership["train"], dtype=np.int64)
    validation = np.asarray(membership["validation"], dtype=np.int64)
  sim_train = _canonical_rows(reference_bank, train)
  sim_validation = _canonical_rows(reference_bank, validation)
  diff_train, ratio_train, error_train = _scaled_source_diff_rows(
      source_bank, reference_bank, train
  )
  diff_validation, ratio_validation, error_validation = _scaled_source_diff_rows(
      source_bank, reference_bank, validation
  )
  exp_train, exp_validation, donor_train, donor_validation = _full_scale_donor_pairs(
      out / "paired_donors.npz"
  )
  arrays = {
      "sim_train_off": sim_train[:, 0],
      "sim_train_base_diff": diff_train,
      "sim_validation_off": sim_validation[:, 0],
      "sim_validation_base_diff": diff_validation,
      "exp_train_off": exp_train[:, 0],
      "exp_train_on": exp_train[:, 1],
      "exp_validation_off": exp_validation[:, 0],
      "exp_validation_on": exp_validation[:, 1],
      "donor_train_indices": donor_train,
      "donor_validation_indices": donor_validation,
      "scale_ratio_train": ratio_train,
      "scale_ratio_validation": ratio_validation,
      "on_alignment_max_error": np.array(
          max(error_train, error_validation), dtype=np.float64
      ),
  }
  for name, array in arrays.items():
    if name.startswith(("donor_", "scale_ratio_")) or name == "on_alignment_max_error":
      continue
    if (
        array.dtype != np.float32
        or array.ndim != 3
        or array.shape[1:] != (2, 2048)
        or not np.isfinite(array).all()
    ):
      raise ValueError(f"invalid formal training array: {name}")
  return arrays


def _mean_losses(rows: list[dict[str, float]]) -> dict[str, float]:
  if not rows:
    raise ValueError("no minibatch losses")
  return {
      key: float(np.mean([row[key] for row in rows]))
      for key in rows[0]
  }


def _validation_metrics(model, arrays: dict[str, np.ndarray], device) -> dict[str, float]:
  import torch

  model.eval()
  donor_total = 0.0
  donor_count = 0
  residual_total = 0.0
  residual_count = 0
  lowpass_total = 0.0
  lowpass_count = 0
  roi_error = 0.0
  residual_max = 0.0
  with torch.no_grad():
    for start in range(0, len(arrays["exp_validation_off"]), 32):
      stop = min(start + 32, len(arrays["exp_validation_off"]))
      off = torch.from_numpy(arrays["exp_validation_off"][start:stop]).to(device)
      on = torch.from_numpy(arrays["exp_validation_on"][start:stop]).to(device)
      z = torch.zeros(len(off), model.cfg.latent_dim, device=device)
      predicted_on, _, _ = model.generate(off, on - off, z)
      donor_total += float(torch.sum(torch.abs(predicted_on - on)).item())
      donor_count += int(on.numel())

    for start in range(0, len(arrays["sim_validation_off"]), 32):
      stop = min(start + 32, len(arrays["sim_validation_off"]))
      off = torch.from_numpy(arrays["sim_validation_off"][start:stop]).to(device)
      base_diff = torch.from_numpy(
          arrays["sim_validation_base_diff"][start:stop]
      ).to(device)
      z = torch.zeros(len(off), model.cfg.latent_dim, device=device)
      _, predicted_diff, residual = model.generate(off, base_diff, z)
      residual_total += float(torch.sum(torch.abs(residual)).item())
      residual_count += int(residual.numel())
      low = model._lowpass(residual)
      lowpass_total += float(torch.sum(torch.abs(low)).item())
      lowpass_count += int(low.numel())
      roi_error = max(
          roi_error,
          float(torch.max(torch.abs(
              predicted_diff[..., model.roi_mask] - base_diff[..., model.roi_mask]
          )).item()),
      )
      residual_max = max(residual_max, float(residual.abs().max().item()))

    off = torch.from_numpy(arrays["sim_validation_off"][:64]).to(device)
    base_diff = torch.from_numpy(arrays["sim_validation_base_diff"][:64]).to(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(20261110)
    z1 = torch.randn(len(off), model.cfg.latent_dim, generator=gen, device=device)
    z2 = torch.randn(len(off), model.cfg.latent_dim, generator=gen, device=device)
    on1, _, _ = model.generate(off, base_diff, z1)
    on2, _, _ = model.generate(off, base_diff, z2)
    latent_sensitivity = float(torch.mean(torch.abs(on1 - on2)).item())

  return {
      "donor_identity_on_l1": donor_total / donor_count,
      "sim_residual_l1": residual_total / residual_count,
      "sim_lowpass_residual_l1": lowpass_total / lowpass_count,
      "sim_roi_diff_max_error": roi_error,
      "sim_residual_abs_max": residual_max,
      "latent_on_sensitivity": latent_sensitivity,
      "source_on_alignment_max_error": float(arrays["on_alignment_max_error"]),
      "scale_ratio_min": float(min(
          arrays["scale_ratio_train"].min(), arrays["scale_ratio_validation"].min()
      )),
      "scale_ratio_max": float(max(
          arrays["scale_ratio_train"].max(), arrays["scale_ratio_validation"].max()
      )),
  }


def train(out: Path) -> None:
  import torch
  from models.off_guided_on.diff_preserving import (
      DiffPreservingConfig,
      DiffPreservingOffGuidedOnGAN,
  )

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
  model_cfg = DiffPreservingConfig(**cfg["model"])
  model = DiffPreservingOffGuidedOnGAN(
      model_cfg, torch.from_numpy(mi.protected_mask(model_cfg.spectral_length))
  ).to(device)
  train_dir = out / "DIFF_PRESERVING_ON"
  checkpoints = train_dir / "checkpoints"
  checkpoints.mkdir(parents=True)
  history: dict[str, list] = {"train": [], "validation": []}
  rng = np.random.default_rng(seed)
  total_steps = 0
  write(out / "training_entry.json", {
      "status": "FORMAL_DIFF_PRESERVING_ON_G50_RUNNING",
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
      sim_diff = torch.from_numpy(arrays["sim_train_base_diff"][sim_idx]).to(device)
      exp_off = torch.from_numpy(arrays["exp_train_off"][donor_idx]).to(device)
      exp_on = torch.from_numpy(arrays["exp_train_on"][donor_idx]).to(device)
      z_sim = torch.randn(len(sim_idx), model_cfg.latent_dim, device=device)
      z_exp = torch.randn(len(donor_idx), model_cfg.latent_dim, device=device)
      losses = model.train_step(sim_off, sim_diff, exp_off, exp_on, z_sim, z_exp)
      if not all(np.isfinite(value) for value in losses.values()):
        raise RuntimeError("non-finite formal minibatch loss")
      epoch_rows.append(losses)
      total_steps += 1
      if total_steps == 1 or total_steps % 50 == 0:
        write(out / "progress.json", {
            "stage": "DIFF_PRESERVING_ON_GAN",
            "epoch": epoch,
            "minibatches_completed": total_steps,
            "minibatches_per_epoch": len(sim_order) // BATCH_SIZE,
            "epoch_budget": EPOCHS,
            "losses": losses,
            "pid": os.getpid(),
            "updated_unix": time.time(),
        })
    train_metrics = _mean_losses(epoch_rows)
    validation = _validation_metrics(model, arrays, device)
    history["train"].append(train_metrics)
    history["validation"].append(validation)
    torch.save(
        model.checkpoint(epoch, history),
        checkpoints / "DIFF_PRESERVING_ON_latest.pt",
    )
    print(
        f"[diff-preserving] epoch={epoch}/{EPOCHS} "
        f"G={train_metrics['G_total']:.4f} "
        f"res={validation['sim_residual_l1']:.6f} "
        f"roi={validation['sim_roi_diff_max_error']:.3g}",
        flush=True,
    )

  if total_steps != EPOCHS * 1000:
    raise RuntimeError(f"unexpected minibatch count: {total_steps}")
  epoch50 = checkpoints / "DIFF_PRESERVING_ON_epoch050.pt"
  torch.save(model.checkpoint(EPOCHS, history), epoch50)
  history_path = train_dir / "history.json"
  history_path.write_text(json.dumps(plain(history), indent=2) + "\n")
  final_validation = history["validation"][-1]
  eps = np.finfo(np.float32).eps
  gate_pass = (
      final_validation["sim_roi_diff_max_error"] <= 4 * eps
      and final_validation["sim_residual_abs_max"]
      <= model_cfg.residual_scale + 4 * eps
      and final_validation["source_on_alignment_max_error"] <= 2e-6
  )
  write(out / "training_completion.json", {
      "status": (
          "FORMAL_DIFF_PRESERVING_ON_G50_STRUCTURAL_GATE_PASS"
          if gate_pass else "FORMAL_DIFF_PRESERVING_ON_G50_STRUCTURAL_GATE_FAIL"
      ),
      "epochs": EPOCHS,
      "minibatches": total_steps,
      "selection": "fixed epoch50; no best-checkpoint selection",
      "final_validation": final_validation,
      "structural_gate_pass": gate_pass,
      "checkpoint": str(epoch50),
      "checkpoint_sha256": sha(epoch50),
      "history_sha256": sha(history_path),
  })
  if not gate_pass:
    raise RuntimeError("structural preservation gate failed; do not export or run CAEQ")


def _load_model(out: Path, device):
  import torch
  from models.off_guided_on.diff_preserving import DiffPreservingOffGuidedOnGAN

  done = read(out / "training_completion.json")
  if not done["structural_gate_pass"]:
    raise RuntimeError("structural gate did not pass")
  checkpoint = Path(done["checkpoint"])
  if sha(checkpoint) != done["checkpoint_sha256"]:
    raise RuntimeError("changed DIFF-preserving checkpoint")
  payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
  if int(payload["epoch"]) != EPOCHS:
    raise RuntimeError("formal export requires fixed epoch50")
  model = DiffPreservingOffGuidedOnGAN.from_checkpoint(payload, device)
  model.eval()
  return model, done


def export(out: Path) -> None:
  import torch

  cfg = binding(out)
  device = torch.device("cuda")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required")
  model, done = _load_model(out, device)
  source = np.load(cfg["paths"]["source_S_bank"], mmap_mode="r")
  reference = np.load(cfg["paths"]["source_O_bank"], mmap_mode="r")
  if source.shape != (10000, 2, 2, 2048) or reference.shape != source.shape:
    raise ValueError("unexpected source/reference bank shape")
  output = np.lib.format.open_memmap(
      out / "banks" / f"{ARM}_input.npy",
      mode="w+",
      dtype="float32",
      shape=reference.shape,
  )
  latent = np.lib.format.open_memmap(
      out / "export_latent.npy",
      mode="w+",
      dtype="float32",
      shape=(len(reference), model.cfg.latent_dim),
  )
  scale_ratio = np.lib.format.open_memmap(
      out / "source_to_reference_scale_ratio.npy",
      mode="w+",
      dtype="float32",
      shape=(len(reference),),
  )
  latent_seed = int(cfg["block"]["generator_seed"]) ^ 20261110
  rng = np.random.default_rng(latent_seed)
  max_off_difference = 0.0
  max_roi_diff_error = 0.0
  max_residual = 0.0
  max_on_alignment_error = 0.0
  on_abs_max = 0.0
  with torch.no_grad():
    for start in range(0, len(reference), 64):
      stop = min(start + 64, len(reference))
      indices = np.arange(start, stop)
      canonical = _canonical_rows(reference, indices)
      base_diff, ratios, alignment_error = _scaled_source_diff_rows(
          source, reference, indices, chunk_size=64
      )
      max_on_alignment_error = max(max_on_alignment_error, alignment_error)
      z = rng.normal(size=(len(indices), model.cfg.latent_dim)).astype(np.float32)
      off = torch.from_numpy(canonical[:, 0]).to(device)
      base = torch.from_numpy(base_diff).to(device)
      on, diff, residual = model.generate(off, base, torch.from_numpy(z).to(device))
      on_np = on.cpu().numpy().astype(np.float32)
      diff_np = diff.cpu().numpy().astype(np.float32)
      residual_np = residual.cpu().numpy().astype(np.float32)
      max_roi_diff_error = max(
          max_roi_diff_error,
          float(np.max(np.abs(
              diff_np[..., mi.protected_mask()] - base_diff[..., mi.protected_mask()]
          ))),
      )
      max_residual = max(max_residual, float(np.max(np.abs(residual_np))))
      on_abs_max = max(on_abs_max, float(np.max(np.abs(on_np))))
      generated = canonical.copy()
      generated[:, 1] = on_np
      exported = mi._mrsnet_order(generated)
      output[indices] = exported
      latent[indices] = z
      scale_ratio[indices] = ratios
      max_off_difference = max(
          max_off_difference,
          float(np.max(np.abs(exported[:, 0] - reference[indices, 0]))),
      )
      if start % 2048 == 0:
        print(f"[diff-preserving-export] {stop}/10000", flush=True)
  output.flush()
  latent.flush()
  scale_ratio.flush()
  eps = np.finfo(np.float32).eps
  if max_off_difference != 0.0:
    raise AssertionError(f"conditional export changed OFF: {max_off_difference}")
  if max_roi_diff_error > 4 * eps:
    raise AssertionError(f"protected DIFF changed: {max_roi_diff_error}")
  if max_residual > model.cfg.residual_scale + 4 * eps:
    raise AssertionError(f"residual exceeded configured bound: {max_residual}")
  if max_on_alignment_error > 2e-6:
    raise AssertionError(f"invalid S/O scale alignment: {max_on_alignment_error}")
  final = np.load(out / "banks" / f"{ARM}_input.npy", mmap_mode="r")
  if not np.isfinite(final).all() or on_abs_max > 4.0:
    raise RuntimeError("DIFF-preserving ON export has an unsafe numeric range")
  artifacts = {path.name: sha(path) for path in (out / "banks").iterdir()}
  write(out / "suite_export_acceptance.json", {
      "status": "MATCHED_DIFF_PRESERVING_ON_PILOT_EXPORT_ACCEPTED",
      "condition": CONDITION,
      "rows": len(reference),
      "OFF_source": "accepted O bank, bitwise unchanged",
      "OFF_max_difference": max_off_difference,
      "protected_DIFF_max_difference": max_roi_diff_error,
      "residual_absolute_max": max_residual,
      "residual_bound": model.cfg.residual_scale,
      "source_ON_alignment_max_error": max_on_alignment_error,
      "ON_absolute_max": on_abs_max,
      "normalisation": "inherited full-band complex O-OFF maximum; no ON rescaling",
      "latent_seed": latent_seed,
      "latent_sha256": sha(out / "export_latent.npy"),
      "scale_ratio_sha256": sha(out / "source_to_reference_scale_ratio.npy"),
      "checkpoint_sha256": done["checkpoint_sha256"],
      "artifact_sha256": artifacts,
  })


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
      raise RuntimeError(f"changed bank artifact: {name}")
  with np.load(out / "membership_labels.npz") as membership:
    validation = np.asarray(membership["validation"], dtype=np.int64)
  source_block = Path(cfg["paths"]["source_block"])
  pairs = {
      "S": _canonical_rows(np.load(cfg["paths"]["source_S_bank"], mmap_mode="r"), validation),
      "O": _canonical_rows(np.load(cfg["paths"]["source_O_bank"], mmap_mode="r"), validation),
      "P": _canonical_rows(np.load(cfg["paths"]["source_P_bank"], mmap_mode="r"), validation),
      ARM: _canonical_rows(np.load(out / "banks" / f"{ARM}_input.npy", mmap_mode="r"), validation),
  }
  base_diff, _, alignment_error = _scaled_source_diff_rows(
      np.load(cfg["paths"]["source_S_bank"], mmap_mode="r"),
      np.load(cfg["paths"]["source_O_bank"], mmap_mode="r"),
      validation,
  )
  preserved = pairs["O"].copy()
  preserved[:, 1] = preserved[:, 0] + base_diff
  pairs["base_DIFF_only"] = preserved
  _, exp_validation, _, donor_validation = _full_scale_donor_pairs(
      out / "paired_donors.npz"
  )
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
  generated_diff = pairs[ARM][:, 1] - pairs[ARM][:, 0]
  write(out / "pair_diagnostic.json", {
      "status": "MATCHED_DIFF_PRESERVING_ON_PILOT_DIAGNOSTIC_COMPLETE",
      "selection_role": "reported only; not used for checkpoint or benchmark selection",
      "simulation_validation_rows": int(len(validation)),
      "real_validation_donors": int(len(donor_validation)),
      "OFF_L_vs_O_max_difference": float(np.max(np.abs(pairs[ARM][:, 0] - pairs["O"][:, 0]))),
      "protected_DIFF_L_vs_base_max_difference": float(np.max(np.abs(
          generated_diff[..., mi.protected_mask()] - base_diff[..., mi.protected_mask()]
      ))),
      "source_ON_alignment_max_error": alignment_error,
      "metrics": result,
  })


def train_caeq(out: Path, repeat: int) -> None:
  cfg = binding(out)
  if not (out / "pair_diagnostic.json").is_file():
    raise RuntimeError("pair diagnostic must precede CAEQ")
  matched.caeq(out, ARM, repeat)
  actual = read(out / f"Q{repeat}_initial_weights.json")["sha256"]
  expected = cfg["baseline_initial_weight_sha256"][f"Q{repeat}"]
  if actual != expected:
    raise RuntimeError(f"Q{repeat} initial weights differ from matched controls")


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
      raise RuntimeError(f"changed CAEQ model: Q{repeat}")
    model = AutoencoderQuantifier.load(str(folder))
    raw = model.predict(benchmark_input, verbose=0)
    if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
      raise RuntimeError(f"invalid benchmark predictions: Q{repeat}")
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
  source_benchmark = Path(cfg["paths"]["source_benchmark"])
  if sha(source_benchmark) != cfg["baseline_benchmark_sha256"]:
    raise RuntimeError("matched source benchmark changed")
  controls = read(source_benchmark)["results"]
  for repeat in (1, 2):
    for arm in ("O", "P"):
      results[f"Q{repeat}/{arm}"] = controls[f"Q{repeat}/{arm}"]
  write(out / "benchmark_completion.json", {
      "status": "MATCHED_DIFF_PRESERVING_ON_PILOT_BENCHMARK_COMPLETE",
      "results": results,
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream block with two nested CAEQ repeats",
  })
  rows = {}
  for arm in (ARM, "O", "P"):
    values = [
        float(results[f"Q{repeat}/{arm}"]["official_5met_MAE"])
        for repeat in (1, 2)
    ]
    per_metabolite = {
        metabolite: {
            "Q_values": [
                float(results[f"Q{repeat}/{arm}"]["per_metabolite_MAE"][metabolite])
                for repeat in (1, 2)
            ]
        }
        for metabolite in mi.METABOLITES
    }
    for values_met in per_metabolite.values():
      values_met["mean_MAE"] = float(np.mean(values_met["Q_values"]))
    rows[arm] = {
        "condition": CONDITION if arm == ARM else controls[f"Q1/{arm}"]["condition"],
        "Q_values": values,
        "mean_5met_MAE": float(np.mean(values)),
        "per_metabolite": per_metabolite,
    }
  write(out / "pilot_summary.json", {
      "status": "MATCHED_DIFF_PRESERVING_ON_PILOT_SUMMARY_COMPLETE",
      "headline": "official max-normalised 5-met MAE (Cr/GABA/Gln/Glu/NAA)",
      "rows": rows,
      "comparisons": {
          "L-O": rows[ARM]["mean_5met_MAE"] - rows["O"]["mean_5met_MAE"],
          "L-P": rows[ARM]["mean_5met_MAE"] - rows["P"]["mean_5met_MAE"],
      },
      "interpretation_boundary": "single upstream block; Q1/Q2 are nested repeats",
  })


def run_worker(out: Path, stage: str, repeat: int | None = None) -> None:
  interpreter = (
      [str(ROOT / "run-tfgpu.sh")]
      if stage in ("environment", "caeq", "evaluate")
      else [sys.executable]
  )
  command = interpreter + [
      str(Path(__file__).resolve()), "--stage", stage, "--output", str(out.parent)
  ]
  if repeat is not None:
    command += ["--repeat", str(repeat)]
  label = stage + (f"-Q{repeat}" if repeat is not None else "")
  log_path = out / f"{label}.log"
  with log_path.open("x") as stream:
    child = subprocess.Popen(
        command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
    )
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


def run(root: Path) -> None:
  out = root / "block01"
  binding(out)
  write(out / "pipeline_launch.json", {
      "pid": os.getpid(),
      "started_unix": time.time(),
      "launch_sha256": sha(out / "launch.json"),
  })
  stages = [("environment", None), ("train", None), ("export", None), ("diagnostic", None)]
  stages += [("caeq", repeat) for repeat in (1, 2)]
  stages += [("evaluate", None)]
  for stage, repeat in stages:
    run_worker(out, stage, repeat=repeat)
  write(root / "queue_status.json", {
      "status": "COMPLETE",
      "summary_sha256": sha(out / "pilot_summary.json"),
      "completed_unix": time.time(),
  })


def self_test() -> None:
  from models.off_guided_on.diff_preserving import (
      DiffPreservingConfig,
      DiffPreservingOffGuidedOnGAN,
      source_diff_in_reference_off_scale,
  )
  import torch

  rng = np.random.default_rng(20261110)
  source = rng.normal(size=(4, 2, 2, 64)).astype(np.float32)
  ratio = np.array([0.6, 0.8, 1.0, 1.2], dtype=np.float32)
  reference = rng.normal(size=source.shape).astype(np.float32)
  reference[:, 1] = ratio[:, None, None] * source[:, 1]
  base_diff, recovered, error = source_diff_in_reference_off_scale(source, reference)
  np.testing.assert_allclose(recovered, ratio, rtol=2e-6, atol=2e-6)
  if error > 2e-6:
    raise AssertionError(error)
  mask = torch.zeros(64, dtype=torch.bool)
  mask[16:32] = True
  model = DiffPreservingOffGuidedOnGAN(
      DiffPreservingConfig(
          spectral_length=64,
          latent_dim=4,
          g_base=4,
          d_base=4,
          g_blocks=1,
          lowpass_kernel=5,
      ),
      mask,
  )
  off = torch.from_numpy(reference[:, 0])
  base = torch.from_numpy(base_diff)
  with torch.no_grad():
    on, generated_diff, residual = model.generate(off, base, torch.zeros(4, 4))
  torch.testing.assert_close(
      on - off,
      generated_diff,
      rtol=0,
      atol=4 * np.finfo(np.float32).eps,
  )
  torch.testing.assert_close(generated_diff[..., mask], base[..., mask], rtol=0, atol=0)
  if float(residual.abs().max()) > model.cfg.residual_scale:
    raise AssertionError("residual bound failed")
  print("[self-test] DIFF-preserving model and scale recovery PASS", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=(
      "self-test", "freeze", "environment", "train", "export", "diagnostic",
      "caeq", "evaluate", "run",
  ))
  parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()
  root = args.output.resolve()
  out = root / "block01"
  try:
    if args.stage == "self-test":
      self_test()
    elif args.stage == "freeze":
      freeze(root, args.source_root.resolve())
    elif args.stage == "environment":
      matched.tf_environment(out)
    elif args.stage == "train":
      train(out)
    elif args.stage == "export":
      export(out)
    elif args.stage == "diagnostic":
      diagnostic(out)
    elif args.stage == "caeq":
      if args.repeat is None:
        raise ValueError("--repeat is required")
      train_caeq(out, args.repeat)
    elif args.stage == "evaluate":
      evaluate(out)
    elif args.stage == "run":
      run(root)
  except Exception:
    target = out if out.exists() and out.is_dir() else root
    if target.exists():
      write(target / f"failure_{args.stage}_{int(time.time())}.json", {
          "stage": args.stage,
          "pid": os.getpid(),
          "traceback": traceback.format_exc(),
          "failed_unix": time.time(),
      })
    raise
