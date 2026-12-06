#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched clean-OFF unlocked-transfer controls.

The three controls inherit the completed clean-OFF component-suite identities,
splits, donors, seeds, targets and benchmark.  They change OFF only:

* UP: empirical donor-minus-TRAIN-mean transfer over the full band;
* UG: a freshly trained CycleGAN without ROI locking or an ROI-only D view;
* UF: a freshly trained CFM whose donor residual target spans the full band.

All final CAEQ inputs use the full-band complex OFF maximum.  ON remains the
exact noisy simulated ON used by the matched clean-OFF component suite.
"""
from __future__ import annotations

import argparse
import copy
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

from models.cfm.analysis import run_matched_fullband_f as cfm
from models.cfm.models import VectorField1D
from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_clean_off_component_suite as clean
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


SOURCE_ROOT = ROOT / "outputs/cycle_gan_run/clean_off_component_suite_20261027_v3"
DEFAULT_ROOT = ROOT / "outputs/cycle_gan_run/clean_off_unlocked_suite_20261028_v1"
ARMS = ("UP", "UG", "UF")
ARM_NAMES = {
    "UP": "Paste-Unlocked",
    "UG": "GAN-Unlocked",
    "UF": "CFM-Unlocked",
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


def unlocked_training_arrays(
    donors: np.ndarray,
    mean_sim_off: np.ndarray,
    donor_indices: np.ndarray,
    residual_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
  """Return the locked-F condition and an unlocked full-band target."""
  mask = mi.protected_mask(donors.shape[-1])
  selected = np.ascontiguousarray(donors[donor_indices], dtype=np.float32)
  hp = cfm._highpass(selected, 33)
  condition = np.zeros_like(selected)
  condition[..., mask] = np.float32(0.5) * hp[..., mask]
  target = selected - np.asarray(mean_sim_off, dtype=np.float32)[None]
  scale = (float(np.sqrt(np.mean(np.square(target, dtype=np.float64))))
           if residual_scale is None else float(residual_scale))
  if not np.isfinite(scale) or scale < 1e-8:
    raise ValueError("invalid unlocked full-band CFM residual scale")
  standardized = (target / np.float32(scale)).astype(np.float32)
  if not np.isfinite(condition).all() or not np.isfinite(standardized).all():
    raise ValueError("nonfinite unlocked CFM arrays")
  if np.count_nonzero(condition[..., ~mask]):
    raise AssertionError("CFM condition crossed the declared ROI")
  return condition, standardized, scale


def freeze(out: Path, source_block: Path) -> None:
  import torch

  out = out.resolve()
  source_block = source_block.resolve()
  if out.exists() or not out.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW block directory under outputs/")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required")
  source_cfg = clean.binding(source_block)
  if read(source_block / "status.json").get("status") != "BLOCK_COMPLETE":
    raise RuntimeError("source clean-OFF block is not complete")
  source_acceptance = read(source_block / "suite_export_acceptance.json")
  if source_acceptance.get("status") != "CLEAN_OFF_COMPONENT_SUITE_EXPORT_ACCEPTED":
    raise RuntimeError("source clean-OFF export is not accepted")

  required = [
      source_block / "launch.json",
      source_block / "suite_export_acceptance.json",
      source_block / "membership_labels.npz",
      source_block / "benchmark_native.npz",
      source_block / "base_cleanOFF_noisyON.npy",
      source_block / "clean_construction.npz",
      source_block / "full_target.npy",
      source_block / "labels_sum.npy",
      Path(source_cfg["paths"]["donor_pool"]),
      ROOT / source_cfg["block"]["SIM_manifest"],
      ROOT / source_cfg["block"]["donor_split_manifest"],
  ]
  missing = [str(path) for path in required if not path.is_file()]
  if missing:
    raise FileNotFoundError("missing frozen source: " + ", ".join(missing))

  out.mkdir(parents=True)
  link_modes = {}
  for name in ("membership_labels.npz", "benchmark_native.npz"):
    shutil.copyfile(source_block / name, out / name)
    link_modes[name] = "copy"
  for name in ("base_cleanOFF_noisyON.npy", "full_target.npy", "labels_sum.npy"):
    link_modes[name] = hardlink_or_copy(source_block / name, out / name)
  shutil.copyfile(source_block / "clean_construction.npz", out / "clean_construction.npz")
  link_modes["clean_construction.npz"] = "copy"

  base = np.load(out / "base_cleanOFF_noisyON.npy", mmap_mode="r")
  if base.shape != (10000, 2, 2, 2048):
    raise RuntimeError("unexpected base-pair shape")
  with np.load(out / "membership_labels.npz") as membership:
    if (len(membership["train"]), len(membership["validation"])) != (8000, 2000):
      raise RuntimeError("unexpected SIM split")
  with np.load(source_cfg["paths"]["donor_pool"]) as donor_data, np.load(
          out / "clean_construction.npz") as construction:
    donors = donor_data["scaled_off"]
    dti = construction["donor_train_indices"]
    dvi = construction["donor_validation_indices"]
    assignment = construction["donor_assignment"]
    mean_clean = construction["mean_sim_off"]
    if not np.isin(assignment, dti).all():
      raise RuntimeError("production donor assignments are not TRAIN-only")
    _, train_target, residual_scale = unlocked_training_arrays(donors, mean_clean, dti)
    _, val_target, _ = unlocked_training_arrays(
        donors, mean_clean, dvi, residual_scale=residual_scale)
    train_rms = float(np.sqrt(np.mean(np.square(train_target, dtype=np.float64))))
    if abs(train_rms - 1.0) > 1e-5 or len(val_target) != len(dvi):
      raise AssertionError("unlocked CFM target preparation failed")

  gan_options = copy.deepcopy(source_cfg["GAN_options"])
  gan_options.update({
      "seed": int(source_cfg["block"]["generator_seed"]),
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
      "cyc_roi_noise_inject": False,
      "cyc_exp_discriminator_view": "full",
  })
  if gan_options.get("cyc_roi_noise_inject") or gan_options.get("cyc_exp_discriminator_view") != "full":
    raise AssertionError("unlocked CycleGAN settings were not applied")
  if (gan_options.get("cyc_g_sim_to_exp_arch") != "resnet"
          or not gan_options.get("cyc_d_spectral_norm")
          or not gan_options.get("cyc_d_no_norm")
          or gan_options.get("cyc_g_sim_to_exp_noise_cond")):
    raise RuntimeError("GAN architecture differs from the matched recipe")

  source_paths = [
      Path(__file__),
      ROOT / "models/cyclegan/GAN_check/analysis/run_clean_off_component_suite.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cfm/analysis/run_matched_fullband_f.py",
      ROOT / "models/cfm/models.py",
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/cyclegan_train_torch.py",
      ROOT / "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "mrsnet/dataset.py",
      ROOT / "mrsnet.py",
      ROOT / "run-tfgpu.sh",
  ]
  input_hashes = {str(path): sha(path) for path in required}
  for path in (
      out / "membership_labels.npz",
      out / "benchmark_native.npz",
      out / "base_cleanOFF_noisyON.npy",
      out / "clean_construction.npz",
      out / "full_target.npy",
      out / "labels_sum.npy",
  ):
    input_hashes[str(path)] = sha(path)

  launch = {
      "status": "CLEAN_OFF_UNLOCKED_BLOCK_FROZEN",
      "protocol_version": "clean-off-unlocked-suite-v1-20261028",
      "authorization": "2026-10-28 user: SIM-Full not required; run the other three under the current matched protocol",
      "source_clean_block": str(source_block),
      "block": copy.deepcopy(source_cfg["block"]),
      "arms": ARM_NAMES,
      "arm_order": list(ARMS),
      "scope": "one clean-OFF/noisy-ON upstream replicate; three full-band unlocked OFF transfers; two nested CAEQ repeats",
      "base_pair": "clean simulated OFF plus exact original noisy simulated ON",
      "interventions": {
          "UP": "base clean OFF plus assigned donor OFF minus block TRAIN clean-SIM OFF mean, across the full band",
          "UG": "fresh CycleGAN with full discriminator view and no ROI-locked construction; raw generated OFF retained across the full band",
          "UF": "fresh CFM with the matched ROI condition and donor-minus-TRAIN-mean target across the full band",
      },
      "GAN_options": gan_options,
      "CFM": {
          "architecture": "VectorField1D(in_channels=2,cond_channels=2,base=64,n_blocks=6)",
          "training_seed": int(source_cfg["CFM"]["training_seed"]),
          "sampling_seed": int(source_cfg["CFM"]["sampling_seed"]),
          "steps": 6000,
          "batch_size": 64,
          "learning_rate": 2e-4,
          "checkpoint_selection": "fixed final step 6000; no benchmark selection",
          "target": "production donor OFF minus block TRAIN clean-SIM OFF mean over the complete band",
          "condition": "production 0.5*HP33 donor OFF, hard-masked to the same ROI as matched F",
          "sampler": "Heun",
          "sampling_steps": 32,
          "sampling_chunk": 64,
          "residual_scale": residual_scale,
      },
      "CAEQ": copy.deepcopy(source_cfg["CAEQ"]),
      "paths": {
          "prep": source_cfg["paths"]["prep"],
          "base_pair": str(out / "base_cleanOFF_noisyON.npy"),
          "construction": str(out / "clean_construction.npz"),
          "donor_pool": source_cfg["paths"]["donor_pool"],
          "source_manifest": source_cfg["paths"]["source_manifest"],
          "donor_split": source_cfg["paths"]["donor_split"],
          "full_target": str(out / "full_target.npy"),
          "labels_sum": str(out / "labels_sum.npy"),
      },
      "fixed_variables": [
          "10000 simulation identities and labels",
          "clean simulated OFF and exact original noisy simulated ON",
          "8000/2000 membership",
          "block donor split and assignment",
          "generator and CFM training/sampling seeds",
          "full-band complex OFF maximum for final CAEQ input",
          "CAEQ initialisation and shuffle seeds",
          "native 144 benchmark identities and references",
      ],
      "intended_differences": [
          "UP replaces protected ROI texture with empirical full-band donor deviation",
          "UG replaces the ROI-locked GAN training/export with full-band GAN training/export",
          "UF removes the Non-ROI target mask and applies the generated CFM residual over the full band",
      ],
      "linked_inputs": link_modes,
      "source_sha256": {str(path): sha(path) for path in source_paths},
      "input_sha256": input_hashes,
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
  print(f"[freeze] {source_cfg['block']['id']} unlocked contract PASS", flush=True)


def train_gan(out: Path) -> None:
  matched.gan(out)


def train_cfm(out: Path) -> None:
  import torch

  cfg = binding(out)
  spec = cfg["CFM"]
  with np.load(cfg["paths"]["donor_pool"]) as donor_data, np.load(
          cfg["paths"]["construction"]) as construction:
    donors = donor_data["scaled_off"]
    mean_clean = construction["mean_sim_off"]
    dti = construction["donor_train_indices"]
    dvi = construction["donor_validation_indices"]
    train_cond, train_target, scale = unlocked_training_arrays(donors, mean_clean, dti)
    val_cond, val_target, _ = unlocked_training_arrays(
        donors, mean_clean, dvi, residual_scale=scale)
  if abs(scale - float(spec["residual_scale"])) > 1e-10:
    raise RuntimeError("frozen unlocked CFM scale changed")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required; no CPU fallback")
  dev = torch.device("cuda")
  torch.set_num_threads(2)
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False
  torch.backends.cudnn.benchmark = False
  seed = int(spec["training_seed"])
  torch.manual_seed(seed)
  rng = np.random.default_rng(seed)
  net = VectorField1D(in_channels=2, cond_channels=2).to(dev)
  optimizer = torch.optim.Adam(net.parameters(), lr=float(spec["learning_rate"]))
  cond_t = torch.from_numpy(train_cond).to(dev)
  target_t = torch.from_numpy(train_target).to(dev)
  val_cond_t = torch.from_numpy(val_cond).to(dev)
  val_target_t = torch.from_numpy(val_target).to(dev)
  val_gen = torch.Generator(device=dev).manual_seed(seed ^ 0x51A7)
  val_x0 = torch.randn(val_target_t.shape, generator=val_gen, device=dev)
  val_t = torch.rand((len(val_target_t),), generator=val_gen, device=dev)
  steps = int(spec["steps"])
  batch_size = int(spec["batch_size"])
  history = []
  started = time.time()
  for step in range(1, steps + 1):
    idx = torch.as_tensor(rng.choice(len(train_target), batch_size), device=dev)
    x1 = target_t[idx]
    condition = cond_t[idx]
    x0 = torch.randn_like(x1)
    t = torch.rand((batch_size,), device=dev)
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
    loss = torch.mean((net(xt, t, condition) - (x1 - x0)) ** 2)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step == 1 or step % 100 == 0 or step == steps:
      if not torch.isfinite(loss):
        raise RuntimeError("nonfinite unlocked CFM loss")
      record = {"step": step, "train_loss": float(loss.detach()),
                "elapsed_seconds": time.time() - started}
      if step == 1 or step % 500 == 0 or step == steps:
        with torch.no_grad():
          vt = ((1 - val_t[:, None, None]) * val_x0
                + val_t[:, None, None] * val_target_t)
          val_loss = torch.mean(
              (net(vt, val_t, val_cond_t) - (val_target_t - val_x0)) ** 2)
        if not torch.isfinite(val_loss):
          raise RuntimeError("nonfinite unlocked CFM validation loss")
        record["validation_loss"] = float(val_loss)
        history.append(record)
        print(f"[CFM-unlocked] step={step}/{steps} train={float(loss.detach()):.6f} "
              f"val={float(val_loss):.6f}", flush=True)
      write(out / "progress.json", {"stage": "CFM_UNLOCKED_TRAIN", "pid": os.getpid(), **record})
  checkpoint = out / "CFM" / "unlocked_fullband_step6000.pt"
  checkpoint.parent.mkdir(parents=True)
  torch.save({
      "state": {key: value.detach().cpu() for key, value in net.state_dict().items()},
      "training_seed": seed,
      "steps": steps,
      "batch_size": batch_size,
      "learning_rate": float(spec["learning_rate"]),
      "residual_scale": scale,
      "condition": spec["condition"],
      "target": spec["target"],
      "history": history,
  }, checkpoint)
  write(out / "cfm_completion.json", {
      "status": "UNLOCKED_CFM_TRAINING_COMPLETE",
      "checkpoint": str(checkpoint),
      "checkpoint_sha256": sha(checkpoint),
      "fixed_step": steps,
      "train_donors": len(train_target),
      "validation_donors": len(val_target),
      "residual_scale": scale,
      "history": history,
      "elapsed_seconds": time.time() - started,
      "benchmark_accessed": False,
  })


def export(out: Path) -> None:
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import (
      _build_g_sim_to_exp,
      _highpass,
      _load_model_config,
  )

  cfg = binding(out)
  gan_done = read(out / "gan_completion.json")
  gan_checkpoint = Path(gan_done["checkpoint"])
  if sha(gan_checkpoint) != gan_done["checkpoint_sha256"]:
    raise RuntimeError("unlocked GAN checkpoint changed")
  gan_state = torch.load(gan_checkpoint, map_location="cpu", weights_only=False)
  if int(gan_state["epoch"]) != 50:
    raise RuntimeError("wrong unlocked GAN checkpoint")
  gan_spec = _load_model_config(out / "GAN", "OFF")
  if gan_spec.roi_noise_inject or gan_spec.exp_discriminator_view != "full":
    raise RuntimeError("saved GAN is not unlocked")
  generator = _build_g_sim_to_exp(gan_spec).to("cuda")
  generator.load_state_dict(gan_state["model_state"]["G_sim_to_exp"])
  generator.eval()

  cfm_done = read(out / "cfm_completion.json")
  cfm_checkpoint = Path(cfm_done["checkpoint"])
  if sha(cfm_checkpoint) != cfm_done["checkpoint_sha256"]:
    raise RuntimeError("unlocked CFM checkpoint changed")
  cfm_state = torch.load(cfm_checkpoint, map_location="cpu", weights_only=False)
  net = VectorField1D(in_channels=2, cond_channels=2).to("cuda")
  net.load_state_dict(cfm_state["state"])
  net.eval()

  base = np.load(cfg["paths"]["base_pair"], mmap_mode="r")
  with np.load(cfg["paths"]["donor_pool"]) as donor_data, np.load(
          cfg["paths"]["construction"]) as construction:
    donors = donor_data["scaled_off"]
    assignment = construction["donor_assignment"]
    mean_clean = construction["mean_sim_off"]
  mask = mi.protected_mask(base.shape[-1])
  banks = out / "banks"
  banks.mkdir()
  arrays = {
      arm: np.lib.format.open_memmap(
          banks / f"{arm}_input.npy", mode="w+", dtype="float32", shape=base.shape)
      for arm in ARMS
  }
  link_modes = {
      "full_target.npy": hardlink_or_copy(Path(cfg["paths"]["full_target"]), banks / "full_target.npy"),
      "labels_sum.npy": hardlink_or_copy(Path(cfg["paths"]["labels_sum"]), banks / "labels_sum.npy"),
  }
  sampling_gen = torch.Generator(device="cuda").manual_seed(int(cfg["CFM"]["sampling_seed"]))
  sampling_steps = int(cfg["CFM"]["sampling_steps"])
  chunk = int(cfg["CFM"]["sampling_chunk"])
  cfm_scale = np.float32(cfm_state["residual_scale"])
  raw_on_delta = 0.0
  paste_formula_delta = 0.0
  roi_transfer_rms = {arm: [] for arm in ARMS}
  started = time.time()
  with torch.no_grad():
    for start in range(0, len(base), chunk):
      stop = min(start + chunk, len(base))
      ix = np.arange(start, stop)
      z = np.asarray(base[ix]).copy()
      donor_rows = np.ascontiguousarray(donors[assignment[ix]], dtype=np.float32)
      hp = _highpass(torch.from_numpy(donor_rows), 33).numpy().astype(np.float32)
      condition = np.zeros_like(donor_rows)
      condition[..., mask] = np.float32(0.5) * hp[..., mask]

      scaled, scalar = mi.finalise_pair(z, mask, False)
      generated = generator(torch.from_numpy(scaled[:, 0]).to("cuda")).cpu().numpy().astype(np.float32)
      generated = mi.restore_gan_off(generated, scalar)
      sampled = cfm._sample_heun(
          net, torch.from_numpy(condition).to("cuda"), sampling_steps, sampling_gen)
      residual = (sampled.cpu().numpy() * cfm_scale).astype(np.float32)

      off = {
          "UP": z[:, 0] + donor_rows - mean_clean[None],
          "UG": generated,
          "UF": z[:, 0] + residual,
      }
      expected_paste = z[:, 0] + donor_rows - mean_clean[None]
      paste_formula_delta = max(
          paste_formula_delta, float(np.max(np.abs(off["UP"] - expected_paste))))
      for arm in ARMS:
        pair = z.copy()
        pair[:, 0] = off[arm]
        raw_on_delta = max(
            raw_on_delta, float(np.max(np.abs(pair[:, 1] - z[:, 1]))))
        roi_transfer_rms[arm].append(np.sqrt(np.mean(
            np.square(pair[:, 0, :, mask] - z[:, 0, :, mask], dtype=np.float64),
            axis=(1, 2))))
        final, denominator = mi.finalise_mrsnet_pair(pair, mask, False)
        expected_denominator = np.hypot(pair[:, 0, 0], pair[:, 0, 1]).max(axis=-1)
        np.testing.assert_array_equal(denominator, expected_denominator)
        arrays[arm][ix] = mi._mrsnet_order(final)
      if start == 0 or stop == len(base) or stop % 1024 == 0:
        print(f"[unlocked-export] {stop}/{len(base)}", flush=True)
        write(out / "progress.json", {
            "stage": "UNLOCKED_EXPORT", "rows": stop, "total": len(base),
            "pid": os.getpid(), "elapsed_seconds": time.time() - started,
        })
  for array in arrays.values():
    array.flush()
  if raw_on_delta != 0.0 or paste_formula_delta != 0.0:
    raise AssertionError("unlocked export identity check failed")
  roi_stats = {}
  for arm, pieces in roi_transfer_rms.items():
    values = np.concatenate(pieces)
    roi_stats[arm] = {
        "mean": float(values.mean()),
        "sample_SD_ddof1": float(values.std(ddof=1)),
        "median": float(np.median(values)),
    }
  artifacts = {path.name: sha(path) for path in banks.iterdir()}
  write(out / "suite_export_acceptance.json", {
      "status": "CLEAN_OFF_UNLOCKED_SUITE_EXPORT_ACCEPTED",
      "rows": len(base),
      "arms": ARM_NAMES,
      "base_OFF": "clean simulated OFF",
      "base_ON": "exact original noisy simulated ON; unchanged before final scaling",
      "all_interventions_modify_OFF_only": True,
      "all_transfer_outputs_retained_over_full_band": True,
      "final_full_band_complex_OFF_normalisation": True,
      "raw_ON_max_difference": raw_on_delta,
      "Paste_full_band_formula_max_difference": paste_formula_delta,
      "ROI_transfer_complex_RMS": roi_stats,
      "GAN_checkpoint_sha256": gan_done["checkpoint_sha256"],
      "CFM_checkpoint_sha256": cfm_done["checkpoint_sha256"],
      "linked_targets": link_modes,
      "artifact_sha256": artifacts,
      "elapsed_seconds": time.time() - started,
  })


def train_caeq(out: Path, arm: str, repeat: int) -> None:
  if arm not in ARMS:
    raise ValueError(arm)
  matched.caeq(out, arm, repeat)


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
        raise RuntimeError(f"saved CAEQ changed: {arm} Q{repeat}")
      model = AutoencoderQuantifier.load(str(folder))
      raw = model.predict(benchmark_input, verbose=0)
      if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
        raise RuntimeError(f"invalid predictions: {arm} Q{repeat}")
      model.predict = lambda inp, verbose=0, values=raw: values.copy()
      analyse_model(
          model, benchmark_input, reference.copy(), str(folder), "benchmark_all_max",
          id=ids, norm="max", save_conc=True, verbose=0,
          image_dpi=[], create_plots=False,
      )
      result_path = folder / "benchmark_all_max_concentration_errors.json"
      official = read(result_path)
      if official["norm"] != "max" or len(official["predicted"]) != 144:
        raise RuntimeError("wrong official benchmark output")
      results[f"Q{repeat}/{arm}"] = {
          "condition": ARM_NAMES[arm],
          "official_5met_MAE": official["total"]["abserror"]["mean"],
          "per_metabolite_MAE": {
              met: official[met]["abserror"]["mean"] for met in mi.METABOLITES
          },
          "official_JSON_sha256": sha(result_path),
      }
      tf.keras.backend.clear_session()
  write(out / "benchmark_completion.json", {
      "status": "CLEAN_OFF_UNLOCKED_BLOCK_BENCHMARK_COMPLETE",
      "results": results,
      "benchmark_rows": 144,
      "normalisation": "official max",
      "replication_scope": "one upstream block with two nested Q repeats",
      "source_clean_block": cfg["source_clean_block"],
  })


def run_worker(out: Path, stage: str, arm: str | None = None, repeat: int | None = None) -> None:
  interpreter = ([str(ROOT / "run-tfgpu.sh")]
                 if stage in ("environment", "caeq", "evaluate") else [sys.executable])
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
  if not (out / "suite_export_acceptance.json").exists():
    run_worker(out, "export")
  if not (out / "tensorflow_environment.json").exists():
    run_worker(out, "environment")
  for repeat in (1, 2):
    for arm in ARMS:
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
  initial_weight_checks = []
  for block_id in ("block01", "block02", "block03"):
    out = root / block_id
    result = read(out / "benchmark_completion.json")["results"]
    source_block = Path(read(out / "launch.json")["source_clean_block"])
    for repeat in (1, 2):
      new_initial = read(out / f"Q{repeat}_initial_weights.json")
      source_initial = read(source_block / f"Q{repeat}_initial_weights.json")
      initial_weight_checks.append({
          "block": block_id,
          "repeat": repeat,
          "new_sha256": new_initial["sha256"],
          "source_sha256": source_initial["sha256"],
          "exact_match": new_initial["sha256"] == source_initial["sha256"],
      })
      for arm in ARMS:
        rows.append({
            "block": block_id,
            "repeat": repeat,
            "arm": arm,
            **result[f"Q{repeat}/{arm}"],
        })
  if not all(item["exact_match"] for item in initial_weight_checks):
    raise RuntimeError("CAEQ initial weights do not match the source clean-OFF suite")
  conditions = {}
  for arm in ARMS:
    block_values = []
    per_met = {met: [] for met in mi.METABOLITES}
    for block_id in ("block01", "block02", "block03"):
      selected = [row for row in rows if row["arm"] == arm and row["block"] == block_id]
      block_values.append(float(np.mean([row["official_5met_MAE"] for row in selected])))
      for met in mi.METABOLITES:
        per_met[met].append(float(np.mean(
            [row["per_metabolite_MAE"][met] for row in selected])))
    conditions[arm] = {
        "name": ARM_NAMES[arm],
        "5met_MAE": {
            "block_means": block_values,
            "mean": float(np.mean(block_values)),
            "sample_SD_ddof1": float(np.std(block_values, ddof=1)),
        },
        "per_metabolite": {
            met: {
                "block_means": values,
                "mean": float(np.mean(values)),
                "sample_SD_ddof1": float(np.std(values, ddof=1)),
            }
            for met, values in per_met.items()
        },
    }
  write(root / "three_block_summary.json", {
      "status": "PASS",
      "protocol": "clean-OFF plus exact original noisy-ON; unlocked full-band transfers",
      "training_blocks": 3,
      "independent_unlocked_CycleGAN_trainings": 3,
      "independent_unlocked_CFM_trainings": 3,
      "Q_repeats_per_block": 2,
      "benchmark_rows": 144,
      "replication_unit": "block mean after averaging two nested Q repeats",
      "CAEQ_initial_weight_checks": initial_weight_checks,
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
    command = [sys.executable, str(Path(__file__).resolve()),
               "--stage", "run", "--output", str(out)]
    log_path = out / "pipeline.log"
    if log_path.exists():
      log_path = out / f"pipeline-retry-{int(time.time())}.log"
    with log_path.open("x") as stream:
      child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
      write(root / "queue_status.json", {
          "status": "RUNNING", "block": block_id,
          "queue_pid": os.getpid(), "worker_pid": child.pid, "log": str(log_path),
      })
      code = child.wait()
    if code:
      write(root / "queue_status.json", {
          "status": "FAILED", "block": block_id,
          "queue_pid": os.getpid(), "failed_unix": time.time(), "log": str(log_path),
      })
      raise RuntimeError(f"{block_id} failed; inspect {log_path}")
  summarise(root)
  write(root / "queue_status.json", {
      "status": "COMPLETE", "completed_unix": time.time(),
      "summary_sha256": sha(root / "three_block_summary.json"),
  })


def freeze_all(root: Path, source_root: Path) -> None:
  root = root.resolve()
  source_root = source_root.resolve()
  if root.exists() or not root.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW root under outputs/")
  root.mkdir(parents=True)
  for block_id in ("block01", "block02", "block03"):
    freeze(root / block_id, source_root / block_id)
  write(root / "freeze_completion.json", {
      "status": "THREE_UNLOCKED_BLOCKS_FROZEN",
      "source_root": str(source_root),
      "blocks": ["block01", "block02", "block03"],
      "launch_sha256": {
          block_id: sha(root / block_id / "launch.json")
          for block_id in ("block01", "block02", "block03")
      },
      "created_unix": time.time(),
  })


def self_test() -> None:
  rng = np.random.default_rng(20261028)
  donors = rng.normal(size=(9, 2, 64)).astype(np.float32)
  mean = rng.normal(size=(2, 64)).astype(np.float32)
  condition, target, scale = unlocked_training_arrays(donors, mean, np.arange(9))
  mask = mi.protected_mask(64)
  assert condition.shape == target.shape == donors.shape
  assert np.count_nonzero(condition[..., ~mask]) == 0
  assert np.count_nonzero(target[..., mask]) > 0
  assert np.count_nonzero(target[..., ~mask]) > 0
  np.testing.assert_allclose(
      np.sqrt(np.mean(np.square(target, dtype=np.float64))), 1.0, rtol=1e-6)
  assert scale > 0 and len(ARMS) == 3 and set(ARMS) == set(ARM_NAMES)
  print("clean-OFF unlocked suite self-test PASS")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=(
      "freeze", "freeze-all", "gan", "cfm-train", "export", "environment",
      "caeq", "evaluate", "run", "queue", "summarise", "self-test",
  ))
  parser.add_argument("--output", type=Path)
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--source-block", type=Path)
  parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
  parser.add_argument("--arm", choices=ARMS)
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()
  output = args.output.resolve() if args.output else None
  target = output if output is not None else args.root.resolve()
  try:
    if args.stage == "self-test":
      self_test()
    elif args.stage == "freeze":
      if output is None or args.source_block is None:
        raise ValueError("freeze requires --output and --source-block")
      freeze(output, args.source_block)
    elif args.stage == "freeze-all":
      freeze_all(args.root.resolve(), args.source_root.resolve())
    elif args.stage == "gan":
      train_gan(output)
    elif args.stage == "cfm-train":
      train_cfm(output)
    elif args.stage == "export":
      export(output)
    elif args.stage == "environment":
      matched.tf_environment(output)
    elif args.stage == "caeq":
      if args.arm is None or args.repeat is None:
        raise ValueError("caeq requires --arm and --repeat")
      train_caeq(output, args.arm, args.repeat)
    elif args.stage == "evaluate":
      evaluate(output)
    elif args.stage == "run":
      run_block(output)
    elif args.stage == "queue":
      queue(args.root.resolve())
    elif args.stage == "summarise":
      summarise(args.root.resolve())
  except Exception:
    if target.exists():
      write(target / f"failure_{args.stage}.json", {
          "stage": args.stage,
          "pid": os.getpid(),
          "traceback": traceback.format_exc(),
          "failed_unix": time.time(),
      })
    raise
