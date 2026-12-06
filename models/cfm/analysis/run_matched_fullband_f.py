#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched arm F: block-specific CFM Non-ROI with full-spectrum CAEQ input.

Each block trains one conditional flow on the production Paste residual
``donor_off - mean_train_sim_off`` outside the protected ROI.  The condition is
the exact ``0.5 * HP33(donor_off)`` texture used inside the ROI by matched arms
C and D.  Sampling changes only the pre-normalisation OFF Non-ROI; noisy ON,
ROI treatment, SIM identities, CAEQ splits/seeds, full-band scaling and the
144-acquisition benchmark are inherited from the frozen full-band A--E study.
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as matched
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


PRIMARY_ROOT = ROOT / "outputs/cycle_gan_run/matched_fullband_mrsnet_20261014_v1"
DEFAULT_ROOT = ROOT / "outputs/cfm/matched_fullband_f_20261023_v3"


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


def binding(out: Path) -> dict:
  cfg = read(out / "launch.json")
  for group in ("source_sha256", "input_sha256"):
    for path, digest in cfg[group].items():
      if sha(path) != digest:
        raise RuntimeError(f"frozen {group} item changed: {path}")
  return cfg


def _highpass(array: np.ndarray, kernel: int = 33) -> np.ndarray:
  """Production reflect-padded moving-average high-pass, evaluated on CPU."""
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass as hp

  if array.ndim != 3 or array.shape[1] != 2 or array.dtype != np.float32:
    raise ValueError("expected float32 [row, real/imag, frequency]")
  with torch.no_grad():
    result = hp(torch.from_numpy(np.ascontiguousarray(array)), kernel).numpy()
  return result.astype(np.float32, copy=False)


def matched_training_arrays(
    donors: np.ndarray,
    mean_sim_off: np.ndarray,
    donor_indices: np.ndarray,
    residual_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
  """Return condition, standardized target and train-derived target scale."""
  mask = mi.protected_mask(donors.shape[-1])
  selected = np.ascontiguousarray(donors[donor_indices], dtype=np.float32)
  hp = _highpass(selected, 33)
  condition = np.zeros_like(selected)
  condition[..., mask] = np.float32(0.5) * hp[..., mask]
  target = selected - np.asarray(mean_sim_off, dtype=np.float32)[None]
  target[..., mask] = 0
  scale = (float(np.sqrt(np.mean(np.square(target, dtype=np.float64))))
           if residual_scale is None else float(residual_scale))
  if not np.isfinite(scale) or scale < 1e-8:
    raise ValueError("invalid matched Non-ROI residual scale")
  standardized = (target / np.float32(scale)).astype(np.float32)
  if not np.isfinite(condition).all() or not np.isfinite(standardized).all():
    raise ValueError("nonfinite CFM arrays")
  if np.count_nonzero(condition[..., ~mask]) or np.count_nonzero(standardized[..., mask]):
    raise AssertionError("condition/target support crossed the protected boundary")
  return condition, standardized, scale


def _derive_sampling_seed(generator_seed: int) -> int:
  payload = f"matched-fullband-F-sampling:{int(generator_seed)}".encode()
  return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def freeze(out: Path, primary_block: Path) -> None:
  import torch

  out = out.resolve()
  primary_block = primary_block.resolve()
  if out.exists() or not out.is_relative_to((ROOT / "outputs").resolve()):
    raise ValueError("choose a NEW block directory under outputs/")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required for the formal CFM block")
  primary_cfg = read(primary_block / "launch.json")
  primary_acceptance = read(primary_block / "export_acceptance.json")
  if primary_acceptance["status"] != "FULL_FIVE_ARM_EXPORT_ACCEPTED":
    raise RuntimeError("primary full-band block is not accepted")
  for path, digest in primary_cfg["input_sha256"].items():
    if sha(path) != digest:
      raise RuntimeError(f"primary frozen input changed: {path}")

  block = primary_cfg["block"]
  prep = Path(primary_cfg["paths"]["prep"])
  construction = prep / block["id"] / "construction.npz"
  donor_pool = prep / "donor_pool_engineering.npz"
  required = [
      primary_block / "launch.json",
      primary_block / "export_acceptance.json",
      primary_block / "membership_labels.npz",
      primary_block / "benchmark_native.npz",
      primary_block / "banks/full_target.npy",
      primary_block / "banks/labels_sum.npy",
      construction,
      donor_pool,
      ROOT / block["SIM_manifest"],
      ROOT / block["donor_split_manifest"],
  ]
  if any(not path.is_file() for path in required):
    missing = [str(path) for path in required if not path.is_file()]
    raise FileNotFoundError("missing frozen input: " + ", ".join(missing))

  with np.load(donor_pool) as d, np.load(construction) as c:
    donors = d["scaled_off"]
    dti, dvi = c["donor_train_indices"], c["donor_validation_indices"]
    assignment = c["donor_assignment"]
    mean_sim = c["mean_sim_off"]
    if not np.isin(assignment, dti).all():
      raise RuntimeError("production donor assignments are not TRAIN-only")
    train_condition, train_target, residual_scale = matched_training_arrays(donors, mean_sim, dti)
    val_condition, val_target, _ = matched_training_arrays(
        donors, mean_sim, dvi, residual_scale=residual_scale)
    if train_condition.shape[0] != len(dti) or val_condition.shape[0] != len(dvi):
      raise AssertionError("donor split mismatch")
    if abs(float(np.sqrt(np.mean(np.square(train_target, dtype=np.float64)))) - 1.0) > 1e-5:
      raise AssertionError("training target standardisation failed")

  code = [
      Path(__file__),
      ROOT / "models/cfm/models.py",
      ROOT / "models/cyclegan/matched_inputs.py",
      ROOT / "models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_matched_five_arm.py",
      ROOT / "models/cyclegan/GAN_check/analysis/run_roi_fixed_phase_downstream.py",
      ROOT / "mrsnet/ae_quantifier.py",
      ROOT / "mrsnet/analyse.py",
      ROOT / "mrsnet/dataset.py",
      ROOT / "run-tfgpu.sh",
      ROOT / "mrsnet.py",
  ]
  inputs = {str(path): sha(path) for path in required}
  out.mkdir(parents=True)
  shutil.copyfile(primary_block / "membership_labels.npz", out / "membership_labels.npz")
  shutil.copyfile(primary_block / "benchmark_native.npz", out / "benchmark_native.npz")
  inputs[str(out / "membership_labels.npz")] = sha(out / "membership_labels.npz")
  inputs[str(out / "benchmark_native.npz")] = sha(out / "benchmark_native.npz")
  launch = {
      "status": "MATCHED_CFM_F_BLOCK_FROZEN",
      "protocol_version": "matched-fullband-cfm-F-v1-20261023",
      "authorization": "2026-10-23 user: 开始",
      "block": block,
      "arm": "F",
      "scope": "one independent CFM training; one 10000-row matched Non-ROI bank; two nested CAEQ repeats; fixed 144 benchmark",
      "primary_block": str(primary_block),
      "paths": {
          "prep": str(prep),
          "construction": str(construction),
          "donor_pool": str(donor_pool),
          "full_target": str(primary_block / "banks/full_target.npy"),
          "labels_sum": str(primary_block / "banks/labels_sum.npy"),
      },
      "CFM": {
          "architecture": "VectorField1D(in_channels=2,cond_channels=2,base=64,n_blocks=6)",
          "training_seed": int(block["generator_seed"]),
          "sampling_seed": _derive_sampling_seed(block["generator_seed"]),
          "steps": 6000,
          "batch_size": 64,
          "learning_rate": 2e-4,
          "checkpoint_selection": "fixed final step 6000; no benchmark selection",
          "target": "production donor_OFF - block TRAIN SIM mean, hard-masked to Non-ROI",
          "condition": "production 0.5 * HP33(donor_OFF), hard-masked to ROI",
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
      "fixed_variables": [
          "10000 noisy SIM OFF/ON identities",
          "8000/2000 CAEQ membership",
          "block donor split and donor assignment",
          "0.5*HP33 donor ROI texture",
          "noisy ON",
          "full exported-band complex OFF maximum",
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
  print(f"[freeze] {block['id']} matched CFM-F contract PASS", flush=True)


def train(out: Path) -> None:
  import torch
  from models.cfm.models import VectorField1D

  cfg = binding(out)
  cfm = cfg["CFM"]
  prep = Path(cfg["paths"]["prep"])
  with np.load(cfg["paths"]["donor_pool"]) as d, np.load(cfg["paths"]["construction"]) as c:
    donors = d["scaled_off"]
    mean_sim = c["mean_sim_off"]
    dti, dvi = c["donor_train_indices"], c["donor_validation_indices"]
    train_cond, train_target, scale = matched_training_arrays(donors, mean_sim, dti)
    val_cond, val_target, _ = matched_training_arrays(
        donors, mean_sim, dvi, residual_scale=scale)
  if abs(scale - float(cfm["residual_scale"])) > 1e-10:
    raise RuntimeError("frozen CFM target scale changed")

  dev = torch.device("cuda")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required; no CPU fallback")
  torch.set_num_threads(2)
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False
  torch.backends.cudnn.benchmark = False
  seed = int(cfm["training_seed"])
  torch.manual_seed(seed)
  np_rng = np.random.default_rng(seed)
  net = VectorField1D(in_channels=2, cond_channels=2).to(dev)
  optimizer = torch.optim.Adam(net.parameters(), lr=float(cfm["learning_rate"]))
  cond_t = torch.from_numpy(train_cond).to(dev)
  target_t = torch.from_numpy(train_target).to(dev)
  val_cond_t = torch.from_numpy(val_cond).to(dev)
  val_target_t = torch.from_numpy(val_target).to(dev)
  val_gen = torch.Generator(device=dev).manual_seed(seed ^ 0x51A7)
  val_x0 = torch.randn(val_target_t.shape, generator=val_gen, device=dev)
  val_t = torch.rand((len(val_target_t),), generator=val_gen, device=dev)
  batch_size = int(cfm["batch_size"])
  steps = int(cfm["steps"])
  history = []
  started = time.time()
  for step in range(1, steps + 1):
    idx = torch.as_tensor(np_rng.choice(len(train_target), batch_size), device=dev)
    x1, condition = target_t[idx], cond_t[idx]
    x0 = torch.randn_like(x1)
    t = torch.rand((batch_size,), device=dev)
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
    loss = torch.mean((net(xt, t, condition) - (x1 - x0)) ** 2)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step == 1 or step % 100 == 0 or step == steps:
      if not torch.isfinite(loss):
        raise RuntimeError("nonfinite CFM training loss")
      record = {"step": step, "train_loss": float(loss.detach()), "elapsed_seconds": time.time() - started}
      if step == 1 or step % 500 == 0 or step == steps:
        with torch.no_grad():
          vt = (1 - val_t[:, None, None]) * val_x0 + val_t[:, None, None] * val_target_t
          val_loss = torch.mean((net(vt, val_t, val_cond_t) - (val_target_t - val_x0)) ** 2)
        if not torch.isfinite(val_loss):
          raise RuntimeError("nonfinite CFM validation loss")
        record["validation_loss"] = float(val_loss)
        history.append(record)
        print(f"[CFM] step={step}/{steps} train={float(loss.detach()):.6f} val={float(val_loss):.6f}", flush=True)
      write(out / "progress.json", {"stage": "CFM_TRAIN", "pid": os.getpid(), **record})

  checkpoint = out / "CFM" / "matched_nonroi_step6000.pt"
  checkpoint.parent.mkdir(parents=True)
  torch.save({
      "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
      "training_seed": seed,
      "steps": steps,
      "batch_size": batch_size,
      "learning_rate": float(cfm["learning_rate"]),
      "residual_scale": scale,
      "condition": cfm["condition"],
      "target": cfm["target"],
      "history": history,
  }, checkpoint)
  write(out / "cfm_completion.json", {
      "status": "MATCHED_CFM_TRAINING_COMPLETE",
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


def _sample_heun(net, condition, steps: int, generator):
  import torch

  x = torch.randn(condition.shape, generator=generator, device=condition.device)
  dt = 1.0 / steps
  for k in range(steps):
    t0 = torch.full((len(x),), k / steps, device=x.device)
    v0 = net(x, t0, condition)
    proposal = x + dt * v0
    t1 = torch.full((len(x),), (k + 1) / steps, device=x.device)
    v1 = net(proposal, t1, condition)
    x = x + (0.5 * dt) * (v0 + v1)
  return x


def _hardlink_or_copy(source: Path, destination: Path) -> str:
  try:
    os.link(source, destination)
    return "hardlink"
  except OSError:
    shutil.copyfile(source, destination)
    return "copy"


def export(out: Path) -> None:
  import torch
  from models.cfm.models import VectorField1D

  cfg = binding(out)
  done = read(out / "cfm_completion.json")
  checkpoint = Path(done["checkpoint"])
  if sha(checkpoint) != done["checkpoint_sha256"]:
    raise RuntimeError("CFM checkpoint changed")
  state = torch.load(checkpoint, map_location="cpu", weights_only=False)
  if int(state["steps"]) != int(cfg["CFM"]["steps"]):
    raise RuntimeError("wrong fixed CFM checkpoint")
  dev = torch.device("cuda")
  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required; no CPU fallback")
  net = VectorField1D(in_channels=2, cond_channels=2).to(dev)
  net.load_state_dict(state["state"])
  net.eval()
  prep = Path(cfg["paths"]["prep"])
  base_pair_path = Path(cfg["paths"].get("base_pair", prep / "noisy_native.npy"))
  noisy = np.load(base_pair_path, mmap_mode="r")
  with np.load(cfg["paths"]["donor_pool"]) as d, np.load(cfg["paths"]["construction"]) as c:
    donors = d["scaled_off"]
    assignment = c["donor_assignment"]
    mean_sim = c["mean_sim_off"]
  mask = mi.protected_mask(noisy.shape[-1])
  banks = out / "banks"
  banks.mkdir()
  f_input = np.lib.format.open_memmap(banks / "F_input.npy", mode="w+", dtype="float32", shape=noisy.shape)
  residual_bank = np.lib.format.open_memmap(
      banks / "F_nonroi_residual_native.npy", mode="w+", dtype="float32", shape=(len(noisy), 2, noisy.shape[-1])
  )
  link_modes = {
      "full_target.npy": _hardlink_or_copy(Path(cfg["paths"]["full_target"]), banks / "full_target.npy"),
      "labels_sum.npy": _hardlink_or_copy(Path(cfg["paths"]["labels_sum"]), banks / "labels_sum.npy"),
  }
  sampling_gen = torch.Generator(device=dev).manual_seed(int(cfg["CFM"]["sampling_seed"]))
  chunk = int(cfg["CFM"]["sampling_chunk"])
  sampling_steps = int(cfg["CFM"]["sampling_steps"])
  scale = np.float32(state["residual_scale"])
  rms_values = []
  max_roi_delta = 0.0
  started = time.time()
  with torch.no_grad():
    for start in range(0, len(noisy), chunk):
      stop = min(start + chunk, len(noisy))
      ix = np.arange(start, stop)
      donor_rows = np.ascontiguousarray(donors[assignment[ix]], dtype=np.float32)
      hp = _highpass(donor_rows, 33)
      condition = np.zeros_like(donor_rows)
      condition[..., mask] = np.float32(0.5) * hp[..., mask]
      sampled = _sample_heun(net, torch.from_numpy(condition).to(dev), sampling_steps, sampling_gen)
      residual = (sampled.cpu().numpy() * scale).astype(np.float32)
      residual[..., mask] = 0
      if np.count_nonzero(residual[..., mask]):
        raise AssertionError("generated residual entered the protected ROI")
      z = np.asarray(noisy[ix]).copy()
      pair = z.copy()
      pair[:, 0] = z[:, 0] + residual
      pair[:, 0][:, :, mask] = z[:, 0][:, :, mask] + np.float32(0.5) * hp[..., mask]
      c_pairs = mi.build_matched_pairs(z, donor_rows, mean_sim)
      np.testing.assert_array_equal(pair[:, 0][:, :, mask], c_pairs["C"][:, 0][:, :, mask])
      np.testing.assert_array_equal(pair[:, 1], z[:, 1])
      max_roi_delta = max(max_roi_delta, float(np.max(np.abs(
          pair[:, 0][:, :, mask] - c_pairs["C"][:, 0][:, :, mask]))))
      final, denominator = mi.finalise_mrsnet_pair(pair, mask, False)
      expected_denominator = np.hypot(pair[:, 0, 0], pair[:, 0, 1]).max(axis=-1)
      np.testing.assert_array_equal(denominator, expected_denominator)
      f_input[ix] = mi._mrsnet_order(final)
      residual_bank[ix] = residual
      rms_values.append(np.sqrt(np.mean(np.square(residual[..., ~mask], dtype=np.float64), axis=(1, 2))))
      if start == 0 or stop == len(noisy) or stop % 1024 == 0:
        print(f"[CFM-export] {stop}/{len(noisy)}", flush=True)
        write(out / "progress.json", {
            "stage": "CFM_EXPORT", "rows": stop, "total": len(noisy), "pid": os.getpid(),
            "elapsed_seconds": time.time() - started,
        })
  f_input.flush()
  residual_bank.flush()
  rms = np.concatenate(rms_values)
  artifacts = {path.name: sha(path) for path in banks.iterdir()}
  write(out / "export_acceptance.json", {
      "status": "MATCHED_CFM_F_EXPORT_ACCEPTED",
      "rows": len(noisy),
      "CFM_checkpoint_sha256": done["checkpoint_sha256"],
      "CFM_training_seed": cfg["CFM"]["training_seed"],
      "CFM_sampling_seed": cfg["CFM"]["sampling_seed"],
      "sampling": {"method": "Heun", "steps": sampling_steps, "chunk": chunk},
      "only_pre_normalisation_OFF_nonROI_changed": True,
      "pre_normalisation_ROI_equal_to_C_D": True,
      "pre_normalisation_ROI_max_difference": max_roi_delta,
      "noisy_ON_unchanged": True,
      "final_MRSNet_scale": "full_exported_band_complex_OFF_maximum",
      "generated_nonroi_complex_RMS": {
          "mean": float(rms.mean()), "sd_ddof1": float(rms.std(ddof=1)),
          "median": float(np.median(rms)), "q25": float(np.quantile(rms, 0.25)), "q75": float(np.quantile(rms, 0.75)),
      },
      "linked_primary_arrays": link_modes,
      "artifact_sha256": artifacts,
      "elapsed_seconds": time.time() - started,
  })


def caeq(out: Path, repeat: int) -> None:
  matched.caeq(out, "F", repeat)


def evaluate(out: Path) -> None:
  cfg = binding(out)
  tf, _ = matched.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model

  with np.load(out / "benchmark_native.npz") as d:
    pairs, reference, ids = d["pairs"], d["reference"], d["ids"].tolist()
  results = {}
  for repeat in (1, 2):
    folder = out / "CAEQ" / f"Q{repeat}" / "F"
    done = read(folder / "completion.json")
    if sha(folder / "model.keras") != done["model_sha256"]:
      raise RuntimeError("saved F CAEQ changed")
    model = AutoencoderQuantifier.load(str(folder))
    data, _ = mi.evaluation_input(pairs, "A")
    raw = model.predict(data, verbose=0)
    if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0):
      raise RuntimeError("invalid F benchmark predictions")
    model.predict = lambda inp, verbose=0, values=raw: values.copy()
    analyse_model(model, data, reference.copy(), str(folder), "benchmark_all_max", id=ids,
                  norm="max", save_conc=True, verbose=0, image_dpi=[], create_plots=False)
    official_path = folder / "benchmark_all_max_concentration_errors.json"
    official = read(official_path)
    if official["norm"] != "max" or len(official["predicted"]) != 144:
      raise RuntimeError("wrong official F benchmark result")
    results[f"Q{repeat}/F"] = {
        "official_5met_MAE": official["total"]["abserror"]["mean"],
        "per_metabolite_MAE": {m: official[m]["abserror"]["mean"] for m in mi.METABOLITES},
        "official_JSON_sha256": sha(official_path),
    }
    tf.keras.backend.clear_session()
  write(out / "benchmark_completion.json", {
      "status": "MATCHED_CFM_F_BLOCK_BENCHMARK_COMPLETE",
      "results": results,
      "benchmark_rows": 144,
      "normalisation": "official max",
      "scope": "one of three independent CFM training blocks; two nested Q repeats",
  })


def run(out: Path) -> None:
  binding(out)
  stages = [("train", None), ("export", None), ("environment", None), ("caeq", 1), ("caeq", 2), ("evaluate", None)]
  write(out / "pipeline_launch.json", {"pid": os.getpid(), "started_unix": time.time(), "launch_sha256": sha(out / "launch.json")})
  for stage, repeat in stages:
    interpreter = [str(ROOT / "run-tfgpu.sh")] if stage in ("environment", "caeq", "evaluate") else [sys.executable]
    command = interpreter + [str(Path(__file__).resolve()), "--stage", stage, "--output", str(out)]
    if repeat is not None:
      command += ["--repeat", str(repeat)]
    suffix = f"-Q{repeat}-F" if repeat is not None else ""
    log_path = out / f"{stage}{suffix}.log"
    with log_path.open("x") as stream:
      child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
      write(out / "status.json", {
          "status": "RUNNING", "stage": stage, "repeat": repeat,
          "pipeline_pid": os.getpid(), "worker_pid": child.pid,
          "updated_unix": time.time(), "command": command,
      })
      code = child.wait()
    if code:
      raise RuntimeError(f"{stage} Q{repeat or ''} exited {code}; inspect {log_path}")
  write(out / "status.json", {"status": "BLOCK_COMPLETE", "pipeline_pid": os.getpid(), "completed_unix": time.time()})


def summarise(root: Path) -> None:
  rows = []
  for block_id in ("block01", "block02", "block03"):
    out = root / block_id
    result = read(out / "benchmark_completion.json")["results"]
    for repeat in (1, 2):
      row = result[f"Q{repeat}/F"]
      rows.append({"block": block_id, "repeat": repeat, **row})
  block_means = []
  per_met = {m: [] for m in mi.METABOLITES}
  for block_id in ("block01", "block02", "block03"):
    selected = [row for row in rows if row["block"] == block_id]
    block_means.append(float(np.mean([row["official_5met_MAE"] for row in selected])))
    for met in mi.METABOLITES:
      per_met[met].append(float(np.mean([row["per_metabolite_MAE"][met] for row in selected])))
  write(root / "three_block_summary.json", {
      "status": "PASS",
      "arm": "F",
      "training_blocks": 3,
      "independent_CFM_trainings": 3,
      "Q_repeats_per_block": 2,
      "benchmark_rows": 144,
      "replication_unit": "block mean after averaging two nested Q repeats",
      "official_5met_MAE": {
          "block_means": block_means,
          "mean": float(np.mean(block_means)),
          "sample_SD_ddof1": float(np.std(block_means, ddof=1)),
      },
      "per_metabolite": {
          met: {"block_means": values, "mean": float(np.mean(values)), "sample_SD_ddof1": float(np.std(values, ddof=1))}
          for met, values in per_met.items()
      },
      "fits": rows,
  })


def queue(root: Path) -> None:
  write(root / "queue_launch.json", {"pid": os.getpid(), "started_unix": time.time(), "blocks": ["block01", "block02", "block03"]})
  for block_id in ("block01", "block02", "block03"):
    out = root / block_id
    if read(out / "status.json").get("status") == "BLOCK_COMPLETE" if (out / "status.json").exists() else False:
      continue
    command = [sys.executable, str(Path(__file__).resolve()), "--stage", "run", "--output", str(out)]
    with (out / "queue_worker.log").open("x") as stream:
      child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
      code = child.wait()
    if code:
      raise RuntimeError(f"queue stopped after {block_id}; inspect {out / 'queue_worker.log'}")
  summarise(root)
  write(root / "queue_completion.json", {"status": "COMPLETE", "completed_unix": time.time(), "summary_sha256": sha(root / "three_block_summary.json")})


def self_test() -> None:
  rng = np.random.default_rng(17)
  donors = rng.normal(size=(7, 2, 64)).astype(np.float32)
  mean = rng.normal(size=(2, 64)).astype(np.float32)
  condition, target, scale = matched_training_arrays(donors, mean, np.arange(7))
  mask = mi.protected_mask(64)
  assert condition.shape == target.shape == donors.shape
  assert scale > 0 and np.count_nonzero(condition[..., ~mask]) == 0
  assert np.count_nonzero(target[..., mask]) == 0
  np.testing.assert_allclose(np.sqrt(np.mean(np.square(target, dtype=np.float64))), 1, rtol=1e-6)
  print("SELF_TEST_PASS")


def gpu_smoke() -> None:
  """One optimizer update and a two-step sample; no project data or checkpoint."""
  import torch
  from models.cfm.models import VectorField1D

  if not torch.cuda.is_available():
    raise RuntimeError("Torch GPU required")
  dev = torch.device("cuda")
  torch.manual_seed(23)
  net = VectorField1D(in_channels=2, cond_channels=2, base=4, n_blocks=1).to(dev)
  optimizer = torch.optim.Adam(net.parameters(), lr=2e-4)
  x0 = torch.randn((2, 2, 64), device=dev)
  x1 = torch.randn_like(x0)
  condition = torch.randn_like(x0)
  t = torch.rand((2,), device=dev)
  xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
  loss = torch.mean((net(xt, t, condition) - (x1 - x0)) ** 2)
  optimizer.zero_grad(set_to_none=True)
  loss.backward()
  optimizer.step()
  generator = torch.Generator(device=dev).manual_seed(24)
  with torch.no_grad():
    sampled = _sample_heun(net, condition, 2, generator)
  if not torch.isfinite(loss) or not torch.isfinite(sampled).all():
    raise RuntimeError("nonfinite CFM GPU smoke result")
  print(f"GPU_SMOKE_PASS loss={float(loss.detach()):.6f} device={torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", required=True, choices=("freeze", "train", "export", "environment", "caeq", "evaluate", "run", "queue", "summarise", "self-test", "gpu-smoke"))
  parser.add_argument("--output", type=Path)
  parser.add_argument("--primary-block", type=Path)
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--repeat", type=int, choices=(1, 2))
  args = parser.parse_args()
  output = args.output.resolve() if args.output else None
  try:
    if args.stage == "self-test":
      self_test()
    elif args.stage == "gpu-smoke":
      gpu_smoke()
    elif args.stage == "freeze":
      if output is None or args.primary_block is None:
        raise ValueError("freeze requires --output and --primary-block")
      freeze(output, args.primary_block)
    elif args.stage == "train":
      train(output)
    elif args.stage == "export":
      export(output)
    elif args.stage == "environment":
      matched.tf_environment(output)
    elif args.stage == "caeq":
      if args.repeat is None:
        raise ValueError("caeq requires --repeat")
      caeq(output, args.repeat)
    elif args.stage == "evaluate":
      evaluate(output)
    elif args.stage == "run":
      run(output)
    elif args.stage == "queue":
      queue(args.root.resolve())
    elif args.stage == "summarise":
      summarise(args.root.resolve())
  except Exception:
    target = output if output is not None else args.root.resolve()
    if target.exists():
      write(target / f"failure_{args.stage}.json", {"stage": args.stage, "pid": os.getpid(), "traceback": traceback.format_exc(), "failed_unix": time.time()})
      if output is not None and args.stage in ("run", "train", "export", "caeq", "evaluate"):
        write(output / "status.json", {"status": "FAILED", "stage": args.stage, "failed_unix": time.time()})
    raise
