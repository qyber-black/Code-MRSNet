# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Evaluate legacy REG/CycleGAN checkpoints with the flow benchmark protocol."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from mrsnet.generative_data import build_benchmark_arrays
from models.flow.config import DataConfig
from models.flow.data import load_sim_data, split_arrays, to_torch
from models.flow.metrics import concentration_summary, domain_gap_summary, roi_pair_metrics
from mrsnet.gan_torch.reg_cyclegan_1d import (
    LinearPhysicsModel1D,
    REGCycleGANConfig,
    REGCycleGANTorch,
    load_training_checkpoint,
)


def _device_from_arg(name: str) -> torch.device:
  if name == "auto":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
  return torch.device(name)


def _log(message: str) -> None:
  print(message, flush=True)


def _load_legacy_reg_model(base_dir: str, prefix: str, device: torch.device) -> REGCycleGANTorch:
  base = Path(base_dir)
  config_path = base / "checkpoints" / f"{prefix}_model_config.json"
  latest_path = base / "checkpoints" / f"{prefix}_latest.pt"
  best_path = base / "checkpoints" / f"{prefix}_best.pt"
  q_path = base / f"{prefix}_Q.pth"
  g_path = base / f"{prefix}_G.pth"
  d_path = base / f"{prefix}_D.pth"
  physics_path = base / f"{prefix}_physics.pth"

  if config_path.exists():
    with open(config_path) as f:
      cfg_data = json.load(f)
  elif latest_path.exists():
    cfg_data = torch.load(latest_path, map_location="cpu").get("cfg", {})
  elif best_path.exists():
    cfg_data = torch.load(best_path, map_location="cpu").get("cfg", {})
  else:
    raise FileNotFoundError(f"No REG config found under {base}")

  allowed = {field.name for field in fields(REGCycleGANConfig)}
  cfg_data = {k: v for k, v in dict(cfg_data).items() if k in allowed}
  cfg_data.setdefault("generator_mode", "direct")
  cfg_data.setdefault("residual_scale", 1.0)
  cfg = REGCycleGANConfig(**cfg_data)

  if not physics_path.exists():
    raise FileNotFoundError(f"Missing physics weights: {physics_path}")
  physics_state = torch.load(physics_path, map_location="cpu")
  basis = physics_state["basis"].numpy().astype(np.float32)
  q_min = physics_state["q_min"].numpy().reshape(-1).astype(np.float32)
  q_scale = physics_state["q_scale"].numpy().reshape(-1).astype(np.float32)
  physics = LinearPhysicsModel1D(
      basis=basis,
      quantity_min=q_min,
      quantity_max=(q_min + q_scale).astype(np.float32),
      normalize_output=True,
  ).to(device)

  model = REGCycleGANTorch(cfg, physics).to(device)
  if q_path.exists() and g_path.exists():
    model.netQ.load_state_dict(torch.load(q_path, map_location=device))
    model.netG.load_state_dict(torch.load(g_path, map_location=device))
    if d_path.exists():
      model.D_exp.load_state_dict(torch.load(d_path, map_location=device))
  elif latest_path.exists():
    load_training_checkpoint(str(latest_path), model, device)
  elif best_path.exists():
    load_training_checkpoint(str(best_path), model, device)
  else:
    raise FileNotFoundError(f"No REG checkpoint or exported weights found under {base}")

  model.eval()
  return model


def main() -> None:
  parser = argparse.ArgumentParser(description="Evaluate legacy REG checkpoint on the flow benchmark protocol")
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--benchmark-path", default="data/benchmark")
  parser.add_argument("--mode", choices=["on", "off"], default="off")
  parser.add_argument("--target-spec-len", type=int, default=2048)
  parser.add_argument("--val-ratio", type=float, default=0.1)
  parser.add_argument("--val-seed", type=int, default=42)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--ckpt-dir", required=True, help="Legacy REG run directory, e.g. outputs/runs/reg_off_teacher_style_50ep")
  parser.add_argument("--output-dir", required=True)
  parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  args = parser.parse_args()

  device = _device_from_arg(args.device)
  out_dir = Path(args.output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  prefix = "ON_REG" if args.mode == "on" else "OFF_REG"

  data_cfg = DataConfig(
      sim_path=args.sim_path,
      biggaba_root="",
      benchmark_path=args.benchmark_path,
      mode=args.mode,
      target_spec_len=args.target_spec_len,
      sim_data="clean",
      val_ratio=args.val_ratio,
      val_seed=args.val_seed,
  )

  _log(f"[legacy_reg] output_dir={out_dir}")
  _log(f"[legacy_reg] device={device}")
  _log(f"[legacy_reg] loading model from {args.ckpt_dir}")
  model = _load_legacy_reg_model(args.ckpt_dir, prefix, device)

  _log(f"[legacy_reg] loading sim data from {args.sim_path}")
  sim_clean, conc, metabolites = load_sim_data(data_cfg, normalise=True, force_clean=True)
  sim_split = split_arrays(sim_clean, conc, args.val_ratio, args.val_seed)
  sim_eval = sim_split.val_x if sim_split.val_x is not None else sim_split.train_x
  conc_eval = sim_split.val_y if sim_split.val_y is not None else sim_split.train_y
  _log(
      "[legacy_reg] sim eval sizes: "
      f"train={sim_split.train_x.shape[0]} val={0 if sim_split.val_x is None else sim_split.val_x.shape[0]} "
      f"eval={sim_eval.shape[0]}"
  )

  _log(f"[legacy_reg] loading benchmark target from {args.benchmark_path}")
  bench_on, bench_off = build_benchmark_arrays(args.benchmark_path, metabolites, args.mode, args.target_spec_len)
  benchmark = bench_on if args.mode == "on" else bench_off
  if benchmark.size == 0:
    raise RuntimeError("No benchmark spectra found for legacy REG evaluation.")
  _log(f"[legacy_reg] benchmark count={benchmark.shape[0]}")

  pred_batches = []
  recon_batches = []
  ideal_batches = []
  fake_batches = []
  for start in range(0, sim_eval.shape[0], args.batch_size):
    stop = min(start + args.batch_size, sim_eval.shape[0])
    x = to_torch(sim_eval[start:stop], device)
    with torch.no_grad():
      forward_out = model.forward_step(x)
      if len(forward_out) != 4:
        raise RuntimeError(f"Unexpected forward_step output length: {len(forward_out)}")
      pred_params, ideal_pred, fake_exp, rec_params = forward_out
      pred_q = model.physics.param_to_quantity(pred_params)
      rec_q = model.physics.param_to_quantity(rec_params)
    pred_batches.append(pred_q.detach().cpu().numpy().astype(np.float32))
    recon_batches.append(rec_q.detach().cpu().numpy().astype(np.float32))
    ideal_batches.append(ideal_pred.detach().cpu().numpy().astype(np.float32))
    fake_batches.append(fake_exp.detach().cpu().numpy().astype(np.float32))

  pred_eval = np.concatenate(pred_batches, axis=0)
  recon_eval = np.concatenate(recon_batches, axis=0)
  ideal_eval = np.concatenate(ideal_batches, axis=0)
  fake_eval = np.concatenate(fake_batches, axis=0)
  conc_metrics = concentration_summary(conc_eval, pred_eval, metabolites)
  recon_metrics = concentration_summary(conc_eval, recon_eval, metabolites)
  content_metrics = roi_pair_metrics(sim_eval, fake_eval)
  ideal_gap_metrics = roi_pair_metrics(ideal_eval, fake_eval)
  gap_metrics = domain_gap_summary(sim_eval, fake_eval, benchmark)

  summary = {
      "mode": args.mode,
      "num_samples": int(sim_eval.shape[0]),
      "metabolites": metabolites,
      "ckpt_dir": args.ckpt_dir,
      "pred_concentration": conc_metrics,
      "recon_concentration": recon_metrics,
      "content_gap": content_metrics,
      "ideal_gap": ideal_gap_metrics,
      "domain_gap": gap_metrics,
      "real_target_source": "benchmark",
  }
  Path(out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
  np.save(out_dir / "fake_eval.npy", fake_eval)
  np.save(out_dir / "sim_eval.npy", sim_eval)
  np.save(out_dir / "pred_q.npy", pred_eval)
  np.save(out_dir / "recon_q.npy", recon_eval)
  _log(f"[legacy_reg] saved summary to {out_dir / 'summary.json'}")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
