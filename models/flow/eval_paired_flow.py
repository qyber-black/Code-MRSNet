# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Diagnostic evaluation for experimental paired off/on Flow checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.flow.config import DataConfig
from models.flow.data import DEFAULT_ROI_WINDOWS, ppm_axis, roi_mask, to_torch
from models.flow.io import load_content_ae_bundle, load_qpm_bundle
from models.flow.metrics import concentration_summary, vector_metrics
from models.flow.paired.data import PairedDataConfig, build_paired_style_view, load_paired_biggaba_data, load_paired_sim_data
from models.flow.paired.losses import paired_apply_residual_constraints
from models.flow.paired.models import (
    PairedConditionalRectifiedFlow,
    PairedFlowCondition,
    PairedResidualAutoencoder,
    PairedResidualDecoder,
    PairedStyleEncoder,
    paired_difference,
    sample_paired_rectified_flow,
)


def _device_from_arg(name: str) -> torch.device:
  if name == "auto":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
  return torch.device(name)


def _resolve_ckpt(path_like: str, default_name: str) -> Path:
  path = Path(path_like)
  if path.is_dir():
    candidate = path / default_name
    if candidate.exists():
      return candidate
  return path


def _metric_pair(reference: np.ndarray, candidate: np.ndarray) -> dict[str, object]:
  return {
      "overall": vector_metrics(candidate, reference),
      "mean_abs_per_sample": {
          "mean": float(np.mean(np.mean(np.abs(candidate - reference), axis=(1, 2)))),
          "p50": float(np.quantile(np.mean(np.abs(candidate - reference), axis=(1, 2)), 0.5)),
          "p90": float(np.quantile(np.mean(np.abs(candidate - reference), axis=(1, 2)), 0.9)),
          "max": float(np.max(np.mean(np.abs(candidate - reference), axis=(1, 2)))),
      },
  }


def _roi_window_metrics(delta: np.ndarray) -> dict[str, dict[str, float]]:
  ppm = ppm_axis(delta.shape[-1])
  out: dict[str, dict[str, float]] = {}
  for name, (lo, hi) in DEFAULT_ROI_WINDOWS.items():
    left = min(float(lo), float(hi))
    right = max(float(lo), float(hi))
    mask = (ppm >= left) & (ppm <= right)
    if not np.any(mask):
      continue
    win = delta[..., mask]
    out[name] = {
        "mean_abs": float(np.mean(np.abs(win))),
        "rms": float(np.sqrt(np.mean(np.square(win)))),
    }
  return out


def _load_paired_flow(path: str | Path, device: torch.device) -> dict[str, object]:
  ckpt = torch.load(path, map_location=device, weights_only=False)
  cfg = ckpt["model_cfg"]
  latent_channels = int(cfg["latent_channels"])
  base_channels = int(cfg["base_channels"])

  style_encoder = PairedStyleEncoder(
      in_channels=6,
      style_dim=int(cfg["style_dim"]),
      base=int(cfg["style_base"]),
  ).to(device)
  style_encoder.load_state_dict(ckpt["paired_style_encoder_state"])
  style_encoder.eval()

  residual_ae = PairedResidualAutoencoder(latent_channels=latent_channels, base=base_channels).to(device)
  residual_ae.load_state_dict(ckpt["paired_residual_ae_state"])
  residual_ae.eval()

  residual_decoder = PairedResidualDecoder(
      latent_channels=latent_channels,
      content_channels=latent_channels,
      base=base_channels,
  ).to(device)
  residual_decoder.load_state_dict(ckpt["paired_residual_decoder_state"])
  residual_decoder.eval()

  flow_state = ckpt["paired_flow_state"]
  output_bias = max(
      (v for k, v in flow_state.items() if k.endswith(".bias")),
      key=lambda tensor: tensor.numel(),
  )
  latent_length = int(output_bias.numel()) // (2 * latent_channels)
  flow = PairedConditionalRectifiedFlow(
      residual_shape=(latent_channels, latent_length),
      concentration_dim=int(cfg["num_metabolites"]),
      style_dim=int(cfg["style_dim"]),
      hidden_dim=int(cfg["hidden_dim"]),
      num_layers=int(cfg["num_flow_layers"]),
  ).to(device)
  flow.load_state_dict(flow_state)
  flow.eval()

  return {
      "ckpt": ckpt,
      "cfg": cfg,
      "style_encoder": style_encoder,
      "residual_ae": residual_ae,
      "residual_decoder": residual_decoder,
      "flow": flow,
  }


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Diagnose paired off/on Flow fake-pair drift")
  parser.add_argument("--paired-flow-ckpt", required=True)
  parser.add_argument("--sim-path", default="")
  parser.add_argument("--biggaba-root", default="")
  parser.add_argument("--target-spec-len", type=int, default=2048)
  parser.add_argument("--sim-data", choices=["clean", "noisy"], default="clean")
  parser.add_argument("--val-ratio", type=float, default=0.1)
  parser.add_argument("--val-seed", type=int, default=42)
  parser.add_argument("--off-qpm-ckpt", default="")
  parser.add_argument("--on-qpm-ckpt", default="")
  parser.add_argument("--off-ae-ckpt", default="")
  parser.add_argument("--on-ae-ckpt", default="")
  parser.add_argument("--batch-size", type=int, default=16)
  parser.add_argument("--max-batches", type=int, default=4)
  parser.add_argument("--sampling-steps", type=int, default=1)
  parser.add_argument("--residual-tanh-ratio", type=float, default=0.2)
  parser.add_argument("--residual-roi-attenuation", type=float, default=1.0)
  parser.add_argument("--seed", type=int, default=123)
  parser.add_argument("--output-dir", default="outputs/flow_runs/paired_eval")
  parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  device = _device_from_arg(args.device)
  out_dir = Path(args.output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  paired_bundle = _load_paired_flow(args.paired_flow_ckpt, device)
  ckpt = paired_bundle["ckpt"]
  ckpt_data_cfg = dict(ckpt.get("paired_data_config", {}))
  sim_path = args.sim_path or ckpt_data_cfg.get("sim_path", "")
  biggaba_root = args.biggaba_root or ckpt_data_cfg.get("biggaba_root", "")
  if not sim_path or not biggaba_root:
    raise RuntimeError("Missing sim/biggaba paths; provide args or use a checkpoint with paired_data_config.")

  off_qpm_path = args.off_qpm_ckpt or str(ckpt.get("off_qpm_ckpt", ""))
  on_qpm_path = args.on_qpm_ckpt or str(ckpt.get("on_qpm_ckpt", ""))
  off_ae_path = args.off_ae_ckpt or str(ckpt.get("off_ae_ckpt", ""))
  on_ae_path = args.on_ae_ckpt or str(ckpt.get("on_ae_ckpt", ""))
  if not all([off_qpm_path, on_qpm_path, off_ae_path, on_ae_path]):
    raise RuntimeError("Missing qpm/ae checkpoints; provide args or use a paired checkpoint with paths.")

  off_qpm = load_qpm_bundle(_resolve_ckpt(off_qpm_path, "qpm_best.pt"), device)
  on_qpm = load_qpm_bundle(_resolve_ckpt(on_qpm_path, "qpm_best.pt"), device)
  off_ae = load_content_ae_bundle(_resolve_ckpt(off_ae_path, "content_ae_best.pt"), device)
  on_ae = load_content_ae_bundle(_resolve_ckpt(on_ae_path, "content_ae_best.pt"), device)
  metabolites = list(off_qpm["metabolites"])

  cfg = PairedDataConfig(
      sim_path=sim_path,
      biggaba_root=biggaba_root,
      target_spec_len=args.target_spec_len,
      sim_data=args.sim_data,
      val_ratio=args.val_ratio,
      val_seed=args.val_seed,
  )
  sim = load_paired_sim_data(cfg, normalise=True, force_clean=(args.sim_data == "clean"))
  _, val_sim = sim.split(args.val_ratio, args.val_seed)
  eval_sim = val_sim if val_sim is not None else sim
  bg = load_paired_biggaba_data(cfg)

  rng = np.random.default_rng(args.seed)
  peak_binary = torch.from_numpy(roi_mask(args.target_spec_len, invert=False)).to(
      device=device,
      dtype=torch.float32,
  ).view(1, 1, -1)

  fake_pairs: list[np.ndarray] = []
  base_pairs: list[np.ndarray] = []
  target_batches: list[np.ndarray] = []
  pred_off_batches: list[np.ndarray] = []
  pred_on_batches: list[np.ndarray] = []
  base_pred_off_batches: list[np.ndarray] = []
  base_pred_on_batches: list[np.ndarray] = []

  style_encoder = paired_bundle["style_encoder"]
  residual_decoder = paired_bundle["residual_decoder"]
  flow = paired_bundle["flow"]
  total_batches = (eval_sim.edit_off.shape[0] + args.batch_size - 1) // args.batch_size
  if args.max_batches > 0:
    total_batches = min(total_batches, args.max_batches)

  for batch_idx, start in enumerate(range(0, eval_sim.edit_off.shape[0], args.batch_size)):
    if batch_idx >= total_batches:
      break
    stop = min(start + args.batch_size, eval_sim.edit_off.shape[0])
    conc_np = eval_sim.concentrations[start:stop]
    style_idx = rng.choice(bg.edit_off.shape[0], size=stop - start, replace=True)
    style_off = bg.edit_off[style_idx]
    style_on = bg.edit_on[style_idx]
    with torch.no_grad():
      q_batch = to_torch(conc_np, device)
      off_content = off_qpm["physics"](off_qpm["physics"].quantity_to_param(q_batch))
      on_content = on_qpm["physics"](on_qpm["physics"].quantity_to_param(q_batch))
      z_off = off_ae["model"].encoder(off_content)
      z_on = on_ae["model"].encoder(on_content)
      base_off = off_ae["model"].decoder(z_off)
      base_on = on_ae["model"].decoder(z_on)
      z_pair = torch.stack([z_off, z_on], dim=1)
      base_pair = torch.stack([base_off, base_on], dim=1)
      style_view = to_torch(build_paired_style_view(style_off, style_on), device)
      style = style_encoder(style_view)
      cond = PairedFlowCondition(z_content_pair=z_pair, concentrations=q_batch, style=style)
      z_res = sample_paired_rectified_flow(flow, cond, steps=args.sampling_steps, device=device)
      delta_pair = residual_decoder(z_res, z_pair)
      delta_pair = paired_apply_residual_constraints(
          delta_pair,
          base_pair,
          peak_binary,
          tanh_ratio=args.residual_tanh_ratio,
          roi_attenuation=args.residual_roi_attenuation,
      )
      fake_pair = base_pair + delta_pair
      pred_off = off_qpm["teacher"](fake_pair[:, 0])
      pred_on = on_qpm["teacher"](fake_pair[:, 1])
      base_pred_off = off_qpm["teacher"](base_pair[:, 0])
      base_pred_on = on_qpm["teacher"](base_pair[:, 1])

    fake_pairs.append(fake_pair.detach().cpu().numpy().astype(np.float32))
    base_pairs.append(base_pair.detach().cpu().numpy().astype(np.float32))
    target_batches.append(conc_np.astype(np.float32))
    pred_off_batches.append(pred_off.detach().cpu().numpy().astype(np.float32))
    pred_on_batches.append(pred_on.detach().cpu().numpy().astype(np.float32))
    base_pred_off_batches.append(base_pred_off.detach().cpu().numpy().astype(np.float32))
    base_pred_on_batches.append(base_pred_on.detach().cpu().numpy().astype(np.float32))

  fake = np.concatenate(fake_pairs, axis=0)
  base = np.concatenate(base_pairs, axis=0)
  target = np.concatenate(target_batches, axis=0)
  pred_off = np.concatenate(pred_off_batches, axis=0)
  pred_on = np.concatenate(pred_on_batches, axis=0)
  base_pred_off = np.concatenate(base_pred_off_batches, axis=0)
  base_pred_on = np.concatenate(base_pred_on_batches, axis=0)
  delta = fake - base
  fake_diff = fake[:, 1] - fake[:, 0]
  base_diff = base[:, 1] - base[:, 0]

  summary = {
      "paired_flow_ckpt": str(args.paired_flow_ckpt),
      "num_samples": int(fake.shape[0]),
      "sampling_steps": int(args.sampling_steps),
      "metabolites": metabolites,
      "concentration": {
          "off_fake_vs_target": concentration_summary(target, pred_off, metabolites),
          "on_fake_vs_target": concentration_summary(target, pred_on, metabolites),
          "off_base_vs_target": concentration_summary(target, base_pred_off, metabolites),
          "on_base_vs_target": concentration_summary(target, base_pred_on, metabolites),
          "off_fake_vs_base_teacher": concentration_summary(base_pred_off, pred_off, metabolites),
          "on_fake_vs_base_teacher": concentration_summary(base_pred_on, pred_on, metabolites),
      },
      "residual": {
          "off_fake_minus_base": _metric_pair(base[:, 0], fake[:, 0]),
          "on_fake_minus_base": _metric_pair(base[:, 1], fake[:, 1]),
          "diff_drift": _metric_pair(base_diff, fake_diff),
          "off_roi": _roi_window_metrics(delta[:, 0]),
          "on_roi": _roi_window_metrics(delta[:, 1]),
          "diff_roi": _roi_window_metrics(fake_diff - base_diff),
      },
  }
  (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
  np.save(out_dir / "fake_pair.npy", fake)
  np.save(out_dir / "base_pair.npy", base)
  np.save(out_dir / "target_concentration.npy", target)
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
