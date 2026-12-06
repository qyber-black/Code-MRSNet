# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Experimental paired off/on flow training.

This file remains isolated from the existing single-lane training entry points.
It supports:

- `--dry-run`: dataset and tensor-shape validation only
- synthetic warmup training on paired SIM content
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from models.flow.config import ensure_dir, save_config
from models.flow.data import chunk_iterable, to_torch
from models.flow.io import load_content_ae_bundle, load_qpm_bundle, save_torch_checkpoint
from models.flow.losses import (
    concentration_loss,
    fft_regularization_loss,
    peak_preservation_loss,
    quantifier_ensemble_l1_loss,
    residual_energy_loss,
    roi_weight_mask,
    sliced_wasserstein_loss,
    smoothness_l2_loss,
    smoothness_loss,
    soft_peak_residual_l2_loss,
)
from models.flow.paired.data import (
    PairedDataConfig,
    batch_paired_synthetic_residuals,
    build_paired_style_view,
    load_paired_biggaba_data,
    load_paired_sim_data,
)
from models.flow.paired.losses import (
    cross_lane_residual_balance_loss,
    paired_apply_residual_constraints,
    paired_difference_consistency_loss,
    paired_keep_loss,
    paired_rectified_flow_matching_loss,
)
from models.flow.paired.models import (
    PairedConditionalRectifiedFlow,
    PairedFlowCondition,
    PairedResidualAutoencoder,
    PairedResidualDecoder,
    PairedStyleEncoder,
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


def _freeze(module: torch.nn.Module) -> None:
  module.eval()
  for param in module.parameters():
    param.requires_grad_(False)


def _qpeak_scale(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
  """Linear ramp 0→1 starting after `warmup_epochs`, full strength after `warmup_epochs + ramp_epochs`."""

  if epoch <= warmup_epochs:
    return 0.0
  return float(min(1.0, (epoch - warmup_epochs) / max(int(ramp_epochs), 1)))


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Dry-run paired off/on flow design")
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--biggaba-root", required=True)
  parser.add_argument("--target-spec-len", type=int, default=2048)
  parser.add_argument("--sim-data", choices=["clean", "noisy"], default="clean")
  parser.add_argument("--val-ratio", type=float, default=0.1)
  parser.add_argument("--val-seed", type=int, default=42)
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--off-qpm-ckpt", default="")
  parser.add_argument("--on-qpm-ckpt", default="")
  parser.add_argument("--off-ae-ckpt", default="")
  parser.add_argument("--on-ae-ckpt", default="")
  parser.add_argument("--batch-size", type=int, default=16)
  parser.add_argument("--warmup-epochs", type=int, default=10)
  parser.add_argument("--adapt-epochs", type=int, default=0)
  parser.add_argument("--lr", type=float, default=2e-4)
  parser.add_argument("--weight-decay", type=float, default=1e-5)
  parser.add_argument("--style-dim", type=int, default=32)
  parser.add_argument("--style-base", type=int, default=32)
  parser.add_argument("--hidden-dim", type=int, default=512)
  parser.add_argument("--num-flow-layers", type=int, default=3)
  parser.add_argument("--sample-steps", type=int, default=4)
  parser.add_argument("--max-train-batches", type=int, default=0)
  parser.add_argument("--max-val-batches", type=int, default=8)
  parser.add_argument("--lambda-flow", type=float, default=1.0)
  parser.add_argument("--lambda-residual-recon", type=float, default=2.0)
  parser.add_argument("--lambda-conc", type=float, default=8.0)
  parser.add_argument("--lambda-diff", type=float, default=4.0)
  parser.add_argument("--lambda-keep", type=float, default=2.0)
  parser.add_argument("--lambda-peak", type=float, default=4.0)
  parser.add_argument("--lambda-fft", type=float, default=0.02)
  parser.add_argument("--lambda-smooth", type=float, default=0.1)
  parser.add_argument("--lambda-residual-energy", type=float, default=0.5)
  parser.add_argument("--lambda-balance", type=float, default=0.25)
  parser.add_argument(
      "--lambda-teacher-drift",
      type=float,
      default=0.0,
      help="Penalize paired teacher prediction drift from the base content spectra.",
  )
  parser.add_argument(
      "--lambda-on-protect",
      type=float,
      default=0.0,
      help="Penalize ON-lane teacher prediction drift from base content spectra (ON-only, asymmetric).",
  )
  parser.add_argument("--lambda-real-flow", type=float, default=0.25)
  parser.add_argument("--lambda-real-diff", type=float, default=2.0)
  parser.add_argument("--lambda-real-conc", type=float, default=2.0)
  parser.add_argument("--lambda-swd", type=float, default=0.1)
  parser.add_argument("--residual-tanh-ratio", type=float, default=0.2)
  parser.add_argument("--residual-roi-attenuation", type=float, default=1.0)
  parser.add_argument(
      "--lambda-q-ensemble",
      type=float,
      default=0.0,
      help="Σ_k ‖Q_k(content + r̂) − c‖_1 across off/on frozen teachers (paired Q-ensemble).",
  )
  parser.add_argument(
      "--lambda-soft-peak-l2",
      type=float,
      default=0.0,
      help="‖r̂·M_peak‖_2 with the soft (boosted) ROI mask, applied per-lane and averaged.",
  )
  parser.add_argument(
      "--lambda-smooth-l2",
      type=float,
      default=0.0,
      help="‖∇r̂‖_2 — L2 smoothness on generated paired residuals (companion to existing L1).",
  )
  parser.add_argument(
      "--qpeak-warmup-epochs",
      type=int,
      default=10,
      help="Epochs with Q-ensemble / soft-peak-L2 / smooth-L2 weights at 0 to avoid identity collapse.",
  )
  parser.add_argument(
      "--qpeak-ramp-epochs",
      type=int,
      default=10,
      help="Epochs over which the new losses ramp linearly from 0 to full strength.",
  )
  parser.add_argument(
      "--freeze-residual-ae-after-epochs",
      type=int,
      default=0,
      help="Freeze the paired residual autoencoder after this many epochs; 0 disables.",
  )
  parser.add_argument("--output-dir", default="outputs/flow_runs/paired_design_probe")
  parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  cfg = PairedDataConfig(
      sim_path=args.sim_path,
      biggaba_root=args.biggaba_root,
      target_spec_len=args.target_spec_len,
      sim_data=args.sim_data,
      val_ratio=args.val_ratio,
      val_seed=args.val_seed,
  )

  sim = load_paired_sim_data(cfg, normalise=True, force_clean=(args.sim_data == "clean"))
  train_sim, val_sim = sim.split(cfg.val_ratio, cfg.val_seed)
  bg = load_paired_biggaba_data(cfg)
  out_dir = ensure_dir(args.output_dir)

  probe = {
      "sim": {
          "edit_off": list(sim.edit_off.shape),
          "edit_on": list(sim.edit_on.shape),
          "difference": list(sim.difference.shape),
          "concentrations": list(sim.concentrations.shape),
          "metabolites": list(sim.metabolites),
      },
      "split": {
          "train_edit_off": list(train_sim.edit_off.shape),
          "train_edit_on": list(train_sim.edit_on.shape),
          "val_edit_off": None if val_sim is None else list(val_sim.edit_off.shape),
          "val_edit_on": None if val_sim is None else list(val_sim.edit_on.shape),
      },
      "style_view": {
          "sim_train": list(build_paired_style_view(train_sim.edit_off, train_sim.edit_on).shape),
          "biggaba": list(bg.style_view().shape),
      },
      "biggaba": {
          "edit_off": list(bg.edit_off.shape),
          "edit_on": list(bg.edit_on.shape),
          "difference": list(bg.difference.shape),
      },
  }
  out_path = Path(out_dir) / "paired_design_probe.json"
  out_path.write_text(json.dumps(probe, indent=2))
  print(json.dumps(probe, indent=2))
  print(f"[paired] wrote probe to {out_path}")

  if args.dry_run:
    return

  missing = [
      key
      for key, value in {
          "off_qpm_ckpt": args.off_qpm_ckpt,
          "on_qpm_ckpt": args.on_qpm_ckpt,
          "off_ae_ckpt": args.off_ae_ckpt,
          "on_ae_ckpt": args.on_ae_ckpt,
      }.items()
      if not value
  ]
  if missing:
    raise RuntimeError(f"Paired warmup requires checkpoints: {', '.join(missing)}")

  device = _device_from_arg(args.device)
  print(f"[paired] device={device}", flush=True)

  off_qpm = load_qpm_bundle(_resolve_ckpt(args.off_qpm_ckpt, "qpm_best.pt"), device)
  on_qpm = load_qpm_bundle(_resolve_ckpt(args.on_qpm_ckpt, "qpm_best.pt"), device)
  off_ae = load_content_ae_bundle(_resolve_ckpt(args.off_ae_ckpt, "content_ae_best.pt"), device)
  on_ae = load_content_ae_bundle(_resolve_ckpt(args.on_ae_ckpt, "content_ae_best.pt"), device)
  for module in [off_qpm["teacher"], off_qpm["physics"], on_qpm["teacher"], on_qpm["physics"], off_ae["model"], on_ae["model"]]:
    _freeze(module)

  latent_channels = int(off_ae["cfg"]["latent_channels"])
  base_channels = int(off_ae["cfg"]["base_channels"])
  style_encoder = PairedStyleEncoder(in_channels=6, style_dim=args.style_dim, base=args.style_base).to(device)
  residual_ae = PairedResidualAutoencoder(latent_channels=latent_channels, base=base_channels).to(device)
  residual_decoder = PairedResidualDecoder(latent_channels=latent_channels, content_channels=latent_channels, base=base_channels).to(device)
  flow = PairedConditionalRectifiedFlow(
      residual_shape=(latent_channels, off_ae["model"].encoder(torch.zeros(1, 2, cfg.target_spec_len, device=device)).shape[-1]),
      concentration_dim=len(sim.metabolites),
      style_dim=args.style_dim,
      hidden_dim=args.hidden_dim,
      num_layers=args.num_flow_layers,
  ).to(device)

  optimizer = torch.optim.Adam(
      list(style_encoder.parameters()) + list(residual_ae.parameters()) + list(residual_decoder.parameters()) + list(flow.parameters()),
      lr=args.lr,
      weight_decay=args.weight_decay,
  )
  peak_weight = roi_weight_mask(cfg.target_spec_len).to(device=device, dtype=torch.float32)
  peak_binary = (peak_weight > 1.0).to(dtype=torch.float32)
  history: list[dict[str, float]] = []
  best_val = None

  def _pair_confidence(real_pair: torch.Tensor, content_pair: torch.Tensor) -> torch.Tensor:
    mismatch = torch.mean(
        torch.abs((real_pair - content_pair) * peak_binary.view(1, 1, 1, -1)),
        dim=(1, 2, 3),
    )
    confidence = torch.exp(-5.0 * mismatch)
    return torch.clamp(confidence, min=0.05, max=1.0).detach()

  def _encode_content_pair(conc_np: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    conc_t = to_torch(conc_np, device)
    with torch.no_grad():
      off_params = off_qpm["physics"].quantity_to_param(conc_t)
      on_params = on_qpm["physics"].quantity_to_param(conc_t)
      off_content = off_qpm["physics"](off_params)
      on_content = on_qpm["physics"](on_params)
      z_off = off_ae["model"].encoder(off_content)
      z_on = on_ae["model"].encoder(on_content)
      base_off = off_ae["model"].decoder(z_off)
      base_on = on_ae["model"].decoder(z_on)
    z_pair = torch.stack([z_off, z_on], dim=1)
    base_pair = torch.stack([base_off, base_on], dim=1)
    return z_pair, base_pair

  def _synthetic_step(batch_idx: np.ndarray, *, seed: int, qpeak_scale: float = 0.0) -> dict[str, torch.Tensor]:
    conc_np = train_sim.concentrations[batch_idx]
    z_content_pair, base_pair = _encode_content_pair(conc_np)
    base_np = base_pair.detach().cpu().numpy().astype(np.float32)
    augmented_np, residual_np = batch_paired_synthetic_residuals(base_np[:, 0], base_np[:, 1], seed=seed)
    style_view = to_torch(build_paired_style_view(augmented_np[:, 0], augmented_np[:, 1]), device)
    residual_pair = to_torch(residual_np, device)
    q_batch = to_torch(conc_np, device)
    z_target_pair, residual_recon = residual_ae(residual_pair)
    style = style_encoder(style_view)
    cond = PairedFlowCondition(z_content_pair=z_content_pair.detach(), concentrations=q_batch, style=style)
    loss_flow = args.lambda_flow * paired_rectified_flow_matching_loss(flow, z_target_pair.detach(), cond)
    z_sample_pair = sample_paired_rectified_flow(flow, cond, steps=args.sample_steps, device=device)
    delta_pair = residual_decoder(z_sample_pair, z_content_pair.detach())
    delta_pair = paired_apply_residual_constraints(
        delta_pair,
        base_pair.detach(),
        peak_binary,
        tanh_ratio=args.residual_tanh_ratio,
        roi_attenuation=args.residual_roi_attenuation,
    )
    fake_pair = base_pair.detach() + delta_pair
    off_pred = off_qpm["teacher"](fake_pair[:, 0])
    on_pred = on_qpm["teacher"](fake_pair[:, 1])
    loss_conc = 0.5 * args.lambda_conc * (concentration_loss(off_pred, q_batch) + concentration_loss(on_pred, q_batch))
    if args.lambda_teacher_drift > 0.0:
      with torch.no_grad():
        off_base_pred = off_qpm["teacher"](base_pair[:, 0].detach())
        on_base_pred = on_qpm["teacher"](base_pair[:, 1].detach())
      loss_teacher_drift = 0.5 * args.lambda_teacher_drift * (
          concentration_loss(off_pred, off_base_pred)
          + concentration_loss(on_pred, on_base_pred)
      )
    else:
      loss_teacher_drift = torch.zeros((), device=device)
    if args.lambda_on_protect > 0.0:
      with torch.no_grad():
        on_base_pred_protect = on_qpm["teacher"](base_pair[:, 1].detach())
      loss_on_protect = args.lambda_on_protect * concentration_loss(on_pred, on_base_pred_protect)
    else:
      loss_on_protect = torch.zeros((), device=device)
    loss_recon = args.lambda_residual_recon * (torch.nn.functional.l1_loss(residual_recon, residual_pair) + 0.5 * torch.nn.functional.mse_loss(residual_recon, residual_pair))
    loss_diff = args.lambda_diff * paired_difference_consistency_loss(fake_pair, base_pair.detach())
    loss_keep = args.lambda_keep * paired_keep_loss(fake_pair, base_pair.detach())
    loss_peak = args.lambda_peak * peak_preservation_loss(
        fake_pair.view(-1, fake_pair.shape[2], fake_pair.shape[3]),
        base_pair.detach().view(-1, base_pair.shape[2], base_pair.shape[3]),
        peak_weight,
    )
    loss_fft = args.lambda_fft * fft_regularization_loss(delta_pair.view(-1, delta_pair.shape[2], delta_pair.shape[3]))
    loss_smooth = args.lambda_smooth * smoothness_loss(delta_pair.view(-1, delta_pair.shape[2], delta_pair.shape[3]))
    loss_residual_energy = args.lambda_residual_energy * residual_energy_loss(
        delta_pair.view(-1, delta_pair.shape[2], delta_pair.shape[3]),
        base_pair.detach().view(-1, base_pair.shape[2], base_pair.shape[3]),
    )
    loss_balance = args.lambda_balance * cross_lane_residual_balance_loss(delta_pair)
    # Paired Q-ensemble: off + on frozen teachers (K=2 by lane). Aux is jointly trained
    # in the single-lane model only — the paired pipeline has none, so the ensemble is
    # exactly the two frozen teachers.
    ensemble_preds = [off_pred, on_pred]
    delta_flat = delta_pair.view(-1, delta_pair.shape[2], delta_pair.shape[3])
    loss_q_ensemble = (
        args.lambda_q_ensemble
        * float(qpeak_scale)
        * quantifier_ensemble_l1_loss(ensemble_preds, q_batch)
    )
    loss_soft_peak_l2 = (
        args.lambda_soft_peak_l2
        * float(qpeak_scale)
        * soft_peak_residual_l2_loss(delta_flat, peak_weight)
    )
    loss_smooth_l2 = (
        args.lambda_smooth_l2
        * float(qpeak_scale)
        * smoothness_l2_loss(delta_flat)
    )
    return {
        "loss_flow": loss_flow,
        "loss_residual_recon": loss_recon,
        "loss_conc": loss_conc,
        "loss_teacher_drift": loss_teacher_drift,
        "loss_on_protect": loss_on_protect,
        "loss_diff": loss_diff,
        "loss_keep": loss_keep,
        "loss_peak": loss_peak,
        "loss_fft": loss_fft,
        "loss_smooth": loss_smooth,
        "loss_residual_energy": loss_residual_energy,
        "loss_balance": loss_balance,
        "loss_q_ensemble": loss_q_ensemble,
        "loss_soft_peak_l2": loss_soft_peak_l2,
        "loss_smooth_l2": loss_smooth_l2,
    }

  def _real_step(real_off_np: np.ndarray, real_on_np: np.ndarray, *, qpeak_scale: float = 0.0) -> dict[str, torch.Tensor]:
    real_off = to_torch(real_off_np, device)
    real_on = to_torch(real_on_np, device)
    real_pair = torch.stack([real_off, real_on], dim=1)
    with torch.no_grad():
      c_off = off_qpm["teacher"](real_off)
      c_on = on_qpm["teacher"](real_on)
      c_pseudo = 0.5 * (c_off + c_on)
      z_content_pair, base_pair = _encode_content_pair(c_pseudo.detach().cpu().numpy().astype(np.float32))
      confidence = _pair_confidence(real_pair, base_pair)
    pseudo_residual = real_pair - base_pair
    style_view = to_torch(build_paired_style_view(real_off_np, real_on_np), device)
    z_target_pair, residual_recon = residual_ae(pseudo_residual)
    style = style_encoder(style_view)
    cond = PairedFlowCondition(z_content_pair=z_content_pair.detach(), concentrations=c_pseudo.detach(), style=style)
    z_sample_pair = sample_paired_rectified_flow(flow, cond, steps=args.sample_steps, device=device)
    delta_pair = residual_decoder(z_sample_pair, z_content_pair.detach())
    delta_pair = paired_apply_residual_constraints(
        delta_pair,
        base_pair.detach(),
        peak_binary,
        tanh_ratio=args.residual_tanh_ratio,
        roi_attenuation=args.residual_roi_attenuation,
    )
    fake_pair = base_pair.detach() + delta_pair
    off_pred = off_qpm["teacher"](fake_pair[:, 0])
    on_pred = on_qpm["teacher"](fake_pair[:, 1])
    return {
        "loss_real_flow": args.lambda_real_flow * paired_rectified_flow_matching_loss(
            flow, z_target_pair.detach(), cond, weight=confidence
        ),
        "loss_real_recon": args.lambda_real_flow * torch.mean(confidence) * (
            torch.nn.functional.l1_loss(residual_recon, pseudo_residual)
            + 0.5 * torch.nn.functional.mse_loss(residual_recon, pseudo_residual)
        ),
        "loss_real_diff": args.lambda_real_diff * torch.mean(confidence) * paired_difference_consistency_loss(
            fake_pair, real_pair
        ),
        "loss_real_conc": 0.5 * args.lambda_real_conc * torch.mean(confidence) * (
            concentration_loss(off_pred, c_pseudo.detach()) + concentration_loss(on_pred, c_pseudo.detach())
        ),
        "loss_real_swd": args.lambda_swd * sliced_wasserstein_loss(
            delta_pair.view(delta_pair.shape[0], -1, delta_pair.shape[-1]),
            pseudo_residual.view(pseudo_residual.shape[0], -1, pseudo_residual.shape[-1]),
        ),
        "loss_real_keep": 0.25 * args.lambda_keep * paired_keep_loss(fake_pair, base_pair.detach()),
        "loss_real_balance": 0.25 * args.lambda_balance * cross_lane_residual_balance_loss(delta_pair),
        "loss_real_q_ensemble": 0.25
        * args.lambda_q_ensemble
        * float(qpeak_scale)
        * torch.mean(confidence)
        * quantifier_ensemble_l1_loss([off_pred, on_pred], c_pseudo.detach()),
        "loss_real_soft_peak_l2": 0.25
        * args.lambda_soft_peak_l2
        * float(qpeak_scale)
        * soft_peak_residual_l2_loss(
            delta_pair.view(-1, delta_pair.shape[2], delta_pair.shape[3]),
            peak_weight,
        ),
        "loss_real_smooth_l2": 0.25
        * args.lambda_smooth_l2
        * float(qpeak_scale)
        * smoothness_l2_loss(delta_pair.view(-1, delta_pair.shape[2], delta_pair.shape[3])),
    }

  def _evaluate(epoch: int) -> dict[str, float]:
    if val_sim is None:
      return {"val_total": float("nan")}
    style_encoder.eval()
    residual_ae.eval()
    residual_decoder.eval()
    flow.eval()
    metrics: dict[str, float] = {}
    qpeak_scale = _qpeak_scale(epoch, args.qpeak_warmup_epochs, args.qpeak_ramp_epochs)
    batches = list(chunk_iterable(val_sim.edit_off.shape[0], args.batch_size, seed=100_000 + epoch))
    if args.max_val_batches > 0:
      batches = batches[:args.max_val_batches]
    with torch.no_grad():
      for step_idx, batch_idx in enumerate(batches):
        conc_np = val_sim.concentrations[batch_idx]
        z_content_pair, base_pair = _encode_content_pair(conc_np)
        base_np = base_pair.detach().cpu().numpy().astype(np.float32)
        augmented_np, residual_np = batch_paired_synthetic_residuals(base_np[:, 0], base_np[:, 1], seed=500_000 + epoch * 1000 + step_idx)
        style_view = to_torch(build_paired_style_view(augmented_np[:, 0], augmented_np[:, 1]), device)
        residual_pair = to_torch(residual_np, device)
        q_batch = to_torch(conc_np, device)
        z_target_pair, residual_recon = residual_ae(residual_pair)
        style = style_encoder(style_view)
        cond = PairedFlowCondition(z_content_pair=z_content_pair.detach(), concentrations=q_batch, style=style)
        losses = {
            "loss_flow": args.lambda_flow * paired_rectified_flow_matching_loss(flow, z_target_pair.detach(), cond),
            "loss_residual_recon": args.lambda_residual_recon * (torch.nn.functional.l1_loss(residual_recon, residual_pair) + 0.5 * torch.nn.functional.mse_loss(residual_recon, residual_pair)),
        }
        z_sample_pair = sample_paired_rectified_flow(flow, cond, steps=args.sample_steps, device=device)
        delta_pair = residual_decoder(z_sample_pair, z_content_pair.detach())
        delta_pair = paired_apply_residual_constraints(delta_pair, base_pair.detach(), peak_binary, tanh_ratio=args.residual_tanh_ratio, roi_attenuation=args.residual_roi_attenuation)
        fake_pair = base_pair.detach() + delta_pair
        off_pred = off_qpm["teacher"](fake_pair[:, 0])
        on_pred = on_qpm["teacher"](fake_pair[:, 1])
        losses["loss_conc"] = 0.5 * args.lambda_conc * (concentration_loss(off_pred, q_batch) + concentration_loss(on_pred, q_batch))
        if args.lambda_teacher_drift > 0.0:
          off_base_pred = off_qpm["teacher"](base_pair[:, 0].detach())
          on_base_pred = on_qpm["teacher"](base_pair[:, 1].detach())
          losses["loss_teacher_drift"] = 0.5 * args.lambda_teacher_drift * (
              concentration_loss(off_pred, off_base_pred)
              + concentration_loss(on_pred, on_base_pred)
          )
        if args.lambda_on_protect > 0.0:
          on_base_pred_protect = on_qpm["teacher"](base_pair[:, 1].detach())
          losses["loss_on_protect"] = args.lambda_on_protect * concentration_loss(on_pred, on_base_pred_protect)
        losses["loss_diff"] = args.lambda_diff * paired_difference_consistency_loss(fake_pair, base_pair.detach())
        losses["loss_keep"] = args.lambda_keep * paired_keep_loss(fake_pair, base_pair.detach())
        losses["loss_balance"] = args.lambda_balance * cross_lane_residual_balance_loss(delta_pair)
        delta_flat_eval = delta_pair.view(-1, delta_pair.shape[2], delta_pair.shape[3])
        losses["loss_q_ensemble"] = (
            args.lambda_q_ensemble
            * float(qpeak_scale)
            * quantifier_ensemble_l1_loss([off_pred, on_pred], q_batch)
        )
        losses["loss_soft_peak_l2"] = (
            args.lambda_soft_peak_l2
            * float(qpeak_scale)
            * soft_peak_residual_l2_loss(delta_flat_eval, peak_weight)
        )
        losses["loss_smooth_l2"] = (
            args.lambda_smooth_l2
            * float(qpeak_scale)
            * smoothness_l2_loss(delta_flat_eval)
        )
        for key, value in losses.items():
          metrics[f"val_{key}"] = metrics.get(f"val_{key}", 0.0) + float(value.item())
    denom = max(len(batches), 1)
    for key in list(metrics):
      metrics[key] /= denom
    real_batches = list(chunk_iterable(bg.edit_off.shape[0], args.batch_size, seed=200_000 + epoch))
    if args.max_val_batches > 0:
      real_batches = real_batches[:args.max_val_batches]
    with torch.no_grad():
      for batch_idx in real_batches:
        real_losses = _real_step(bg.edit_off[batch_idx], bg.edit_on[batch_idx], qpeak_scale=qpeak_scale)
        for key, value in real_losses.items():
          metrics[f"val_{key}"] = metrics.get(f"val_{key}", 0.0) + float(value.item())
    real_denom = max(len(real_batches), 1)
    for key in list(metrics):
      if key.startswith("val_loss_real_"):
        metrics[key] /= real_denom
    metrics["val_total"] = float(sum(value for key, value in metrics.items() if key.startswith("val_loss_")))
    style_encoder.train()
    residual_ae.train()
    residual_decoder.train()
    flow.train()
    return metrics

  def _bundle_payload() -> dict[str, object]:
    return {
        "paired_style_encoder_state": {k: v.detach().cpu() for k, v in style_encoder.state_dict().items()},
        "paired_residual_ae_state": {k: v.detach().cpu() for k, v in residual_ae.state_dict().items()},
        "paired_residual_decoder_state": {k: v.detach().cpu() for k, v in residual_decoder.state_dict().items()},
        "paired_flow_state": {k: v.detach().cpu() for k, v in flow.state_dict().items()},
        "model_cfg": {
            "latent_channels": latent_channels,
            "base_channels": base_channels,
            "style_dim": args.style_dim,
            "style_base": args.style_base,
            "hidden_dim": args.hidden_dim,
            "num_flow_layers": args.num_flow_layers,
            "target_spec_len": cfg.target_spec_len,
            "num_metabolites": len(sim.metabolites),
            "residual_tanh_ratio": args.residual_tanh_ratio,
            "residual_roi_attenuation": args.residual_roi_attenuation,
            "lambda_q_ensemble": args.lambda_q_ensemble,
            "lambda_soft_peak_l2": args.lambda_soft_peak_l2,
            "lambda_smooth_l2": args.lambda_smooth_l2,
            "qpeak_warmup_epochs": args.qpeak_warmup_epochs,
            "qpeak_ramp_epochs": args.qpeak_ramp_epochs,
        },
        "history": history,
        "metabolites": sim.metabolites,
        "paired_data_config": asdict(cfg),
        "probe": probe,
        "off_qpm_ckpt": str(_resolve_ckpt(args.off_qpm_ckpt, "qpm_best.pt")),
        "on_qpm_ckpt": str(_resolve_ckpt(args.on_qpm_ckpt, "qpm_best.pt")),
        "off_ae_ckpt": str(_resolve_ckpt(args.off_ae_ckpt, "content_ae_best.pt")),
        "on_ae_ckpt": str(_resolve_ckpt(args.on_ae_ckpt, "content_ae_best.pt")),
    }

  total_epochs = args.warmup_epochs + args.adapt_epochs
  bg_batches = list(chunk_iterable(bg.edit_off.shape[0], args.batch_size, seed=700 + cfg.val_seed))
  for epoch in range(1, total_epochs + 1):
    is_adapt = epoch > args.warmup_epochs
    residual_ae_frozen = (
        args.freeze_residual_ae_after_epochs > 0
        and epoch > args.freeze_residual_ae_after_epochs
    )
    if residual_ae_frozen:
      residual_ae.eval()
      for param in residual_ae.parameters():
        param.requires_grad_(False)
    else:
      residual_ae.train()
    epoch_losses: dict[str, float] = {}
    batches = list(chunk_iterable(train_sim.edit_off.shape[0], args.batch_size, seed=cfg.val_seed + epoch))
    if args.max_train_batches > 0:
      batches = batches[:args.max_train_batches]
    qpeak_scale = _qpeak_scale(epoch, args.qpeak_warmup_epochs, args.qpeak_ramp_epochs)
    print(
        f"[paired] epoch={epoch} stage={'adapt' if is_adapt else 'warmup'} "
        f"train_batches={len(batches)} real_batches={len(bg_batches)} "
        f"qpeak_scale={qpeak_scale:.3f}",
        flush=True,
    )
    for step_idx, batch_idx in enumerate(batches):
      optimizer.zero_grad(set_to_none=True)
      losses = _synthetic_step(batch_idx, seed=epoch * 1000 + step_idx, qpeak_scale=qpeak_scale)
      total = sum(losses.values())
      if is_adapt and bg_batches:
        real_idx = bg_batches[step_idx % len(bg_batches)]
        real_losses = _real_step(bg.edit_off[real_idx], bg.edit_on[real_idx], qpeak_scale=qpeak_scale)
        losses.update(real_losses)
        total = total + sum(real_losses.values())
      total.backward()
      optimizer.step()
      for key, value in losses.items():
        epoch_losses[key] = epoch_losses.get(key, 0.0) + float(value.item())
    metrics = {"epoch": epoch, "stage": "adapt" if is_adapt else "warmup"}
    metrics["residual_ae_frozen"] = float(residual_ae_frozen)
    denom = max(len(batches), 1)
    for key, value in epoch_losses.items():
      metrics[key] = value / denom
    val_metrics = _evaluate(epoch)
    metrics.update(val_metrics)
    current_val = metrics.get("val_total")
    # See note in flow/train_flow.py: gate "best" tracking until qpeak schedule fully ramps,
    # otherwise warmup epochs always outscore adapt epochs because val_total includes the
    # additively-scheduled new losses.
    new_loss_active = (
        args.lambda_q_ensemble > 0.0
        or args.lambda_soft_peak_l2 > 0.0
        or args.lambda_smooth_l2 > 0.0
    )
    ramp_complete_epoch = args.qpeak_warmup_epochs + args.qpeak_ramp_epochs
    eligible_for_best = (not new_loss_active) or (epoch > ramp_complete_epoch)
    is_best = bool(
        eligible_for_best
        and np.isfinite(current_val)
        and (best_val is None or current_val < best_val)
    )
    if is_best:
      best_val = current_val
    metrics["best_val_total"] = None if best_val is None else float(best_val)
    history.append(metrics)
    if is_best:
      save_torch_checkpoint(Path(out_dir) / "paired_flow_best.pt", _bundle_payload())
    print(json.dumps(metrics), flush=True)

  save_torch_checkpoint(Path(out_dir) / "paired_flow_latest.pt", _bundle_payload())
  if not (Path(out_dir) / "paired_flow_best.pt").exists():
    save_torch_checkpoint(Path(out_dir) / "paired_flow_best.pt", _bundle_payload())
  save_config(Path(out_dir) / "run_config.json", paired_data_config=cfg, probe=probe)
  Path(out_dir / "history.json").write_text(json.dumps(history, indent=2))
  print(f"[paired] saved warmup bundle to {Path(out_dir) / 'paired_flow_best.pt'}", flush=True)


if __name__ == "__main__":
  main()
