# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Train the residual branch and conditional flow on SIM + BigGABA."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from itertools import cycle
from pathlib import Path

import numpy as np
import torch

from models.flow.config import DataConfig, FlowTrainConfig, SyntheticResidualConfig, ensure_dir, save_config
from models.flow.data import (
    build_style_view,
    batch_synthetic_residuals,
    chunk_iterable,
    roi_mask,
    split_arrays,
    to_torch,
)
from mrsnet.generative_data import load_route_data
from models.flow.io import load_content_ae_bundle, load_legacy_reg_quantifier, load_qpm_bundle, save_torch_checkpoint
from models.flow.losses import (
    apply_residual_roi_gate,
    apply_residual_tanh_clamp,
    concentration_loss,
    fft_regularization_loss,
    feature_distillation_loss,
    keep_loss,
    peak_preservation_loss,
    peak_residual_energy_loss,
    quantifier_ensemble_l1_loss,
    rectified_flow_matching_loss,
    residual_energy_loss,
    residual_reconstruction_loss,
    sliced_wasserstein_loss,
    smoothness_l2_loss,
    hilbert_consistency_loss,
    smoothness_loss,
    soft_peak_residual_l2_loss,
    style_leakage_loss,
    roi_weight_mask,
)
from models.flow.models import (
    ConcentrationEncoder1D,
    ConditionalRectifiedFlow,
    LocalFiLMRectifiedFlow,
    FlowCondition,
    MaskedStyleEncoder,
    ResidualAutoencoder,
    ResidualDecoder,
    sample_rectified_flow,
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


def _confidence_from_pseudo_content(real_x: torch.Tensor, content_x: torch.Tensor, peak_mask: torch.Tensor) -> torch.Tensor:
  mismatch = torch.mean(torch.abs((real_x - content_x) * peak_mask), dim=(1, 2))
  confidence = torch.exp(-5.0 * mismatch)
  return torch.clamp(confidence, min=0.05, max=1.0).detach()


def _log(message: str) -> None:
  print(message, flush=True)


def _qpeak_scale(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
  """Linear ramp 0→1 starting after `warmup_epochs`, full strength after `warmup_epochs + ramp_epochs`."""

  if epoch <= warmup_epochs:
    return 0.0
  return float(min(1.0, (epoch - warmup_epochs) / max(int(ramp_epochs), 1)))


def _quantifier_features(module: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
  features = getattr(module, "features", None)
  if features is None:
    return None
  feat = features(x)
  return feat.flatten(start_dim=1)


def main() -> None:
  parser = argparse.ArgumentParser(description="Train flow-framework residual branch + conditional flow")
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--biggaba-root", required=True)
  parser.add_argument("--benchmark-path", default="")
  parser.add_argument("--mode", choices=["on", "off"], default="off")
  parser.add_argument("--target-spec-len", type=int, default=2048)
  parser.add_argument("--val-ratio", type=float, default=0.1)
  parser.add_argument("--val-seed", type=int, default=42)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--warmup-epochs", type=int, default=25)
  parser.add_argument("--adapt-epochs", type=int, default=25)
  parser.add_argument("--lr", type=float, default=2e-4)
  parser.add_argument("--weight-decay", type=float, default=1e-5)
  parser.add_argument("--style-dim", type=int, default=32)
  parser.add_argument("--style-base", type=int, default=32)
  parser.add_argument(
      "--style-dropout-prob",
      type=float,
      default=0.0,
      help="Per-sample probability of replacing the style token with zero during training.",
  )
  parser.add_argument(
      "--style-center-batch",
      action="store_true",
      help="Subtract the current batch mean from style tokens before conditioning the flow.",
  )
  parser.add_argument(
      "--flow-architecture",
      choices=["mlp", "local_film"],
      default="mlp",
      help="Rectified-flow vector field architecture. local_film keeps residual latent locality.",
  )
  parser.add_argument("--hidden-dim", type=int, default=512)
  parser.add_argument("--num-flow-layers", type=int, default=3)
  parser.add_argument("--sample-steps", type=int, default=4)
  parser.add_argument("--max-train-batches", type=int, default=0)
  parser.add_argument("--max-val-batches", type=int, default=8)
  parser.add_argument("--residual-tanh-ratio", type=float, default=0.2)
  parser.add_argument("--residual-roi-attenuation", type=float, default=1.0)
  parser.add_argument("--lambda-residual-energy", type=float, default=0.5)
  parser.add_argument("--lambda-conc", type=float, default=8.0)
  parser.add_argument("--lambda-keep", type=float, default=2.0)
  parser.add_argument("--lambda-real-flow", type=float, default=0.25)
  parser.add_argument("--lambda-swd", type=float, default=0.1)
  parser.add_argument("--lambda-fft", type=float, default=0.02)
  parser.add_argument(
      "--lambda-peak-residual-energy",
      type=float,
      default=0.0,
      help="Penalize generated residual energy inside metabolite peak windows.",
  )
  parser.add_argument(
      "--lambda-teacher-drift",
      type=float,
      default=0.0,
      help="Penalize teacher prediction drift between generated spectra and base content.",
  )
  parser.add_argument("--lambda-legacy-conc", type=float, default=0.0)
  parser.add_argument(
      "--lambda-q-ensemble",
      type=float,
      default=0.0,
      help="Σ_k ‖Q_k(content + r̂) − c‖_1 over frozen quantifiers (teacher + legacy if loaded).",
  )
  parser.add_argument(
      "--lambda-soft-peak-l2",
      type=float,
      default=0.0,
      help="‖r̂·M_peak‖_2 with the soft (boosted) ROI mask. Replaces hard-copy ROI suppression.",
  )
  parser.add_argument(
      "--lambda-smooth-l2",
      type=float,
      default=0.0,
      help="‖∇r̂‖_2 — L2 smoothness on generated residual (companion to existing L1 lambda_smooth).",
  )
  parser.add_argument(
      "--lambda-hilbert",
      type=float,
      default=0.0,
      help="Analytic-signal consistency: λ · ‖fake_imag − (−Hilbert(fake_real))‖_1. "
           "Pushes generator to preserve Lorentzian complex structure (clean MRS spectra "
           "have imag = −H{real}). Targets the imag-channel damage diagnosed in KFold_5-7 "
           "Hilbert-fix ablation. Default 0 (disabled). Recommended initial value: 1.0.",
  )
  parser.add_argument(
      "--qpeak-warmup-epochs",
      type=int,
      default=10,
      help="Epochs with Q-ensemble / soft-peak-L2 / smooth-L2 weights held at 0 to avoid identity collapse.",
  )
  parser.add_argument(
      "--qpeak-ramp-epochs",
      type=int,
      default=10,
      help="Epochs over which the new losses ramp linearly from 0 to full strength.",
  )
  parser.add_argument(
      "--cr-window-boost",
      type=float,
      default=4.0,
      help="Per-window soft-mask boost for the narrow Cr 3.03 ppm window. "
      "Default 4.0 = uniform with other metabolite windows (no metabolite-aware override). "
      "Higher (e.g., 8.0) attacks systematic Cr regression seen in qpres-lineage ckpts.",
  )
  parser.add_argument("--lambda-aux-base", type=float, default=4.0)
  parser.add_argument("--lambda-aux-fake", type=float, default=8.0)
  parser.add_argument("--lambda-real-aux", type=float, default=2.0)
  parser.add_argument("--lambda-aux-feature", type=float, default=1.0)
  parser.add_argument("--lambda-legacy-feature", type=float, default=0.5)
  parser.add_argument("--legacy-reg-ckpt", default="")
  parser.add_argument("--aux-q-base", type=int, default=0)
  parser.add_argument("--aux-q-init", choices=["teacher", "random"], default="teacher")
  parser.add_argument("--qpm-ckpt", required=True)
  parser.add_argument("--ae-ckpt", required=True)
  parser.add_argument("--output-dir", default="outputs/flow_runs/flow")
  parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  # === Auxiliary scanner-matched phantom anchor (Option-3 supervised) ===
  # When --use-aux-phantoms is on, load DEFAULT_AUX_PHANTOM_SPECS via the same
  # DICOM path as build_benchmark_arrays, then expose them to flow training
  # as a SECOND real-domain pool with GT concentration supervision (bypassing
  # the teacher pseudo-label step). See [[reference-phantom-unused-experiments]]
  # for curation rationale (5 phantoms, E10/E5a/E5b excluded).
  parser.add_argument(
      "--use-aux-phantoms",
      action="store_true",
      help="Enable supervised auxiliary phantom anchor in flow real_step training. "
           "Default off → BigGABA-only real domain (matches KFold_5-3 baseline).",
  )
  parser.add_argument(
      "--aux-phantom-root",
      default="data/benchmark",
      help="Directory containing the auxiliary phantom subdirs (same root as official benchmark).",
  )
  parser.add_argument(
      "--lambda-aux-phantom-conc",
      type=float,
      default=16.0,
      help="Weight on supervised concentration loss for aux phantom batches "
           "(teacher(fake) ↔ GT concentration). 2× lambda_conc=8 since aux GT is "
           "scanner-matched and higher fidelity than BigGABA teacher pseudo-labels.",
  )
  args = parser.parse_args()

  data_cfg = DataConfig(
      sim_path=args.sim_path,
      biggaba_root=args.biggaba_root,
      benchmark_path=args.benchmark_path,
      mode=args.mode,
      target_spec_len=args.target_spec_len,
      sim_data="clean",
      val_ratio=args.val_ratio,
      val_seed=args.val_seed,
  )
  train_cfg = FlowTrainConfig(
      batch_size=args.batch_size,
      warmup_epochs=args.warmup_epochs,
      adapt_epochs=args.adapt_epochs,
      lr=args.lr,
      weight_decay=args.weight_decay,
      style_dim=args.style_dim,
      style_dropout_prob=args.style_dropout_prob,
      style_center_batch=args.style_center_batch,
      flow_architecture=args.flow_architecture,
      hidden_dim=args.hidden_dim,
      num_flow_layers=args.num_flow_layers,
      sample_steps=args.sample_steps,
      max_train_batches=args.max_train_batches,
      max_val_batches=args.max_val_batches,
      lambda_conc=args.lambda_conc,
      lambda_keep=args.lambda_keep,
      lambda_real_flow=args.lambda_real_flow,
      lambda_swd=args.lambda_swd,
      lambda_fft=args.lambda_fft,
      lambda_residual_energy=args.lambda_residual_energy,
      lambda_peak_residual_energy=args.lambda_peak_residual_energy,
      lambda_teacher_drift=args.lambda_teacher_drift,
      lambda_legacy_conc=args.lambda_legacy_conc,
      lambda_aux_base=args.lambda_aux_base,
      lambda_aux_fake=args.lambda_aux_fake,
      lambda_real_aux=args.lambda_real_aux,
      lambda_aux_feature=args.lambda_aux_feature,
      lambda_legacy_feature=args.lambda_legacy_feature,
      residual_tanh_ratio=args.residual_tanh_ratio,
      residual_roi_attenuation=args.residual_roi_attenuation,
      lambda_q_ensemble=args.lambda_q_ensemble,
      lambda_soft_peak_l2=args.lambda_soft_peak_l2,
      lambda_smooth_l2=args.lambda_smooth_l2,
      qpeak_warmup_epochs=args.qpeak_warmup_epochs,
      qpeak_ramp_epochs=args.qpeak_ramp_epochs,
      output_dir=args.output_dir,
  )
  synth_cfg = SyntheticResidualConfig()
  out_dir = ensure_dir(train_cfg.output_dir)
  device = _device_from_arg(args.device)
  _log(f"[flow] output_dir={out_dir}")
  _log(f"[flow] device={device}")
  _log(f"[flow] loading qpm bundle from {_resolve_ckpt(args.qpm_ckpt, 'qpm_best.pt')}")

  qpm_bundle = load_qpm_bundle(_resolve_ckpt(args.qpm_ckpt, "qpm_best.pt"), device)
  _log(f"[flow] loading content ae bundle from {_resolve_ckpt(args.ae_ckpt, 'content_ae_best.pt')}")
  ae_bundle = load_content_ae_bundle(_resolve_ckpt(args.ae_ckpt, "content_ae_best.pt"), device)
  teacher = qpm_bundle["teacher"]
  physics = qpm_bundle["physics"]
  content_ae = ae_bundle["model"]
  legacy_quantifier = None
  if args.legacy_reg_ckpt:
    prefix = "ON_REG" if args.mode == "on" else "OFF_REG"
    _log(f"[flow] loading legacy REG quantifier from {args.legacy_reg_ckpt}")
    legacy_quantifier = load_legacy_reg_quantifier(args.legacy_reg_ckpt, prefix, device)["quantifier"]
  metabolites = list(qpm_bundle["metabolites"])
  frozen_modules = [teacher, physics, content_ae]
  if legacy_quantifier is not None:
    frozen_modules.append(legacy_quantifier)
  for module in frozen_modules:
    _freeze(module)

  _log(f"[flow] loading data from sim={data_cfg.sim_path} biggaba={data_cfg.biggaba_root}")
  if data_cfg.mode not in ('on', 'off'):
    raise RuntimeError("flow framework currently supports --mode on/off only")
  _log(f"[flow] aux phantom anchor: enabled={args.use_aux_phantoms} root={args.aux_phantom_root}")
  route = load_route_data(
      sim_path=data_cfg.sim_path,
      mode=data_cfg.mode,
      target_len=data_cfg.target_spec_len,
      force_clean=True,
      biggaba_root=data_cfg.biggaba_root,
      want_basis=False,
      want_benchmark=False,           # benchmark is eval-only for Flow (zero-leakage)
      want_difference=False,
      want_paired_sim_on=False,
      want_aux_phantom=args.use_aux_phantoms,
      aux_phantom_root=args.aux_phantom_root,
  )
  sim_clean = route.sim_on if data_cfg.mode == 'on' else route.sim_off
  conc = route.conc_on if data_cfg.mode == 'on' else route.conc_off
  sim_split = split_arrays(sim_clean, conc, data_cfg.val_ratio, data_cfg.val_seed)
  _log(
      "[flow] sim split sizes: "
      f"train={sim_split.train_x.shape[0]} val={0 if sim_split.val_x is None else sim_split.val_x.shape[0]}"
  )
  biggaba = route.biggaba_on if data_cfg.mode == 'on' else route.biggaba_off
  biggaba_split = split_arrays(biggaba, None, data_cfg.val_ratio, data_cfg.val_seed + 101)
  _log(
      "[flow] biggaba split sizes: "
      f"train={biggaba_split.train_x.shape[0]} val={0 if biggaba_split.val_x is None else biggaba_split.val_x.shape[0]}"
  )
  if biggaba_split.train_x.shape[0] == 0:
    raise RuntimeError("No BigGABA real-domain spectra available for flow training.")

  # === Auxiliary phantom split (supervised real-domain anchor, opt-in) ===
  aux_phantom = route.aux_phantom_on if data_cfg.mode == 'on' else route.aux_phantom_off
  aux_conc_arr = route.aux_phantom_conc
  aux_split = None
  if args.use_aux_phantoms and aux_phantom.shape[0] > 0:
    aux_split = split_arrays(aux_phantom, aux_conc_arr, data_cfg.val_ratio, data_cfg.val_seed + 202)
    _log(
        f"[flow] aux phantom specs: {route.aux_phantom_specs}"
    )
    _log(
        f"[flow] aux phantom split sizes: train={aux_split.train_x.shape[0]} "
        f"val={0 if aux_split.val_x is None else aux_split.val_x.shape[0]}"
    )
    _log(f"[flow] aux phantom λ_aux_phantom_conc = {args.lambda_aux_phantom_conc}")
  elif args.use_aux_phantoms:
    _log("[flow] WARN: --use-aux-phantoms set but no aux phantoms loaded; falling back to BigGABA-only")

  latent_channels = int(ae_bundle["cfg"]["latent_channels"])
  base_channels = int(ae_bundle["cfg"]["base_channels"])
  aux_q_base = int(args.aux_q_base) if int(args.aux_q_base) > 0 else int(qpm_bundle["teacher_cfg"]["q_base"])
  dummy = torch.zeros(1, 2, data_cfg.target_spec_len, device=device)
  with torch.no_grad():
    residual_shape = tuple(ContentAE_res_shape for ContentAE_res_shape in content_ae.encoder(dummy).shape[1:])
  _log(f"[flow] residual latent shape={residual_shape}")
  residual_ae = ResidualAutoencoder(latent_channels=latent_channels, base=base_channels).to(device)
  style_encoder = MaskedStyleEncoder(in_channels=2, style_dim=train_cfg.style_dim, base=args.style_base).to(device)
  residual_decoder = ResidualDecoder(
      latent_channels=latent_channels,
      content_channels=latent_channels,
      base=base_channels,
  ).to(device)
  flow_cls = LocalFiLMRectifiedFlow if train_cfg.flow_architecture == "local_film" else ConditionalRectifiedFlow
  flow = flow_cls(
      residual_shape=residual_shape,
      concentration_dim=len(metabolites),
      style_dim=train_cfg.style_dim,
      hidden_dim=train_cfg.hidden_dim,
      num_layers=train_cfg.num_flow_layers,
  ).to(device)
  _log(f"[flow] flow architecture={train_cfg.flow_architecture}")
  aux_quantifier = ConcentrationEncoder1D(
      in_channels=2,
      out_features=len(metabolites),
      base=aux_q_base,
  ).to(device)
  if args.aux_q_init == "teacher":
    aux_quantifier.load_state_dict(teacher.state_dict())

  optimizer = torch.optim.Adam(
      list(residual_ae.parameters())
      + list(style_encoder.parameters())
      + list(residual_decoder.parameters())
      + list(flow.parameters()),
      lr=train_cfg.lr,
      weight_decay=train_cfg.weight_decay,
  )
  aux_optimizer = torch.optim.Adam(
      list(aux_quantifier.parameters()),
      lr=train_cfg.lr,
      weight_decay=train_cfg.weight_decay,
  )

  boost_per_window = None
  if abs(args.cr_window_boost - 4.0) > 1e-9:
    boost_per_window = {"cr_3p03ppm": float(args.cr_window_boost)}
    _log(f"[flow] metabolite-aware ROI boost: cr_3p03ppm={args.cr_window_boost} (others=4.0)")
  peak_weight = roi_weight_mask(
      data_cfg.target_spec_len,
      boost_per_window=boost_per_window,
  ).to(device=device, dtype=torch.float32)
  peak_binary = torch.from_numpy(roi_mask(data_cfg.target_spec_len, invert=False)).to(device=device, dtype=torch.float32).view(1, 1, -1)
  history: list[dict[str, float]] = []

  def _condition_style(style: torch.Tensor, *, training: bool) -> torch.Tensor:
    if train_cfg.style_center_batch and style.shape[0] > 1:
      style = style - style.mean(dim=0, keepdim=True)
    dropout_prob = float(train_cfg.style_dropout_prob)
    if training and dropout_prob > 0.0:
      if dropout_prob >= 1.0:
        return torch.zeros_like(style)
      keep = (torch.rand(style.shape[0], 1, device=style.device) >= dropout_prob).to(style.dtype)
      style = style * keep
    return style

  def _bundle_payload() -> dict[str, object]:
    return {
        "residual_ae_state": {k: v.detach().cpu() for k, v in residual_ae.state_dict().items()},
        "style_encoder_state": {k: v.detach().cpu() for k, v in style_encoder.state_dict().items()},
        "residual_decoder_state": {k: v.detach().cpu() for k, v in residual_decoder.state_dict().items()},
        "flow_state": {k: v.detach().cpu() for k, v in flow.state_dict().items()},
        "aux_quantifier_state": {k: v.detach().cpu() for k, v in aux_quantifier.state_dict().items()},
        "model_cfg": {
            "latent_channels": latent_channels,
            "base_channels": base_channels,
            "style_dim": train_cfg.style_dim,
            "style_base": args.style_base,
            "style_dropout_prob": train_cfg.style_dropout_prob,
            "style_center_batch": train_cfg.style_center_batch,
            "flow_architecture": train_cfg.flow_architecture,
            "hidden_dim": train_cfg.hidden_dim,
            "num_flow_layers": train_cfg.num_flow_layers,
            "residual_shape": list(residual_shape),
            "num_metabolites": len(metabolites),
            "aux_q_base": aux_q_base,
            "residual_tanh_ratio": train_cfg.residual_tanh_ratio,
            "residual_roi_attenuation": train_cfg.residual_roi_attenuation,
            "lambda_peak_residual_energy": train_cfg.lambda_peak_residual_energy,
            "lambda_teacher_drift": train_cfg.lambda_teacher_drift,
            "lambda_q_ensemble": train_cfg.lambda_q_ensemble,
            "lambda_soft_peak_l2": train_cfg.lambda_soft_peak_l2,
            "lambda_smooth_l2": train_cfg.lambda_smooth_l2,
            "qpeak_warmup_epochs": train_cfg.qpeak_warmup_epochs,
            "qpeak_ramp_epochs": train_cfg.qpeak_ramp_epochs,
        },
        "metabolites": metabolites,
        "history": history,
        "data_config": asdict(data_cfg),
        "train_config": asdict(train_cfg),
        "synthetic_config": asdict(synth_cfg),
    }

  def _synthetic_step(
      source_x: np.ndarray,
      source_y: np.ndarray,
      batch_idx: np.ndarray,
      seed: int,
      qpeak_scale: float = 0.0,
  ) -> dict[str, torch.Tensor]:
    conc_batch = source_y[batch_idx]
    content = to_torch(source_x[batch_idx], device)
    # Re-anchor content on the physics model so the residual branch always sees the same content definition.
    with torch.no_grad():
      q_batch = to_torch(conc_batch, device)
      params = physics.quantity_to_param(q_batch)
      content = physics(params)
      z_c = content_ae.encoder(content)
      base_content = content_ae.decoder(z_c)
    content_np = content.detach().cpu().numpy().astype(np.float32)
    augmented_np, residual_np = batch_synthetic_residuals(content_np, synth_cfg, seed=seed)
    residual = to_torch(residual_np, device)
    augmented = to_torch(augmented_np, device)
    style_view = to_torch(build_style_view(augmented_np, residual_np), device)
    z_r_true, residual_recon = residual_ae(residual)
    style = _condition_style(style_encoder(style_view), training=flow.training)
    cond = FlowCondition(z_content=z_c.detach(), concentrations=q_batch, style=style)
    z_r_sample = sample_rectified_flow(flow, cond, steps=train_cfg.sample_steps, device=device)
    r_hat_raw = residual_decoder(z_r_sample, z_c.detach())
    r_hat = apply_residual_tanh_clamp(
        r_hat_raw,
        base_content.detach(),
        ratio=train_cfg.residual_tanh_ratio,
    )
    r_hat = apply_residual_roi_gate(
        r_hat,
        peak_binary,
        attenuation=train_cfg.residual_roi_attenuation,
    )
    fake = base_content.detach() + r_hat
    pred_q, teacher_fake_feat = teacher.forward_with_features(fake)
    with torch.no_grad():
      base_teacher_q = teacher(base_content.detach())
    aux_base_q, aux_base_feat = aux_quantifier.forward_with_features(base_content.detach())
    aux_fake_q, aux_fake_feat = aux_quantifier.forward_with_features(fake)
    legacy_fake_feat = _quantifier_features(legacy_quantifier, fake) if legacy_quantifier is not None else None
    # Q-ensemble of frozen quantifiers (teacher always; legacy if loaded). Aux is jointly trained
    # so it is excluded — letting the generator co-adapt with its own evaluator would trivially
    # satisfy the constraint and defeat the quantification-preservation goal.
    ensemble_preds: list[torch.Tensor] = [pred_q]
    if legacy_quantifier is not None:
      ensemble_preds.append(legacy_quantifier(fake))
    return {
        "loss_residual_recon": train_cfg.lambda_residual_recon * residual_reconstruction_loss(residual_recon, residual),
        "loss_flow": train_cfg.lambda_flow * rectified_flow_matching_loss(flow, z_r_true.detach(), cond),
        "loss_conc": train_cfg.lambda_conc * concentration_loss(pred_q, q_batch),
        "loss_aux_base": train_cfg.lambda_aux_base * concentration_loss(aux_base_q, q_batch),
        "loss_aux_fake": train_cfg.lambda_aux_fake * concentration_loss(aux_fake_q, q_batch),
        "loss_aux_feature": train_cfg.lambda_aux_feature * feature_distillation_loss(aux_fake_feat, aux_base_feat.detach()),
        "loss_teacher_feature": train_cfg.lambda_aux_feature * feature_distillation_loss(aux_fake_feat, teacher_fake_feat.detach()),
        "loss_legacy_feature": (
            train_cfg.lambda_legacy_feature * feature_distillation_loss(aux_fake_feat, legacy_fake_feat.detach())
            if legacy_fake_feat is not None and train_cfg.lambda_legacy_feature > 0.0
            else torch.zeros((), device=device, dtype=fake.dtype)
        ),
        "loss_legacy_conc": (
            train_cfg.lambda_legacy_conc * concentration_loss(legacy_quantifier(fake), q_batch)
            if legacy_quantifier is not None and train_cfg.lambda_legacy_conc > 0.0
            else torch.zeros((), device=device, dtype=fake.dtype)
        ),
        "loss_peak": train_cfg.lambda_peak * peak_preservation_loss(fake, content, peak_weight),
        "loss_keep": train_cfg.lambda_keep * keep_loss(fake, content),
        "loss_fft": train_cfg.lambda_fft * fft_regularization_loss(r_hat),
        "loss_smooth": train_cfg.lambda_smooth * smoothness_loss(r_hat),
        "loss_residual_energy": train_cfg.lambda_residual_energy * residual_energy_loss(r_hat, base_content.detach()),
        "loss_peak_residual_energy": train_cfg.lambda_peak_residual_energy
        * peak_residual_energy_loss(r_hat, base_content.detach(), peak_binary),
        "loss_teacher_drift": train_cfg.lambda_teacher_drift * concentration_loss(pred_q, base_teacher_q),
        "loss_style_leakage": train_cfg.lambda_style_leakage * style_leakage_loss(style, q_batch),
        "loss_q_ensemble": train_cfg.lambda_q_ensemble
        * float(qpeak_scale)
        * quantifier_ensemble_l1_loss(ensemble_preds, q_batch),
        "loss_soft_peak_l2": train_cfg.lambda_soft_peak_l2
        * float(qpeak_scale)
        * soft_peak_residual_l2_loss(r_hat, peak_weight),
        "loss_smooth_l2": train_cfg.lambda_smooth_l2
        * float(qpeak_scale)
        * smoothness_l2_loss(r_hat),
        "loss_hilbert": float(args.lambda_hilbert) * hilbert_consistency_loss(fake),
    }

  def _real_step(real_batch: np.ndarray, qpeak_scale: float = 0.0) -> dict[str, torch.Tensor]:
    real_x = to_torch(real_batch, device)
    with torch.no_grad():
      c_pseudo = teacher(real_x)
      x_content = physics(physics.quantity_to_param(c_pseudo))
      z_c = content_ae.encoder(x_content)
      base_content = content_ae.decoder(z_c)
    pseudo_residual = real_x - x_content
    style_view = to_torch(
        build_style_view(
            real_batch,
            pseudo_residual.detach().cpu().numpy().astype(np.float32),
        ),
        device,
    )
    style = _condition_style(style_encoder(style_view), training=flow.training)
    z_r_pseudo, residual_recon = residual_ae(pseudo_residual)
    confidence = _confidence_from_pseudo_content(real_x, x_content, peak_binary)
    cond = FlowCondition(z_content=z_c.detach(), concentrations=c_pseudo.detach(), style=style)
    z_r_sample = sample_rectified_flow(flow, cond, steps=train_cfg.sample_steps, device=device)
    r_hat_raw = residual_decoder(z_r_sample, z_c.detach())
    r_hat = apply_residual_tanh_clamp(
        r_hat_raw,
        base_content.detach(),
        ratio=train_cfg.residual_tanh_ratio,
    )
    r_hat = apply_residual_roi_gate(
        r_hat,
        peak_binary,
        attenuation=train_cfg.residual_roi_attenuation,
    )
    fake = base_content.detach() + r_hat
    aux_fake_q, aux_fake_feat = aux_quantifier.forward_with_features(fake)
    teacher_fake_feat = teacher.encode_features(fake)
    with torch.no_grad():
      base_teacher_q = teacher(base_content.detach())
    legacy_fake_feat = _quantifier_features(legacy_quantifier, fake) if legacy_quantifier is not None else None
    aux_content_feat = aux_quantifier.encode_features(base_content.detach())
    # Real-batch Q-ensemble: legacy only — labels here are teacher pseudo-labels, so including
    # the teacher itself would be tautological (zero loss).
    real_ensemble_preds: list[torch.Tensor] = []
    if legacy_quantifier is not None:
      real_ensemble_preds.append(legacy_quantifier(fake))
    return {
        "loss_real_recon": (train_cfg.lambda_real_flow * torch.mean(confidence)) * residual_reconstruction_loss(residual_recon, pseudo_residual),
        "loss_real_flow": train_cfg.lambda_real_flow * rectified_flow_matching_loss(
            flow,
            z_r_pseudo.detach(),
            cond,
            weight=confidence,
        ),
        "loss_real_swd": train_cfg.lambda_swd * sliced_wasserstein_loss(r_hat, pseudo_residual),
        "loss_real_keep": 0.25 * train_cfg.lambda_keep * keep_loss(fake, x_content),
        "loss_real_conc": 0.25 * train_cfg.lambda_conc * torch.mean(confidence) * concentration_loss(teacher(fake), c_pseudo.detach()),
        "loss_real_aux": 0.25 * train_cfg.lambda_real_aux * torch.mean(confidence) * concentration_loss(aux_fake_q, c_pseudo.detach()),
        "loss_real_aux_feature": 0.25 * train_cfg.lambda_aux_feature * torch.mean(confidence) * feature_distillation_loss(aux_fake_feat, aux_content_feat.detach()),
        "loss_real_teacher_feature": 0.25 * train_cfg.lambda_aux_feature * torch.mean(confidence) * feature_distillation_loss(aux_fake_feat, teacher_fake_feat.detach()),
        "loss_real_legacy_feature": (
            0.25 * train_cfg.lambda_legacy_feature * torch.mean(confidence) * feature_distillation_loss(aux_fake_feat, legacy_fake_feat.detach())
            if legacy_fake_feat is not None and train_cfg.lambda_legacy_feature > 0.0
            else torch.zeros((), device=device, dtype=fake.dtype)
        ),
        "loss_real_peak": 0.25 * train_cfg.lambda_peak * peak_preservation_loss(fake, x_content, peak_weight),
        "loss_real_residual_energy": 0.25 * train_cfg.lambda_residual_energy * residual_energy_loss(r_hat, base_content.detach()),
        "loss_real_peak_residual_energy": 0.25
        * train_cfg.lambda_peak_residual_energy
        * peak_residual_energy_loss(r_hat, base_content.detach(), peak_binary),
        "loss_real_teacher_drift": 0.25
        * train_cfg.lambda_teacher_drift
        * torch.mean(confidence)
        * concentration_loss(teacher(fake), base_teacher_q),
        "loss_real_q_ensemble": 0.25
        * train_cfg.lambda_q_ensemble
        * float(qpeak_scale)
        * torch.mean(confidence)
        * quantifier_ensemble_l1_loss(real_ensemble_preds, c_pseudo.detach()),
        "loss_real_soft_peak_l2": 0.25
        * train_cfg.lambda_soft_peak_l2
        * float(qpeak_scale)
        * soft_peak_residual_l2_loss(r_hat, peak_weight),
        "loss_real_smooth_l2": 0.25
        * train_cfg.lambda_smooth_l2
        * float(qpeak_scale)
        * smoothness_l2_loss(r_hat),
        "loss_real_hilbert": 0.25 * float(args.lambda_hilbert) * hilbert_consistency_loss(fake),
    }

  def _aux_phantom_step(
      aux_batch: np.ndarray,
      aux_conc_batch: np.ndarray,
      qpeak_scale: float = 0.0,
  ) -> dict[str, torch.Tensor]:
    """Supervised auxiliary-phantom training step (Option-3 design).

    Mirrors `_real_step` but uses GROUND-TRUTH concentration from the aux
    phantom's `concentrations.json` instead of the teacher pseudo-label.
    Adds a single explicit supervised concentration loss
    `loss_phantom_conc_sup = λ_aux_phantom_conc · ‖teacher(fake) − c_true‖`.
    Confidence weighting dropped (GT is reliable; not pseudo-label).
    """
    aux_x = to_torch(aux_batch, device)
    c_true = to_torch(aux_conc_batch, device)
    with torch.no_grad():
      x_content = physics(physics.quantity_to_param(c_true))
      z_c = content_ae.encoder(x_content)
      base_content = content_ae.decoder(z_c)
    target_residual = aux_x - x_content
    style_view = to_torch(
        build_style_view(
            aux_batch,
            target_residual.detach().cpu().numpy().astype(np.float32),
        ),
        device,
    )
    style = _condition_style(style_encoder(style_view), training=flow.training)
    z_r_true, residual_recon = residual_ae(target_residual)
    cond = FlowCondition(z_content=z_c.detach(), concentrations=c_true.detach(), style=style)
    z_r_sample = sample_rectified_flow(flow, cond, steps=train_cfg.sample_steps, device=device)
    r_hat_raw = residual_decoder(z_r_sample, z_c.detach())
    r_hat = apply_residual_tanh_clamp(
        r_hat_raw,
        base_content.detach(),
        ratio=train_cfg.residual_tanh_ratio,
    )
    r_hat = apply_residual_roi_gate(
        r_hat,
        peak_binary,
        attenuation=train_cfg.residual_roi_attenuation,
    )
    fake = base_content.detach() + r_hat
    aux_fake_q, aux_fake_feat = aux_quantifier.forward_with_features(fake)
    aux_content_feat = aux_quantifier.encode_features(base_content.detach())
    return {
        "loss_phantom_recon": train_cfg.lambda_real_flow * residual_reconstruction_loss(residual_recon, target_residual),
        "loss_phantom_flow":  train_cfg.lambda_real_flow * rectified_flow_matching_loss(flow, z_r_true.detach(), cond),
        "loss_phantom_swd":   train_cfg.lambda_swd * sliced_wasserstein_loss(r_hat, target_residual),
        "loss_phantom_keep":  0.25 * train_cfg.lambda_keep * keep_loss(fake, x_content),
            # ★ HEADLINE: supervised concentration loss with GT — this is the Option-3 contribution
        "loss_phantom_conc_sup": float(args.lambda_aux_phantom_conc) * concentration_loss(teacher(fake), c_true.detach()),
        "loss_phantom_aux_q":  0.25 * train_cfg.lambda_real_aux * concentration_loss(aux_fake_q, c_true.detach()),
        "loss_phantom_aux_feature": 0.25 * train_cfg.lambda_aux_feature * feature_distillation_loss(aux_fake_feat, aux_content_feat.detach()),
        "loss_phantom_peak": 0.25 * train_cfg.lambda_peak * peak_preservation_loss(fake, x_content, peak_weight),
        "loss_phantom_residual_energy": 0.25 * train_cfg.lambda_residual_energy * residual_energy_loss(r_hat, base_content.detach()),
        "loss_phantom_soft_peak_l2": 0.25 * train_cfg.lambda_soft_peak_l2 * float(qpeak_scale) * soft_peak_residual_l2_loss(r_hat, peak_weight),
        "loss_phantom_smooth_l2": 0.25 * train_cfg.lambda_smooth_l2 * float(qpeak_scale) * smoothness_l2_loss(r_hat),
        "loss_phantom_hilbert": 0.25 * float(args.lambda_hilbert) * hilbert_consistency_loss(fake),
    }

  def _evaluate(epoch: int) -> dict[str, float]:
    metrics: dict[str, float] = {}
    count = 0
    qpeak_scale = _qpeak_scale(epoch, train_cfg.qpeak_warmup_epochs, train_cfg.qpeak_ramp_epochs)
    if split.val_x is not None and split.val_y is not None:
      residual_ae.eval()
      style_encoder.eval()
      residual_decoder.eval()
      flow.eval()
      aux_quantifier.eval()
      with torch.no_grad():
        for step_idx, start in enumerate(range(0, split.val_x.shape[0], train_cfg.batch_size)):
          if train_cfg.max_val_batches > 0 and step_idx >= train_cfg.max_val_batches:
            break
          batch_idx = np.arange(start, min(start + train_cfg.batch_size, split.val_x.shape[0]))
          losses = _synthetic_step(
              split.val_x,
              split.val_y,
              batch_idx,
              seed=500_000 + (epoch * 1000) + step_idx,
              qpeak_scale=qpeak_scale,
          )
          for key, value in losses.items():
            metrics[f"val_{key}"] = metrics.get(f"val_{key}", 0.0) + float(value.item())
          count += 1
      residual_ae.train()
      style_encoder.train()
      residual_decoder.train()
      flow.train()
      aux_quantifier.train()
    if count > 0:
      for key in list(metrics):
        metrics[key] /= count

    real_count = 0
    if biggaba_split.val_x is not None and biggaba_split.val_x.shape[0] > 0:
      residual_ae.eval()
      style_encoder.eval()
      residual_decoder.eval()
      flow.eval()
      aux_quantifier.eval()
      with torch.no_grad():
        for step_idx, start in enumerate(range(0, biggaba_split.val_x.shape[0], train_cfg.batch_size)):
          if train_cfg.max_val_batches > 0 and step_idx >= train_cfg.max_val_batches:
            break
          real_batch = biggaba_split.val_x[start:start + train_cfg.batch_size]
          real_losses = _real_step(real_batch, qpeak_scale=qpeak_scale)
          for key, value in real_losses.items():
            metrics[f"val_{key}"] = metrics.get(f"val_{key}", 0.0) + float(value.item())
          real_count += 1
      residual_ae.train()
      style_encoder.train()
      residual_decoder.train()
      flow.train()
      aux_quantifier.train()
    if real_count > 0:
      for key in list(metrics):
        if key.startswith("val_loss_real_"):
          metrics[key] /= real_count

    metrics["val_total"] = float(sum(value for key, value in metrics.items() if key.startswith("val_loss_")))
    return metrics

  split = sim_split
  best_val_total = None
  for epoch in range(1, train_cfg.warmup_epochs + train_cfg.adapt_epochs + 1):
    is_adapt = epoch > train_cfg.warmup_epochs
    qpeak_scale = _qpeak_scale(epoch, train_cfg.qpeak_warmup_epochs, train_cfg.qpeak_ramp_epochs)
    epoch_losses: dict[str, float] = {}
    train_batches = list(chunk_iterable(split.train_x.shape[0], train_cfg.batch_size, seed=data_cfg.val_seed + epoch))
    if train_cfg.max_train_batches > 0:
      train_batches = train_batches[:train_cfg.max_train_batches]
    real_batches = list(chunk_iterable(biggaba_split.train_x.shape[0], train_cfg.batch_size, seed=data_cfg.val_seed + 700 + epoch))
    real_cycle = cycle(real_batches)
    # Aux phantom batches cycled separately when enabled.
    aux_cycle = None
    if args.use_aux_phantoms and aux_split is not None and aux_split.train_x.shape[0] > 0:
      aux_batches_epoch = list(chunk_iterable(
          aux_split.train_x.shape[0], train_cfg.batch_size,
          seed=data_cfg.val_seed + 800 + epoch,
      ))
      if aux_batches_epoch:
        aux_cycle = cycle(aux_batches_epoch)
    _log(
        f"[flow] epoch={epoch} stage={'adapt' if is_adapt else 'warmup'} "
        f"train_batches={len(train_batches)} real_batches={len(real_batches)} "
        f"aux_phantom={'on' if aux_cycle is not None else 'off'} "
        f"qpeak_scale={qpeak_scale:.3f}"
    )
    for step_idx, batch_idx in enumerate(train_batches):
      optimizer.zero_grad(set_to_none=True)
      aux_optimizer.zero_grad(set_to_none=True)
      losses = _synthetic_step(
          split.train_x,
          split.train_y,
          batch_idx,
          seed=(epoch * 1000) + step_idx,
          qpeak_scale=qpeak_scale,
      )
      total = sum(losses.values())
      if is_adapt:
        real_idx = next(real_cycle)
        real_losses = _real_step(biggaba_split.train_x[real_idx], qpeak_scale=qpeak_scale)
        losses.update(real_losses)
        total = total + sum(real_losses.values())
        # Aux phantom supervised step: only in adapt phase, only if enabled
        if aux_cycle is not None:
          aux_idx = next(aux_cycle)
          aux_losses = _aux_phantom_step(
              aux_split.train_x[aux_idx],
              aux_split.train_y[aux_idx],
              qpeak_scale=qpeak_scale,
          )
          losses.update(aux_losses)
          total = total + sum(aux_losses.values())
      total.backward()
      optimizer.step()
      aux_optimizer.step()
      for key, value in losses.items():
        epoch_losses[key] = epoch_losses.get(key, 0.0) + float(value.item())

    denom = max(len(train_batches), 1)
    metrics = {"epoch": epoch, "stage": "adapt" if is_adapt else "warmup"}
    for key, value in epoch_losses.items():
      metrics[key] = value / denom
    val_metrics = _evaluate(epoch)
    metrics.update(val_metrics)
    current_val = metrics.get("val_total")
    # Only consider a checkpoint "best" once the qpeak schedule is fully ramped — otherwise the
    # warmup epochs always outscore adapt epochs because val_total includes the additively-scheduled
    # new losses, so the best-tracker would lock onto a "Q just barely on" snapshot rather than a
    # converged one. When the new losses are disabled (qpeak λ all 0) this guard is a no-op.
    new_loss_active = (
        train_cfg.lambda_q_ensemble > 0.0
        or train_cfg.lambda_soft_peak_l2 > 0.0
        or train_cfg.lambda_smooth_l2 > 0.0
    )
    ramp_complete_epoch = train_cfg.qpeak_warmup_epochs + train_cfg.qpeak_ramp_epochs
    eligible_for_best = (not new_loss_active) or (epoch > ramp_complete_epoch)
    is_best = bool(
        eligible_for_best
        and np.isfinite(current_val)
        and (best_val_total is None or current_val < best_val_total)
    )
    if is_best:
      best_val_total = current_val
    metrics["best_val_total"] = None if best_val_total is None else float(best_val_total)
    history.append(metrics)
    print(json.dumps(metrics))
    if is_best:
      save_torch_checkpoint(out_dir / "flow_best.pt", _bundle_payload())

  save_torch_checkpoint(out_dir / "flow_latest.pt", _bundle_payload())
  ckpt_path = out_dir / "flow_best.pt"
  if not ckpt_path.exists():
    save_torch_checkpoint(ckpt_path, _bundle_payload())
  save_config(
      out_dir / "run_config.json",
      data_config=data_cfg,
      train_config=train_cfg,
      synthetic_config=synth_cfg,
      metabolites=metabolites,
  )
  Path(out_dir / "history.json").write_text(json.dumps(history, indent=2))
  _log(f"[flow] saved flow bundle to {ckpt_path}")


if __name__ == "__main__":
  main()
