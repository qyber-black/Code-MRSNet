# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checkpoint I/O helpers for the standalone flow framework."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from models.flow.models import (
    ConcentrationEncoder1D,
    ContentAutoencoder,
    LinearPhysicsModel1D,
    ConditionalRectifiedFlow,
    LocalFiLMRectifiedFlow,
    MaskedStyleEncoder,
    ResidualAutoencoder,
    ResidualDecoder,
)
from mrsnet.gan_torch.reg_cyclegan_1d import (
    REGCycleGANConfig,
    REGCycleGANTorch,
    load_training_checkpoint,
)


def save_torch_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
  """Save a checkpoint under a parent directory if needed."""

  out = Path(path)
  out.parent.mkdir(parents=True, exist_ok=True)
  torch.save(payload, out)


def load_qpm_bundle(path: str | Path, device: torch.device) -> dict[str, Any]:
  """Load the teacher quantifier and physics model bundle."""

  ckpt = torch.load(path, map_location=device, weights_only=False)
  teacher_cfg = ckpt["teacher_cfg"]
  model = ConcentrationEncoder1D(
      in_channels=teacher_cfg["in_channels"],
      out_features=teacher_cfg["num_metabolites"],
      base=teacher_cfg["q_base"],
  ).to(device)
  model.load_state_dict(ckpt["teacher_state"])
  model.eval()
  physics = LinearPhysicsModel1D(
      basis=ckpt["physics"]["basis"],
      quantity_min=ckpt["physics"]["q_min"],
      quantity_max=ckpt["physics"]["q_max"],
      normalize_output=True,
  ).to(device)
  physics.eval()
  return {
      "teacher": model,
      "physics": physics,
      "metabolites": ckpt["metabolites"],
      "data_config": ckpt["data_config"],
      "teacher_cfg": ckpt["teacher_cfg"],
  }


def load_content_ae_bundle(path: str | Path, device: torch.device) -> dict[str, Any]:
  """Load the content autoencoder bundle."""

  ckpt = torch.load(path, map_location=device, weights_only=False)
  model = ContentAutoencoder(
      latent_channels=ckpt["model_cfg"]["latent_channels"],
      base=ckpt["model_cfg"]["base_channels"],
  ).to(device)
  model.load_state_dict(ckpt["model_state"])
  model.eval()
  return {"model": model, "cfg": ckpt["model_cfg"], "data_config": ckpt["data_config"]}


def load_flow_bundle(path: str | Path, device: torch.device) -> dict[str, Any]:
  """Load the residual branch and conditional flow bundle."""

  ckpt = torch.load(path, map_location=device, weights_only=False)
  residual_ae = ResidualAutoencoder(
      latent_channels=ckpt["model_cfg"]["latent_channels"],
      base=ckpt["model_cfg"]["base_channels"],
  ).to(device)
  residual_ae.load_state_dict(ckpt["residual_ae_state"])
  residual_ae.eval()

  style_encoder = MaskedStyleEncoder(
      in_channels=2,
      style_dim=ckpt["model_cfg"]["style_dim"],
      base=ckpt["model_cfg"]["style_base"],
  ).to(device)
  style_encoder.load_state_dict(ckpt["style_encoder_state"])
  style_encoder.eval()

  residual_decoder = ResidualDecoder(
      latent_channels=ckpt["model_cfg"]["latent_channels"],
      content_channels=ckpt["model_cfg"]["latent_channels"],
      base=ckpt["model_cfg"]["base_channels"],
  ).to(device)
  residual_decoder.load_state_dict(ckpt["residual_decoder_state"])
  residual_decoder.eval()

  flow_architecture = ckpt["model_cfg"].get("flow_architecture", "mlp")
  flow_cls = LocalFiLMRectifiedFlow if flow_architecture == "local_film" else ConditionalRectifiedFlow
  flow = flow_cls(
      residual_shape=tuple(ckpt["model_cfg"]["residual_shape"]),
      concentration_dim=ckpt["model_cfg"]["num_metabolites"],
      style_dim=ckpt["model_cfg"]["style_dim"],
      hidden_dim=ckpt["model_cfg"]["hidden_dim"],
      num_layers=ckpt["model_cfg"]["num_flow_layers"],
  ).to(device)
  flow.load_state_dict(ckpt["flow_state"])
  flow.eval()

  aux_quantifier = None
  if "aux_quantifier_state" in ckpt:
    aux_base = int(ckpt["model_cfg"].get("aux_q_base", 64))
    aux_quantifier = ConcentrationEncoder1D(
        in_channels=2,
        out_features=ckpt["model_cfg"]["num_metabolites"],
        base=aux_base,
    ).to(device)
    aux_quantifier.load_state_dict(ckpt["aux_quantifier_state"])
    aux_quantifier.eval()

  return {
      "residual_ae": residual_ae,
      "style_encoder": style_encoder,
      "residual_decoder": residual_decoder,
      "flow": flow,
      "aux_quantifier": aux_quantifier,
      "cfg": ckpt["model_cfg"],
      "data_config": ckpt["data_config"],
  }


def load_legacy_reg_quantifier(
    base_dir: str | Path,
    prefix: str,
    device: torch.device,
) -> dict[str, Any]:
  """Load the quantifier head from a legacy REG checkpoint with loose config compatibility."""

  base = Path(base_dir)
  config_path = base / "checkpoints" / f"{prefix}_model_config.json"
  latest_path = base / "checkpoints" / f"{prefix}_latest.pt"
  best_path = base / "checkpoints" / f"{prefix}_best.pt"
  q_path = base / f"{prefix}_Q.pth"
  g_path = base / f"{prefix}_G.pth"
  d_path = base / f"{prefix}_D.pth"
  physics_path = base / f"{prefix}_physics.pth"

  if config_path.exists():
    import json
    with open(config_path) as f:
      cfg_data = json.load(f)
  elif latest_path.exists():
    cfg_data = torch.load(latest_path, map_location="cpu", weights_only=False).get("cfg", {})
  elif best_path.exists():
    cfg_data = torch.load(best_path, map_location="cpu", weights_only=False).get("cfg", {})
  else:
    raise FileNotFoundError(f"No REG config found under {base}")

  allowed = {field.name for field in fields(REGCycleGANConfig)}
  cfg_data = {k: v for k, v in dict(cfg_data).items() if k in allowed}
  cfg_data.setdefault("generator_mode", "direct")
  cfg_data.setdefault("residual_scale", 1.0)
  cfg = REGCycleGANConfig(**cfg_data)

  if not physics_path.exists():
    raise FileNotFoundError(f"Missing physics weights: {physics_path}")
  physics_state = torch.load(physics_path, map_location="cpu", weights_only=False)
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

  def _try_load_generator_weights(state: Any) -> None:
    if not isinstance(state, dict):
      return
    try:
      model.netG.load_state_dict(state)
      return
    except RuntimeError:
      pass
    # Older exported REG generators saved the bare ResNet keys as `net.*`;
    # newer StyleConditionedGenerator1D wraps that module under `backbone.net.*`.
    if any(k.startswith("net.") for k in state.keys()) and any(
        k.startswith("backbone.net.") for k in model.netG.state_dict().keys()
    ):
      remapped = {
          (f"backbone.{k}" if k.startswith("net.") else k): v
          for k, v in state.items()
      }
      try:
        model.netG.load_state_dict(remapped)
      except RuntimeError:
        # The caller only needs the quantifier; generator incompatibility
        # should not block loading the legacy REG quantifier.
        return

  if q_path.exists() and g_path.exists():
    model.netQ.load_state_dict(torch.load(q_path, map_location=device, weights_only=False))
    _try_load_generator_weights(torch.load(g_path, map_location=device, weights_only=False))
    if d_path.exists():
      try:
        model.D_exp.load_state_dict(torch.load(d_path, map_location=device, weights_only=False))
      except RuntimeError:
        pass
  elif latest_path.exists():
    checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
    model_state = checkpoint.get("model_state", {})
    if "netQ" not in model_state:
      raise KeyError(f"Missing netQ in checkpoint model_state: {latest_path}")
    model.netQ.load_state_dict(model_state["netQ"])
    _try_load_generator_weights(model_state.get("netG"))
  elif best_path.exists():
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model_state = checkpoint.get("model_state", {})
    if "netQ" not in model_state:
      raise KeyError(f"Missing netQ in checkpoint model_state: {best_path}")
    model.netQ.load_state_dict(model_state["netQ"])
    _try_load_generator_weights(model_state.get("netG"))
  else:
    raise FileNotFoundError(f"No REG checkpoint or exported weights found under {base}")

  model.netQ.eval()
  for param in model.netQ.parameters():
    param.requires_grad_(False)
  return {"quantifier": model.netQ, "cfg": cfg_data, "prefix": prefix}
