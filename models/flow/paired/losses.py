# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Losses for experimental paired off/on flow training."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.flow.losses import apply_residual_roi_gate, apply_residual_tanh_clamp
from models.flow.paired.models import PairedConditionalRectifiedFlow, PairedFlowCondition, paired_difference


def paired_keep_loss(fake_pair: torch.Tensor, content_pair: torch.Tensor) -> torch.Tensor:
  """Keep both lanes close to their content anchors."""

  return F.l1_loss(fake_pair, content_pair)


def paired_difference_consistency_loss(
    fake_pair: torch.Tensor,
    reference_pair: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
  """Match the generated edit difference to the reference pair difference."""

  fake_diff = paired_difference(fake_pair)
  ref_diff = paired_difference(reference_pair)
  per_sample = torch.mean(torch.abs(fake_diff - ref_diff), dim=(1, 2))
  if weight is not None:
    w = weight.view(-1).to(per_sample.device)
    return torch.sum(per_sample * w) / torch.clamp(torch.sum(w), min=1e-6)
  return torch.mean(per_sample)


def cross_lane_residual_balance_loss(delta_pair: torch.Tensor) -> torch.Tensor:
  """Discourage all residual energy from collapsing into one lane."""

  if delta_pair.ndim != 4 or delta_pair.shape[1] != 2:
    raise ValueError(f"Expected delta_pair shape (B,2,C,L), got {tuple(delta_pair.shape)}")
  lane_energy = torch.mean(delta_pair**2, dim=(2, 3))
  return torch.mean(torch.abs(lane_energy[:, 0] - lane_energy[:, 1]))


def paired_apply_residual_constraints(
    delta_pair: torch.Tensor,
    content_pair: torch.Tensor,
    roi_mask: torch.Tensor,
    *,
    tanh_ratio: float,
    roi_attenuation: float,
) -> torch.Tensor:
  """Apply the same residual guardrails to both lanes."""

  out = apply_residual_tanh_clamp(
      delta_pair.view(-1, delta_pair.shape[2], delta_pair.shape[3]),
      content_pair.view(-1, content_pair.shape[2], content_pair.shape[3]),
      ratio=tanh_ratio,
  )
  out = apply_residual_roi_gate(out, roi_mask, attenuation=roi_attenuation)
  return out.view_as(delta_pair)


def paired_rectified_flow_matching_loss(
    model: PairedConditionalRectifiedFlow,
    z_target_pair: torch.Tensor,
    cond: PairedFlowCondition,
    *,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
  """Rectified-flow matching over a joint off/on latent."""

  z0 = torch.randn_like(z_target_pair)
  t = torch.rand(z_target_pair.shape[0], 1, device=z_target_pair.device, dtype=z_target_pair.dtype)
  z_t = ((1.0 - t).view(-1, 1, 1, 1) * z0) + (t.view(-1, 1, 1, 1) * z_target_pair)
  v_target = z_target_pair - z0
  v_pred = model(z_t, t, cond)
  per_sample = torch.mean((v_pred - v_target) ** 2, dim=(1, 2, 3))
  if weight is not None:
    w = weight.view(-1).to(per_sample.device)
    return torch.sum(per_sample * w) / torch.clamp(torch.sum(w), min=1e-6)
  return torch.mean(per_sample)
