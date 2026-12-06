# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Paired off/on model blocks for experimental flow training."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from models.flow.models import SpectralDecoder1D, SpectralEncoder1D


def paired_difference(pair: torch.Tensor) -> torch.Tensor:
  """Return `edit_on - edit_off` for a `(B, 2, C, L)` tensor."""

  if pair.ndim != 4 or pair.shape[1] != 2:
    raise ValueError(f"Expected pair shape (B,2,C,L), got {tuple(pair.shape)}")
  return pair[:, 1] - pair[:, 0]


class PairedStyleEncoder(nn.Module):
  """Style encoder that jointly sees off, on, and difference style views."""

  def __init__(self, in_channels: int = 6, style_dim: int = 32, base: int = 32):
    super().__init__()
    self.features = nn.Sequential(
        nn.ReflectionPad1d(3),
        nn.Conv1d(in_channels, base, kernel_size=7, bias=False),
        nn.InstanceNorm1d(base, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base, base * 2, kernel_size=3, stride=2, bias=False),
        nn.InstanceNorm1d(base * 2, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base * 2, base * 4, kernel_size=3, stride=2, bias=False),
        nn.InstanceNorm1d(base * 4, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool1d(1),
    )
    self.head = nn.Sequential(
        nn.Flatten(),
        nn.Linear(base * 4, base * 2),
        nn.ReLU(inplace=True),
        nn.Linear(base * 2, style_dim),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.head(self.features(x))


class PairedResidualAutoencoder(nn.Module):
  """Residual autoencoder over a joint off/on pair."""

  def __init__(self, latent_channels: int = 32, base: int = 64):
    super().__init__()
    self.encoder = SpectralEncoder1D(in_channels=4, latent_channels=latent_channels * 2, base=base)
    self.decoder = SpectralDecoder1D(out_channels=4, latent_channels=latent_channels * 2, base=base)

  def forward(self, residual_pair: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if residual_pair.ndim != 4 or residual_pair.shape[1] != 2 or residual_pair.shape[2] != 2:
      raise ValueError(f"Expected residual_pair shape (B,2,2,L), got {tuple(residual_pair.shape)}")
    bsz, lanes, channels, length = residual_pair.shape
    flat = residual_pair.view(bsz, lanes * channels, length)
    z = self.encoder(flat)
    recon = self.decoder(z).view(bsz, 2, 2, length)
    return z.view(bsz, 2, z.shape[1] // 2, z.shape[2]), recon


class PairedResidualDecoder(nn.Module):
  """Decode both residual lanes jointly with light shared modulation."""

  def __init__(self, latent_channels: int = 32, content_channels: int = 32, base: int = 64):
    super().__init__()
    self.affine = nn.Sequential(
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(content_channels * 2, latent_channels * 4),
    )
    self.decoder = SpectralDecoder1D(out_channels=4, latent_channels=latent_channels * 2, base=base)

  def forward(self, z_res_pair: torch.Tensor, z_content_pair: torch.Tensor) -> torch.Tensor:
    if z_res_pair.ndim != 4 or z_res_pair.shape[1] != 2:
      raise ValueError(f"Expected z_res_pair shape (B,2,C,L), got {tuple(z_res_pair.shape)}")
    if z_content_pair.ndim != 4 or z_content_pair.shape[1] != 2:
      raise ValueError(f"Expected z_content_pair shape (B,2,C,L), got {tuple(z_content_pair.shape)}")
    bsz, lanes, channels, length = z_res_pair.shape
    flat_res = z_res_pair.reshape(bsz, lanes * channels, length)
    flat_content = z_content_pair.reshape(bsz, lanes * channels, length)
    affine = self.affine(flat_content)
    scale, shift = torch.chunk(affine, 2, dim=1)
    scale = scale.unsqueeze(-1)
    shift = shift.unsqueeze(-1)
    modulated = flat_res * (1.0 + 0.1 * torch.tanh(scale)) + 0.1 * torch.tanh(shift)
    decoded = self.decoder(modulated)
    return decoded.view(bsz, 2, 2, decoded.shape[-1])


@dataclass
class PairedFlowCondition:
  """Joint condition for paired off/on rectified flow."""

  z_content_pair: torch.Tensor
  concentrations: torch.Tensor
  style: torch.Tensor


class PairedConditionalRectifiedFlow(nn.Module):
  """Rectified flow over a joint off/on residual latent."""

  def __init__(
      self,
      residual_shape: tuple[int, int],
      concentration_dim: int,
      style_dim: int,
      hidden_dim: int = 512,
      num_layers: int = 3,
  ):
    super().__init__()
    latent_channels, latent_length = residual_shape
    self.residual_shape = residual_shape
    pair_dim = 2 * latent_channels * latent_length
    cond_dim = pair_dim + concentration_dim + style_dim + 1
    layers: list[nn.Module] = []
    in_dim = pair_dim + cond_dim
    for _ in range(max(1, num_layers)):
      layers.append(nn.Linear(in_dim, hidden_dim))
      layers.append(nn.SiLU())
      in_dim = hidden_dim
    layers.append(nn.Linear(hidden_dim, pair_dim))
    self.net = nn.Sequential(*layers)

  def forward(self, z_t_pair: torch.Tensor, t: torch.Tensor, cond: PairedFlowCondition) -> torch.Tensor:
    if z_t_pair.ndim != 4 or z_t_pair.shape[1] != 2:
      raise ValueError(f"Expected z_t_pair shape (B,2,C,L), got {tuple(z_t_pair.shape)}")
    flat_z = z_t_pair.flatten(start_dim=1)
    flat_content = cond.z_content_pair.flatten(start_dim=1)
    x = torch.cat([flat_z, flat_content, cond.concentrations, cond.style, t], dim=1)
    out = self.net(x)
    return out.view(z_t_pair.shape[0], 2, *self.residual_shape)


def sample_paired_rectified_flow(
    model: PairedConditionalRectifiedFlow,
    cond: PairedFlowCondition,
    *,
    steps: int = 16,
    device: torch.device,
) -> torch.Tensor:
  """Euler-solve the paired rectified flow from Gaussian noise."""

  z = torch.randn(
      cond.z_content_pair.shape[0],
      2,
      *model.residual_shape,
      device=device,
      dtype=cond.z_content_pair.dtype,
  )
  dt = 1.0 / max(int(steps), 1)
  for step in range(max(int(steps), 1)):
    t = torch.full((z.shape[0], 1), fill_value=step * dt, device=device, dtype=z.dtype)
    v = model(z, t, cond)
    z = z + (dt * v)
  return z
