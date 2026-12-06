# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Model components for the standalone flow framework."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class ConcentrationEncoder1D(nn.Module):
  """Compact quantifier used as the frozen teacher."""

  def __init__(self, in_channels: int, out_features: int, base: int = 64):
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
        nn.ReflectionPad1d(1),
        nn.Conv1d(base * 4, base * 4, kernel_size=3, stride=2, bias=False),
        nn.InstanceNorm1d(base * 4, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool1d(1),
    )
    self.head = nn.Sequential(
        nn.Flatten(),
        nn.Linear(base * 4, base * 2),
        nn.ReLU(inplace=True),
        nn.Linear(base * 2, out_features),
        nn.Sigmoid(),
    )
    self.feature_dim = base * 4

  def encode_features(self, x: torch.Tensor) -> torch.Tensor:
    feat = self.features(x)
    return feat.flatten(start_dim=1)

  def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    feat = self.encode_features(x)
    pred = self.head(feat)
    return pred, feat

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    pred, _ = self.forward_with_features(x)
    return pred


class LinearPhysicsModel1D(nn.Module):
  """Simple linear concentration-to-spectrum map fitted from SIM clean data."""

  def __init__(
      self,
      basis: np.ndarray,
      quantity_min: np.ndarray,
      quantity_max: np.ndarray,
      *,
      normalize_output: bool = True,
  ):
    super().__init__()
    basis_arr = np.asarray(basis, dtype=np.float32)
    q_min = np.asarray(quantity_min, dtype=np.float32).reshape(1, -1)
    q_max = np.asarray(quantity_max, dtype=np.float32).reshape(1, -1)
    q_scale = np.clip(q_max - q_min, 1e-6, None)
    self.normalize_output = bool(normalize_output)
    self.register_buffer("basis", torch.from_numpy(basis_arr))
    self.register_buffer("q_min", torch.from_numpy(q_min))
    self.register_buffer("q_scale", torch.from_numpy(q_scale))

  @classmethod
  def from_data(
      cls,
      spectra: np.ndarray,
      quantities: np.ndarray,
      *,
      ridge: float = 1e-4,
      normalize_output: bool = True,
  ) -> "LinearPhysicsModel1D":
    spec = np.asarray(spectra, dtype=np.float32)
    q = np.asarray(quantities, dtype=np.float32)
    if spec.shape[0] != q.shape[0]:
      raise ValueError("spectra and quantities must have the same number of samples")
    spec_flat = spec.reshape(spec.shape[0], -1)
    qtq = q.T @ q
    reg = ridge * np.eye(q.shape[1], dtype=np.float32)
    basis_flat = np.linalg.solve(qtq + reg, q.T @ spec_flat)
    basis = basis_flat.reshape(q.shape[1], spec.shape[1], spec.shape[2])
    return cls(
        basis=basis,
        quantity_min=np.min(q, axis=0),
        quantity_max=np.max(q, axis=0),
        normalize_output=normalize_output,
    )

  def quantity_to_param(self, quantities: torch.Tensor) -> torch.Tensor:
    return (quantities - self.q_min) / self.q_scale

  def param_to_quantity(self, params: torch.Tensor) -> torch.Tensor:
    return params * self.q_scale + self.q_min

  def forward(self, params: torch.Tensor) -> torch.Tensor:
    quantities = self.param_to_quantity(params)
    out = torch.einsum("bm,mcl->bcl", quantities, self.basis)
    if self.normalize_output:
      scale = out.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
      out = out / scale
    return out


class SpectralEncoder1D(nn.Module):
  """Shared encoder used for content and residual branches."""

  def __init__(self, in_channels: int = 2, latent_channels: int = 32, base: int = 64):
    super().__init__()
    self.net = nn.Sequential(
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
        nn.ReflectionPad1d(1),
        nn.Conv1d(base * 4, latent_channels, kernel_size=3, stride=2, bias=True),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(x)


class SpectralDecoder1D(nn.Module):
  """Decoder that inverts :class:`SpectralEncoder1D`."""

  def __init__(self, out_channels: int = 2, latent_channels: int = 32, base: int = 64):
    super().__init__()
    self.net = nn.Sequential(
        nn.ConvTranspose1d(latent_channels, base * 4, kernel_size=4, stride=2, padding=1),
        nn.InstanceNorm1d(base * 4, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ConvTranspose1d(base * 4, base * 2, kernel_size=4, stride=2, padding=1),
        nn.InstanceNorm1d(base * 2, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ConvTranspose1d(base * 2, base, kernel_size=4, stride=2, padding=1),
        nn.InstanceNorm1d(base, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(3),
        nn.Conv1d(base, out_channels, kernel_size=7),
    )

  def forward(self, z: torch.Tensor) -> torch.Tensor:
    return self.net(z)


class ContentAutoencoder(nn.Module):
  """Autoencoder used only for the content branch."""

  def __init__(self, latent_channels: int = 32, base: int = 64):
    super().__init__()
    self.encoder = SpectralEncoder1D(latent_channels=latent_channels, base=base)
    self.decoder = SpectralDecoder1D(latent_channels=latent_channels, base=base)

  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    z = self.encoder(x)
    recon = self.decoder(z)
    return z, recon


class ResidualAutoencoder(nn.Module):
  """Autoencoder dedicated to residual spectra."""

  def __init__(self, latent_channels: int = 32, base: int = 64):
    super().__init__()
    self.encoder = SpectralEncoder1D(latent_channels=latent_channels, base=base)
    self.decoder = SpectralDecoder1D(latent_channels=latent_channels, base=base)

  def forward(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    z = self.encoder(residual)
    recon = self.decoder(z)
    return z, recon


class MaskedStyleEncoder(nn.Module):
  """Style encoder that only sees nuisance-heavy views."""

  def __init__(self, in_channels: int = 2, style_dim: int = 32, base: int = 32):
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


class ResidualDecoder(nn.Module):
  """Decode a residual latent while allowing mild content conditioning."""

  def __init__(self, latent_channels: int = 32, content_channels: int = 32, base: int = 64):
    super().__init__()
    self.affine = nn.Sequential(
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(content_channels, latent_channels * 2),
    )
    self.decoder = SpectralDecoder1D(out_channels=2, latent_channels=latent_channels, base=base)

  def forward(self, z_res: torch.Tensor, z_content: torch.Tensor) -> torch.Tensor:
    affine = self.affine(z_content)
    scale, shift = torch.chunk(affine, 2, dim=1)
    scale = scale.unsqueeze(-1)
    shift = shift.unsqueeze(-1)
    modulated = z_res * (1.0 + 0.1 * torch.tanh(scale)) + 0.1 * torch.tanh(shift)
    return self.decoder(modulated)


@dataclass
class FlowCondition:
  """Packed condition used by the rectified flow module."""

  z_content: torch.Tensor
  concentrations: torch.Tensor
  style: torch.Tensor


class ConditionalRectifiedFlow(nn.Module):
  """Small rectified-flow network over residual latents."""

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
    residual_dim = latent_channels * latent_length
    content_dim = residual_dim
    cond_dim = content_dim + concentration_dim + style_dim + 1
    layers: list[nn.Module] = []
    in_dim = residual_dim + cond_dim
    for _ in range(max(1, num_layers)):
      layers.append(nn.Linear(in_dim, hidden_dim))
      layers.append(nn.SiLU())
      in_dim = hidden_dim
    layers.append(nn.Linear(hidden_dim, residual_dim))
    self.net = nn.Sequential(*layers)

  def forward(self, z_t: torch.Tensor, t: torch.Tensor, cond: FlowCondition) -> torch.Tensor:
    flat_z = z_t.flatten(start_dim=1)
    flat_content = cond.z_content.flatten(start_dim=1)
    x = torch.cat([flat_z, flat_content, cond.concentrations, cond.style, t], dim=1)
    out = self.net(x)
    return out.view(z_t.shape[0], *self.residual_shape)


class LocalFiLMRectifiedFlow(nn.Module):
  """Local 1D rectified-flow vector field over residual latents.

  The legacy MLP sees the full residual latent as one flat vector. This
  variant keeps the latent length axis intact: z_t and z_content are local
  channels, while concentration/style/time enter only as global FiLM
  modulation. That tests whether Flow needs spectral locality in latent
  space instead of more export filtering.
  """

  def __init__(
      self,
      residual_shape: tuple[int, int],
      concentration_dim: int,
      style_dim: int,
      hidden_dim: int = 128,
      num_layers: int = 4,
  ):
    super().__init__()
    latent_channels, _ = residual_shape
    self.residual_shape = residual_shape
    hidden_channels = max(int(hidden_dim), latent_channels)
    cond_dim = concentration_dim + style_dim + 1
    self.input = nn.Conv1d(latent_channels * 2, hidden_channels, kernel_size=3, padding=1)
    self.blocks = nn.ModuleList(
        nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        for _ in range(max(int(num_layers), 1))
    )
    self.film = nn.ModuleList(
        nn.Linear(cond_dim, hidden_channels * 2)
        for _ in range(max(int(num_layers), 1))
    )
    self.output = nn.Conv1d(hidden_channels, latent_channels, kernel_size=3, padding=1)
    nn.init.zeros_(self.output.weight)
    nn.init.zeros_(self.output.bias)
    self.activation = nn.SiLU()

  def forward(self, z_t: torch.Tensor, t: torch.Tensor, cond: FlowCondition) -> torch.Tensor:
    global_cond = torch.cat([cond.concentrations, cond.style, t], dim=1)
    h = self.activation(self.input(torch.cat([z_t, cond.z_content], dim=1)))
    for conv, film in zip(self.blocks, self.film):
      scale, shift = torch.chunk(film(global_cond), 2, dim=1)
      scale = 0.1 * torch.tanh(scale).unsqueeze(-1)
      shift = 0.1 * torch.tanh(shift).unsqueeze(-1)
      h = h + self.activation((conv(h) * (1.0 + scale)) + shift)
    return self.output(h)


def sample_rectified_flow(
    model: nn.Module,
    cond: FlowCondition,
    *,
    steps: int = 16,
    device: torch.device,
) -> torch.Tensor:
  """Euler-solve the learned rectified flow from Gaussian noise."""

  z = torch.randn(
      cond.z_content.shape[0],
      *model.residual_shape,
      device=device,
      dtype=cond.z_content.dtype,
  )
  dt = 1.0 / max(int(steps), 1)
  for step in range(max(int(steps), 1)):
    t = torch.full((z.shape[0], 1), fill_value=step * dt, device=device, dtype=z.dtype)
    v = model(z, t, cond)
    z = z + (dt * v)
  return z
