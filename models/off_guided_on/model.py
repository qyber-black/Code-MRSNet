# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Complex 1D OFF-guided conditional ON GAN.

The model keeps OFF fixed, predicts a complex DIFF spectrum, and reconstructs
ON exactly as OFF + DIFF.  Two critics judge ON and DIFF separately.  A paired
experimental branch supplies sample-wise OFF/ON supervision, while a frozen
OFF-only SIM bank supplies deployment-domain content preservation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from mrsnet.gan_torch.cyclegan_1d import (
    GANLoss,
    LatentFiLMGenerator1D,
    NLayerDiscriminator1D,
)


@dataclass
class OffGuidedOnConfig:
  channels: int = 2
  spectral_length: int = 2048
  latent_dim: int = 16
  g_base: int = 64
  d_base: int = 64
  g_blocks: int = 6
  diff_scale: float = 1.0
  lambda_adv_on: float = 1.0
  lambda_adv_diff: float = 5.0
  lambda_real_pair: float = 10.0
  lambda_sim_content: float = 10.0
  lambda_sim_roi: float = 20.0
  lowpass_kernel: int = 33
  lr: float = 2e-4
  beta1: float = 0.5
  beta2: float = 0.999
  d_spectral_norm: bool = True
  d_no_norm: bool = True
  gan_mode: str = "lsgan"

  def to_dict(self) -> dict:
    return asdict(self)


class OffGuidedOnGAN(nn.Module):
  """Generate ON conditionally while preserving the supplied OFF exactly."""

  def __init__(self, cfg: OffGuidedOnConfig, roi_mask: torch.Tensor):
    super().__init__()
    if cfg.channels != 2:
      raise ValueError("OFF-guided model requires complex real/imaginary channels")
    if cfg.latent_dim <= 0:
      raise ValueError("latent_dim must be positive")
    if cfg.spectral_length < 4 or cfg.spectral_length % 4:
      raise ValueError("spectral_length must be positive and divisible by four")
    if cfg.lowpass_kernel < 3 or cfg.lowpass_kernel % 2 == 0:
      raise ValueError("lowpass_kernel must be an odd integer >= 3")
    if roi_mask.dtype != torch.bool or tuple(roi_mask.shape) != (cfg.spectral_length,):
      raise ValueError("roi_mask must be a 1D bool tensor matching spectral_length")
    if not bool(roi_mask.any()) or bool(roi_mask.all()):
      raise ValueError("roi_mask must contain protected and non-protected points")

    self.cfg = cfg
    self.register_buffer("roi_mask", roi_mask.clone(), persistent=True)
    self.G_diff = LatentFiLMGenerator1D(
        cfg.channels,
        cfg.latent_dim,
        cfg.channels,
        n_blocks=cfg.g_blocks,
        base=cfg.g_base,
    )
    d_kwargs = {
        "spectral_norm": bool(cfg.d_spectral_norm),
        "use_norm": not bool(cfg.d_no_norm),
    }
    self.D_on = NLayerDiscriminator1D(cfg.channels, base=cfg.d_base, **d_kwargs)
    self.D_diff = NLayerDiscriminator1D(cfg.channels, base=cfg.d_base, **d_kwargs)
    self.gan_loss = GANLoss(cfg.gan_mode)
    self.l1 = nn.L1Loss()
    self.opt_G = torch.optim.Adam(
        self.G_diff.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2)
    )
    self.opt_D_on = torch.optim.Adam(
        self.D_on.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2)
    )
    self.opt_D_diff = torch.optim.Adam(
        self.D_diff.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2)
    )

  def _validate_spectrum(self, value: torch.Tensor, name: str) -> None:
    expected = (self.cfg.channels, self.cfg.spectral_length)
    if value.ndim != 3 or tuple(value.shape[1:]) != expected:
      raise ValueError(f"{name} must have shape [B, {expected[0]}, {expected[1]}]")
    if not torch.isfinite(value).all():
      raise ValueError(f"{name} contains non-finite values")

  def _validate_latent(self, off: torch.Tensor, z: torch.Tensor) -> None:
    if z.ndim != 2 or tuple(z.shape) != (off.shape[0], self.cfg.latent_dim):
      raise ValueError("latent z has the wrong shape")
    if not torch.isfinite(z).all():
      raise ValueError("latent z contains non-finite values")

  def generate(self, off: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    self._validate_spectrum(off, "OFF")
    self._validate_latent(off, z)
    diff = float(self.cfg.diff_scale) * self.G_diff(off, z)
    on = off + diff
    return on, diff

  def _lowpass(self, value: torch.Tensor) -> torch.Tensor:
    kernel = int(self.cfg.lowpass_kernel)
    pad = kernel // 2
    return F.avg_pool1d(
        F.pad(value, (pad, pad), mode="reflect"), kernel_size=kernel, stride=1
    )

  def _set_critic_grad(self, enabled: bool) -> None:
    for critic in (self.D_on, self.D_diff):
      for parameter in critic.parameters():
        parameter.requires_grad_(enabled)

  @staticmethod
  def _disc_stats(real: torch.Tensor, fake: torch.Tensor) -> tuple[float, float]:
    return float(real.detach().mean().item()), float(fake.detach().mean().item())

  def train_step(
      self,
      sim_off: torch.Tensor,
      sim_on: torch.Tensor,
      exp_off: torch.Tensor,
      exp_on: torch.Tensor,
      z_sim: torch.Tensor,
      z_exp: torch.Tensor,
  ) -> Dict[str, float]:
    self.train()
    for name, value in (
        ("sim_off", sim_off),
        ("sim_on", sim_on),
        ("exp_off", exp_off),
        ("exp_on", exp_on),
    ):
      self._validate_spectrum(value, name)
    if sim_off.shape != sim_on.shape or exp_off.shape != exp_on.shape:
      raise ValueError("OFF/ON pairs must have identical shapes")
    self._validate_latent(sim_off, z_sim)
    self._validate_latent(exp_off, z_exp)

    self._set_critic_grad(False)
    self.opt_G.zero_grad(set_to_none=True)
    fake_sim_on, fake_sim_diff = self.generate(sim_off, z_sim)
    fake_exp_on, _ = self.generate(exp_off, z_exp)
    sim_diff_target = sim_on - sim_off

    loss_adv_on = float(self.cfg.lambda_adv_on) * self.gan_loss(
        self.D_on(fake_sim_on), True
    )
    loss_adv_diff = float(self.cfg.lambda_adv_diff) * self.gan_loss(
        self.D_diff(fake_sim_diff), True
    )
    loss_real_pair = float(self.cfg.lambda_real_pair) * self.l1(fake_exp_on, exp_on)
    loss_sim_content = float(self.cfg.lambda_sim_content) * self.l1(
        self._lowpass(fake_sim_diff), self._lowpass(sim_diff_target)
    )
    mask = self.roi_mask
    loss_sim_roi = float(self.cfg.lambda_sim_roi) * self.l1(
        fake_sim_on[..., mask], sim_on[..., mask]
    )
    loss_G = (
        loss_adv_on
        + loss_adv_diff
        + loss_real_pair
        + loss_sim_content
        + loss_sim_roi
    )
    loss_G.backward()
    self.opt_G.step()

    self._set_critic_grad(True)
    with torch.no_grad():
      fake_sim_on_d, fake_sim_diff_d = self.generate(sim_off, z_sim)

    self.opt_D_on.zero_grad(set_to_none=True)
    pred_on_real = self.D_on(exp_on)
    pred_on_fake = self.D_on(fake_sim_on_d.detach())
    loss_D_on = 0.5 * (
        self.gan_loss(pred_on_real, True) + self.gan_loss(pred_on_fake, False)
    )
    loss_D_on.backward()
    self.opt_D_on.step()

    self.opt_D_diff.zero_grad(set_to_none=True)
    pred_diff_real = self.D_diff(exp_on - exp_off)
    pred_diff_fake = self.D_diff(fake_sim_diff_d.detach())
    loss_D_diff = 0.5 * (
        self.gan_loss(pred_diff_real, True) + self.gan_loss(pred_diff_fake, False)
    )
    loss_D_diff.backward()
    self.opt_D_diff.step()
    on_real_score, on_fake_score = self._disc_stats(pred_on_real, pred_on_fake)
    diff_real_score, diff_fake_score = self._disc_stats(pred_diff_real, pred_diff_fake)

    values = {
        "G_total": loss_G,
        "G_adv_on": loss_adv_on,
        "G_adv_diff": loss_adv_diff,
        "G_real_pair": loss_real_pair,
        "G_sim_content": loss_sim_content,
        "G_sim_roi": loss_sim_roi,
        "D_on": loss_D_on,
        "D_diff": loss_D_diff,
    }
    if not all(torch.isfinite(value).all() for value in values.values()):
      raise RuntimeError("non-finite OFF-guided ON loss")
    return {
        **{name: float(value.detach().item()) for name, value in values.items()},
        "D_on_real_score": on_real_score,
        "D_on_fake_score": on_fake_score,
        "D_diff_real_score": diff_real_score,
        "D_diff_fake_score": diff_fake_score,
    }

  def checkpoint(self, epoch: int, history: dict) -> dict:
    return {
        "epoch": int(epoch),
        "config": self.cfg.to_dict(),
        "model_state": self.state_dict(),
        "optimizer_state": {
            "G": self.opt_G.state_dict(),
            "D_on": self.opt_D_on.state_dict(),
            "D_diff": self.opt_D_diff.state_dict(),
        },
        "history": history,
    }

  @classmethod
  def from_checkpoint(cls, payload: dict, device: torch.device) -> "OffGuidedOnGAN":
    cfg = OffGuidedOnConfig(**payload["config"])
    state = payload["model_state"]
    roi_mask = state["roi_mask"].to(torch.bool)
    model = cls(cfg, roi_mask)
    model.load_state_dict(state)
    return model.to(device)
