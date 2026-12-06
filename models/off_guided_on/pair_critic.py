# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""OFF-guided conditional ON GAN with an explicit joint OFF/ON critic.

This is a strict extension of :mod:`models.off_guided_on.model`: the generator,
ON critic, DIFF critic, reconstruction terms, and defaults are unchanged.  The
only added objective is an adversarial critic on the concatenated complex
``[OFF, ON]`` pair.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import torch

from mrsnet.gan_torch.cyclegan_1d import NLayerDiscriminator1D
from models.off_guided_on.model import OffGuidedOnConfig, OffGuidedOnGAN


@dataclass
class OffGuidedOnPairCriticConfig(OffGuidedOnConfig):
  lambda_adv_pair: float = 1.0

  def to_dict(self) -> dict:
    return asdict(self)


class OffGuidedOnPairCriticGAN(OffGuidedOnGAN):
  """Add a four-channel critic on the complete complex OFF/ON pair."""

  def __init__(self, cfg: OffGuidedOnPairCriticConfig, roi_mask: torch.Tensor):
    super().__init__(cfg, roi_mask)
    if float(cfg.lambda_adv_pair) <= 0.0:
      raise ValueError("lambda_adv_pair must be positive")
    # Keep the post-construction RNG state identical to the no-pair-critic
    # baseline so minibatch latent draws remain a strict matched ablation.
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    self.D_pair = NLayerDiscriminator1D(
        2 * cfg.channels,
        base=cfg.d_base,
        spectral_norm=bool(cfg.d_spectral_norm),
        use_norm=not bool(cfg.d_no_norm),
    )
    torch.set_rng_state(cpu_rng_state)
    if cuda_rng_state is not None:
      torch.cuda.set_rng_state_all(cuda_rng_state)
    self.opt_D_pair = torch.optim.Adam(
        self.D_pair.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2)
    )

  @staticmethod
  def _pair(off: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    if off.shape != on.shape:
      raise ValueError("OFF and ON must have identical shapes")
    return torch.cat((off, on), dim=1)

  def _set_critic_grad(self, enabled: bool) -> None:
    super()._set_critic_grad(enabled)
    for parameter in self.D_pair.parameters():
      parameter.requires_grad_(enabled)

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
    loss_adv_pair = float(self.cfg.lambda_adv_pair) * self.gan_loss(
        self.D_pair(self._pair(sim_off, fake_sim_on)), True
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
        + loss_adv_pair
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

    self.opt_D_pair.zero_grad(set_to_none=True)
    pred_pair_real = self.D_pair(self._pair(exp_off, exp_on))
    pred_pair_fake = self.D_pair(
        self._pair(sim_off, fake_sim_on_d.detach())
    )
    loss_D_pair = 0.5 * (
        self.gan_loss(pred_pair_real, True)
        + self.gan_loss(pred_pair_fake, False)
    )
    loss_D_pair.backward()
    self.opt_D_pair.step()

    on_real_score, on_fake_score = self._disc_stats(pred_on_real, pred_on_fake)
    diff_real_score, diff_fake_score = self._disc_stats(pred_diff_real, pred_diff_fake)
    pair_real_score, pair_fake_score = self._disc_stats(
        pred_pair_real, pred_pair_fake
    )
    values = {
        "G_total": loss_G,
        "G_adv_on": loss_adv_on,
        "G_adv_diff": loss_adv_diff,
        "G_adv_pair": loss_adv_pair,
        "G_real_pair": loss_real_pair,
        "G_sim_content": loss_sim_content,
        "G_sim_roi": loss_sim_roi,
        "D_on": loss_D_on,
        "D_diff": loss_D_diff,
        "D_pair": loss_D_pair,
    }
    if not all(torch.isfinite(value).all() for value in values.values()):
      raise RuntimeError("non-finite pair-critic loss")
    return {
        **{name: float(value.detach().item()) for name, value in values.items()},
        "D_on_real_score": on_real_score,
        "D_on_fake_score": on_fake_score,
        "D_diff_real_score": diff_real_score,
        "D_diff_fake_score": diff_fake_score,
        "D_pair_real_score": pair_real_score,
        "D_pair_fake_score": pair_fake_score,
    }

  def checkpoint(self, epoch: int, history: dict) -> dict:
    payload = super().checkpoint(epoch, history)
    payload["optimizer_state"]["D_pair"] = self.opt_D_pair.state_dict()
    return payload

  @classmethod
  def from_checkpoint(
      cls, payload: dict, device: torch.device
  ) -> "OffGuidedOnPairCriticGAN":
    cfg = OffGuidedOnPairCriticConfig(**payload["config"])
    state = payload["model_state"]
    model = cls(cfg, state["roi_mask"].to(torch.bool))
    model.load_state_dict(state)
    return model.to(device)
