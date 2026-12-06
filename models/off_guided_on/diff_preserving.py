# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Label-preserving OFF-guided residual ON generator.

This is a versioned successor to :mod:`models.off_guided_on.model`. The
completed ``OFF,z -> DIFF`` experiment is intentionally left unchanged. Here
the same-row simulated difference spectrum is an explicit, fixed skip path and
the generator may add only a bounded nuisance residual:

    DIFF_hat = DIFF_sim + residual(OFF, z)
    ON_hat = OFF + DIFF_hat

The protected metabolite windows are immutable by construction when
``roi_residual_scale == 0``. Adversarial losses can therefore improve the
unprotected nuisance distribution without asking the generator to reconstruct
the concentration-bearing difference spectrum from OFF alone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from mrsnet.gan_torch.cyclegan_1d import (
    GANLoss,
    LatentFiLMGenerator1D,
    NLayerDiscriminator1D,
)


def source_diff_in_reference_off_scale(
    source_pair: np.ndarray,
    reference_pair: np.ndarray,
    *,
    proportional_atol: float = 2e-6,
) -> tuple[np.ndarray, np.ndarray, float]:
  """Return the source same-row DIFF in the reference OFF normalisation.

  Both inputs use canonical ``[row, OFF/ON, real/imaginary, frequency]``
  order. ``source_pair`` is the untouched paired SIM bank (S) and
  ``reference_pair`` is the OFF-transferred bank (O). Their ON lanes must be
  the same pre-normalisation spectrum. That invariant makes the two ON lanes
  proportional by one positive scalar per row and lets us recover the exact
  S-to-O scale ratio without guessing an amplitude conversion.

  Inputs whose ON lanes are not proportional are rejected. Applying this
  conversion to independently generated ON spectra would manufacture a false
  pairing.
  """

  source = np.asarray(source_pair)
  reference = np.asarray(reference_pair)
  expected_tail = (2, 2)
  for name, value in (("source_pair", source), ("reference_pair", reference)):
    if value.ndim != 4 or value.shape[1:3] != expected_tail:
      raise ValueError(
          f"{name} must have shape [row, OFF/ON, real/imaginary, frequency]"
      )
    if value.dtype not in (np.dtype("float32"), np.dtype("float64")):
      raise ValueError(f"{name} must be float32 or float64")
    if not np.isfinite(value).all():
      raise ValueError(f"{name} contains non-finite values")
  if source.shape != reference.shape or not len(source):
    raise ValueError("source/reference pairs must have the same non-empty shape")
  if not np.isfinite(proportional_atol) or proportional_atol <= 0:
    raise ValueError("proportional_atol must be finite and positive")

  source_on = source[:, 1].astype(np.float64, copy=False)
  reference_on = reference[:, 1].astype(np.float64, copy=False)
  denominator = np.sum(source_on * source_on, axis=(1, 2))
  if np.any(denominator <= np.finfo(np.float64).tiny):
    raise ValueError("source ON contains an unusable zero-energy row")
  ratio64 = np.sum(source_on * reference_on, axis=(1, 2)) / denominator
  if not np.isfinite(ratio64).all() or np.any(ratio64 <= 0):
    raise ValueError("S-to-O ON scale ratio must be finite and positive")

  aligned_on = ratio64[:, None, None] * source_on
  maximum_error = float(np.max(np.abs(aligned_on - reference_on)))
  if maximum_error > proportional_atol:
    raise ValueError(
        "source/reference ON lanes are not the same spectrum under a row scalar: "
        f"maximum error {maximum_error:.6g} > {proportional_atol:.6g}"
    )

  source_diff = source[:, 1].astype(np.float64) - source[:, 0].astype(np.float64)
  scaled_diff = ratio64[:, None, None] * source_diff
  if not np.isfinite(scaled_diff).all():
    raise ValueError("scaled same-row DIFF contains non-finite values")
  return (
      np.ascontiguousarray(scaled_diff, dtype=np.float32),
      np.ascontiguousarray(ratio64, dtype=np.float32),
      maximum_error,
  )


@dataclass
class DiffPreservingConfig:
  channels: int = 2
  spectral_length: int = 2048
  latent_dim: int = 16
  g_base: int = 64
  d_base: int = 64
  g_blocks: int = 6
  residual_scale: float = 0.05
  roi_residual_scale: float = 0.0
  lambda_adv_on: float = 1.0
  lambda_adv_diff: float = 5.0
  lambda_real_identity: float = 10.0
  lambda_sim_residual: float = 10.0
  lambda_sim_lowpass: float = 20.0
  lowpass_kernel: int = 33
  lr: float = 2e-4
  beta1: float = 0.5
  beta2: float = 0.999
  d_spectral_norm: bool = True
  d_no_norm: bool = True
  gan_mode: str = "lsgan"

  def to_dict(self) -> dict:
    return asdict(self)


class DiffPreservingOffGuidedOnGAN(nn.Module):
  """Add a bounded nuisance residual to a fixed same-row SIM DIFF."""

  def __init__(self, cfg: DiffPreservingConfig, roi_mask: torch.Tensor):
    super().__init__()
    if cfg.channels != 2:
      raise ValueError("the model requires complex real/imaginary channels")
    if cfg.latent_dim <= 0:
      raise ValueError("latent_dim must be positive")
    if cfg.spectral_length < 4 or cfg.spectral_length % 4:
      raise ValueError("spectral_length must be positive and divisible by four")
    if cfg.lowpass_kernel < 3 or cfg.lowpass_kernel % 2 == 0:
      raise ValueError("lowpass_kernel must be an odd integer >= 3")
    if not 0.0 < float(cfg.residual_scale) <= 1.0:
      raise ValueError("residual_scale must be in (0, 1]")
    if not 0.0 <= float(cfg.roi_residual_scale) <= 1.0:
      raise ValueError("roi_residual_scale must be in [0, 1]")
    if roi_mask.dtype != torch.bool or tuple(roi_mask.shape) != (cfg.spectral_length,):
      raise ValueError("roi_mask must be a 1D bool tensor matching spectral_length")
    if not bool(roi_mask.any()) or bool(roi_mask.all()):
      raise ValueError("roi_mask must contain protected and unprotected points")

    self.cfg = cfg
    self.register_buffer("roi_mask", roi_mask.clone(), persistent=True)
    attenuation = torch.ones(cfg.spectral_length, dtype=torch.float32)
    attenuation[roi_mask] = float(cfg.roi_residual_scale)
    self.register_buffer("residual_attenuation", attenuation, persistent=True)
    self.G_residual = LatentFiLMGenerator1D(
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
        self.G_residual.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2)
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

  def generate(
      self,
      off: torch.Tensor,
      base_diff: torch.Tensor,
      z: torch.Tensor,
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    self._validate_spectrum(off, "OFF")
    self._validate_spectrum(base_diff, "base DIFF")
    if off.shape != base_diff.shape:
      raise ValueError("OFF and base DIFF must have identical shapes")
    self._validate_latent(off, z)
    raw = self.G_residual(off, z)
    attenuation = self.residual_attenuation.view(1, 1, -1)
    residual = float(self.cfg.residual_scale) * attenuation * raw
    diff = base_diff + residual
    on = off + diff
    return on, diff, residual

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
      sim_base_diff: torch.Tensor,
      exp_off: torch.Tensor,
      exp_on: torch.Tensor,
      z_sim: torch.Tensor,
      z_exp: torch.Tensor,
  ) -> Dict[str, float]:
    self.train()
    for name, value in (
        ("sim_off", sim_off),
        ("sim_base_diff", sim_base_diff),
        ("exp_off", exp_off),
        ("exp_on", exp_on),
    ):
      self._validate_spectrum(value, name)
    if sim_off.shape != sim_base_diff.shape or exp_off.shape != exp_on.shape:
      raise ValueError("paired tensors must have identical shapes")
    self._validate_latent(sim_off, z_sim)
    self._validate_latent(exp_off, z_exp)

    self._set_critic_grad(False)
    self.opt_G.zero_grad(set_to_none=True)
    fake_sim_on, fake_sim_diff, sim_residual = self.generate(
        sim_off, sim_base_diff, z_sim
    )
    exp_base_diff = exp_on - exp_off
    fake_exp_on, _, _ = self.generate(exp_off, exp_base_diff, z_exp)

    loss_adv_on = float(self.cfg.lambda_adv_on) * self.gan_loss(
        self.D_on(fake_sim_on), True
    )
    loss_adv_diff = float(self.cfg.lambda_adv_diff) * self.gan_loss(
        self.D_diff(fake_sim_diff), True
    )
    loss_real_identity = float(self.cfg.lambda_real_identity) * self.l1(
        fake_exp_on, exp_on
    )
    loss_sim_residual = float(self.cfg.lambda_sim_residual) * self.l1(
        fake_sim_diff, sim_base_diff
    )
    loss_sim_lowpass = float(self.cfg.lambda_sim_lowpass) * self.l1(
        self._lowpass(sim_residual), torch.zeros_like(sim_residual)
    )
    loss_G = (
        loss_adv_on
        + loss_adv_diff
        + loss_real_identity
        + loss_sim_residual
        + loss_sim_lowpass
    )
    loss_G.backward()
    self.opt_G.step()

    self._set_critic_grad(True)
    with torch.no_grad():
      fake_sim_on_d, fake_sim_diff_d, _ = self.generate(
          sim_off, sim_base_diff, z_sim
      )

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
        "G_real_identity": loss_real_identity,
        "G_sim_residual": loss_sim_residual,
        "G_sim_lowpass": loss_sim_lowpass,
        "D_on": loss_D_on,
        "D_diff": loss_D_diff,
    }
    if not all(torch.isfinite(value).all() for value in values.values()):
      raise RuntimeError("non-finite DIFF-preserving loss")
    return {
        **{name: float(value.detach().item()) for name, value in values.items()},
        "D_on_real_score": on_real_score,
        "D_on_fake_score": on_fake_score,
        "D_diff_real_score": diff_real_score,
        "D_diff_fake_score": diff_fake_score,
        "residual_abs_mean": float(sim_residual.detach().abs().mean().item()),
        "residual_abs_max": float(sim_residual.detach().abs().max().item()),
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
  def from_checkpoint(
      cls, payload: dict, device: torch.device
  ) -> "DiffPreservingOffGuidedOnGAN":
    cfg = DiffPreservingConfig(**payload["config"])
    state = payload["model_state"]
    roi_mask = state["roi_mask"].to(torch.bool)
    model = cls(cfg, roi_mask)
    model.load_state_dict(state)
    return model.to(device)
