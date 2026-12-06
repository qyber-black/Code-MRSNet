# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from mrsnet.gan_torch.cyclegan_1d import GANLoss, NLayerDiscriminator1D, ResnetGenerator1D, _as_cl
from mrsnet.gan_torch.image_pool import ImagePool
from mrsnet.gan_torch.lr_scheduler import build_scheduler

HISTORY_KEYS = [
    'G_total', 'adv_exp', 'q_sup', 'q_cycle', 'physics_sim', 'keep_exp', 'keep_roi_exp', 'smooth_exp', 'D_exp',
    'q_paired_sup', 'q_paired_cycle', 'q_ensemble',
    'lr_G', 'lr_D_exp',
    'val_total', 'val_adv_exp', 'val_q_sup', 'val_q_cycle', 'val_physics_sim', 'val_keep_exp', 'val_keep_roi_exp', 'val_smooth_exp',
    'val_q_paired_sup', 'val_q_paired_cycle', 'val_q_ensemble',
    'val_pred_concentration_mae', 'val_recon_concentration_mae',
    'val_paired_pred_concentration_mae', 'val_paired_recon_concentration_mae',
    'best_val_total', 'best_val_recon_concentration_mae',
]


class ConcentrationEncoder1D(nn.Module):
  def __init__(self, in_channels: int, out_features: int, base: int = 64):
    super().__init__()
    self.features = nn.Sequential(
        nn.ReflectionPad1d(3),
        nn.Conv1d(in_channels, base, kernel_size=7, stride=1, padding=0, bias=False),
        nn.InstanceNorm1d(base, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base, base * 2, kernel_size=3, stride=2, padding=0, bias=False),
        nn.InstanceNorm1d(base * 2, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base * 2, base * 4, kernel_size=3, stride=2, padding=0, bias=False),
        nn.InstanceNorm1d(base * 4, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base * 4, base * 4, kernel_size=3, stride=2, padding=0, bias=False),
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

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.head(self.features(x))


class StyleEncoder1D(nn.Module):
  def __init__(self, in_channels: int, style_dim: int, base: int = 32):
    super().__init__()
    self.features = nn.Sequential(
        nn.ReflectionPad1d(3),
        nn.Conv1d(in_channels, base, kernel_size=7, stride=1, padding=0, bias=False),
        nn.InstanceNorm1d(base, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base, base * 2, kernel_size=3, stride=2, padding=0, bias=False),
        nn.InstanceNorm1d(base * 2, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base * 2, base * 4, kernel_size=3, stride=2, padding=0, bias=False),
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


class StyleConditionedGenerator1D(nn.Module):
  def __init__(self, content_channels: int, out_channels: int, style_dim: int, n_blocks: int = 6, base: int = 64):
    super().__init__()
    self.style_dim = int(style_dim)
    self.backbone = ResnetGenerator1D(content_channels + style_dim, out_channels, n_blocks=n_blocks, base=base)

  def forward(self, content: torch.Tensor, style_code: torch.Tensor) -> torch.Tensor:
    if style_code.ndim != 2:
      raise ValueError(f'style_code must have shape (B, D), got {tuple(style_code.shape)}')
    style_map = style_code.unsqueeze(-1).expand(-1, -1, content.shape[-1])
    return self.backbone(torch.cat([content, style_map], dim=1))


class LinearPhysicsModel1D(nn.Module):
  def __init__(
      self,
      basis: np.ndarray,
      quantity_min: np.ndarray,
      quantity_max: np.ndarray,
      normalize_output: bool = True,
  ):
    super().__init__()
    self.normalize_output = normalize_output
    basis_arr = np.asarray(basis, dtype=np.float32)
    if basis_arr.ndim != 3:
      raise ValueError('basis must have shape (M, C, L)')
    q_min = np.asarray(quantity_min, dtype=np.float32).reshape(1, -1)
    q_max = np.asarray(quantity_max, dtype=np.float32).reshape(1, -1)
    q_scale = np.clip(q_max - q_min, 1e-6, None)
    self.register_buffer('basis', torch.from_numpy(basis_arr))
    self.register_buffer('q_min', torch.from_numpy(q_min))
    self.register_buffer('q_scale', torch.from_numpy(q_scale))

  @classmethod
  def from_data(
      cls,
      spectra: np.ndarray,
      quantities: np.ndarray,
      ridge: float = 1e-4,
      normalize_output: bool = True,
  ) -> 'LinearPhysicsModel1D':
    spec = _as_cl(spectra)
    q = np.asarray(quantities, dtype=np.float32)
    if spec.shape[0] != q.shape[0]:
      raise ValueError('spectra and quantities must have the same number of samples')
    s_flat = spec.reshape(spec.shape[0], -1)
    qtq = q.T @ q
    reg = ridge * np.eye(q.shape[1], dtype=np.float32)
    basis_flat = np.linalg.solve(qtq + reg, q.T @ s_flat)
    basis = basis_flat.reshape(q.shape[1], spec.shape[1], spec.shape[2])
    return cls(
        basis=basis,
        quantity_min=np.min(q, axis=0),
        quantity_max=np.max(q, axis=0),
        normalize_output=normalize_output,
    )

  def quantity_to_param(self, quantities: torch.Tensor) -> torch.Tensor:
    quantities = quantities.to(self.q_min.device)
    return (quantities - self.q_min) / self.q_scale

  def param_to_quantity(self, params: torch.Tensor) -> torch.Tensor:
    params = params.to(self.q_min.device)
    return params * self.q_scale + self.q_min

  def forward(self, params: torch.Tensor) -> torch.Tensor:
    quantities = self.param_to_quantity(params)
    out = torch.einsum('bm,mcl->bcl', quantities, self.basis)
    if self.normalize_output:
      scale = out.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
      out = out / scale
    return out


@dataclass
class REGCycleGANConfig:
  in_channels: int = 2
  out_channels: int = 2
  num_metabolites: int = 5
  q_aux_channels: int = 0
  q_base: int = 64
  style_base: int = 32
  style_dim: int = 8
  style_ema_decay: float = 0.99
  g_base: int = 64
  d_base: int = 64
  g_blocks: int = 6
  generator_mode: str = 'residual'
  style_source: str = 'ideal_pred'
  residual_scale: float = 0.25
  gan_mode: str = 'lsgan'
  lambda_adv: float = 1.0
  lambda_q_sup: float = 10.0
  lambda_q_cycle: float = 10.0
  q_loss_weights: Optional[list[float]] = None
  lambda_physics: float = 5.0
  lambda_keep: float = 5.0
  lambda_keep_roi: float = 0.0
  roi_keep_ppm_low: float = -3.2
  roi_keep_ppm_high: float = -2.8
  lambda_delta_smooth: float = 0.0
  lr: float = 2e-4
  lr_G: Optional[float] = None
  lr_D_exp: Optional[float] = None
  beta1: float = 0.5
  beta2: float = 0.999
  pool_size: int = 0
  lr_policy: str = 'warmup_cosine'
  lr_warmup_epochs: int = 2
  lr_decay_start_epoch: int = -1
  min_lr_scale: float = 0.1
  lr_step_size: int = 10
  lr_step_gamma: float = 0.5
  physics_ridge: float = 1e-4
  physics_normalize_output: bool = True
  exp_discriminator_view: str = 'full'
  exp_disc_smooth_kernel: int = 33
  exp_disc_edge_ratio: float = 0.25
  paired_joint_q: bool = False
  lambda_q_ensemble: float = 0.0
  lambda_q_paired_sup: float = 10.0
  lambda_q_paired_cycle: float = 10.0


class REGCycleGANTorch(nn.Module):
  def __init__(self, cfg: REGCycleGANConfig, physics_model: LinearPhysicsModel1D):
    super().__init__()
    self.cfg = cfg
    self.physics = physics_model
    self.netQ = ConcentrationEncoder1D(cfg.in_channels + cfg.q_aux_channels, cfg.num_metabolites, base=cfg.q_base)
    self.netStyle = StyleEncoder1D(cfg.in_channels, cfg.style_dim, base=cfg.style_base)
    self.netG = StyleConditionedGenerator1D(
        cfg.in_channels,
        cfg.out_channels,
        cfg.style_dim,
        n_blocks=cfg.g_blocks,
        base=cfg.g_base,
    )
    self.D_exp = NLayerDiscriminator1D(cfg.out_channels, base=cfg.d_base)
    self.register_buffer('style_mean', torch.zeros(cfg.style_dim, dtype=torch.float32))
    self.style_mean_initialized = False

    # Paired-aware joint quantifier: reads (paired_sim_on, fake_off) along
    # the channel axis. No q_aux for this head; sim_on serves as the
    # conditioning signal that gives the quantifier the difference view.
    if cfg.paired_joint_q:
      self.netQ_paired = ConcentrationEncoder1D(
          cfg.in_channels + cfg.out_channels,
          cfg.num_metabolites,
          base=cfg.q_base,
      )
    else:
      self.netQ_paired = None

    self.gan_loss = GANLoss(cfg.gan_mode)
    self.l1 = nn.L1Loss()
    self.fake_exp_pool = ImagePool(cfg.pool_size)
    if cfg.q_loss_weights is None:
      q_loss_weights = torch.ones(cfg.num_metabolites, dtype=torch.float32)
    else:
      q_loss_weights = torch.as_tensor(cfg.q_loss_weights, dtype=torch.float32)
      if q_loss_weights.ndim != 1 or q_loss_weights.numel() != cfg.num_metabolites:
        raise ValueError('q_loss_weights must have shape (num_metabolites,)')
    self.register_buffer('q_loss_weights', q_loss_weights)
    lr_G = cfg.lr if cfg.lr_G is None else cfg.lr_G
    lr_D_exp = cfg.lr if cfg.lr_D_exp is None else cfg.lr_D_exp

    g_params = (
        list(self.netQ.parameters())
        + list(self.netStyle.parameters())
        + list(self.netG.parameters())
    )
    if self.netQ_paired is not None:
      g_params += list(self.netQ_paired.parameters())
    self.opt_G = torch.optim.Adam(
        g_params,
        lr=lr_G,
        betas=(cfg.beta1, cfg.beta2),
    )
    self.opt_D_exp = torch.optim.Adam(self.D_exp.parameters(), lr=lr_D_exp, betas=(cfg.beta1, cfg.beta2))

    if cfg.generator_mode not in ('direct', 'residual'):
      raise ValueError("generator_mode must be 'direct' or 'residual'")
    if cfg.q_aux_channels < 0:
      raise ValueError('q_aux_channels must be >= 0')
    if cfg.style_source not in ('ideal_pred', 'ideal_real', 'exp_latent'):
      raise ValueError("style_source must be 'ideal_pred', 'ideal_real', or 'exp_latent'")
    if cfg.exp_discriminator_view not in ('full', 'highpass', 'highpass_edges', 'residual'):
      raise ValueError("exp_discriminator_view must be 'full', 'highpass', 'highpass_edges', or 'residual'")
    if cfg.exp_disc_smooth_kernel <= 0 or (cfg.exp_disc_smooth_kernel % 2) == 0:
      raise ValueError('exp_disc_smooth_kernel must be a positive odd integer')
    if not (0.0 < cfg.exp_disc_edge_ratio <= 0.5):
      raise ValueError('exp_disc_edge_ratio must be in (0, 0.5]')
    if not (0.0 <= cfg.style_ema_decay < 1.0):
      raise ValueError('style_ema_decay must be in [0, 1)')
    if cfg.lambda_keep_roi < 0.0:
      raise ValueError('lambda_keep_roi must be >= 0')
    if cfg.lambda_q_ensemble < 0.0:
      raise ValueError('lambda_q_ensemble must be >= 0')
    if cfg.lambda_q_paired_sup < 0.0:
      raise ValueError('lambda_q_paired_sup must be >= 0')
    if cfg.lambda_q_paired_cycle < 0.0:
      raise ValueError('lambda_q_paired_cycle must be >= 0')
    if cfg.lambda_q_ensemble > 0.0 and not cfg.paired_joint_q:
      raise ValueError('lambda_q_ensemble > 0 requires paired_joint_q=True')
    roi_lo = min(float(cfg.roi_keep_ppm_low), float(cfg.roi_keep_ppm_high))
    roi_hi = max(float(cfg.roi_keep_ppm_low), float(cfg.roi_keep_ppm_high))
    if roi_lo == roi_hi:
      raise ValueError('roi_keep_ppm_low and roi_keep_ppm_high must define a non-zero interval')

  def _update_style_mean(self, style_code: torch.Tensor) -> None:
    batch_mean = style_code.detach().mean(dim=0)
    if not self.style_mean_initialized:
      self.style_mean.copy_(batch_mean)
      self.style_mean_initialized = True
      return
    decay = float(self.cfg.style_ema_decay)
    self.style_mean.mul_(decay).add_(batch_mean * (1.0 - decay))

  def _resolve_style_code(
      self,
      ideal_pred: torch.Tensor,
      *,
      ideal_real: Optional[torch.Tensor] = None,
      real_exp: Optional[torch.Tensor] = None,
      update_stats: bool = False,
  ) -> torch.Tensor:
    if self.cfg.style_source == 'exp_latent':
      if real_exp is not None:
        style_code = self.netStyle(real_exp)
        if update_stats:
          self._update_style_mean(style_code)
        return style_code
      if self.style_mean_initialized:
        return self.style_mean.unsqueeze(0).expand(ideal_pred.shape[0], -1)
      return ideal_pred.new_zeros((ideal_pred.shape[0], self.cfg.style_dim))

    if self.cfg.style_source == 'ideal_real' and ideal_real is not None:
      return self.netStyle(ideal_real)

    return self.netStyle(ideal_pred)

  def _build_q_input(self, main_input: torch.Tensor, q_aux_input: Optional[torch.Tensor] = None) -> torch.Tensor:
    if self.cfg.q_aux_channels <= 0:
      return main_input
    if q_aux_input is None:
      raise ValueError('q_aux_input is required when q_aux_channels > 0')
    if q_aux_input.shape[1] != self.cfg.q_aux_channels:
      raise ValueError(
          f'q_aux_input must have {self.cfg.q_aux_channels} channels, got {q_aux_input.shape[1]}'
      )
    if q_aux_input.shape[0] != main_input.shape[0] or q_aux_input.shape[-1] != main_input.shape[-1]:
      raise ValueError('q_aux_input must align with main_input in batch and length')
    return torch.cat([main_input, q_aux_input], dim=1)

  def _build_paired_q_input(
      self,
      spectrum: torch.Tensor,
      paired_sim_on: torch.Tensor,
  ) -> torch.Tensor:
    if self.netQ_paired is None:
      raise RuntimeError('netQ_paired is not configured; cannot build paired-Q input')
    if paired_sim_on.shape[0] != spectrum.shape[0] or paired_sim_on.shape[-1] != spectrum.shape[-1]:
      raise ValueError(
          f'paired_sim_on must align in batch and length with spectrum, '
          f'got {tuple(paired_sim_on.shape)} vs {tuple(spectrum.shape)}'
      )
    if paired_sim_on.shape[1] != self.cfg.in_channels:
      raise ValueError(
          f'paired_sim_on must have {self.cfg.in_channels} channels, got {paired_sim_on.shape[1]}'
      )
    return torch.cat([paired_sim_on, spectrum], dim=1)

  def forward_step(
      self,
      sim_input: torch.Tensor,
      *,
      sim_params: Optional[torch.Tensor] = None,
      real_exp: Optional[torch.Tensor] = None,
      update_style_stats: bool = False,
      q_aux_input: Optional[torch.Tensor] = None,
      paired_sim_on: Optional[torch.Tensor] = None,
  ) -> Tuple[torch.Tensor, ...]:
    pred_params = self.netQ(self._build_q_input(sim_input, q_aux_input))
    ideal_pred = self.physics(pred_params)
    ideal_real = None if sim_params is None else self.physics(sim_params)
    style_code = self._resolve_style_code(
        ideal_pred,
        ideal_real=ideal_real,
        real_exp=real_exp,
        update_stats=update_style_stats,
    )
    g_out = self.netG(ideal_pred, style_code)
    if self.cfg.generator_mode == 'residual':
      fake_exp = ideal_pred + (self.cfg.residual_scale * g_out)
    else:
      fake_exp = g_out
    rec_params = self.netQ(self._build_q_input(fake_exp, q_aux_input))
    if self.netQ_paired is None or paired_sim_on is None:
      joint_pred_params = None
      joint_rec_params = None
    else:
      joint_pred_params = self.netQ_paired(self._build_paired_q_input(sim_input, paired_sim_on))
      joint_rec_params = self.netQ_paired(self._build_paired_q_input(fake_exp, paired_sim_on))
    return pred_params, ideal_pred, fake_exp, rec_params, joint_pred_params, joint_rec_params

  @staticmethod
  def _smoothness_loss(delta: torch.Tensor) -> torch.Tensor:
    if delta.shape[-1] <= 1:
      return delta.new_zeros(())
    return torch.mean(torch.abs(delta[..., 1:] - delta[..., :-1]))

  def _weighted_param_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    weights = self.q_loss_weights.to(pred.device).view(1, -1)
    diff = pred - target
    abs_term = torch.abs(diff)
    sq_term = diff ** 2
    return 0.5 * torch.mean(abs_term * weights) + 0.5 * torch.mean(sq_term * weights)

  def _roi_keep_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape != target.shape:
      raise ValueError(f'ROI keep loss shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}')
    length = pred.shape[-1]
    ppm = torch.linspace(-4.5, -1.0, length, device=pred.device, dtype=pred.dtype)
    roi_lo = min(float(self.cfg.roi_keep_ppm_low), float(self.cfg.roi_keep_ppm_high))
    roi_hi = max(float(self.cfg.roi_keep_ppm_low), float(self.cfg.roi_keep_ppm_high))
    mask = (ppm >= roi_lo) & (ppm <= roi_hi)
    if not torch.any(mask):
      return pred.new_zeros(())
    return self.l1(pred[..., mask], target[..., mask])

  def _apply_exp_discriminator_view(self, x: torch.Tensor, reference: Optional[torch.Tensor] = None) -> torch.Tensor:
    if self.cfg.exp_discriminator_view == 'full':
      return x
    if self.cfg.exp_discriminator_view == 'residual':
      if reference is None:
        raise ValueError('reference spectrum is required for residual exp discriminator view')
      return x - reference
    pad = self.cfg.exp_disc_smooth_kernel // 2
    smooth = F.avg_pool1d(F.pad(x, (pad, pad), mode='reflect'), kernel_size=self.cfg.exp_disc_smooth_kernel, stride=1)
    highpass = x - smooth
    if self.cfg.exp_discriminator_view == 'highpass':
      return highpass
    edge_width = max(1, min(int(round(highpass.shape[-1] * self.cfg.exp_disc_edge_ratio)), highpass.shape[-1] // 2))
    mask = torch.zeros_like(highpass)
    mask[..., :edge_width] = 1.0
    mask[..., -edge_width:] = 1.0
    return highpass * mask

  def generator_losses(
      self,
      sim_input: torch.Tensor,
      real_exp: torch.Tensor,
      sim_params: torch.Tensor,
      q_aux_input: Optional[torch.Tensor] = None,
      paired_sim_on: Optional[torch.Tensor] = None,
  ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    ideal_real = self.physics(sim_params)
    (
        pred_params,
        ideal_pred,
        fake_exp,
        rec_params,
        joint_pred_params,
        joint_rec_params,
    ) = self.forward_step(
        sim_input,
        sim_params=sim_params,
        real_exp=real_exp,
        update_style_stats=True,
        q_aux_input=q_aux_input,
        paired_sim_on=paired_sim_on,
    )
    loss_adv = self.cfg.lambda_adv * self.gan_loss(
        self.D_exp(self._apply_exp_discriminator_view(fake_exp, reference=ideal_real)),
        True,
    )
    loss_q_sup = self.cfg.lambda_q_sup * self._weighted_param_loss(pred_params, sim_params)
    loss_q_cycle = self.cfg.lambda_q_cycle * self._weighted_param_loss(rec_params, sim_params)
    loss_physics = self.cfg.lambda_physics * self.l1(ideal_pred, ideal_real)
    loss_keep = self.cfg.lambda_keep * self.l1(fake_exp, ideal_pred)
    loss_keep_roi = self.cfg.lambda_keep_roi * self._roi_keep_loss(fake_exp, ideal_pred)
    delta = fake_exp - ideal_pred
    loss_smooth = self.cfg.lambda_delta_smooth * self._smoothness_loss(delta)

    zero = fake_exp.new_zeros(())
    if joint_pred_params is None or joint_rec_params is None:
      loss_q_paired_sup = zero
      loss_q_paired_cycle = zero
      loss_q_ensemble = zero
    else:
      loss_q_paired_sup = self.cfg.lambda_q_paired_sup * self._weighted_param_loss(
          joint_pred_params, sim_params
      )
      loss_q_paired_cycle = self.cfg.lambda_q_paired_cycle * self._weighted_param_loss(
          joint_rec_params, sim_params
      )
      if self.cfg.lambda_q_ensemble > 0.0:
        # Detach the joint head's reading on fake_off so this term
        # pushes both netQ and the generator toward the joint head's
        # answer without the joint head simply matching netQ.
        loss_q_ensemble = self.cfg.lambda_q_ensemble * self.l1(
            rec_params, joint_rec_params.detach()
        )
      else:
        loss_q_ensemble = zero

    total = (
        loss_adv
        + loss_q_sup
        + loss_q_cycle
        + loss_physics
        + loss_keep
        + loss_keep_roi
        + loss_smooth
        + loss_q_paired_sup
        + loss_q_paired_cycle
        + loss_q_ensemble
    )
    return total, {
        'adv_exp': loss_adv,
        'q_sup': loss_q_sup,
        'q_cycle': loss_q_cycle,
        'physics_sim': loss_physics,
        'keep_exp': loss_keep,
        'keep_roi_exp': loss_keep_roi,
        'smooth_exp': loss_smooth,
        'q_paired_sup': loss_q_paired_sup,
        'q_paired_cycle': loss_q_paired_cycle,
        'q_ensemble': loss_q_ensemble,
        'fake_exp': fake_exp,
        'joint_pred_params': joint_pred_params,
        'joint_rec_params': joint_rec_params,
    }

  def train_step(
      self,
      sim_input: torch.Tensor,
      real_exp: torch.Tensor,
      sim_params: torch.Tensor,
      device: torch.device,
      q_aux_input: Optional[torch.Tensor] = None,
      paired_sim_on: Optional[torch.Tensor] = None,
  ) -> Dict[str, float]:
    self.train()
    sim_input = sim_input.to(device)
    real_exp = real_exp.to(device)
    sim_params = sim_params.to(device)
    if q_aux_input is not None:
      q_aux_input = q_aux_input.to(device)
    if paired_sim_on is not None:
      paired_sim_on = paired_sim_on.to(device)

    self.opt_G.zero_grad(set_to_none=True)
    loss_G_total, losses = self.generator_losses(
        sim_input,
        real_exp,
        sim_params,
        q_aux_input=q_aux_input,
        paired_sim_on=paired_sim_on,
    )
    loss_G_total.backward()
    self.opt_G.step()

    self.opt_D_exp.zero_grad(set_to_none=True)
    # Residual-view D is conditioned on the current physics reference, so
    # reusing pooled fakes would mismatch past residuals with the wrong
    # reference spectrum.
    if self.cfg.exp_discriminator_view == 'residual':
      fake_exp_det = losses['fake_exp'].detach()
    else:
      fake_exp_det = self.fake_exp_pool.query(losses['fake_exp'])
    ideal_real = self.physics(sim_params)
    pred_real = self.D_exp(self._apply_exp_discriminator_view(real_exp, reference=ideal_real))
    pred_fake = self.D_exp(self._apply_exp_discriminator_view(fake_exp_det, reference=ideal_real))
    loss_D_exp = 0.5 * (self.gan_loss(pred_real, True) + self.gan_loss(pred_fake, False))
    loss_D_exp.backward()
    self.opt_D_exp.step()

    return {
        'G_total': float(loss_G_total.item()),
        'adv_exp': float(losses['adv_exp'].item()),
        'q_sup': float(losses['q_sup'].item()),
        'q_cycle': float(losses['q_cycle'].item()),
        'physics_sim': float(losses['physics_sim'].item()),
        'keep_exp': float(losses['keep_exp'].item()),
        'keep_roi_exp': float(losses['keep_roi_exp'].item()),
        'smooth_exp': float(losses['smooth_exp'].item()),
        'q_paired_sup': float(losses['q_paired_sup'].item()),
        'q_paired_cycle': float(losses['q_paired_cycle'].item()),
        'q_ensemble': float(losses['q_ensemble'].item()),
        'D_exp': float(loss_D_exp.item()),
    }


def _param_count(module: nn.Module) -> int:
  return sum(p.numel() for p in module.parameters())


def save_architecture_report(model: REGCycleGANTorch, out_dir: str, prefix: str) -> None:
  os.makedirs(out_dir, exist_ok=True)
  basis_shape = tuple(model.physics.basis.shape)
  sections = [
      f"{prefix} REG Architecture",
      "",
      f"generator_mode: {model.cfg.generator_mode}",
      f"style_source: {model.cfg.style_source}",
      f"residual_scale: {model.cfg.residual_scale}",
      f"physics_normalize_output: {model.cfg.physics_normalize_output}",
      f"q_loss_weights: {None if model.cfg.q_loss_weights is None else list(model.cfg.q_loss_weights)}",
      f"q_aux_channels: {model.cfg.q_aux_channels}",
      f"paired_joint_q: {model.cfg.paired_joint_q}",
      f"lambda_q_ensemble: {model.cfg.lambda_q_ensemble}",
      f"lambda_q_paired_sup: {model.cfg.lambda_q_paired_sup}",
      f"lambda_q_paired_cycle: {model.cfg.lambda_q_paired_cycle}",
      "",
      f"netQ parameters: {_param_count(model.netQ):,}",
      str(model.netQ),
      "",
      f"netStyle parameters: {_param_count(model.netStyle):,}",
      str(model.netStyle),
      "",
      f"netG parameters: {_param_count(model.netG):,}",
      str(model.netG),
      "",
      f"D_exp parameters: {_param_count(model.D_exp):,}",
      str(model.D_exp),
      "",
  ]
  if model.netQ_paired is not None:
    sections += [
        f"netQ_paired parameters: {_param_count(model.netQ_paired):,}",
        str(model.netQ_paired),
        "",
    ]
  sections.append(f"physics basis shape: {basis_shape}")
  with open(os.path.join(out_dir, f'{prefix}_architecture.txt'), 'w') as f:
    f.write("\n".join(sections))


def save_config_report(cfg: REGCycleGANConfig, out_dir: str, prefix: str) -> None:
  os.makedirs(out_dir, exist_ok=True)
  with open(os.path.join(out_dir, f'{prefix}_model_config.json'), 'w') as f:
    json.dump(asdict(cfg), f, indent=2)


def save_best_report(
    out_dir: str,
    prefix: str,
    epoch: int,
    metrics: Dict[str, float],
    filename: Optional[str] = None,
    selection_metric: Optional[str] = None,
) -> None:
  os.makedirs(out_dir, exist_ok=True)
  payload = {'best_epoch': epoch, 'metrics': metrics}
  if selection_metric is not None:
    payload['selection_metric'] = selection_metric
    payload['selection_value'] = metrics.get(selection_metric)
  report_name = f'{prefix}_best_metrics.json' if filename is None else filename
  with open(os.path.join(out_dir, report_name), 'w') as f:
    json.dump(payload, f, indent=2)


def save_training_checkpoint(
    model: REGCycleGANTorch,
    out_dir: str,
    filename: str,
    epoch: int,
    total_epochs: int,
    history: Dict[str, list],
    cfg: REGCycleGANConfig,
    numpy_rng_state=None,
    sched_G=None,
    sched_D_exp=None,
) -> None:
  os.makedirs(out_dir, exist_ok=True)
  checkpoint = {
      'epoch': epoch,
      'total_epochs': total_epochs,
      'cfg': asdict(cfg),
      'history': history,
      'rng_state': {
          'torch_cpu': torch.get_rng_state(),
          'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
      },
      'numpy_rng_state': numpy_rng_state,
      'model_state': {
          'netQ': model.netQ.state_dict(),
          'netStyle': model.netStyle.state_dict(),
          'netG': model.netG.state_dict(),
          'D_exp': model.D_exp.state_dict(),
          'physics_basis': model.physics.basis.detach().cpu(),
          'physics_q_min': model.physics.q_min.detach().cpu(),
          'physics_q_scale': model.physics.q_scale.detach().cpu(),
          'style_mean': model.style_mean.detach().cpu(),
          'style_mean_initialized': model.style_mean_initialized,
          'netQ_paired': None if model.netQ_paired is None else model.netQ_paired.state_dict(),
      },
      'optimizer_state': {
          'G': model.opt_G.state_dict(),
          'D_exp': model.opt_D_exp.state_dict(),
      },
      'scheduler_state': {
          'G': None if sched_G is None else sched_G.state_dict(),
          'D_exp': None if sched_D_exp is None else sched_D_exp.state_dict(),
      },
  }
  torch.save(checkpoint, os.path.join(out_dir, filename))


def load_training_checkpoint(
    path: str,
    model: REGCycleGANTorch,
    device: torch.device,
    sched_G=None,
    sched_D_exp=None,
) -> Dict[str, object]:
  checkpoint = torch.load(path, map_location=device)
  model_state = checkpoint['model_state']
  model.netQ.load_state_dict(model_state['netQ'])
  if 'netStyle' in model_state:
    model.netStyle.load_state_dict(model_state['netStyle'])
  model.netG.load_state_dict(model_state['netG'])
  model.D_exp.load_state_dict(model_state['D_exp'])
  model.physics.basis.copy_(model_state['physics_basis'].to(device))
  model.physics.q_min.copy_(model_state['physics_q_min'].to(device))
  model.physics.q_scale.copy_(model_state['physics_q_scale'].to(device))
  if 'style_mean' in model_state:
    model.style_mean.copy_(model_state['style_mean'].to(device))
    model.style_mean_initialized = bool(model_state.get('style_mean_initialized', True))
  paired_state = model_state.get('netQ_paired')
  if paired_state is not None and model.netQ_paired is not None:
    model.netQ_paired.load_state_dict(paired_state)

  optimizer_state = checkpoint.get('optimizer_state', {})
  if optimizer_state:
    model.opt_G.load_state_dict(optimizer_state['G'])
    model.opt_D_exp.load_state_dict(optimizer_state['D_exp'])

  scheduler_state = checkpoint.get('scheduler_state', {})
  if sched_G is not None and scheduler_state.get('G') is not None:
    sched_G.load_state_dict(scheduler_state['G'])
  if sched_D_exp is not None and scheduler_state.get('D_exp') is not None:
    sched_D_exp.load_state_dict(scheduler_state['D_exp'])

  def _coerce_rng_state(state):
    if state is None:
      return None
    # Checkpoints can materialize RNG state on CUDA when loaded with
    # map_location=device; torch expects CPU ByteTensor state here.
    if not isinstance(state, torch.Tensor):
      state = torch.as_tensor(state)
    return state.detach().flatten().contiguous().to(device='cpu', dtype=torch.uint8)

  rng_state = checkpoint.get('rng_state', {})
  cpu_rng_state = _coerce_rng_state(rng_state.get('torch_cpu'))
  if cpu_rng_state is not None:
    torch.set_rng_state(cpu_rng_state)
  if torch.cuda.is_available() and rng_state.get('torch_cuda') is not None:
    cuda_states = [_coerce_rng_state(state) for state in rng_state['torch_cuda']]
    torch.cuda.set_rng_state_all(cuda_states)
  return checkpoint


def load_reg_model_for_inference(
    base_dir: str,
    prefix: str,
    device: torch.device,
) -> REGCycleGANTorch:
  base = Path(base_dir)
  config_path = base / 'checkpoints' / f'{prefix}_model_config.json'
  latest_path = base / 'checkpoints' / f'{prefix}_latest.pt'
  best_path = base / 'checkpoints' / f'{prefix}_best.pt'
  q_path = base / f'{prefix}_Q.pth'
  g_path = base / f'{prefix}_G.pth'
  d_path = base / f'{prefix}_D.pth'
  physics_path = base / f'{prefix}_physics.pth'

  cfg_data = None
  if config_path.exists():
    with open(config_path) as f:
      cfg_data = json.load(f)
  elif latest_path.exists():
    cfg_data = torch.load(latest_path, map_location='cpu').get('cfg')
  elif best_path.exists():
    cfg_data = torch.load(best_path, map_location='cpu').get('cfg')
  else:
    raise FileNotFoundError(f'No REG config found under {base}')

  cfg_data = dict(cfg_data)
  cfg_data.setdefault('generator_mode', 'direct')
  cfg_data.setdefault('residual_scale', 1.0)
  cfg_data.setdefault('style_base', 32)
  cfg_data.setdefault('style_dim', 8)
  cfg_data.setdefault('style_ema_decay', 0.99)
  cfg_data.setdefault('style_source', 'ideal_pred')
  cfg_data.setdefault('exp_discriminator_view', 'full')
  cfg_data.setdefault('exp_disc_smooth_kernel', 33)
  cfg_data.setdefault('exp_disc_edge_ratio', 0.25)
  cfg_data.setdefault('physics_normalize_output', True)
  cfg_data.setdefault('q_loss_weights', None)
  cfg_data.setdefault('q_aux_channels', 0)
  cfg_data.setdefault('paired_joint_q', False)
  cfg_data.setdefault('lambda_q_ensemble', 0.0)
  cfg_data.setdefault('lambda_q_paired_sup', 10.0)
  cfg_data.setdefault('lambda_q_paired_cycle', 10.0)
  cfg = REGCycleGANConfig(**cfg_data)

  if physics_path.exists():
    physics_state = torch.load(physics_path, map_location='cpu')
    basis = physics_state['basis'].numpy().astype(np.float32)
    q_min = physics_state['q_min'].numpy().reshape(-1).astype(np.float32)
    q_scale = physics_state['q_scale'].numpy().reshape(-1).astype(np.float32)
    physics = LinearPhysicsModel1D(
        basis=basis,
        quantity_min=q_min,
        quantity_max=(q_min + q_scale).astype(np.float32),
        normalize_output=bool(cfg.physics_normalize_output),
    ).to(device)
  else:
    raise FileNotFoundError(f'Missing physics weights: {physics_path}')

  model = REGCycleGANTorch(cfg, physics).to(device)

  if q_path.exists() and g_path.exists():
    model.netQ.load_state_dict(torch.load(q_path, map_location=device))
    style_path = base / f'{prefix}_Style.pth'
    if style_path.exists():
      model.netStyle.load_state_dict(torch.load(style_path, map_location=device))
    elif latest_path.exists() or best_path.exists():
      ckpt_path = latest_path if latest_path.exists() else best_path
      load_training_checkpoint(str(ckpt_path), model, device)
      model.eval()
      return model
    model.netG.load_state_dict(torch.load(g_path, map_location=device))
    if d_path.exists():
      model.D_exp.load_state_dict(torch.load(d_path, map_location=device))
    q_paired_path = base / f'{prefix}_Q_paired.pth'
    if q_paired_path.exists() and model.netQ_paired is not None:
      model.netQ_paired.load_state_dict(torch.load(q_paired_path, map_location=device))
    if 'style_mean' in physics_state:
      model.style_mean.copy_(physics_state['style_mean'].to(device))
      model.style_mean_initialized = bool(physics_state.get('style_mean_initialized', True))
  elif latest_path.exists():
    load_training_checkpoint(str(latest_path), model, device)
  elif best_path.exists():
    load_training_checkpoint(str(best_path), model, device)
  else:
    raise FileNotFoundError(f'No REG checkpoint or exported weights found under {base}')

  model.eval()
  return model


def _history_template() -> Dict[str, list]:
  return {k: [] for k in HISTORY_KEYS}


def _merge_history(saved_history: Optional[Dict[str, list]]) -> Dict[str, list]:
  history = _history_template()
  if not saved_history:
    return history
  for key in HISTORY_KEYS:
    if key in saved_history:
      history[key] = list(saved_history[key])
  return history


def _warn_resume_cfg_diff(current_cfg: REGCycleGANConfig, saved_cfg: Optional[dict], checkpoint_path: str) -> None:
  if not saved_cfg:
    return
  current = asdict(current_cfg)
  diffs = [k for k, v in current.items() if saved_cfg.get(k) != v]
  if diffs:
    details = ", ".join(f"{k}: saved={saved_cfg.get(k)!r} current={current[k]!r}" for k in diffs)
    print(f"Warning: resume config differs from checkpoint {checkpoint_path}: {details}")


def evaluate_reg_cyclegan_torch(
    model: REGCycleGANTorch,
    sim_data: np.ndarray,
    sim_quantities: np.ndarray,
    exp_data: np.ndarray,
    sim_aux_data: Optional[np.ndarray],
    batch_size: int,
    device: torch.device,
    paired_sim_on_data: Optional[np.ndarray] = None,
) -> Dict[str, float]:
  sim_cl = _as_cl(sim_data)
  sim_q = np.asarray(sim_quantities, dtype=np.float32)
  exp_cl = _as_cl(exp_data)
  sim_aux_cl = None if sim_aux_data is None else _as_cl(sim_aux_data)
  paired_on_cl = None if paired_sim_on_data is None else _as_cl(paired_sim_on_data)
  n_eval = min(sim_cl.shape[0], sim_q.shape[0], exp_cl.shape[0])
  if sim_aux_cl is not None:
    n_eval = min(n_eval, sim_aux_cl.shape[0])
  if paired_on_cl is not None:
    n_eval = min(n_eval, paired_on_cl.shape[0])
  if n_eval <= 0:
    raise ValueError('Validation arrays must contain at least one sample.')

  total = 0.0
  adv_sum = 0.0
  q_sup_sum = 0.0
  q_cycle_sum = 0.0
  physics_sum = 0.0
  keep_sum = 0.0
  keep_roi_sum = 0.0
  smooth_sum = 0.0
  q_paired_sup_sum = 0.0
  q_paired_cycle_sum = 0.0
  q_ensemble_sum = 0.0
  pred_mae_sum = 0.0
  recon_mae_sum = 0.0
  paired_pred_mae_sum = 0.0
  paired_recon_mae_sum = 0.0
  num_batches = 0
  num_samples = 0
  paired_active = paired_on_cl is not None and model.netQ_paired is not None

  model.eval()
  with torch.no_grad():
    for start in range(0, n_eval, batch_size):
      end = min(start + batch_size, n_eval)
      sim_batch = torch.from_numpy(sim_cl[start:end]).to(device)
      exp_batch = torch.from_numpy(exp_cl[start:end]).to(device)
      sim_q_batch = torch.from_numpy(sim_q[start:end]).to(device)
      sim_aux_batch = None if sim_aux_cl is None else torch.from_numpy(sim_aux_cl[start:end]).to(device)
      paired_on_batch = None if paired_on_cl is None else torch.from_numpy(paired_on_cl[start:end]).to(device)
      sim_params = model.physics.quantity_to_param(sim_q_batch)
      total_loss, losses = model.generator_losses(
          sim_batch,
          exp_batch,
          sim_params,
          q_aux_input=sim_aux_batch,
          paired_sim_on=paired_on_batch,
      )
      (
          pred_params,
          _,
          _,
          rec_params,
          joint_pred_params,
          joint_rec_params,
      ) = model.forward_step(
          sim_batch,
          q_aux_input=sim_aux_batch,
          paired_sim_on=paired_on_batch,
      )
      pred_q = model.physics.param_to_quantity(pred_params)
      rec_q = model.physics.param_to_quantity(rec_params)
      total += float(total_loss.item())
      adv_sum += float(losses['adv_exp'].item())
      q_sup_sum += float(losses['q_sup'].item())
      q_cycle_sum += float(losses['q_cycle'].item())
      physics_sum += float(losses['physics_sim'].item())
      keep_sum += float(losses['keep_exp'].item())
      keep_roi_sum += float(losses['keep_roi_exp'].item())
      smooth_sum += float(losses['smooth_exp'].item())
      q_paired_sup_sum += float(losses['q_paired_sup'].item())
      q_paired_cycle_sum += float(losses['q_paired_cycle'].item())
      q_ensemble_sum += float(losses['q_ensemble'].item())
      batch_count = end - start
      pred_mae_sum += float(torch.abs(pred_q - sim_q_batch).mean().item()) * batch_count
      recon_mae_sum += float(torch.abs(rec_q - sim_q_batch).mean().item()) * batch_count
      if paired_active and joint_pred_params is not None and joint_rec_params is not None:
        joint_pred_q = model.physics.param_to_quantity(joint_pred_params)
        joint_rec_q = model.physics.param_to_quantity(joint_rec_params)
        paired_pred_mae_sum += float(torch.abs(joint_pred_q - sim_q_batch).mean().item()) * batch_count
        paired_recon_mae_sum += float(torch.abs(joint_rec_q - sim_q_batch).mean().item()) * batch_count
      num_batches += 1
      num_samples += batch_count

  denom = max(1, num_batches)
  sample_denom = max(1, num_samples)
  metrics = {
      'val_total': total / denom,
      'val_adv_exp': adv_sum / denom,
      'val_q_sup': q_sup_sum / denom,
      'val_q_cycle': q_cycle_sum / denom,
      'val_physics_sim': physics_sum / denom,
      'val_keep_exp': keep_sum / denom,
      'val_keep_roi_exp': keep_roi_sum / denom,
      'val_smooth_exp': smooth_sum / denom,
      'val_q_paired_sup': q_paired_sup_sum / denom,
      'val_q_paired_cycle': q_paired_cycle_sum / denom,
      'val_q_ensemble': q_ensemble_sum / denom,
      'val_pred_concentration_mae': pred_mae_sum / sample_denom,
      'val_recon_concentration_mae': recon_mae_sum / sample_denom,
  }
  if paired_active:
    metrics['val_paired_pred_concentration_mae'] = paired_pred_mae_sum / sample_denom
    metrics['val_paired_recon_concentration_mae'] = paired_recon_mae_sum / sample_denom
  else:
    metrics['val_paired_pred_concentration_mae'] = None
    metrics['val_paired_recon_concentration_mae'] = None
  return metrics


def train_reg_cyclegan_torch(
    sim_data: np.ndarray,
    sim_quantities: np.ndarray,
    exp_data: np.ndarray,
    physics_fit_spectra: np.ndarray,
    physics_fit_quantities: np.ndarray,
    sim_aux_data: Optional[np.ndarray] = None,
    paired_sim_on_data: Optional[np.ndarray] = None,
    epochs: int = 100,
    batch_size: int = 8,
    cfg: Optional[REGCycleGANConfig] = None,
    out_dir: Optional[str] = None,
    checkpoint_prefix: str = 'REG',
    save_every: int = 10,
    resume_from: Optional[str] = None,
    val_sim: Optional[np.ndarray] = None,
    val_sim_q: Optional[np.ndarray] = None,
    val_exp: Optional[np.ndarray] = None,
    val_sim_aux: Optional[np.ndarray] = None,
    val_paired_sim_on: Optional[np.ndarray] = None,
    val_every: int = 1,
    val_batch_size: Optional[int] = None,
    verbose: int = 1,
) -> Tuple[REGCycleGANTorch, Dict[str, list]]:
  if cfg is None:
    cfg = REGCycleGANConfig()
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

  sim_cl = _as_cl(sim_data)
  sim_q = np.asarray(sim_quantities, dtype=np.float32)
  exp_cl = _as_cl(exp_data)
  sim_aux_cl = None if sim_aux_data is None else _as_cl(sim_aux_data)
  paired_on_cl = None if paired_sim_on_data is None else _as_cl(paired_sim_on_data)
  if sim_cl.shape[0] != sim_q.shape[0]:
    raise ValueError('sim_data and sim_quantities must contain the same number of samples')
  if sim_aux_cl is not None and sim_aux_cl.shape[0] != sim_cl.shape[0]:
    raise ValueError('sim_aux_data must contain the same number of samples as sim_data')
  if paired_on_cl is not None and paired_on_cl.shape[0] != sim_cl.shape[0]:
    raise ValueError('paired_sim_on_data must contain the same number of samples as sim_data')
  if sim_cl.shape[0] <= 0 or exp_cl.shape[0] <= 0:
    raise ValueError('Training arrays must not be empty')

  physics_model = LinearPhysicsModel1D.from_data(
      physics_fit_spectra,
      physics_fit_quantities,
      ridge=cfg.physics_ridge,
      normalize_output=bool(cfg.physics_normalize_output),
  ).to(device)
  cfg.num_metabolites = int(sim_q.shape[1])
  model = REGCycleGANTorch(cfg, physics_model).to(device)

  if out_dir:
    save_architecture_report(model, out_dir, checkpoint_prefix)
    save_config_report(cfg, out_dir, checkpoint_prefix)

  sched_G = build_scheduler(
      model.opt_G,
      policy=cfg.lr_policy,
      total_epochs=epochs,
      warmup_epochs=cfg.lr_warmup_epochs,
      decay_start_epoch=cfg.lr_decay_start_epoch,
      min_lr_scale=cfg.min_lr_scale,
      step_size=cfg.lr_step_size,
      step_gamma=cfg.lr_step_gamma,
  )
  sched_D_exp = build_scheduler(
      model.opt_D_exp,
      policy=cfg.lr_policy,
      total_epochs=epochs,
      warmup_epochs=cfg.lr_warmup_epochs,
      decay_start_epoch=cfg.lr_decay_start_epoch,
      min_lr_scale=cfg.min_lr_scale,
      step_size=cfg.lr_step_size,
      step_gamma=cfg.lr_step_gamma,
  )

  val_sim_cl = None if val_sim is None else _as_cl(val_sim)
  val_sim_q_cl = None if val_sim_q is None else np.asarray(val_sim_q, dtype=np.float32)
  val_exp_cl = None if val_exp is None else _as_cl(val_exp)
  val_sim_aux_cl = None if val_sim_aux is None else _as_cl(val_sim_aux)
  val_paired_on_cl = None if val_paired_sim_on is None else _as_cl(val_paired_sim_on)
  has_val = (
      val_sim_cl is not None and val_sim_q_cl is not None and val_exp_cl is not None
      and len(val_sim_cl) > 0 and len(val_sim_q_cl) > 0 and len(val_exp_cl) > 0
  )
  if has_val and val_sim_aux_cl is not None and len(val_sim_aux_cl) == 0:
    val_sim_aux_cl = None
  if has_val and val_paired_on_cl is not None and len(val_paired_on_cl) == 0:
    val_paired_on_cl = None
  val_batch_size = batch_size if not val_batch_size or val_batch_size <= 0 else val_batch_size

  history = _history_template()
  start_epoch = 1
  best_val_total = None
  best_val_recon_concentration_mae = None
  rng = np.random.default_rng(42)
  if resume_from:
    checkpoint = load_training_checkpoint(
        resume_from,
        model,
        device,
        sched_G=sched_G,
        sched_D_exp=sched_D_exp,
    )
    _warn_resume_cfg_diff(cfg, checkpoint.get('cfg'), resume_from)
    history = _merge_history(checkpoint.get('history'))
    saved_rng_state = checkpoint.get('numpy_rng_state')
    if saved_rng_state is not None:
      rng.bit_generator.state = saved_rng_state
    start_epoch = int(checkpoint.get('epoch', 0)) + 1
    for value in history['best_val_total']:
      if value is not None:
        best_val_total = value if best_val_total is None else min(best_val_total, value)
    for value in history['best_val_recon_concentration_mae']:
      if value is not None:
        best_val_recon_concentration_mae = (
            value if best_val_recon_concentration_mae is None else min(best_val_recon_concentration_mae, value)
        )
    if verbose:
      print(f"Resuming {checkpoint_prefix} from {resume_from} at epoch {start_epoch}")

  num_sim, num_exp = sim_cl.shape[0], exp_cl.shape[0]
  steps_per_epoch = max(1, max(num_sim, num_exp) // batch_size)
  sim_params_all = model.physics.quantity_to_param(torch.from_numpy(sim_q)).cpu().numpy().astype(np.float32)

  for ep in range(start_epoch, epochs + 1):
    idx_sim = rng.permutation(num_sim)
    idx_exp = rng.permutation(num_exp)
    pos_sim = 0
    pos_exp = 0
    last_losses = None
    for _ in range(steps_per_epoch):
      sim_idx_slice = idx_sim[pos_sim:pos_sim + batch_size]
      sim_batch = sim_cl[sim_idx_slice]
      sim_params_batch = sim_params_all[sim_idx_slice]
      sim_aux_batch = None if sim_aux_cl is None else sim_aux_cl[sim_idx_slice]
      paired_on_batch = None if paired_on_cl is None else paired_on_cl[sim_idx_slice]
      exp_batch = exp_cl[idx_exp[pos_exp:pos_exp + batch_size]]
      if sim_batch.shape[0] < batch_size:
        pos_sim = 0
        idx_sim = rng.permutation(num_sim)
        sim_idx_slice = idx_sim[pos_sim:pos_sim + batch_size]
        sim_batch = sim_cl[sim_idx_slice]
        sim_params_batch = sim_params_all[sim_idx_slice]
        sim_aux_batch = None if sim_aux_cl is None else sim_aux_cl[sim_idx_slice]
        paired_on_batch = None if paired_on_cl is None else paired_on_cl[sim_idx_slice]
      if exp_batch.shape[0] < batch_size:
        pos_exp = 0
        idx_exp = rng.permutation(num_exp)
        exp_batch = exp_cl[idx_exp[pos_exp:pos_exp + batch_size]]
      pos_sim += batch_size
      pos_exp += batch_size
      sim_input = torch.from_numpy(sim_batch)
      real_exp = torch.from_numpy(exp_batch)
      sim_params = torch.from_numpy(sim_params_batch)
      q_aux_input = None if sim_aux_batch is None else torch.from_numpy(sim_aux_batch)
      paired_sim_on_input = None if paired_on_batch is None else torch.from_numpy(paired_on_batch)
      last_losses = model.train_step(
          sim_input,
          real_exp,
          sim_params,
          device,
          q_aux_input=q_aux_input,
          paired_sim_on=paired_sim_on_input,
      )

    if last_losses is not None:
      for k, v in last_losses.items():
        history[k].append(v)
      history['lr_G'].append(float(model.opt_G.param_groups[0]['lr']))
      history['lr_D_exp'].append(float(model.opt_D_exp.param_groups[0]['lr']))

    val_metrics = None
    is_new_best_total = False
    is_new_best_recon = False
    if has_val and ep % max(1, val_every) == 0:
      val_metrics = evaluate_reg_cyclegan_torch(
          model,
          val_sim_cl,
          val_sim_q_cl,
          val_exp_cl,
          val_sim_aux_cl,
          val_batch_size,
          device,
          paired_sim_on_data=val_paired_on_cl,
      )
      current_val_total = val_metrics['val_total']
      current_val_recon = val_metrics['val_recon_concentration_mae']
      if best_val_total is None or current_val_total < best_val_total:
        best_val_total = current_val_total
        is_new_best_total = True
      if best_val_recon_concentration_mae is None or current_val_recon < best_val_recon_concentration_mae:
        best_val_recon_concentration_mae = current_val_recon
        is_new_best_recon = True
    history['val_total'].append(None if val_metrics is None else float(val_metrics['val_total']))
    history['val_adv_exp'].append(None if val_metrics is None else float(val_metrics['val_adv_exp']))
    history['val_q_sup'].append(None if val_metrics is None else float(val_metrics['val_q_sup']))
    history['val_q_cycle'].append(None if val_metrics is None else float(val_metrics['val_q_cycle']))
    history['val_physics_sim'].append(None if val_metrics is None else float(val_metrics['val_physics_sim']))
    history['val_keep_exp'].append(None if val_metrics is None else float(val_metrics['val_keep_exp']))
    history['val_keep_roi_exp'].append(None if val_metrics is None else float(val_metrics['val_keep_roi_exp']))
    history['val_smooth_exp'].append(None if val_metrics is None else float(val_metrics['val_smooth_exp']))
    history['val_q_paired_sup'].append(None if val_metrics is None else float(val_metrics['val_q_paired_sup']))
    history['val_q_paired_cycle'].append(None if val_metrics is None else float(val_metrics['val_q_paired_cycle']))
    history['val_q_ensemble'].append(None if val_metrics is None else float(val_metrics['val_q_ensemble']))
    history['val_pred_concentration_mae'].append(
        None if val_metrics is None else float(val_metrics['val_pred_concentration_mae'])
    )
    history['val_recon_concentration_mae'].append(
        None if val_metrics is None else float(val_metrics['val_recon_concentration_mae'])
    )
    history['val_paired_pred_concentration_mae'].append(
        None
        if val_metrics is None or val_metrics.get('val_paired_pred_concentration_mae') is None
        else float(val_metrics['val_paired_pred_concentration_mae'])
    )
    history['val_paired_recon_concentration_mae'].append(
        None
        if val_metrics is None or val_metrics.get('val_paired_recon_concentration_mae') is None
        else float(val_metrics['val_paired_recon_concentration_mae'])
    )
    history['best_val_total'].append(None if best_val_total is None else float(best_val_total))
    history['best_val_recon_concentration_mae'].append(
        None if best_val_recon_concentration_mae is None else float(best_val_recon_concentration_mae)
    )

    if is_new_best_total and out_dir and val_metrics is not None:
      save_training_checkpoint(
          model,
          out_dir,
          filename=f'{checkpoint_prefix}_best_val_total.pt',
          epoch=ep,
          total_epochs=epochs,
          history=history,
          cfg=cfg,
          numpy_rng_state=rng.bit_generator.state,
          sched_G=sched_G,
          sched_D_exp=sched_D_exp,
      )
      save_best_report(
          out_dir,
          checkpoint_prefix,
          ep,
          val_metrics,
          filename=f'{checkpoint_prefix}_best_val_total_metrics.json',
          selection_metric='val_total',
      )

    if is_new_best_recon and out_dir and val_metrics is not None:
      save_training_checkpoint(
          model,
          out_dir,
          filename=f'{checkpoint_prefix}_best.pt',
          epoch=ep,
          total_epochs=epochs,
          history=history,
          cfg=cfg,
          numpy_rng_state=rng.bit_generator.state,
          sched_G=sched_G,
          sched_D_exp=sched_D_exp,
      )
      save_best_report(
          out_dir,
          checkpoint_prefix,
          ep,
          val_metrics,
          filename=f'{checkpoint_prefix}_best_metrics.json',
          selection_metric='val_recon_concentration_mae',
      )

    if out_dir and (ep % max(1, save_every) == 0 or ep == epochs):
      save_training_checkpoint(
          model,
          out_dir,
          filename=f'{checkpoint_prefix}_latest.pt',
          epoch=ep,
          total_epochs=epochs,
          history=history,
          cfg=cfg,
          numpy_rng_state=rng.bit_generator.state,
          sched_G=sched_G,
          sched_D_exp=sched_D_exp,
      )

    if verbose:
      msg = (
          f"Epoch {ep}/{epochs} - "
          f"G_total={history['G_total'][-1]:.4f} "
          f"adv_exp={history['adv_exp'][-1]:.4f} "
          f"q_sup={history['q_sup'][-1]:.4f} "
          f"q_cycle={history['q_cycle'][-1]:.4f} "
          f"keep_exp={history['keep_exp'][-1]:.4f} "
          f"keep_roi_exp={history['keep_roi_exp'][-1]:.4f} "
          f"smooth_exp={history['smooth_exp'][-1]:.4f} "
          f"D_exp={history['D_exp'][-1]:.4f}"
      )
      if val_metrics is not None:
        msg += (
            f" val={val_metrics['val_total']:.4f}"
            f" best_total={best_val_total:.4f}"
            f" val_keep_roi={val_metrics['val_keep_roi_exp']:.4f}"
            f" val_recon_mae={val_metrics['val_recon_concentration_mae']:.4f}"
            f" best_recon_mae={best_val_recon_concentration_mae:.4f}"
        )
      print(msg)

    if sched_G is not None:
      if isinstance(sched_G, ReduceLROnPlateau):
        sched_G.step(history['val_total'][-1] if history['val_total'][-1] is not None else history['G_total'][-1])
      else:
        sched_G.step()
    if sched_D_exp is not None:
      if isinstance(sched_D_exp, ReduceLROnPlateau):
        sched_D_exp.step(history['val_total'][-1] if history['val_total'][-1] is not None else history['D_exp'][-1])
      else:
        sched_D_exp.step()

  return model, history
