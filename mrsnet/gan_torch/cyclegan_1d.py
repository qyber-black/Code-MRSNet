# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

import math
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from mrsnet.gan_torch.image_pool import ImagePool
from mrsnet.gan_torch.lr_scheduler import build_scheduler

HISTORY_KEYS = [
    'G_total', 'G_sim_to_exp', 'G_exp_to_sim', 'G_noise', 'cycle_sim', 'cycle_exp', 'idt_exp', 'idt_sim',
    'keep_sim_to_exp', 'keep_roi_sim_to_exp', 'delta_smooth_sim_to_exp', 'delta_mag_sim_to_exp',
    'highpass_keep_sim_to_exp',
    'peak_integral_sim_to_exp', 'peak_position_sim_to_exp', 'baseline_smooth_sim_to_exp',
    'lowpass_keep_roi_sim_to_exp',
    'latent_div', 'latent_inv', 'latent_sub', 'latent_wmean', 'latent_wvar',
    'D_exp', 'D_sim', 'D_noise',
    'D_exp_real_score', 'D_exp_fake_score', 'D_exp_acc', 'D_sim_real_score', 'D_sim_fake_score', 'D_sim_acc',
    'D_noise_real_score', 'D_noise_fake_score', 'D_noise_acc',
    'lr_G', 'lr_D_exp', 'lr_D_sim', 'lr_D_noise',
    'val_total', 'val_cycle_sim', 'val_cycle_exp', 'val_idt_exp', 'val_idt_sim',
    'val_keep_sim_to_exp', 'val_keep_roi_sim_to_exp', 'val_delta_smooth_sim_to_exp', 'val_delta_mag_sim_to_exp',
    'val_highpass_keep_sim_to_exp',
    'val_peak_integral_sim_to_exp', 'val_peak_position_sim_to_exp', 'val_baseline_smooth_sim_to_exp',
    'val_lowpass_keep_roi_sim_to_exp',
    'val_D_exp', 'val_D_sim', 'val_D_noise',
    'val_D_exp_real_score', 'val_D_exp_fake_score', 'val_D_exp_acc',
    'val_D_sim_real_score', 'val_D_sim_fake_score', 'val_D_sim_acc',
    'val_D_noise_real_score', 'val_D_noise_fake_score', 'val_D_noise_acc',
    'val_d_healthy', 'best_val_total',
]


def _pad1d(ks: int) -> nn.Module:
  p = (ks - 1) // 2
  return nn.ReflectionPad1d(p) if p > 0 else nn.Identity()


def _conv1d(in_c: int, out_c: int, ks: int, stride: int = 1, norm: bool = True, act: Optional[str] = None) -> nn.Sequential:
  layers = []
  layers.append(_pad1d(ks))
  layers.append(nn.Conv1d(in_c, out_c, kernel_size=ks, stride=stride, padding=0, bias=not norm))
  if norm:
    layers.append(nn.InstanceNorm1d(out_c, affine=False, track_running_stats=False))
  if act:
    if act == 'relu':
      layers.append(nn.ReLU(inplace=True))
    elif act == 'lrelu':
      layers.append(nn.LeakyReLU(0.2, inplace=True))
    elif act == 'tanh':
      layers.append(nn.Tanh())
    else:
      layers.append(getattr(nn, act)())
  return nn.Sequential(*layers)


def _as_cl(x: np.ndarray) -> np.ndarray:
  x = np.asarray(x)
  if x.ndim != 3:
    raise ValueError('Expected shape (N, 2, L) or (N, L, 2)')
  if x.shape[1] != 2 and x.shape[2] == 2:
    x = np.transpose(x, (0, 2, 1))
  return x.astype(np.float32)


class ResnetBlock1D(nn.Module):
  def __init__(self, dim: int, ks: int = 3):
    super().__init__()
    self.c1 = _conv1d(dim, dim, ks, 1, norm=True, act='relu')
    self.c2 = _conv1d(dim, dim, ks, 1, norm=True, act=None)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y = self.c1(x)
    y = self.c2(y)
    return F.relu(x + y, inplace=True)


class ResnetGenerator1D(nn.Module):
  def __init__(self, in_c: int, out_c: int, n_blocks: int = 6, base: int = 64):
    super().__init__()
    model = []
    # c7s1-64, d128, d256
    model += [_conv1d(in_c, base, 7, 1, norm=True, act='relu')]
    model += [_conv1d(base, base * 2, 3, 2, norm=True, act='relu')]
    model += [_conv1d(base * 2, base * 4, 3, 2, norm=True, act='relu')]
    # res blocks
    for _ in range(n_blocks):
      model += [ResnetBlock1D(base * 4)]
    # upsample + conv
    model += [nn.Upsample(scale_factor=2, mode='nearest'), _conv1d(base * 4, base * 2, 3, 1, norm=True, act='relu')]
    model += [nn.Upsample(scale_factor=2, mode='nearest'), _conv1d(base * 2, base, 3, 1, norm=True, act='relu')]
    model += [_conv1d(base, out_c, 7, 1, norm=False, act='tanh')]
    self.net = nn.Sequential(*model)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(x)


class LatentFiLMGenerator1D(nn.Module):
  """ResnetGenerator1D backbone whose latent code z modulates the features by FiLM.

  Why not concat z as constant channels (NoiseConditionedGenerator1D): every conv is followed
  by InstanceNorm1d(affine=False), which subtracts the per-channel mean along L, so a constant
  channel is annihilated at the first layer (measured 2026-09-03: d_z/d_real = 0.00 after
  500 ep even with the div loss on). Here z -> per-site (gamma, beta) applied AFTER each
  residual block and after each decoder conv, i.e. after the norm, so it survives.
  forward(content, cond): cond is (B, dz) or (B, dz, L) (constant along L; only [..., 0] used).
  """
  def __init__(self, content_c: int, latent_dim: int, out_c: int, n_blocks: int = 6, base: int = 64):
    super().__init__()
    self.latent_dim = int(latent_dim)
    self.enc = nn.Sequential(_conv1d(content_c, base, 7, 1, norm=True, act='relu'),
                             _conv1d(base, base * 2, 3, 2, norm=True, act='relu'),
                             _conv1d(base * 2, base * 4, 3, 2, norm=True, act='relu'))
    self.blocks = nn.ModuleList([ResnetBlock1D(base * 4) for _ in range(n_blocks)])
    self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), _conv1d(base * 4, base * 2, 3, 1, norm=True, act='relu'))
    self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), _conv1d(base * 2, base, 3, 1, norm=True, act='relu'))
    self.out = _conv1d(base, out_c, 7, 1, norm=False, act='tanh')
    self.site_dims = [base * 4] * n_blocks + [base * 2, base]
    self.film = nn.Sequential(nn.Linear(self.latent_dim, 128), nn.ReLU(inplace=True),
                              nn.Linear(128, 2 * sum(self.site_dims)))
    with torch.no_grad():                       # small but non-zero: z acts from step 0
      self.film[-1].weight.mul_(0.1)
      self.film[-1].bias.zero_()

  def forward(self, content: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
    if cond is None:
      cond = torch.zeros(content.shape[0], self.latent_dim, device=content.device, dtype=content.dtype)
    if cond.dim() == 3:
      cond = cond[..., 0]
    if cond.shape[0] != content.shape[0]:
      cond = cond.expand(content.shape[0], -1)
    gb = self.film(cond)                                                  # (B, 2*sum)
    gammas, betas = [], []
    off = 0
    for d in self.site_dims:
      gammas.append(gb[:, off:off + d].unsqueeze(-1)); off += d
    for d in self.site_dims:
      betas.append(gb[:, off:off + d].unsqueeze(-1)); off += d
    h = self.enc(content)
    i = 0
    for blk in self.blocks:
      h = blk(h) * (1.0 + gammas[i]) + betas[i]; i += 1
    h = self.up1(h) * (1.0 + gammas[i]) + betas[i]; i += 1
    h = self.up2(h) * (1.0 + gammas[i]) + betas[i]
    return self.out(h)


class NoiseConditionedGenerator1D(nn.Module):
  """G that takes both content (sim) and a noise reference, concats them as input.

  Used to give G_sim_to_exp access to real noise samples so it doesn't have to
  invent realistic high-freq noise from scratch.
  """
  def __init__(self, content_c: int, cond_c: int, out_c: int, n_blocks: int = 6, base: int = 64):
    super().__init__()
    self.content_c = int(content_c)
    self.cond_c = int(cond_c)
    self.backbone = ResnetGenerator1D(self.content_c + self.cond_c, out_c, n_blocks=n_blocks, base=base)

  def forward(self, content: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
    if cond is None:
      cond = torch.zeros(content.shape[0], self.cond_c, content.shape[-1], device=content.device, dtype=content.dtype)
    elif cond.shape[0] != content.shape[0]:
      # broadcast a single cond sample across batch if needed
      cond = cond.expand(content.shape[0], -1, -1)
    x = torch.cat([content, cond], dim=1)
    return self.backbone(x)


class ResidualGenerator1D(nn.Module):
  def __init__(
      self,
      in_c: int,
      out_c: int,
      n_blocks: int = 6,
      base: int = 64,
      delta_scale: float = 0.25,
      zero_init: bool = True,
  ):
    super().__init__()
    if in_c != out_c:
      raise ValueError('ResidualGenerator1D requires in_c == out_c')
    if float(delta_scale) <= 0.0:
      raise ValueError('residual delta_scale must be > 0')
    self.delta_scale = float(delta_scale)
    self.delta_net = ResnetGenerator1D(in_c, out_c, n_blocks=n_blocks, base=base)
    if zero_init:
      self._zero_init_last_conv()

  def _zero_init_last_conv(self) -> None:
    for module in reversed(list(self.delta_net.modules())):
      if isinstance(module, nn.Conv1d):
        nn.init.zeros_(module.weight)
        if module.bias is not None:
          nn.init.zeros_(module.bias)
        return

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + self.delta_scale * self.delta_net(x)


class FCAEGenerator1D(nn.Module):
  """Fully-connected autoencoder as a drop-in G_sim_to_exp.

  Flattens the (channels x length) spectrum, encodes through FC layers to a
  bottleneck, and decodes back. Output activation matches ResnetGenerator1D
  (tanh). Length is fixed at construction (needed to size the FC layers).
  """
  def __init__(self, in_c: int, out_c: int, length: int, bottleneck: int = 128,
               hidden: tuple = (1024, 256)):
    super().__init__()
    self.in_c = int(in_c)
    self.out_c = int(out_c)
    self.length = int(length)
    in_dim = self.in_c * self.length
    out_dim = self.out_c * self.length
    h1, h2 = int(hidden[0]), int(hidden[1])
    self.encoder = nn.Sequential(
        nn.Linear(in_dim, h1), nn.ReLU(inplace=True),
        nn.Linear(h1, h2), nn.ReLU(inplace=True),
        nn.Linear(h2, int(bottleneck)),
    )
    self.decoder = nn.Sequential(
        nn.Linear(int(bottleneck), h2), nn.ReLU(inplace=True),
        nn.Linear(h2, h1), nn.ReLU(inplace=True),
        nn.Linear(h1, out_dim),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    b = x.shape[0]
    z = self.encoder(x.reshape(b, -1))
    out = self.decoder(z)
    return torch.tanh(out).reshape(b, self.out_c, self.length)


class NLayerDiscriminator1D(nn.Module):
  def __init__(self, in_c: int, base: int = 64, n_layers: int = 3,
               spectral_norm: bool = False, use_norm: bool = True):
    super().__init__()
    kw = 4
    # InstanceNorm rescales by a data-dependent per-instance std, which voids the
    # Lipschitz bound spectral norm is meant to impose; use_norm=False gives the
    # canonical SN-GAN discriminator (no normalisation layers, bias restored).
    sn = nn.utils.spectral_norm if spectral_norm else (lambda m: m)
    norm = nn.InstanceNorm1d if use_norm else (lambda c: nn.Identity())
    bias = not use_norm
    sequence = [
        _pad1d(kw), sn(nn.Conv1d(in_c, base, kw, 2, padding=0)), nn.LeakyReLU(0.2, inplace=True)
    ]
    nf = base
    for n in range(1, n_layers):
      nf_prev = nf
      nf = min(base * (2 ** n), 512)
      sequence += [
          _pad1d(kw), sn(nn.Conv1d(nf_prev, nf, kw, 2, padding=0, bias=bias)), norm(nf), nn.LeakyReLU(0.2, inplace=True)
      ]
    nf_prev = nf
    nf = min(nf * 2, 512)
    sequence += [
        _pad1d(kw), sn(nn.Conv1d(nf_prev, nf, kw, 1, padding=0, bias=bias)), norm(nf), nn.LeakyReLU(0.2, inplace=True)
    ]
    sequence += [_pad1d(kw), sn(nn.Conv1d(nf, 1, kw, 1, padding=0))]
    self.net = nn.Sequential(*sequence)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(x)


@dataclass
class CycleGANConfig:
  in_channels: int = 2
  out_channels: int = 2
  g_base: int = 64
  d_base: int = 64
  d_spectral_norm: bool = False  # Lipschitz-regularised "stable strong D" (SN-GAN)
  d_no_norm: bool = False        # drop InstanceNorm in D; pair with d_spectral_norm for canonical SN-GAN
  g_blocks: int = 6
  gan_mode: str = 'lsgan'  # 'lsgan' | 'vanilla'
  lambda_cycle: float = 10.0
  lambda_cycle_exp: float = -1.0  # <0 means use lambda_cycle; >=0 overrides for cycle_exp only
  detach_cycle_exp: bool = False   # stop G_exp_to_sim gradient through cycle_exp
  lambda_identity: float = 0.0
  lr: float = 2e-4
  lr_G: Optional[float] = None
  lr_D_exp: Optional[float] = None
  lr_D_sim: Optional[float] = None
  lr_D_noise: Optional[float] = None
  beta1: float = 0.5
  beta2: float = 0.999
  pool_size: int = 0
  exp_discriminator_view: str = 'full'
  exp_residual_projection_path: str = ''
  exp_disc_smooth_kernel: int = 33
  residual_sim_to_exp: bool = False
  residual_delta_scale: float = 0.25
  g_sim_to_exp_arch: str = 'resnet'  # 'resnet' | 'fcae'
  fcae_bottleneck: int = 128
  fcae_length: int = 2048
  fcae_pretrained_path: str = ''  # optional pretrain_FCAE.py bundle to init G_sim_to_exp
  g_sim_to_exp_noise_cond: bool = False
  noise_cond_kernel: int = 33
  # R-next (2026-09-03): independent per-sample latent z ~ N(0, I) fed to G_sim_to_exp so
  # per-sample non-ROI shape diversity has a source other than the SIM content. 0 = off.
  # inject: 'film' = z -> per-channel (gamma, beta) after each residual block / decoder conv
  # (LatentFiLMGenerator1D); 'concat' = z as constant channels (FALSIFIED 09-03: InstanceNorm
  # annihilates constant channels, d_z/d_real = 0.00; kept only to reproduce that record).
  g_sim_to_exp_latent_dim: int = 0
  g_sim_to_exp_latent_inject: str = 'film'
  # Latent regularisers on the smooth (lowpass) non-ROI residual delta = G(sim, z) - sim:
  #   div: |E|delta(x,z1)-delta(x,z2)| - d_real| / d_real   (z-driven diversity = real pairwise)
  #   inv: E|delta(x,z)-delta(x',z)| / d_real               (smooth non-ROI shape is z-only)
  #   sub: out-of-real-subspace energy fraction of delta - EMA(delta)  (top-k real residual PCs)
  lambda_latent_div: float = 0.0
  lambda_latent_inv: float = 0.0
  lambda_latent_sub: float = 0.0
  latent_sub_k: int = 11
  latent_smooth_kernel: int = 9
  # Whitened first-moment term on the RAW non-ROI output (2026-09-04, R-next+1): the residual
  # linear C2ST of z16 lives in many small systematic mean offsets along the LOW-variance real
  # PCs (PC>20; runs.md (run_standard_panel) addendum 09-04), invisible to D in raw coordinates.
  #   wmean: mean_j (((m_fake - mu_real) . v_j) / sd_j)^2 over the top-k real non-ROI PCs,
  #   m_fake = EMA of the fake non-ROI mean (value) with gradient alpha * batch mean. Does not
  #   need z; the EMA keeps the variance-shrinking term (Var/B) out of the objective.
  #   k = 0 uses every real PC (n_real - 1). latent_wmean_null > 0 adds the component of
  #   m_fake - mu_real OUTSIDE the real span as one extra whitened coordinate scaled by the
  #   smallest kept sd (runs.md (run_wmean) 09-04: with k=100 the offsets migrated to PC>100 / outside).
  lambda_latent_wmean: float = 0.0
  latent_wmean_k: int = 100
  latent_wmean_ema: float = 0.05
  latent_wmean_null: float = 0.0
  # Second-moment sibling (2026-09-05): the per-PC second moment of the fake non-ROI output
  # about mu_real in the same whitened coordinates (EMA value, alpha * batch gradient) is
  # pulled onto 1 (= the real per-PC variance). runs.md (run_wmean): after the first moment is
  # matched the residual C2ST / recall deficit is the fake being NARROWER than real per PC.
  #   wvar: mean_j (log s_j)^2, s_j = EMA_i(((x_i - mu_real) . v_j) / sd_j)^2 over the same k PCs.
  #   (log ratio, not (s-1)^2: on the tail PCs (sd 0.003) an untrained G has s ~ 1e5 and the
  #   squared form diverged at ep1, see FAILED_RUNS 2026-09-05; log is scale-symmetric.)
  lambda_latent_wvar: float = 0.0
  roi_noise_inject: bool = False
  roi_noise_alpha: float = 0.5
  roi_noise_kernel: int = 33
  nonroi_noise_alpha: float = 0.0
  nonroi_noise_kernel: int = 33
  nonroi_baseline_anchor: bool = False  # non-ROI = sim + (b_i - mean_sim) paste + G residual
  lambda_keep: float = 0.0
  lambda_keep_roi: float = 0.0
  keep_roi_ppm_low: float = -3.2
  keep_roi_ppm_high: float = -2.8
  lambda_delta_smooth: float = 0.0
  lambda_delta_mag: float = 0.0
  keep_roi_ppm_ranges: str = ''
  lambda_highpass_keep: float = 0.0
  highpass_keep_smooth_kernel: int = 33
  lambda_peak_integral: float = 0.0
  lambda_peak_position: float = 0.0
  peak_position_softmax_tau: float = 0.1
  lambda_baseline_smooth: float = 0.0
  baseline_ppm_ranges: str = ''
  baseline_target_rms: float = 0.02
  baseline_rms_factor: float = 1.5
  lambda_lowpass_keep_roi: float = 0.0
  lowpass_keep_smooth_kernel: int = 33
  lambda_adv: float = 1.0
  lambda_adv_exp_to_sim: float = -1.0  # <0 = inherit lambda_adv; set independently to isolate the reverse adversarial term
  lambda_noise_adv: float = 0.0
  noise_disc_kernel: int = 33
  noise_disc_patch_len: int = 0
  noise_disc_patches: int = 1
  noise_disc_patch_normalize: bool = False
  noise_disc_patch_fixed_seed: int = -1
  g_steps: int = 1
  # Curriculum on the G/D update ratio. g_steps_start < 0 disables it and g_steps is a
  # constant, exactly as before. Otherwise the generator gets g_steps_start updates per
  # discriminator update for the first g_steps_warmup_epochs epochs, then g_steps for the
  # rest, so the generator is trained ahead and the discriminator catches up later.
  g_steps_start: int = -1
  g_steps_warmup_epochs: int = 0
  best_min_D_exp: float = 0.0
  best_min_D_sim: float = 0.10
  best_max_D_exp: float = 1.0
  best_max_D_sim: float = 1.0
  lr_policy: str = 'warmup_cosine'
  lr_warmup_epochs: int = 2
  lr_decay_start_epoch: int = -1
  min_lr_scale: float = 0.1
  lr_step_size: int = 10
  lr_step_gamma: float = 0.5


class GANLoss(nn.Module):
  def __init__(self, mode: str = 'lsgan'):
    super().__init__()
    self.mode = mode
    if mode == 'lsgan':
      self.loss = nn.MSELoss()
    elif mode == 'vanilla':
      self.loss = nn.BCEWithLogitsLoss()
    else:
      raise ValueError('GANLoss mode must be lsgan or vanilla')

  def forward(self, pred: torch.Tensor, target_is_real: bool) -> torch.Tensor:
    target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
    return self.loss(pred, target)


def _disc_stats(pred_real: torch.Tensor, pred_fake: torch.Tensor, mode: str) -> Dict[str, float]:
  threshold = 0.0 if mode == 'vanilla' else 0.5
  real_ok = (pred_real.detach() >= threshold).float().mean()
  fake_ok = (pred_fake.detach() < threshold).float().mean()
  return {
      'real_score': float(pred_real.detach().mean().item()),
      'fake_score': float(pred_fake.detach().mean().item()),
      'acc': float((0.5 * (real_ok + fake_ok)).item()),
  }


class CycleGANTorch(nn.Module):
  def __init__(self, cfg: CycleGANConfig):
    super().__init__()
    self.cfg = cfg
    if cfg.exp_discriminator_view not in ('full', 'highpass', 'roi_mask', 'basis_residual_patch'):
      raise ValueError(
          'exp_discriminator_view must be full, highpass, roi_mask, or basis_residual_patch'
      )
    if cfg.exp_discriminator_view == 'highpass':
      if int(cfg.exp_disc_smooth_kernel) < 3 or int(cfg.exp_disc_smooth_kernel) % 2 == 0:
        raise ValueError('exp_disc_smooth_kernel must be an odd integer >= 3')
    if cfg.exp_discriminator_view == 'basis_residual_patch':
      if not str(cfg.exp_residual_projection_path):
        raise ValueError('basis_residual_patch requires exp_residual_projection_path')
      if int(cfg.noise_disc_kernel) != 33 or int(cfg.noise_disc_patch_len) != 128:
        raise ValueError('basis_residual_patch requires kernel=33 and patch_len=128')
      if int(cfg.noise_disc_patches) != 1 or not bool(cfg.noise_disc_patch_normalize):
        raise ValueError(
            'basis_residual_patch requires one patch and noise_disc_patch_normalize=True'
        )
      roi_spec = ''.join(str(cfg.keep_roi_ppm_ranges).split())
      if roi_spec != '3.95:3.65,3.35:2.85,2.55:1.80':
        raise ValueError(
            'basis_residual_patch requires keep_roi_ppm_ranges='
            '3.95:3.65,3.35:2.85,2.55:1.80'
        )
    if bool(cfg.residual_sim_to_exp) and cfg.in_channels != cfg.out_channels:
      raise ValueError('residual_sim_to_exp requires in_channels == out_channels')
    if int(cfg.g_steps) < 1:
      raise ValueError('g_steps must be >= 1')
    if cfg.best_min_D_exp < 0.0 or cfg.best_min_D_sim < 0.0:
      raise ValueError('best minimum D losses must be >= 0')
    if cfg.best_max_D_exp < cfg.best_min_D_exp or cfg.best_max_D_sim < cfg.best_min_D_sim:
      raise ValueError('best maximum D losses must be >= corresponding minimum D losses')
    for name in (
        'lambda_keep', 'lambda_keep_roi', 'lambda_delta_smooth', 'lambda_delta_mag',
        'lambda_highpass_keep', 'lambda_peak_integral', 'lambda_peak_position',
        'lambda_baseline_smooth', 'lambda_lowpass_keep_roi',
    ):
      if float(getattr(cfg, name)) < 0.0:
        raise ValueError(f'{name} must be >= 0')
    if int(cfg.lowpass_keep_smooth_kernel) < 3 or int(cfg.lowpass_keep_smooth_kernel) % 2 == 0:
      raise ValueError('lowpass_keep_smooth_kernel must be an odd integer >= 3')
    if float(cfg.lambda_noise_adv) < 0.0:
      raise ValueError('lambda_noise_adv must be >= 0')
    if int(cfg.noise_disc_kernel) < 3 or int(cfg.noise_disc_kernel) % 2 == 0:
      raise ValueError('noise_disc_kernel must be an odd integer >= 3')
    if int(cfg.noise_disc_patch_len) < 0:
      raise ValueError('noise_disc_patch_len must be >= 0; 0 disables patch sampling')
    if int(cfg.noise_disc_patches) < 1:
      raise ValueError('noise_disc_patches must be >= 1')
    if bool(cfg.roi_noise_inject):
      if int(cfg.roi_noise_kernel) < 3 or int(cfg.roi_noise_kernel) % 2 == 0:
        raise ValueError('roi_noise_kernel must be an odd integer >= 3')
      if int(cfg.nonroi_noise_kernel) < 3 or int(cfg.nonroi_noise_kernel) % 2 == 0:
        raise ValueError('nonroi_noise_kernel must be an odd integer >= 3')
      if float(cfg.roi_noise_alpha) < 0.0:
        raise ValueError('roi_noise_alpha must be >= 0')
      if float(cfg.nonroi_noise_alpha) < 0.0:
        raise ValueError('nonroi_noise_alpha must be >= 0')
    if float(cfg.peak_position_softmax_tau) <= 0.0:
      raise ValueError('peak_position_softmax_tau must be > 0')
    if float(cfg.baseline_target_rms) <= 0.0 or float(cfg.baseline_rms_factor) <= 0.0:
      raise ValueError('baseline_target_rms and baseline_rms_factor must be > 0')
    if float(cfg.lambda_cycle) < 0.0:
      raise ValueError('lambda_cycle must be >= 0')
    if float(cfg.lambda_cycle_exp) != -1.0 and float(cfg.lambda_cycle_exp) < 0.0:
      raise ValueError('lambda_cycle_exp must be -1 (use lambda_cycle) or >= 0')
    if int(cfg.highpass_keep_smooth_kernel) < 3 or int(cfg.highpass_keep_smooth_kernel) % 2 == 0:
      raise ValueError('highpass_keep_smooth_kernel must be an odd integer >= 3')
    # Domain A = simulation, domain B = experiment.
    if bool(cfg.g_sim_to_exp_noise_cond) and bool(cfg.residual_sim_to_exp):
      raise ValueError('g_sim_to_exp_noise_cond and residual_sim_to_exp are mutually exclusive')
    self.noise_cond_enabled = bool(cfg.g_sim_to_exp_noise_cond)
    self.latent_dim = int(getattr(cfg, 'g_sim_to_exp_latent_dim', 0))
    if self.latent_dim < 0:
      raise ValueError('g_sim_to_exp_latent_dim must be >= 0')
    if self.latent_dim > 0 and (self.noise_cond_enabled or bool(cfg.residual_sim_to_exp)
                                or str(getattr(cfg, 'g_sim_to_exp_arch', 'resnet')) == 'fcae'):
      raise ValueError('g_sim_to_exp_latent_dim is incompatible with noise_cond / residual_sim_to_exp / fcae')
    for name in ('lambda_latent_div', 'lambda_latent_inv', 'lambda_latent_sub'):
      if float(getattr(cfg, name, 0.0)) < 0.0:
        raise ValueError(f'{name} must be >= 0')
      if float(getattr(cfg, name, 0.0)) > 0.0 and self.latent_dim <= 0:
        raise ValueError(f'{name} requires g_sim_to_exp_latent_dim > 0')
    if int(getattr(cfg, 'latent_smooth_kernel', 9)) < 3 or int(getattr(cfg, 'latent_smooth_kernel', 9)) % 2 == 0:
      raise ValueError('latent_smooth_kernel must be an odd integer >= 3')
    if float(getattr(cfg, 'lambda_latent_wmean', 0.0)) < 0.0:
      raise ValueError('lambda_latent_wmean must be >= 0')
    if int(getattr(cfg, 'latent_wmean_k', 100)) < 0:
      raise ValueError('latent_wmean_k must be >= 0 (0 = all real PCs)')
    if float(getattr(cfg, 'latent_wmean_null', 0.0)) < 0.0:
      raise ValueError('latent_wmean_null must be >= 0')
    if float(getattr(cfg, 'lambda_latent_wvar', 0.0)) < 0.0:
      raise ValueError('lambda_latent_wvar must be >= 0')
    if not (0.0 < float(getattr(cfg, 'latent_wmean_ema', 0.05)) <= 1.0):
      raise ValueError('latent_wmean_ema must be in (0, 1]')
    if str(getattr(cfg, 'g_sim_to_exp_arch', 'resnet')) == 'fcae':
      if bool(cfg.residual_sim_to_exp) or self.noise_cond_enabled:
        raise ValueError('g_sim_to_exp_arch=fcae is incompatible with residual_sim_to_exp / g_sim_to_exp_noise_cond')
      self.G_sim_to_exp = FCAEGenerator1D(
          cfg.in_channels, cfg.out_channels,
          length=int(cfg.fcae_length), bottleneck=int(cfg.fcae_bottleneck),
      )
      pre_path = str(getattr(cfg, 'fcae_pretrained_path', '') or '')
      if pre_path:
        bundle = torch.load(pre_path, map_location='cpu')
        sd = bundle.get('state_dict', bundle) if isinstance(bundle, dict) else bundle
        # strict=True: a shape/name mismatch means the pretrain arch diverged from
        # FCAEGenerator1D — fail loudly rather than silently fall back to random init.
        self.G_sim_to_exp.load_state_dict(sd, strict=True)
        print(f'[CycleGANTorch] initialised FC-AE G_sim_to_exp from {pre_path}')
    elif bool(cfg.residual_sim_to_exp):
      self.G_sim_to_exp = ResidualGenerator1D(
          cfg.in_channels,
          cfg.out_channels,
          n_blocks=cfg.g_blocks,
          base=cfg.g_base,
          delta_scale=cfg.residual_delta_scale,
          zero_init=True,
      )
    elif self.noise_cond_enabled:
      self.G_sim_to_exp = NoiseConditionedGenerator1D(
          cfg.in_channels, cfg.in_channels, cfg.out_channels,
          n_blocks=cfg.g_blocks, base=cfg.g_base,
      )
    elif self.latent_dim > 0:
      inject = str(getattr(cfg, 'g_sim_to_exp_latent_inject', 'film'))
      if inject == 'film':
        self.G_sim_to_exp = LatentFiLMGenerator1D(
            cfg.in_channels, self.latent_dim, cfg.out_channels,
            n_blocks=cfg.g_blocks, base=cfg.g_base,
        )
      elif inject == 'concat':
        self.G_sim_to_exp = NoiseConditionedGenerator1D(
            cfg.in_channels, self.latent_dim, cfg.out_channels,
            n_blocks=cfg.g_blocks, base=cfg.g_base,
        )
      else:
        raise ValueError('g_sim_to_exp_latent_inject must be film or concat')
    else:
      self.G_sim_to_exp = ResnetGenerator1D(cfg.in_channels, cfg.out_channels, n_blocks=cfg.g_blocks, base=cfg.g_base)
    self.G_exp_to_sim = ResnetGenerator1D(cfg.in_channels, cfg.out_channels, n_blocks=cfg.g_blocks, base=cfg.g_base)
    d_kw = dict(spectral_norm=bool(cfg.d_spectral_norm), use_norm=not bool(cfg.d_no_norm))
    self.D_exp = NLayerDiscriminator1D(cfg.out_channels, base=cfg.d_base, **d_kw)
    self.D_sim = NLayerDiscriminator1D(cfg.in_channels, base=cfg.d_base, **d_kw)
    self.D_noise = NLayerDiscriminator1D(cfg.out_channels, base=cfg.d_base, **d_kw)
    residual_rows = int(cfg.out_channels) * int(cfg.fcae_length)
    if cfg.exp_discriminator_view == 'basis_residual_patch':
      with np.load(str(cfg.exp_residual_projection_path)) as projection:
        required = {
            'span', 'sigmas', 'shifts', 'shift_center_bins', 'metabolites',
            'highpass_kernel', 'patch_len',
        }
        missing = required.difference(projection.files)
        if missing:
          raise ValueError(
              f'residual projection NPZ missing keys: {sorted(missing)}'
          )
        residual_span = np.asarray(projection['span'], dtype=np.float32)
        metadata_ok = (
            residual_span.shape == (residual_rows, 94)
            and np.array_equal(projection['sigmas'], [7.0, 10.0, 16.0])
            and np.array_equal(projection['shifts'], [-4.0, 0.0, 8.0])
            and float(projection['shift_center_bins']) == 4.0
            and list(projection['metabolites'].astype(str))
            == ['Cr', 'GABA', 'Gln', 'Glu', 'NAA']
            and int(projection['highpass_kernel']) == 33
            and int(projection['patch_len']) == 128
        )
      if not metadata_ok:
        raise ValueError('residual projection NPZ does not match the audited candidate')
      if not np.isfinite(residual_span).all():
        raise ValueError('residual projection span must be finite')
      gram = residual_span.T @ residual_span
      if not np.allclose(gram, np.eye(residual_span.shape[1]), atol=1e-4):
        raise ValueError('residual projection span columns must be orthonormal')
    else:
      residual_span = np.zeros((residual_rows, 0), dtype=np.float32)
    self.register_buffer(
        'exp_residual_span', torch.from_numpy(residual_span), persistent=False
    )

    # Per-sample non-ROI baseline anchoring (nonroi_baseline_anchor): mean(sim)
    # over the training set, used to build fake_nonroi = sim + (b_i - mean_sim)
    # + G-residual. Set once from the training data via set_nonroi_baseline_mean();
    # persisted in the checkpoint so export can reuse the exact same reference.
    self.register_buffer(
        'nonroi_baseline_mean',
        torch.zeros(int(cfg.in_channels), int(cfg.fcae_length)),
        persistent=True,
    )
    self._nonroi_baseline_mean_set = False

    # Latent-regulariser targets, set once from the real training pool via
    # set_latent_targets(): d_real = mean pairwise L1 distance of smooth non-ROI shape
    # between two real spectra; latent_sub_basis = top-k PCs of the real smooth non-ROI
    # residuals (rows, flattened (C*L)); latent_delta_ema = running mean of the smooth
    # non-ROI delta so the sub term acts on per-sample deviations, not the mean template.
    self.register_buffer('latent_d_real', torch.zeros(()), persistent=True)
    self.register_buffer(
        'latent_sub_basis',
        torch.zeros(max(1, int(getattr(cfg, 'latent_sub_k', 11))), int(cfg.in_channels) * int(cfg.fcae_length)),
        persistent=True,
    )
    self.register_buffer('latent_delta_ema', torch.zeros(int(cfg.in_channels), int(cfg.fcae_length)), persistent=True)
    self.register_buffer('latent_delta_ema_init', torch.zeros((), dtype=torch.bool), persistent=True)
    # Whitened first-moment targets (raw non-ROI, no smoothing): mu_real (C, L), top-k real
    # PCs (k, C*L) with 1/sd per PC, and the EMA of the fake non-ROI mean.
    _kw = max(1, int(getattr(cfg, 'latent_wmean_k', 100)))
    self.register_buffer('latent_wmean_mu', torch.zeros(int(cfg.in_channels), int(cfg.fcae_length)), persistent=True)
    self.register_buffer('latent_wmean_basis', torch.zeros(_kw, int(cfg.in_channels) * int(cfg.fcae_length)), persistent=True)
    self.register_buffer('latent_wmean_inv_sd', torch.zeros(_kw), persistent=True)
    self.register_buffer('latent_wmean_sd_last', torch.ones(()), persistent=True)
    self.register_buffer('latent_wvar_fake_ema', torch.ones(_kw), persistent=True)
    self.register_buffer('latent_wvar_ema_init', torch.zeros((), dtype=torch.bool), persistent=True)
    self.register_buffer('latent_wmean_fake_ema', torch.zeros(int(cfg.in_channels), int(cfg.fcae_length)), persistent=True)
    self.register_buffer('latent_wmean_ema_init', torch.zeros((), dtype=torch.bool), persistent=True)
    self._latent_targets_set = False

    self.gan_loss = GANLoss(cfg.gan_mode)
    self.l1 = nn.L1Loss()
    self.fake_sim_pool = ImagePool(cfg.pool_size)
    self.fake_exp_pool = ImagePool(cfg.pool_size)
    lr_G = cfg.lr if cfg.lr_G is None else cfg.lr_G
    lr_D_exp = cfg.lr if cfg.lr_D_exp is None else cfg.lr_D_exp
    lr_D_sim = cfg.lr if cfg.lr_D_sim is None else cfg.lr_D_sim
    lr_D_noise = lr_D_exp if cfg.lr_D_noise is None else cfg.lr_D_noise

    self.opt_G = torch.optim.Adam(
        list(self.G_sim_to_exp.parameters()) + list(self.G_exp_to_sim.parameters()), lr=lr_G, betas=(cfg.beta1, cfg.beta2)
    )
    self.opt_D_exp = torch.optim.Adam(self.D_exp.parameters(), lr=lr_D_exp, betas=(cfg.beta1, cfg.beta2))
    self.opt_D_sim = torch.optim.Adam(self.D_sim.parameters(), lr=lr_D_sim, betas=(cfg.beta1, cfg.beta2))
    self.opt_D_noise = torch.optim.Adam(self.D_noise.parameters(), lr=lr_D_noise, betas=(cfg.beta1, cfg.beta2))

  def set_nonroi_baseline_mean(self, mean_sim: torch.Tensor) -> None:
    """Store mean(sim) (shape (C, L)) for nonroi_baseline_anchor construction."""
    t = torch.as_tensor(mean_sim, dtype=self.nonroi_baseline_mean.dtype)
    if tuple(t.shape) != tuple(self.nonroi_baseline_mean.shape):
      # Length/channel mismatch vs the fcae_length default: re-register at the true size.
      self.register_buffer('nonroi_baseline_mean', t.to(self.nonroi_baseline_mean.device), persistent=True)
    else:
      self.nonroi_baseline_mean.copy_(t.to(self.nonroi_baseline_mean.device))
    self._nonroi_baseline_mean_set = True

  # ---- R-next latent machinery -------------------------------------------------------
  def latent_losses_enabled(self) -> bool:
    z_terms = self.latent_dim > 0 and any(
        float(getattr(self.cfg, n, 0.0)) > 0.0
        for n in ('lambda_latent_div', 'lambda_latent_inv', 'lambda_latent_sub'))
    return z_terms or self.wmean_enabled() or self.wvar_enabled()

  def wvar_enabled(self) -> bool:
    return float(getattr(self.cfg, 'lambda_latent_wvar', 0.0)) > 0.0

  def wmean_enabled(self) -> bool:
    """The whitened first-moment term needs no z (usable on a deterministic G)."""
    return float(getattr(self.cfg, 'lambda_latent_wmean', 0.0)) > 0.0

  def _raw_nonroi(self, x: torch.Tensor) -> torch.Tensor:
    return x * (~self._roi_mask(x.shape[-1], x.device)).to(x.dtype)

  def _wmean_offsets(self, m: torch.Tensor) -> torch.Tensor:
    """Whitened per-PC offsets of a (C, L) non-ROI mean vs mu_real: ((m - mu) . v_j) / sd_j, (k,)."""
    d = (m - self.latent_wmean_mu).flatten()
    return (self.latent_wmean_basis @ d) * self.latent_wmean_inv_sd

  def _wmean_scores(self, x: torch.Tensor) -> torch.Tensor:
    """Whitened per-sample PC scores of (B, C, L) non-ROI spectra vs mu_real, (B, k)."""
    d = (x - self.latent_wmean_mu.unsqueeze(0)).flatten(1)
    return (d @ self.latent_wmean_basis.t()) * self.latent_wmean_inv_sd

  def _wmean_null(self, m: torch.Tensor) -> torch.Tensor:
    """Norm of the offset outside the kept real span, scaled by the smallest kept sd (scalar)."""
    d = (m - self.latent_wmean_mu).flatten()
    proj = self.latent_wmean_basis.t() @ (self.latent_wmean_basis @ d)
    return (d - proj).norm() / self.latent_wmean_sd_last

  def _latent_cond(self, batch: int, length: int, device: torch.device) -> torch.Tensor:
    """z ~ N(0, I) of shape (B, latent_dim), broadcast to (B, latent_dim, L)."""
    z = torch.randn(batch, self.latent_dim, device=device)
    return z.unsqueeze(-1).expand(-1, -1, length)

  def _smooth_nonroi(self, delta: torch.Tensor) -> torch.Tensor:
    non_roi = (~self._roi_mask(delta.shape[-1], delta.device)).to(delta.dtype)
    return self._lowpass(delta, int(self.cfg.latent_smooth_kernel)) * non_roi

  def set_latent_targets(self, exp_unique: torch.Tensor, n_pairs: int = 4000, seed: int = 0) -> Dict[str, float]:
    """Compute d_real and the real smooth non-ROI residual PCA basis from the (deduplicated)
    real training pool, shape (N, C, L). Returns a small report for the log."""
    with torch.no_grad():
      x = exp_unique.to(self.latent_d_real.device, dtype=torch.float32)
      s = self._smooth_nonroi(x)                                  # (N, C, L)
      n = s.shape[0]
      n_nr = float((~self._roi_mask(x.shape[-1], x.device)).sum().item())
      gen = torch.Generator(device='cpu'); gen.manual_seed(int(seed))
      i = torch.randint(n, (n_pairs,), generator=gen)
      j = torch.randint(n, (n_pairs,), generator=gen)
      keep = i != j
      i, j = i[keep].to(x.device), j[keep].to(x.device)
      d_real = ((s[i] - s[j]).abs().sum(-1) / n_nr).mean()       # mean over pairs and channels
      res = (s - s.mean(0, keepdim=True)).flatten(1)              # (N, C*L)
      _, sv, vt = torch.linalg.svd(res, full_matrices=False)
      k = int(self.latent_sub_basis.shape[0])
      lam = sv ** 2
      explained = float(lam[:k].sum() / lam.sum())
      basis = vt[:k]
      if tuple(basis.shape) != tuple(self.latent_sub_basis.shape):
        self.register_buffer('latent_sub_basis', basis.contiguous(), persistent=True)
      else:
        self.latent_sub_basis.copy_(basis)
      if tuple(self.latent_delta_ema.shape) != (x.shape[1], x.shape[2]):
        self.register_buffer('latent_delta_ema', torch.zeros(x.shape[1], x.shape[2], device=x.device), persistent=True)
      self.latent_d_real.fill_(float(d_real))
      # Whitened first-moment targets on the RAW non-ROI (all scales; the C2ST cue is not smooth).
      r = self._raw_nonroi(x)                                     # (N, C, L)
      mu = r.mean(0)
      _, sv_w, vt_w = torch.linalg.svd((r - mu.unsqueeze(0)).flatten(1), full_matrices=False)
      kw_cfg = int(getattr(self.cfg, 'latent_wmean_k', 100))
      kw = int(sv_w.shape[0]) - 1 if kw_cfg == 0 else min(kw_cfg, int(sv_w.shape[0]) - 1)
      sd_w = sv_w[:kw] / math.sqrt(max(1, n - 1))
      wm_explained = float((sv_w[:kw] ** 2).sum() / (sv_w ** 2).sum())
      self.register_buffer('latent_wmean_mu', mu.contiguous(), persistent=True)
      self.register_buffer('latent_wmean_basis', vt_w[:kw].contiguous(), persistent=True)
      self.register_buffer('latent_wmean_inv_sd', (1.0 / sd_w.clamp_min(1e-8)).contiguous(), persistent=True)
      self.latent_wmean_sd_last.fill_(float(sd_w[-1].clamp_min(1e-8)))
      self.register_buffer('latent_wmean_fake_ema', torch.zeros_like(mu), persistent=True)
      self.latent_wmean_ema_init.fill_(False)
      self.register_buffer('latent_wvar_fake_ema', torch.ones(kw, device=mu.device), persistent=True)
      self.latent_wvar_ema_init.fill_(False)
      self._latent_targets_set = True
      return {'n_real': int(n), 'd_real': float(d_real), 'sub_k': k, 'sub_explained': explained,
              'wmean_k': kw, 'wmean_explained': wm_explained,
              'wmean_sd_first': float(sd_w[0]), 'wmean_sd_last': float(sd_w[-1])}

  def _latent_regularizers(self, real_sim: torch.Tensor, cond: torch.Tensor,
                           delta_smooth: torch.Tensor,
                           fake_exp: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """div / inv / sub terms on the smooth non-ROI delta; wmean on the raw non-ROI of fake_exp
    (see CycleGANConfig)."""
    zero = torch.tensor(0.0, device=real_sim.device)
    out = {'latent_div': zero, 'latent_inv': zero, 'latent_sub': zero, 'latent_wmean': zero,
           'latent_wvar': zero}
    if not self.latent_losses_enabled():
      return out
    if not self._latent_targets_set:
      raise RuntimeError('latent regularisers require set_latent_targets() before training')
    if self.wmean_enabled() and fake_exp is not None:
      alpha = float(self.cfg.latent_wmean_ema)
      batch_mean = self._raw_nonroi(fake_exp).mean(0)                       # (C, L), with grad
      with torch.no_grad():
        if not bool(self.latent_wmean_ema_init):
          self.latent_wmean_fake_ema.copy_(batch_mean.detach())
          self.latent_wmean_ema_init.fill_(True)
        else:
          self.latent_wmean_fake_ema.mul_(1.0 - alpha).add_(alpha * batch_mean.detach())
      # value = EMA of the fake mean (low noise); gradient = alpha * d(batch mean).
      m = self.latent_wmean_fake_ema + alpha * (batch_mean - batch_mean.detach())
      off2 = (self._wmean_offsets(m) ** 2).sum()
      null_w = float(getattr(self.cfg, 'latent_wmean_null', 0.0))
      n_coord = float(self.latent_wmean_inv_sd.shape[0])
      if null_w > 0.0:
        off2 = off2 + null_w * self._wmean_null(m) ** 2
        n_coord += 1.0
      out['latent_wmean'] = float(self.cfg.lambda_latent_wmean) * off2 / n_coord
    if self.wvar_enabled() and fake_exp is not None:
      alpha = float(self.cfg.latent_wmean_ema)
      batch_s = (self._wmean_scores(self._raw_nonroi(fake_exp)) ** 2).mean(0)     # (k,), with grad
      with torch.no_grad():
        if not bool(self.latent_wvar_ema_init):
          self.latent_wvar_fake_ema.copy_(batch_s.detach())
          self.latent_wvar_ema_init.fill_(True)
        else:
          self.latent_wvar_fake_ema.mul_(1.0 - alpha).add_(alpha * batch_s.detach())
      s2 = self.latent_wvar_fake_ema + alpha * (batch_s - batch_s.detach())
      out['latent_wvar'] = float(self.cfg.lambda_latent_wvar) * (torch.log(s2.clamp_min(1e-8)) ** 2).mean()
    B, L = real_sim.shape[0], real_sim.shape[-1]
    n_nr = float((~self._roi_mask(L, real_sim.device)).sum().item())
    d_real = self.latent_d_real.clamp_min(1e-8)
    if float(self.cfg.lambda_latent_inv) > 0.0 and B > 1:
      x2 = torch.roll(real_sim, 1, dims=0)
      d_roll = self._smooth_nonroi(self.G_sim_to_exp(x2, cond) - x2)
      inv = ((delta_smooth - d_roll).abs().sum(-1) / n_nr).mean() / d_real
      out['latent_inv'] = float(self.cfg.lambda_latent_inv) * inv
    if float(self.cfg.lambda_latent_div) > 0.0:
      cond2 = self._latent_cond(B, L, real_sim.device)
      d2 = self._smooth_nonroi(self.G_sim_to_exp(real_sim, cond2) - real_sim)
      d_fake = ((delta_smooth - d2).abs().sum(-1) / n_nr).mean()
      out['latent_div'] = float(self.cfg.lambda_latent_div) * (d_fake - d_real).abs() / d_real
    if float(self.cfg.lambda_latent_sub) > 0.0:
      with torch.no_grad():
        batch_mean = delta_smooth.detach().mean(0)
        if not bool(self.latent_delta_ema_init):
          self.latent_delta_ema.copy_(batch_mean)
          self.latent_delta_ema_init.fill_(True)
        else:
          self.latent_delta_ema.mul_(0.99).add_(0.01 * batch_mean)
      dev = (delta_smooth - self.latent_delta_ema.unsqueeze(0)).flatten(1)      # (B, C*L)
      U = self.latent_sub_basis
      proj = (dev @ U.t()) @ U
      energy = (dev ** 2).sum(1).clamp_min(1e-12)
      out['latent_sub'] = float(self.cfg.lambda_latent_sub) * (((dev - proj) ** 2).sum(1) / energy).mean()
    return out

  def _apply_noise_discriminator_view(self, x: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
    non_roi_bool = ~self._roi_mask(x.shape[-1], x.device)
    non_roi = non_roi_bool.to(x.dtype)
    view = self._highpass(x, int(self.cfg.noise_disc_kernel)) * non_roi
    patch_len = int(self.cfg.noise_disc_patch_len)
    if patch_len > 0:
      if patch_len > x.shape[-1]:
        raise ValueError('noise_disc_patch_len cannot exceed spectrum length')
      patches = int(self.cfg.noise_disc_patches)
      valid = F.conv1d(
          non_roi_bool.to(x.dtype).view(1, 1, -1),
          torch.ones(1, 1, patch_len, dtype=x.dtype, device=x.device),
      )[0, 0] >= float(patch_len)
      starts = torch.nonzero(valid, as_tuple=False).flatten()
      if starts.numel() == 0:
        raise ValueError('noise_disc_patch_len is too long for the available non-ROI segments')
      if deterministic or int(self.cfg.noise_disc_patch_fixed_seed) >= 0:
        seed = int(self.cfg.noise_disc_patch_fixed_seed) if int(self.cfg.noise_disc_patch_fixed_seed) >= 0 else 0
        gen = torch.Generator(device=x.device)
        gen.manual_seed(seed)
        choice = torch.randint(starts.numel(), (x.shape[0], patches), generator=gen, device=x.device)
      else:
        choice = torch.randint(starts.numel(), (x.shape[0], patches), device=x.device)
      idx = starts[choice].unsqueeze(-1) + torch.arange(patch_len, device=x.device).view(1, 1, -1)
      view = view.unsqueeze(1).expand(-1, patches, -1, -1)
      view = view.gather(3, idx.unsqueeze(2).expand(-1, -1, view.shape[2], -1))
      view = view.reshape(-1, view.shape[2], patch_len)
    if bool(self.cfg.noise_disc_patch_normalize):
      mean = view.mean(dim=-1, keepdim=True)
      std = view.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
      view = (view - mean) / std
    return view

  def _apply_basis_residual_view(self, x: torch.Tensor) -> torch.Tensor:
    expected = int(self.cfg.out_channels) * x.shape[-1]
    if self.exp_residual_span.shape[0] != expected:
      raise ValueError(
          f'residual projection length mismatch: span rows={self.exp_residual_span.shape[0]}, '
          f'input features={expected}'
      )
    flat = x.flatten(1)
    residual = flat - (flat @ self.exp_residual_span) @ self.exp_residual_span.t()
    return residual.view_as(x)

  def _apply_exp_discriminator_view(self, x: torch.Tensor) -> torch.Tensor:
    if self.cfg.exp_discriminator_view == 'full':
      return x
    if self.cfg.exp_discriminator_view == 'roi_mask':
      # Zero out metabolite ROI regions so D only judges non-ROI (style) parts
      non_roi = (~self._roi_mask(x.shape[-1], x.device)).to(x.dtype)
      return x * non_roi
    if self.cfg.exp_discriminator_view == 'basis_residual_patch':
      return self._apply_noise_discriminator_view(self._apply_basis_residual_view(x))
    pad = self.cfg.exp_disc_smooth_kernel // 2
    smooth = F.avg_pool1d(
        F.pad(x, (pad, pad), mode='reflect'),
        kernel_size=self.cfg.exp_disc_smooth_kernel,
        stride=1,
    )
    return x - smooth

  def _extract_noise_cond(self, real_exp: torch.Tensor) -> torch.Tensor:
    """High-pass of real_exp = noise/style reference for G_sim_to_exp conditioning."""
    kernel = int(self.cfg.noise_cond_kernel)
    return self._highpass(real_exp, kernel)

  def _g_sim_to_exp(self, x: torch.Tensor, noise_cond: Optional[torch.Tensor] = None) -> torch.Tensor:
    if self.noise_cond_enabled and isinstance(self.G_sim_to_exp, NoiseConditionedGenerator1D):
      return self.G_sim_to_exp(x, noise_cond)
    if self.latent_dim > 0:
      if noise_cond is None:
        noise_cond = self._latent_cond(x.shape[0], x.shape[-1], x.device)
      return self.G_sim_to_exp(x, noise_cond)
    return self.G_sim_to_exp(x)

  def _construct_roi_locked_with_noise(
      self, fake_exp_raw: torch.Tensor, real_sim: torch.Tensor, real_exp: torch.Tensor
  ) -> torch.Tensor:
    """Replace fake_exp's ROI region with (real_sim + alpha * sampled_real_noise).

    Structural concentration lock + physical noise injection.
    Non-ROI region keeps G's learned output.
    """
    mask = self._roi_mask(fake_exp_raw.shape[-1], fake_exp_raw.device).to(fake_exp_raw.dtype)
    perm = torch.randperm(real_exp.shape[0], device=real_exp.device)
    noise_ref = real_exp[perm]
    roi_noise = self._highpass(noise_ref, int(self.cfg.roi_noise_kernel))
    roi_alpha = float(self.cfg.roi_noise_alpha)
    roi_part = (real_sim + roi_alpha * roi_noise) * mask

    nonroi_alpha = float(self.cfg.nonroi_noise_alpha)
    if bool(self.cfg.nonroi_baseline_anchor):
      # Non-ROI backbone = the winning per-sample real-baseline paste
      # sim + (b_i - mean_sim), with b_i the same real donor used for ROI
      # texture; the generator only adds a learned residual on top. With a
      # zero-init residual G this starts exactly at the paste (0.14293 floor)
      # and G learns whether a per-sample refinement helps.
      if not self._nonroi_baseline_mean_set:
        raise RuntimeError('nonroi_baseline_anchor requires set_nonroi_baseline_mean() before forward')
      paste = real_sim + (noise_ref - self.nonroi_baseline_mean.unsqueeze(0))
      g_residual = fake_exp_raw - real_sim
      non_roi_part = (paste + g_residual) * (1.0 - mask)
    elif nonroi_alpha > 0.0:
      nonroi_kernel = int(self.cfg.nonroi_noise_kernel)
      nonroi_noise = self._highpass(noise_ref, nonroi_kernel)
      fake_low = self._lowpass(fake_exp_raw, nonroi_kernel)
      non_roi_part = (fake_low + nonroi_alpha * nonroi_noise) * (1.0 - mask)
    else:
      non_roi_part = fake_exp_raw * (1.0 - mask)
    return roi_part + non_roi_part

  def forward_step(self, real_sim: torch.Tensor, real_exp: torch.Tensor,
                   noise_cond: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, ...]:
    if self.noise_cond_enabled and noise_cond is None:
      noise_cond = self._extract_noise_cond(real_exp)
    if self.latent_dim > 0 and noise_cond is None:
      # one z per sample, shared by the forward and the cycle reconstruction
      noise_cond = self._latent_cond(real_sim.shape[0], real_sim.shape[-1], real_sim.device)
    fake_exp_raw = self._g_sim_to_exp(real_sim, noise_cond)
    if bool(self.cfg.roi_noise_inject):
      fake_exp = self._construct_roi_locked_with_noise(fake_exp_raw, real_sim, real_exp)
    else:
      fake_exp = fake_exp_raw
    rec_sim = self.G_exp_to_sim(fake_exp)
    fake_sim = self.G_exp_to_sim(real_exp)
    rec_exp_raw = self._g_sim_to_exp(fake_sim, noise_cond)
    if bool(self.cfg.roi_noise_inject):
      rec_exp = self._construct_roi_locked_with_noise(rec_exp_raw, fake_sim, real_exp)
    else:
      rec_exp = rec_exp_raw
    return fake_exp, rec_sim, fake_sim, rec_exp

  def _roi_ranges(self) -> list[tuple[float, float]]:
    spec = str(getattr(self.cfg, 'keep_roi_ppm_ranges', '') or '').strip()
    ranges: list[tuple[float, float]] = []
    if spec:
      for part in spec.split(','):
        part = part.strip()
        if not part:
          continue
        if ':' in part:
          lo_s, hi_s = part.split(':', 1)
        elif '-' in part[1:]:
          split_at = part[1:].find('-') + 1
          lo_s, hi_s = part[:split_at], part[split_at + 1:]
        else:
          raise ValueError(f'Invalid keep ROI range: {part!r}')
        lo = float(lo_s.strip())
        hi = float(hi_s.strip())
        if lo > 0.0 and hi > 0.0:
          lo, hi = -lo, -hi
        ranges.append((min(lo, hi), max(lo, hi)))
    else:
      lo = min(float(self.cfg.keep_roi_ppm_low), float(self.cfg.keep_roi_ppm_high))
      hi = max(float(self.cfg.keep_roi_ppm_low), float(self.cfg.keep_roi_ppm_high))
      ranges.append((lo, hi))
    return ranges

  def _roi_mask(self, length: int, device: torch.device) -> torch.Tensor:
    ppm = torch.linspace(-4.5, -1.0, steps=length, device=device)
    mask = torch.zeros(length, dtype=torch.bool, device=device)
    for lo, hi in self._roi_ranges():
      mask = mask | ((ppm >= lo) & (ppm <= hi))
    return mask

  def _baseline_ranges(self) -> list[tuple[float, float]]:
    spec = str(getattr(self.cfg, 'baseline_ppm_ranges', '') or '').strip()
    ranges: list[tuple[float, float]] = []
    if not spec:
      return ranges
    for part in spec.split(','):
      part = part.strip()
      if not part:
        continue
      if ':' in part:
        lo_s, hi_s = part.split(':', 1)
      elif '-' in part[1:]:
        split_at = part[1:].find('-') + 1
        lo_s, hi_s = part[:split_at], part[split_at + 1:]
      else:
        raise ValueError(f'Invalid baseline range: {part!r}')
      lo = float(lo_s.strip())
      hi = float(hi_s.strip())
      if lo > 0.0 and hi > 0.0:
        lo, hi = -lo, -hi
      ranges.append((min(lo, hi), max(lo, hi)))
    return ranges

  def _highpass(self, x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    pad = int(kernel_size) // 2
    smooth = F.avg_pool1d(
        F.pad(x, (pad, pad), mode='reflect'),
        kernel_size=int(kernel_size),
        stride=1,
    )
    return x - smooth

  def _lowpass(self, x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    pad = int(kernel_size) // 2
    return F.avg_pool1d(
        F.pad(x, (pad, pad), mode='reflect'),
        kernel_size=int(kernel_size),
        stride=1,
    )

  def _lowpass_keep_roi_loss(self, fake_exp: torch.Tensor, real_sim: torch.Tensor) -> torch.Tensor:
    """Low-pass keep loss inside ROI: locks smooth envelope (=concentration) while allowing high-freq noise."""
    zero = torch.tensor(0.0, device=fake_exp.device)
    if float(self.cfg.lambda_lowpass_keep_roi) <= 0.0:
      return zero
    mask = self._roi_mask(fake_exp.shape[-1], fake_exp.device)
    if not bool(mask.any()):
      return zero
    kernel = int(self.cfg.lowpass_keep_smooth_kernel)
    fake_lp = self._lowpass(fake_exp, kernel)
    sim_lp = self._lowpass(real_sim, kernel)
    return float(self.cfg.lambda_lowpass_keep_roi) * self.l1(fake_lp[..., mask], sim_lp[..., mask])

  def _peak_integral_loss(self, fake_exp: torch.Tensor, real_sim: torch.Tensor) -> torch.Tensor:
    """Per-ROI integral preservation: allows linewidth changes but conserves area (~concentration)."""
    zero = torch.tensor(0.0, device=fake_exp.device)
    if float(self.cfg.lambda_peak_integral) <= 0.0:
      return zero
    length = fake_exp.shape[-1]
    ppm_axis = torch.linspace(-4.5, -1.0, steps=length, device=fake_exp.device)
    loss = zero
    n_rois = 0
    for lo, hi in self._roi_ranges():
      mask = (ppm_axis >= lo) & (ppm_axis <= hi)
      if not bool(mask.any()):
        continue
      integral_sim = real_sim[..., mask].sum(dim=-1)
      integral_fake = fake_exp[..., mask].sum(dim=-1)
      loss = loss + (integral_fake - integral_sim).abs().mean()
      n_rois += 1
    if n_rois == 0:
      return zero
    return float(self.cfg.lambda_peak_integral) * (loss / n_rois)

  def _peak_position_loss(self, fake_exp: torch.Tensor, real_sim: torch.Tensor) -> torch.Tensor:
    """Soft-argmax peak position lock per ROI: penalizes peak shift in ppm."""
    zero = torch.tensor(0.0, device=fake_exp.device)
    if float(self.cfg.lambda_peak_position) <= 0.0:
      return zero
    length = fake_exp.shape[-1]
    ppm_axis = torch.linspace(-4.5, -1.0, steps=length, device=fake_exp.device)
    tau = float(self.cfg.peak_position_softmax_tau)
    loss = zero
    n_rois = 0
    for lo, hi in self._roi_ranges():
      mask = (ppm_axis >= lo) & (ppm_axis <= hi)
      if not bool(mask.any()):
        continue
      ppm_roi = ppm_axis[mask]  # (L_roi,)
      # Reduce across channels to magnitude profile in ROI
      sim_amp = real_sim[..., mask].abs().amax(dim=-2)   # (B, L_roi)
      fake_amp = fake_exp[..., mask].abs().amax(dim=-2)  # (B, L_roi)
      w_sim = F.softmax(sim_amp / tau, dim=-1)
      w_fake = F.softmax(fake_amp / tau, dim=-1)
      pos_sim = (w_sim * ppm_roi).sum(dim=-1)
      pos_fake = (w_fake * ppm_roi).sum(dim=-1)
      loss = loss + (pos_fake - pos_sim).abs().mean()
      n_rois += 1
    if n_rois == 0:
      return zero
    return float(self.cfg.lambda_peak_position) * (loss / n_rois)

  def _baseline_smooth_loss(self, fake_exp: torch.Tensor) -> torch.Tensor:
    """Suppress baseline ringing in metabolite-free ppm regions via soft-RMS upper bound."""
    zero = torch.tensor(0.0, device=fake_exp.device)
    if float(self.cfg.lambda_baseline_smooth) <= 0.0:
      return zero
    ranges = self._baseline_ranges()
    if not ranges:
      return zero
    length = fake_exp.shape[-1]
    ppm_axis = torch.linspace(-4.5, -1.0, steps=length, device=fake_exp.device)
    target_rms = float(self.cfg.baseline_target_rms)
    rms_factor = float(self.cfg.baseline_rms_factor)
    loss = zero
    n_regions = 0
    for lo, hi in ranges:
      mask = (ppm_axis >= lo) & (ppm_axis <= hi)
      if not bool(mask.any()):
        continue
      actual_rms = fake_exp[..., mask].std(dim=-1)  # (B, C)
      excess = F.relu(actual_rms - target_rms * rms_factor)
      loss = loss + excess.mean()
      n_regions += 1
    if n_regions == 0:
      return zero
    return float(self.cfg.lambda_baseline_smooth) * (loss / n_regions)

  def _sim_to_exp_regularizers(self, fake_exp: torch.Tensor, real_sim: torch.Tensor) -> Dict[str, torch.Tensor]:
    zero = torch.tensor(0.0, device=fake_exp.device)
    loss_keep = zero
    loss_keep_roi = zero
    loss_delta_smooth = zero
    loss_delta_mag = zero
    loss_highpass_keep = zero
    delta = fake_exp - real_sim
    if float(self.cfg.lambda_keep) > 0.0:
      loss_keep = float(self.cfg.lambda_keep) * self.l1(fake_exp, real_sim)
    if float(self.cfg.lambda_keep_roi) > 0.0:
      mask = self._roi_mask(fake_exp.shape[-1], fake_exp.device)
      if bool(mask.any()):
        loss_keep_roi = float(self.cfg.lambda_keep_roi) * self.l1(fake_exp[..., mask], real_sim[..., mask])
    if float(self.cfg.lambda_delta_smooth) > 0.0 and delta.shape[-1] > 1:
      loss_delta_smooth = float(self.cfg.lambda_delta_smooth) * torch.mean(torch.abs(delta[..., 1:] - delta[..., :-1]))
    if float(self.cfg.lambda_delta_mag) > 0.0:
      loss_delta_mag = float(self.cfg.lambda_delta_mag) * torch.mean(torch.abs(delta))
    if float(self.cfg.lambda_highpass_keep) > 0.0:
      fake_hp = self._highpass(fake_exp, int(self.cfg.highpass_keep_smooth_kernel))
      sim_hp = self._highpass(real_sim, int(self.cfg.highpass_keep_smooth_kernel))
      loss_highpass_keep = float(self.cfg.lambda_highpass_keep) * self.l1(fake_hp, sim_hp)
    loss_peak_integral = self._peak_integral_loss(fake_exp, real_sim)
    loss_peak_position = self._peak_position_loss(fake_exp, real_sim)
    loss_baseline_smooth = self._baseline_smooth_loss(fake_exp)
    loss_lowpass_keep_roi = self._lowpass_keep_roi_loss(fake_exp, real_sim)
    return {
        'keep_sim_to_exp': loss_keep,
        'keep_roi_sim_to_exp': loss_keep_roi,
        'delta_smooth_sim_to_exp': loss_delta_smooth,
        'delta_mag_sim_to_exp': loss_delta_mag,
        'highpass_keep_sim_to_exp': loss_highpass_keep,
        'peak_integral_sim_to_exp': loss_peak_integral,
        'peak_position_sim_to_exp': loss_peak_position,
        'baseline_smooth_sim_to_exp': loss_baseline_smooth,
        'lowpass_keep_roi_sim_to_exp': loss_lowpass_keep_roi,
    }

  def _set_discriminator_requires_grad(self, flag: bool) -> None:
    for d in (self.D_exp, self.D_sim, self.D_noise):
      for p in d.parameters():
        p.requires_grad_(flag)

  def effective_g_steps(self) -> int:
    """Generator updates per discriminator update for the current epoch.

    Constant `g_steps` unless the curriculum is enabled (`g_steps_start >= 1`), in which
    case the first `g_steps_warmup_epochs` epochs use `g_steps_start` instead. `current_epoch`
    is 1-based and set by the training loop; it defaults to 1 so any caller that does not set
    it (unit tests, the validation path) behaves exactly as before.
    """
    start = int(getattr(self.cfg, 'g_steps_start', -1))
    warm = int(getattr(self.cfg, 'g_steps_warmup_epochs', 0))
    if start >= 1 and warm > 0 and int(getattr(self, 'current_epoch', 1)) <= warm:
      return start
    return int(self.cfg.g_steps)

  def train_step(self, real_sim: torch.Tensor, real_exp: torch.Tensor, device: torch.device) -> Dict[str, float]:
    self.train()
    real_sim = real_sim.to(device)
    real_exp = real_exp.to(device)

    # Generators
    last_g_losses = None
    # Freeze D during the generator updates: here D is only a fixed critic for the
    # G loss, so this avoids building/accumulating D gradients (compute + memory)
    # without changing any G loss value. Restored before the D updates below.
    self._set_discriminator_requires_grad(False)
    for _ in range(self.effective_g_steps()):
      self.opt_G.zero_grad(set_to_none=True)
      noise_cond = self._extract_noise_cond(real_exp) if self.noise_cond_enabled else None
      if self.latent_dim > 0:
        noise_cond = self._latent_cond(real_sim.shape[0], real_sim.shape[-1], device)
      fake_exp, rec_sim, fake_sim, rec_exp_full = self.forward_step(real_sim, real_exp, noise_cond=noise_cond)
      pred_fake_exp = self.D_exp(self._apply_exp_discriminator_view(fake_exp))
      pred_fake_sim = self.D_sim(fake_sim)
      loss_G_sim_to_exp = self.gan_loss(pred_fake_exp, True)
      loss_G_exp_to_sim = self.gan_loss(pred_fake_sim, True)
      if float(self.cfg.lambda_noise_adv) > 0.0:
        pred_fake_noise = self.D_noise(self._apply_noise_discriminator_view(fake_exp))
        loss_G_noise = float(self.cfg.lambda_noise_adv) * self.gan_loss(pred_fake_noise, True)
      else:
        loss_G_noise = torch.tensor(0.0, device=device)
      loss_cycle_sim = self.cfg.lambda_cycle * self.l1(rec_sim, real_sim)
      lc_exp = self.cfg.lambda_cycle if self.cfg.lambda_cycle_exp < 0.0 else self.cfg.lambda_cycle_exp
      if lc_exp > 0.0:
        fake_sim_for_cycle = fake_sim.detach() if self.cfg.detach_cycle_exp else fake_sim
        rec_exp = self._g_sim_to_exp(fake_sim_for_cycle, noise_cond) if self.cfg.detach_cycle_exp else rec_exp_full
        loss_cycle_exp = lc_exp * self.l1(rec_exp, real_exp)
      else:
        loss_cycle_exp = torch.tensor(0.0, device=device)
      loss_idt_exp = torch.tensor(0.0, device=device)
      loss_idt_sim = torch.tensor(0.0, device=device)
      if self.cfg.lambda_identity > 0.0:
        idt_exp = self._g_sim_to_exp(real_exp, noise_cond)
        idt_sim = self.G_exp_to_sim(real_sim)
        loss_idt_exp = self.cfg.lambda_identity * self.l1(idt_exp, real_exp)
        loss_idt_sim = self.cfg.lambda_identity * self.l1(idt_sim, real_sim)
      reg_losses = self._sim_to_exp_regularizers(fake_exp, real_sim)
      # Non-ROI of fake_exp is G's raw output (ROI is replaced), so the smooth non-ROI
      # delta of the constructed fake_exp is G's own.
      lat_losses = self._latent_regularizers(
          real_sim, noise_cond, self._smooth_nonroi(fake_exp - real_sim), fake_exp=fake_exp
      ) if self.latent_losses_enabled() else {
          'latent_div': torch.tensor(0.0, device=device),
          'latent_inv': torch.tensor(0.0, device=device),
          'latent_sub': torch.tensor(0.0, device=device),
          'latent_wmean': torch.tensor(0.0, device=device),
          'latent_wvar': torch.tensor(0.0, device=device)}
      lambda_adv_rev = (
          self.cfg.lambda_adv
          if self.cfg.lambda_adv_exp_to_sim < 0.0
          else self.cfg.lambda_adv_exp_to_sim
      )
      loss_G_total = (
          self.cfg.lambda_adv * loss_G_sim_to_exp
          + lambda_adv_rev * loss_G_exp_to_sim
          + loss_G_noise
          + loss_cycle_sim
          + loss_cycle_exp
          + loss_idt_exp
          + loss_idt_sim
          + reg_losses['keep_sim_to_exp']
          + reg_losses['keep_roi_sim_to_exp']
          + reg_losses['delta_smooth_sim_to_exp']
          + reg_losses['delta_mag_sim_to_exp']
          + reg_losses['highpass_keep_sim_to_exp']
          + reg_losses['peak_integral_sim_to_exp']
          + reg_losses['peak_position_sim_to_exp']
          + reg_losses['baseline_smooth_sim_to_exp']
          + reg_losses['lowpass_keep_roi_sim_to_exp']
          + lat_losses['latent_div']
          + lat_losses['latent_inv']
          + lat_losses['latent_sub']
          + lat_losses['latent_wmean']
          + lat_losses['latent_wvar']
      )
      loss_G_total.backward()
      self.opt_G.step()
      last_g_losses = {
          'G_total': float(loss_G_total.item()),
          'latent_div': float(lat_losses['latent_div'].item()),
          'latent_inv': float(lat_losses['latent_inv'].item()),
          'latent_sub': float(lat_losses['latent_sub'].item()),
          'latent_wmean': float(lat_losses['latent_wmean'].item()),
          'latent_wvar': float(lat_losses['latent_wvar'].item()),
          'G_sim_to_exp': float(loss_G_sim_to_exp.item()),
          'G_exp_to_sim': float(loss_G_exp_to_sim.item()),
          'G_noise': float(loss_G_noise.item()),
          'cycle_sim': float(loss_cycle_sim.item()),
          'cycle_exp': float(loss_cycle_exp.item()),
          'idt_exp': float(loss_idt_exp.item()),
          'idt_sim': float(loss_idt_sim.item()),
          'keep_sim_to_exp': float(reg_losses['keep_sim_to_exp'].item()),
          'keep_roi_sim_to_exp': float(reg_losses['keep_roi_sim_to_exp'].item()),
          'delta_smooth_sim_to_exp': float(reg_losses['delta_smooth_sim_to_exp'].item()),
          'delta_mag_sim_to_exp': float(reg_losses['delta_mag_sim_to_exp'].item()),
          'highpass_keep_sim_to_exp': float(reg_losses['highpass_keep_sim_to_exp'].item()),
          'peak_integral_sim_to_exp': float(reg_losses['peak_integral_sim_to_exp'].item()),
          'peak_position_sim_to_exp': float(reg_losses['peak_position_sim_to_exp'].item()),
          'baseline_smooth_sim_to_exp': float(reg_losses['baseline_smooth_sim_to_exp'].item()),
          'lowpass_keep_roi_sim_to_exp': float(reg_losses['lowpass_keep_roi_sim_to_exp'].item()),
      }

    # Restore D gradients for the discriminator updates.
    self._set_discriminator_requires_grad(True)

    with torch.no_grad():
      fake_exp, _, fake_sim, _ = self.forward_step(real_sim, real_exp)

    # Experiment discriminator (domain B / experiment data)
    self.opt_D_exp.zero_grad(set_to_none=True)
    fake_exp_det = self.fake_exp_pool.query(fake_exp)
    pred_real_exp = self.D_exp(self._apply_exp_discriminator_view(real_exp))
    pred_fake_exp = self.D_exp(self._apply_exp_discriminator_view(fake_exp_det))
    loss_D_exp = 0.5 * (self.gan_loss(pred_real_exp, True) + self.gan_loss(pred_fake_exp, False))
    stats_D_exp = _disc_stats(pred_real_exp, pred_fake_exp, self.cfg.gan_mode)
    loss_D_exp.backward()
    self.opt_D_exp.step()

    if float(self.cfg.lambda_noise_adv) > 0.0:
      self.opt_D_noise.zero_grad(set_to_none=True)
      pred_real_noise = self.D_noise(self._apply_noise_discriminator_view(real_exp))
      pred_fake_noise = self.D_noise(self._apply_noise_discriminator_view(fake_exp_det))
      loss_D_noise = 0.5 * (self.gan_loss(pred_real_noise, True) + self.gan_loss(pred_fake_noise, False))
      stats_D_noise = _disc_stats(pred_real_noise, pred_fake_noise, self.cfg.gan_mode)
      loss_D_noise.backward()
      self.opt_D_noise.step()
    else:
      loss_D_noise = torch.tensor(0.0, device=device)
      stats_D_noise = {'real_score': 0.0, 'fake_score': 0.0, 'acc': 0.0}

    # Simulation discriminator (domain A / simulation data)
    self.opt_D_sim.zero_grad(set_to_none=True)
    fake_sim_det = self.fake_sim_pool.query(fake_sim)
    pred_real_sim = self.D_sim(real_sim)
    pred_fake_sim = self.D_sim(fake_sim_det)
    loss_D_sim = 0.5 * (self.gan_loss(pred_real_sim, True) + self.gan_loss(pred_fake_sim, False))
    stats_D_sim = _disc_stats(pred_real_sim, pred_fake_sim, self.cfg.gan_mode)
    loss_D_sim.backward()
    self.opt_D_sim.step()

    return {
        **last_g_losses,
        'D_exp': float(loss_D_exp.item()),
        'D_sim': float(loss_D_sim.item()),
        'D_noise': float(loss_D_noise.item()),
        'D_exp_real_score': stats_D_exp['real_score'],
        'D_exp_fake_score': stats_D_exp['fake_score'],
        'D_exp_acc': stats_D_exp['acc'],
        'D_sim_real_score': stats_D_sim['real_score'],
        'D_sim_fake_score': stats_D_sim['fake_score'],
        'D_sim_acc': stats_D_sim['acc'],
        'D_noise_real_score': stats_D_noise['real_score'],
        'D_noise_fake_score': stats_D_noise['fake_score'],
        'D_noise_acc': stats_D_noise['acc'],
    }

  def save(self, out_dir: str) -> None:
    import os
    os.makedirs(out_dir, exist_ok=True)
    torch.save(self.G_sim_to_exp.state_dict(), os.path.join(out_dir, 'G_sim_to_exp.pth'))
    torch.save(self.G_exp_to_sim.state_dict(), os.path.join(out_dir, 'G_exp_to_sim.pth'))
    torch.save(self.D_exp.state_dict(), os.path.join(out_dir, 'D_exp.pth'))
    torch.save(self.D_sim.state_dict(), os.path.join(out_dir, 'D_sim.pth'))
    torch.save(self.D_noise.state_dict(), os.path.join(out_dir, 'D_noise.pth'))

  def load(self, out_dir: str, map_location: Optional[str | torch.device] = None) -> None:
    self.G_sim_to_exp.load_state_dict(torch.load(os.path.join(out_dir, 'G_sim_to_exp.pth'), map_location=map_location))
    self.G_exp_to_sim.load_state_dict(torch.load(os.path.join(out_dir, 'G_exp_to_sim.pth'), map_location=map_location))
    self.D_exp.load_state_dict(torch.load(os.path.join(out_dir, 'D_exp.pth'), map_location=map_location))
    self.D_sim.load_state_dict(torch.load(os.path.join(out_dir, 'D_sim.pth'), map_location=map_location))
    noise_path = os.path.join(out_dir, 'D_noise.pth')
    if os.path.exists(noise_path):
      self.D_noise.load_state_dict(torch.load(noise_path, map_location=map_location))


def _param_count(module: nn.Module) -> int:
  return sum(p.numel() for p in module.parameters())


def save_architecture_report(model: CycleGANTorch, out_dir: str, prefix: str) -> None:
  os.makedirs(out_dir, exist_ok=True)
  sections = [
      f"{prefix} CycleGAN Architecture",
      "",
      f"G_sim_to_exp parameters: {_param_count(model.G_sim_to_exp):,}",
      str(model.G_sim_to_exp),
      "",
      f"G_exp_to_sim parameters: {_param_count(model.G_exp_to_sim):,}",
      str(model.G_exp_to_sim),
      "",
      f"D_exp parameters: {_param_count(model.D_exp):,}",
      str(model.D_exp),
      "",
      f"D_sim parameters: {_param_count(model.D_sim):,}",
      str(model.D_sim),
      "",
      f"D_noise parameters: {_param_count(model.D_noise):,}",
      str(model.D_noise),
      "",
  ]
  with open(os.path.join(out_dir, f'{prefix}_architecture.txt'), 'w') as f:
    f.write("\n".join(sections))


def save_training_checkpoint(
    model: CycleGANTorch,
    out_dir: str,
    filename: str,
    epoch: int,
    total_epochs: int,
    history: Dict[str, list],
    cfg: CycleGANConfig,
    numpy_rng_state=None,
    sched_G=None,
    sched_D_exp=None,
    sched_D_sim=None,
    sched_D_noise=None,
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
          'G_sim_to_exp': model.G_sim_to_exp.state_dict(),
          'G_exp_to_sim': model.G_exp_to_sim.state_dict(),
          'D_exp': model.D_exp.state_dict(),
          'D_sim': model.D_sim.state_dict(),
          'D_noise': model.D_noise.state_dict(),
      },
      'optimizer_state': {
          'G': model.opt_G.state_dict(),
          'D_exp': model.opt_D_exp.state_dict(),
          'D_sim': model.opt_D_sim.state_dict(),
          'D_noise': model.opt_D_noise.state_dict(),
      },
      'scheduler_state': {
          'G': None if sched_G is None else sched_G.state_dict(),
          'D_exp': None if sched_D_exp is None else sched_D_exp.state_dict(),
          'D_sim': None if sched_D_sim is None else sched_D_sim.state_dict(),
          'D_noise': None if sched_D_noise is None else sched_D_noise.state_dict(),
      },
  }
  torch.save(checkpoint, os.path.join(out_dir, filename))


def save_config_report(cfg: CycleGANConfig, out_dir: str, prefix: str) -> None:
  os.makedirs(out_dir, exist_ok=True)
  with open(os.path.join(out_dir, f'{prefix}_model_config.json'), 'w') as f:
    json.dump(asdict(cfg), f, indent=2)


def save_best_report(out_dir: str, prefix: str, epoch: int, metrics: Dict[str, float]) -> None:
  os.makedirs(out_dir, exist_ok=True)
  with open(os.path.join(out_dir, f'{prefix}_best_metrics.json'), 'w') as f:
    json.dump({'best_epoch': epoch, 'metrics': metrics}, f, indent=2)


def load_training_checkpoint(
    path: str,
    model: CycleGANTorch,
    device: torch.device,
    sched_G=None,
    sched_D_exp=None,
    sched_D_sim=None,
    sched_D_noise=None,
) -> Dict[str, object]:
  checkpoint = torch.load(path, map_location=device)
  model_state = checkpoint['model_state']
  model.G_sim_to_exp.load_state_dict(model_state['G_sim_to_exp'])
  model.G_exp_to_sim.load_state_dict(model_state['G_exp_to_sim'])
  model.D_exp.load_state_dict(model_state['D_exp'])
  model.D_sim.load_state_dict(model_state['D_sim'])
  if 'D_noise' in model_state:
    model.D_noise.load_state_dict(model_state['D_noise'])

  optimizer_state = checkpoint.get('optimizer_state', {})
  if optimizer_state:
    model.opt_G.load_state_dict(optimizer_state['G'])
    model.opt_D_exp.load_state_dict(optimizer_state['D_exp'])
    model.opt_D_sim.load_state_dict(optimizer_state['D_sim'])
    if 'D_noise' in optimizer_state:
      model.opt_D_noise.load_state_dict(optimizer_state['D_noise'])

  scheduler_state = checkpoint.get('scheduler_state', {})
  if sched_G is not None and scheduler_state.get('G') is not None:
    sched_G.load_state_dict(scheduler_state['G'])
  if sched_D_exp is not None and scheduler_state.get('D_exp') is not None:
    sched_D_exp.load_state_dict(scheduler_state['D_exp'])
  if sched_D_sim is not None and scheduler_state.get('D_sim') is not None:
    sched_D_sim.load_state_dict(scheduler_state['D_sim'])
  if sched_D_noise is not None and scheduler_state.get('D_noise') is not None:
    sched_D_noise.load_state_dict(scheduler_state['D_noise'])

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


def _warn_resume_cfg_diff(current_cfg: CycleGANConfig, saved_cfg: Optional[dict], checkpoint_path: str) -> None:
  if not saved_cfg:
    return
  current = asdict(current_cfg)
  diffs = [k for k, v in current.items() if saved_cfg.get(k) != v]
  if diffs:
    details = ", ".join(f"{k}: saved={saved_cfg.get(k)!r} current={current[k]!r}" for k in diffs)
    print(f"Warning: resume config differs from checkpoint {checkpoint_path}: {details}")


def _d_losses_are_healthy(metrics: Dict[str, float], cfg: CycleGANConfig) -> bool:
  d_exp = float(metrics['val_D_exp'])
  d_sim = float(metrics['val_D_sim'])
  return (
      float(cfg.best_min_D_exp) <= d_exp <= float(cfg.best_max_D_exp)
      and float(cfg.best_min_D_sim) <= d_sim <= float(cfg.best_max_D_sim)
  )


def evaluate_cyclegan_torch(
    model: CycleGANTorch,
    sim_data: np.ndarray,
    exp_data: np.ndarray,
    batch_size: int,
    cfg: CycleGANConfig,
    device: torch.device,
) -> Dict[str, float]:
  sim_cl = _as_cl(sim_data)
  exp_cl = _as_cl(exp_data)
  n_eval = min(sim_cl.shape[0], exp_cl.shape[0])
  if n_eval <= 0:
    raise ValueError('Validation arrays must contain at least one sample.')

  total = 0.0
  cycle_sim_sum = 0.0
  cycle_exp_sum = 0.0
  idt_exp_sum = 0.0
  idt_sim_sum = 0.0
  keep_sum = 0.0
  keep_roi_sum = 0.0
  delta_smooth_sum = 0.0
  delta_mag_sum = 0.0
  highpass_keep_sum = 0.0
  peak_integral_sum = 0.0
  peak_position_sum = 0.0
  baseline_smooth_sum = 0.0
  lowpass_keep_roi_sum = 0.0
  d_exp_sum = 0.0
  d_sim_sum = 0.0
  d_noise_sum = 0.0
  d_exp_real_score_sum = 0.0
  d_exp_fake_score_sum = 0.0
  d_exp_acc_sum = 0.0
  d_sim_real_score_sum = 0.0
  d_sim_fake_score_sum = 0.0
  d_sim_acc_sum = 0.0
  d_noise_real_score_sum = 0.0
  d_noise_fake_score_sum = 0.0
  d_noise_acc_sum = 0.0
  num_batches = 0

  model.eval()
  with torch.no_grad():
    for start in range(0, n_eval, batch_size):
      end = min(start + batch_size, n_eval)
      real_sim = torch.from_numpy(sim_cl[start:end]).to(device)
      real_exp = torch.from_numpy(exp_cl[start:end]).to(device)
      noise_cond_val = model._extract_noise_cond(real_exp) if model.noise_cond_enabled else None
      fake_exp, rec_sim, fake_sim, rec_exp = model.forward_step(real_sim, real_exp, noise_cond=noise_cond_val)
      loss_cycle_sim = cfg.lambda_cycle * model.l1(rec_sim, real_sim)
      lc_exp_val = cfg.lambda_cycle if cfg.lambda_cycle_exp < 0.0 else cfg.lambda_cycle_exp
      if lc_exp_val > 0.0:
        # Match the training-time definition of cycle_exp: under
        # --cyc_detach_cycle_exp the training loop (train_step) computes the
        # reconstruction on the RAW generator path (no ROI injection), whereas
        # forward_step returns the ROI-injected rec_exp. Mirror training here so
        # train and val cycle_exp measure the same quantity.
        if cfg.detach_cycle_exp:
          rec_exp_for_loss = model._g_sim_to_exp(fake_sim, noise_cond_val)
        else:
          rec_exp_for_loss = rec_exp
        loss_cycle_exp = lc_exp_val * model.l1(rec_exp_for_loss, real_exp)
      else:
        loss_cycle_exp = torch.tensor(0.0, device=device)
      loss_idt_exp = torch.tensor(0.0, device=device)
      loss_idt_sim = torch.tensor(0.0, device=device)
      if cfg.lambda_identity > 0.0:
        idt_exp = model._g_sim_to_exp(real_exp, noise_cond_val)
        idt_sim = model.G_exp_to_sim(real_sim)
        loss_idt_exp = cfg.lambda_identity * model.l1(idt_exp, real_exp)
        loss_idt_sim = cfg.lambda_identity * model.l1(idt_sim, real_sim)
      reg_losses = model._sim_to_exp_regularizers(fake_exp, real_sim)
      pred_real_exp = model.D_exp(model._apply_exp_discriminator_view(real_exp))
      pred_fake_exp = model.D_exp(model._apply_exp_discriminator_view(fake_exp))
      pred_real_sim = model.D_sim(real_sim)
      pred_fake_sim = model.D_sim(fake_sim)
      loss_D_exp = 0.5 * (model.gan_loss(pred_real_exp, True) + model.gan_loss(pred_fake_exp, False))
      loss_D_sim = 0.5 * (model.gan_loss(pred_real_sim, True) + model.gan_loss(pred_fake_sim, False))
      if float(cfg.lambda_noise_adv) > 0.0:
        pred_real_noise = model.D_noise(model._apply_noise_discriminator_view(real_exp, deterministic=True))
        pred_fake_noise = model.D_noise(model._apply_noise_discriminator_view(fake_exp, deterministic=True))
        loss_D_noise = 0.5 * (model.gan_loss(pred_real_noise, True) + model.gan_loss(pred_fake_noise, False))
        stats_D_noise = _disc_stats(pred_real_noise, pred_fake_noise, cfg.gan_mode)
      else:
        loss_D_noise = torch.tensor(0.0, device=device)
        stats_D_noise = {'real_score': 0.0, 'fake_score': 0.0, 'acc': 0.0}
      stats_D_exp = _disc_stats(pred_real_exp, pred_fake_exp, cfg.gan_mode)
      stats_D_sim = _disc_stats(pred_real_sim, pred_fake_sim, cfg.gan_mode)
      batch_total = (
          loss_cycle_sim
          + loss_cycle_exp
          + loss_idt_exp
          + loss_idt_sim
          + reg_losses['keep_sim_to_exp']
          + reg_losses['keep_roi_sim_to_exp']
          + reg_losses['delta_smooth_sim_to_exp']
          + reg_losses['delta_mag_sim_to_exp']
          + reg_losses['highpass_keep_sim_to_exp']
          + reg_losses['peak_integral_sim_to_exp']
          + reg_losses['peak_position_sim_to_exp']
          + reg_losses['baseline_smooth_sim_to_exp']
          + reg_losses['lowpass_keep_roi_sim_to_exp']
      )
      total += float(batch_total.item())
      cycle_sim_sum += float(loss_cycle_sim.item())
      cycle_exp_sum += float(loss_cycle_exp.item())
      idt_exp_sum += float(loss_idt_exp.item())
      idt_sim_sum += float(loss_idt_sim.item())
      keep_sum += float(reg_losses['keep_sim_to_exp'].item())
      keep_roi_sum += float(reg_losses['keep_roi_sim_to_exp'].item())
      delta_smooth_sum += float(reg_losses['delta_smooth_sim_to_exp'].item())
      delta_mag_sum += float(reg_losses['delta_mag_sim_to_exp'].item())
      highpass_keep_sum += float(reg_losses['highpass_keep_sim_to_exp'].item())
      lowpass_keep_roi_sum += float(reg_losses['lowpass_keep_roi_sim_to_exp'].item())
      peak_integral_sum += float(reg_losses['peak_integral_sim_to_exp'].item())
      peak_position_sum += float(reg_losses['peak_position_sim_to_exp'].item())
      baseline_smooth_sum += float(reg_losses['baseline_smooth_sim_to_exp'].item())
      d_exp_sum += float(loss_D_exp.item())
      d_sim_sum += float(loss_D_sim.item())
      d_noise_sum += float(loss_D_noise.item())
      d_exp_real_score_sum += stats_D_exp['real_score']
      d_exp_fake_score_sum += stats_D_exp['fake_score']
      d_exp_acc_sum += stats_D_exp['acc']
      d_sim_real_score_sum += stats_D_sim['real_score']
      d_sim_fake_score_sum += stats_D_sim['fake_score']
      d_sim_acc_sum += stats_D_sim['acc']
      d_noise_real_score_sum += stats_D_noise['real_score']
      d_noise_fake_score_sum += stats_D_noise['fake_score']
      d_noise_acc_sum += stats_D_noise['acc']
      num_batches += 1

  denom = max(1, num_batches)
  return {
      'val_total': total / denom,
      'val_cycle_sim': cycle_sim_sum / denom,
      'val_cycle_exp': cycle_exp_sum / denom,
      'val_idt_exp': idt_exp_sum / denom,
      'val_idt_sim': idt_sim_sum / denom,
      'val_keep_sim_to_exp': keep_sum / denom,
      'val_keep_roi_sim_to_exp': keep_roi_sum / denom,
      'val_delta_smooth_sim_to_exp': delta_smooth_sum / denom,
      'val_delta_mag_sim_to_exp': delta_mag_sum / denom,
      'val_highpass_keep_sim_to_exp': highpass_keep_sum / denom,
      'val_lowpass_keep_roi_sim_to_exp': lowpass_keep_roi_sum / denom,
      'val_peak_integral_sim_to_exp': peak_integral_sum / denom,
      'val_peak_position_sim_to_exp': peak_position_sum / denom,
      'val_baseline_smooth_sim_to_exp': baseline_smooth_sum / denom,
      'val_D_exp': d_exp_sum / denom,
      'val_D_sim': d_sim_sum / denom,
      'val_D_noise': d_noise_sum / denom,
      'val_D_exp_real_score': d_exp_real_score_sum / denom,
      'val_D_exp_fake_score': d_exp_fake_score_sum / denom,
      'val_D_exp_acc': d_exp_acc_sum / denom,
      'val_D_sim_real_score': d_sim_real_score_sum / denom,
      'val_D_sim_fake_score': d_sim_fake_score_sum / denom,
      'val_D_sim_acc': d_sim_acc_sum / denom,
      'val_D_noise_real_score': d_noise_real_score_sum / denom,
      'val_D_noise_fake_score': d_noise_fake_score_sum / denom,
      'val_D_noise_acc': d_noise_acc_sum / denom,
  }


def train_cyclegan_torch(
    sim_data: np.ndarray,
    exp_data: np.ndarray,
    epochs: int = 100,
    batch_size: int = 8,
    cfg: Optional[CycleGANConfig] = None,
    out_dir: Optional[str] = None,
    checkpoint_prefix: str = 'CycleGAN',
    save_every: int = 10,
    resume_from: Optional[str] = None,
    val_sim: Optional[np.ndarray] = None,
    val_exp: Optional[np.ndarray] = None,
    val_every: int = 1,
    val_batch_size: Optional[int] = None,
    verbose: int = 1,
    seed: int = 42,
) -> Tuple[CycleGANTorch, Dict[str, list]]:
  if cfg is None:
    cfg = CycleGANConfig()
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  torch.manual_seed(int(seed))
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(int(seed))

  sim_cl = _as_cl(sim_data)
  exp_cl = _as_cl(exp_data)
  val_sim_cl = None if val_sim is None else _as_cl(val_sim)
  val_exp_cl = None if val_exp is None else _as_cl(val_exp)
  has_val = val_sim_cl is not None and val_exp_cl is not None and len(val_sim_cl) > 0 and len(val_exp_cl) > 0
  val_batch_size = batch_size if not val_batch_size or val_batch_size <= 0 else val_batch_size

  # Build unpaired loader by zipping independent shuffles
  num_sim, num_exp = sim_cl.shape[0], exp_cl.shape[0]
  steps_per_epoch = max(num_sim, num_exp) // batch_size

  model = CycleGANTorch(cfg).to(device)
  if bool(cfg.nonroi_baseline_anchor):
    mean_sim = sim_cl.mean(axis=0).astype(np.float32)  # (C, L)
    model.set_nonroi_baseline_mean(torch.from_numpy(mean_sim).to(device))
    if verbose:
      print(f'[CycleGANTorch] nonroi_baseline_anchor ON; mean(sim) set '
            f'shape={tuple(mean_sim.shape)} RMS={float(np.sqrt((mean_sim**2).mean())):.5f}')
  if model.latent_losses_enabled():
    # exp_cl is tiled to the sim length; the targets need the unique real spectra.
    exp_unique = np.unique(exp_cl.reshape(exp_cl.shape[0], -1), axis=0).reshape(-1, *exp_cl.shape[1:])
    rep = model.set_latent_targets(torch.from_numpy(exp_unique).to(device), seed=int(seed))
    if verbose:
      print(f'[CycleGANTorch] latent targets from {rep["n_real"]} unique real spectra: '
            f'd_real={rep["d_real"]:.5f} sub_k={rep["sub_k"]} '
            f'(explains {rep["sub_explained"]*100:.1f}% of real smooth non-ROI variance); '
            f'wmean_k={rep["wmean_k"]} (explains {rep["wmean_explained"]*100:.1f}% of raw non-ROI variance, '
            f'sd {rep["wmean_sd_first"]:.4f}..{rep["wmean_sd_last"]:.5f})')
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
  sched_D_sim = build_scheduler(
      model.opt_D_sim,
      policy=cfg.lr_policy,
      total_epochs=epochs,
      warmup_epochs=cfg.lr_warmup_epochs,
      decay_start_epoch=cfg.lr_decay_start_epoch,
      min_lr_scale=cfg.min_lr_scale,
      step_size=cfg.lr_step_size,
      step_gamma=cfg.lr_step_gamma,
  )
  sched_D_noise = build_scheduler(
      model.opt_D_noise,
      policy=cfg.lr_policy,
      total_epochs=epochs,
      warmup_epochs=cfg.lr_warmup_epochs,
      decay_start_epoch=cfg.lr_decay_start_epoch,
      min_lr_scale=cfg.min_lr_scale,
      step_size=cfg.lr_step_size,
      step_gamma=cfg.lr_step_gamma,
  )

  history = _history_template()
  start_epoch = 1
  best_val_total = None
  rng = np.random.default_rng(int(seed))
  if resume_from:
    checkpoint = load_training_checkpoint(
        resume_from,
        model,
        device,
        sched_G=sched_G,
        sched_D_exp=sched_D_exp,
        sched_D_sim=sched_D_sim,
        sched_D_noise=sched_D_noise,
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
    if verbose:
      print(f"Resuming {checkpoint_prefix} from {resume_from} at epoch {start_epoch}")
    if start_epoch > epochs and verbose:
      print(f"{checkpoint_prefix} already reached epoch {start_epoch - 1}; no new epochs to run for target {epochs}.")

  for ep in range(start_epoch, epochs + 1):
    # Drives the g_steps curriculum (no-op unless cfg.g_steps_start is set).
    model.current_epoch = ep
    # fresh permutation each epoch
    idx_sim = rng.permutation(num_sim)
    idx_exp = rng.permutation(num_exp)
    pos_sim = 0
    pos_exp = 0
    # Accumulate per-key loss sums over all steps in the epoch so history stores
    # the epoch MEAN, not the noisy final-mini-batch value (Phase 0 hygiene).
    loss_accum: Dict[str, float] = {}
    n_accum_steps = 0
    for _ in range(steps_per_epoch):
      batch_sim = sim_cl[idx_sim[pos_sim:pos_sim+batch_size]]
      batch_exp = exp_cl[idx_exp[pos_exp:pos_exp+batch_size]]
      if batch_sim.shape[0] < batch_size:
        pos_sim = 0
        idx_sim = rng.permutation(num_sim)
        batch_sim = sim_cl[idx_sim[pos_sim:pos_sim+batch_size]]
      if batch_exp.shape[0] < batch_size:
        pos_exp = 0
        idx_exp = rng.permutation(num_exp)
        batch_exp = exp_cl[idx_exp[pos_exp:pos_exp+batch_size]]
      pos_sim += batch_size
      pos_exp += batch_size
      # to torch tensors (N,2,L)
      real_sim = torch.from_numpy(batch_sim).to(device)
      real_exp = torch.from_numpy(batch_exp).to(device)
      # conv1d expects (N,C,L)
      losses = model.train_step(real_sim, real_exp, device)
      for k, v in losses.items():
        loss_accum[k] = loss_accum.get(k, 0.0) + float(v)
      n_accum_steps += 1
    if n_accum_steps > 0:
      for k, v in loss_accum.items():
        history[k].append(v / n_accum_steps)
      history['lr_G'].append(float(model.opt_G.param_groups[0]['lr']))
      history['lr_D_exp'].append(float(model.opt_D_exp.param_groups[0]['lr']))
      history['lr_D_sim'].append(float(model.opt_D_sim.param_groups[0]['lr']))
      history['lr_D_noise'].append(float(model.opt_D_noise.param_groups[0]['lr']))
    val_metrics = None
    val_d_healthy = False
    is_new_best = False
    if has_val and ep % max(1, val_every) == 0:
      val_metrics = evaluate_cyclegan_torch(model, val_sim_cl, val_exp_cl, val_batch_size, cfg, device)
      val_d_healthy = _d_losses_are_healthy(val_metrics, cfg)
      current_val_total = val_metrics['val_total']
      if val_d_healthy and (best_val_total is None or current_val_total < best_val_total):
        best_val_total = current_val_total
        is_new_best = True
    history['val_total'].append(None if val_metrics is None else float(val_metrics['val_total']))
    history['val_cycle_sim'].append(None if val_metrics is None else float(val_metrics['val_cycle_sim']))
    history['val_cycle_exp'].append(None if val_metrics is None else float(val_metrics['val_cycle_exp']))
    history['val_idt_exp'].append(None if val_metrics is None else float(val_metrics['val_idt_exp']))
    history['val_idt_sim'].append(None if val_metrics is None else float(val_metrics['val_idt_sim']))
    history['val_keep_sim_to_exp'].append(None if val_metrics is None else float(val_metrics['val_keep_sim_to_exp']))
    history['val_keep_roi_sim_to_exp'].append(None if val_metrics is None else float(val_metrics['val_keep_roi_sim_to_exp']))
    history['val_delta_smooth_sim_to_exp'].append(None if val_metrics is None else float(val_metrics['val_delta_smooth_sim_to_exp']))
    history['val_delta_mag_sim_to_exp'].append(None if val_metrics is None else float(val_metrics['val_delta_mag_sim_to_exp']))
    history['val_highpass_keep_sim_to_exp'].append(None if val_metrics is None else float(val_metrics['val_highpass_keep_sim_to_exp']))
    history['val_lowpass_keep_roi_sim_to_exp'].append(None if val_metrics is None else float(val_metrics['val_lowpass_keep_roi_sim_to_exp']))
    history['val_peak_integral_sim_to_exp'].append(None if val_metrics is None else float(val_metrics['val_peak_integral_sim_to_exp']))
    history['val_peak_position_sim_to_exp'].append(None if val_metrics is None else float(val_metrics['val_peak_position_sim_to_exp']))
    history['val_baseline_smooth_sim_to_exp'].append(None if val_metrics is None else float(val_metrics['val_baseline_smooth_sim_to_exp']))
    history['val_D_exp'].append(None if val_metrics is None else float(val_metrics['val_D_exp']))
    history['val_D_sim'].append(None if val_metrics is None else float(val_metrics['val_D_sim']))
    history['val_D_noise'].append(None if val_metrics is None else float(val_metrics['val_D_noise']))
    history['val_D_exp_real_score'].append(None if val_metrics is None else float(val_metrics['val_D_exp_real_score']))
    history['val_D_exp_fake_score'].append(None if val_metrics is None else float(val_metrics['val_D_exp_fake_score']))
    history['val_D_exp_acc'].append(None if val_metrics is None else float(val_metrics['val_D_exp_acc']))
    history['val_D_sim_real_score'].append(None if val_metrics is None else float(val_metrics['val_D_sim_real_score']))
    history['val_D_sim_fake_score'].append(None if val_metrics is None else float(val_metrics['val_D_sim_fake_score']))
    history['val_D_sim_acc'].append(None if val_metrics is None else float(val_metrics['val_D_sim_acc']))
    history['val_D_noise_real_score'].append(None if val_metrics is None else float(val_metrics['val_D_noise_real_score']))
    history['val_D_noise_fake_score'].append(None if val_metrics is None else float(val_metrics['val_D_noise_fake_score']))
    history['val_D_noise_acc'].append(None if val_metrics is None else float(val_metrics['val_D_noise_acc']))
    history['val_d_healthy'].append(None if val_metrics is None else bool(val_d_healthy))
    history['best_val_total'].append(None if best_val_total is None else float(best_val_total))
    if is_new_best and out_dir and val_metrics is not None:
      best_report_metrics = {
          **val_metrics,
          'val_d_healthy': bool(val_d_healthy),
          'best_min_D_exp': float(cfg.best_min_D_exp),
          'best_min_D_sim': float(cfg.best_min_D_sim),
          'best_max_D_exp': float(cfg.best_max_D_exp),
          'best_max_D_sim': float(cfg.best_max_D_sim),
      }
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
          sched_D_sim=sched_D_sim,
          sched_D_noise=sched_D_noise,
      )
      save_best_report(out_dir, checkpoint_prefix, ep, best_report_metrics)
    if verbose:
      msg = (
          f"Epoch {ep}/{epochs} - "
          f"G_total={history['G_total'][-1]:.4f} "
          f"D_exp={history['D_exp'][-1]:.4f} "
          f"D_sim={history['D_sim'][-1]:.4f} "
          f"D_noise={history['D_noise'][-1]:.4f} "
          f"lrG={history['lr_G'][-1]:.2e} "
          f"lrDexp={history['lr_D_exp'][-1]:.2e} "
          f"lrDsim={history['lr_D_sim'][-1]:.2e} "
          f"lrDnoise={history['lr_D_noise'][-1]:.2e}"
      )
      if model.latent_losses_enabled():
        msg += (f" lat_div={history['latent_div'][-1]:.4f} lat_inv={history['latent_inv'][-1]:.4f}"
                f" lat_sub={history['latent_sub'][-1]:.4f} lat_wmean={history['latent_wmean'][-1]:.4f}"
                f" lat_wvar={history['latent_wvar'][-1]:.4f}")
      if val_metrics is not None:
        best_text = 'nan' if best_val_total is None else f'{best_val_total:.4f}'
        msg += (
            f" val={val_metrics['val_total']:.4f} "
            f"valDexp={val_metrics['val_D_exp']:.4f} "
            f"valDsim={val_metrics['val_D_sim']:.4f} "
            f"valDnoise={val_metrics['val_D_noise']:.4f} "
            f"valDacc={val_metrics['val_D_exp_acc']:.2f}/{val_metrics['val_D_sim_acc']:.2f}/{val_metrics['val_D_noise_acc']:.2f} "
            f"d_ok={int(val_d_healthy)} "
            f"best={best_text}"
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
    if sched_D_sim is not None:
      if isinstance(sched_D_sim, ReduceLROnPlateau):
        sched_D_sim.step(history['val_total'][-1] if history['val_total'][-1] is not None else history['D_sim'][-1])
      else:
        sched_D_sim.step()
    if sched_D_noise is not None:
      if isinstance(sched_D_noise, ReduceLROnPlateau):
        sched_D_noise.step(history['val_total'][-1] if history['val_total'][-1] is not None else history['D_noise'][-1])
      else:
        sched_D_noise.step()
    if out_dir:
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
          sched_D_sim=sched_D_sim,
          sched_D_noise=sched_D_noise,
      )
      if ep % max(1, save_every) == 0 or ep == epochs:
        epoch_filename = f'{checkpoint_prefix}_epoch{ep:03d}.pt'
        save_training_checkpoint(
            model,
            out_dir,
            filename=epoch_filename,
            epoch=ep,
            total_epochs=epochs,
            history=history,
            cfg=cfg,
            numpy_rng_state=rng.bit_generator.state,
            sched_G=sched_G,
            sched_D_exp=sched_D_exp,
            sched_D_sim=sched_D_sim,
            sched_D_noise=sched_D_noise,
        )

  return model, history
