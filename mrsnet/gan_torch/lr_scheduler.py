# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

import math

from torch.optim import Optimizer, lr_scheduler


def _clamp_epoch_count(value: int, total_epochs: int) -> int:
  return max(0, min(int(value), max(0, total_epochs - 1)))


def _resolve_decay_start(total_epochs: int, warmup_epochs: int, decay_start_epoch: int) -> int:
  if total_epochs <= 1:
    return 0
  if decay_start_epoch >= 0:
    return max(warmup_epochs, min(int(decay_start_epoch), total_epochs - 1))
  auto_start = max(warmup_epochs, int(math.ceil(total_epochs * 0.4)))
  return min(auto_start, total_epochs - 1)


def build_scheduler(
    optimizer: Optimizer,
    *,
    policy: str,
    total_epochs: int,
    warmup_epochs: int = 0,
    decay_start_epoch: int = -1,
    min_lr_scale: float = 0.1,
    step_size: int = 10,
    step_gamma: float = 0.5,
) -> lr_scheduler.LRScheduler | None:
  """Build a scheduler for CycleGAN training.

  The default warmup-cosine policy is tuned for short/medium adversarial
  training runs: a brief warmup avoids unstable early updates, a hold phase
  preserves the base LR while the adversarial game settles, and cosine decay
  lowers the LR smoothly without the abrupt late-stage drop of linear decay.
  """

  policy = policy.lower()
  if policy == 'none':
    return None

  total_epochs = max(1, int(total_epochs))
  warmup_epochs = _clamp_epoch_count(warmup_epochs, total_epochs)
  min_lr_scale = float(min_lr_scale)
  if not 0.0 < min_lr_scale <= 1.0:
    raise ValueError('min_lr_scale must be in (0, 1].')

  if policy == 'warmup_cosine':
    decay_start = _resolve_decay_start(total_epochs, warmup_epochs, decay_start_epoch)

    def lambda_rule(epoch: int) -> float:
      if total_epochs <= 1:
        return 1.0
      if warmup_epochs > 0 and epoch < warmup_epochs:
        # Start from 30% of base LR to reduce early discriminator shocks.
        return 0.3 + 0.7 * ((epoch + 1) / warmup_epochs)
      if epoch < decay_start:
        return 1.0
      if decay_start >= total_epochs - 1:
        return 1.0
      progress = (epoch - decay_start) / (total_epochs - 1 - decay_start)
      progress = min(max(progress, 0.0), 1.0)
      cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
      return min_lr_scale + (1.0 - min_lr_scale) * cosine

    return lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)

  if policy == 'linear':
    decay_start = _resolve_decay_start(total_epochs, warmup_epochs, decay_start_epoch)

    def lambda_rule(epoch: int) -> float:
      if total_epochs <= 1:
        return 1.0
      if warmup_epochs > 0 and epoch < warmup_epochs:
        return 0.3 + 0.7 * ((epoch + 1) / warmup_epochs)
      if epoch < decay_start:
        return 1.0
      if decay_start >= total_epochs - 1:
        return 1.0
      progress = (epoch - decay_start) / (total_epochs - 1 - decay_start)
      progress = min(max(progress, 0.0), 1.0)
      return 1.0 - (1.0 - min_lr_scale) * progress

    return lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)

  if policy == 'step':
    return lr_scheduler.StepLR(optimizer, step_size=max(1, int(step_size)), gamma=float(step_gamma))

  if policy == 'cosine':
    eta_min = optimizer.param_groups[0]['lr'] * min_lr_scale
    return lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=eta_min)

  if policy == 'plateau':
    return lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=float(step_gamma),
        threshold=0.01,
        patience=max(1, step_size // 2),
    )

  raise ValueError(f'Unknown lr policy: {policy}')
