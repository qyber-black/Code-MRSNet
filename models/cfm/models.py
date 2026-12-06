# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

# models/cfm/models.py - spectral conditional CFM route
#
# Networks for the spectral-domain CFM with a frozen-quantifier label anchor.
# QEncoder1D mirrors models/flow ConcentrationEncoder1D so the route stays
# self-contained (CONTRIBUTING rule: no cross-imports between models/<name>/).

from __future__ import annotations

import torch
import torch.nn as nn


class QEncoder1D(nn.Module):
  """Compact conv quantifier used as the frozen label anchor."""

  def __init__(self, in_channels: int = 2, out_features: int = 5, base: int = 64):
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

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.head(self.features(x))


class _ResBlock(nn.Module):
  def __init__(self, ch: int):
    super().__init__()
    self.block = nn.Sequential(
        nn.ReflectionPad1d(1),
        nn.Conv1d(ch, ch, kernel_size=3, bias=False),
        nn.InstanceNorm1d(ch, affine=False, track_running_stats=False),
        nn.SiLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(ch, ch, kernel_size=3, bias=False),
        nn.InstanceNorm1d(ch, affine=False, track_running_stats=False),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + self.block(x)


class VectorField1D(nn.Module):
  """v(x, t) for the spectral CFM. Time enters as a broadcast constant channel.

  Conv encoder-resnet-decoder mirroring the proven ResnetGenerator1D layout
  (the only backbone family that has survived non-ROI spectral work).
  """

  def __init__(self, in_channels: int = 2, base: int = 64, n_blocks: int = 6,
               cond_channels: int = 0):
    super().__init__()
    self.cond_channels = cond_channels
    self.inp = nn.Sequential(
        nn.ReflectionPad1d(3),
        nn.Conv1d(in_channels + cond_channels + 1, base, kernel_size=7, bias=False),
        nn.InstanceNorm1d(base, affine=False, track_running_stats=False),
        nn.SiLU(inplace=True),
    )
    self.down = nn.Sequential(
        nn.Conv1d(base, base * 2, kernel_size=3, stride=2, padding=1, bias=False),
        nn.InstanceNorm1d(base * 2, affine=False, track_running_stats=False),
        nn.SiLU(inplace=True),
        nn.Conv1d(base * 2, base * 4, kernel_size=3, stride=2, padding=1, bias=False),
        nn.InstanceNorm1d(base * 4, affine=False, track_running_stats=False),
        nn.SiLU(inplace=True),
    )
    self.mid = nn.Sequential(*[_ResBlock(base * 4) for _ in range(n_blocks)])
    self.up = nn.Sequential(
        nn.ConvTranspose1d(base * 4, base * 2, kernel_size=4, stride=2, padding=1, bias=False),
        nn.InstanceNorm1d(base * 2, affine=False, track_running_stats=False),
        nn.SiLU(inplace=True),
        nn.ConvTranspose1d(base * 2, base, kernel_size=4, stride=2, padding=1, bias=False),
        nn.InstanceNorm1d(base, affine=False, track_running_stats=False),
        nn.SiLU(inplace=True),
    )
    self.out = nn.Sequential(nn.ReflectionPad1d(3), nn.Conv1d(base, in_channels, kernel_size=7))

  def forward(self, x: torch.Tensor, t: torch.Tensor,
              cond: torch.Tensor | None = None) -> torch.Tensor:
    tc = t.view(-1, 1, 1).expand(-1, 1, x.shape[-1])
    parts = [x, tc] if cond is None else [x, cond, tc]
    h = self.inp(torch.cat(parts, dim=1))
    h = self.up(self.mid(self.down(h)))
    return self.out(h)
