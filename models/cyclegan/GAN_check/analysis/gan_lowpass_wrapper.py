#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Low-pass overlay wrapper for the OFF CycleGAN generator: output = x + L(G(x) - x).

L is a fixed Gaussian smoothing along the frequency axis of each lane (reflect padding). Smoothing the
change with a Gaussian kernel of FWHM w Hz means every feature the generator can add is at least w Hz
wide (a delta becomes a Gaussian line of FWHM w), so it cannot create or reshape a metabolite-width peak:
the training lines are at most about 17 Hz wide (NAA magnitude FWHM p95 of the broadened Simulation_B rows),
and CUTOFF_FWHM_HZ = 25 Hz lies above that while still passing broad macromolecule (15-25 Hz and broader
after the kernel), baseline and residual-water/lipid shapes. It can still shift the level under a peak (a
broad baseline), which the full-band projection penalty and the label measure (cubic baseline) treat as
baseline, not metabolite.

During training the wrapper replaces CycleGANTorch._g_sim_to_exp (every use of the sim-to-exp generator:
forward, cycle and identity paths), and at inference LowPassGenerator wraps the trained generator module.
"""

from __future__ import annotations

import contextlib

import numpy as np

F = 2048
HZ_PER_BIN = 3.5 * 123.23 / (F - 1)
CUTOFF_FWHM_HZ = 25.0


def sigma_bins(fwhm_hz: float = CUTOFF_FWHM_HZ) -> float:
  return fwhm_hz / HZ_PER_BIN / (2 * np.sqrt(2 * np.log(2)))


def kernel(fwhm_hz: float = CUTOFF_FWHM_HZ) -> np.ndarray:
  s = sigma_bins(fwhm_hz)
  half = int(np.ceil(4 * s))
  x = np.arange(-half, half + 1)
  k = np.exp(-0.5 * (x / s) ** 2)
  return (k / k.sum()).astype(np.float32)


def smooth_torch(d, k_np: np.ndarray):
  """Gaussian smoothing of [B, C, L] along L, per channel, reflect padding."""
  import torch
  import torch.nn.functional as tf
  k = torch.as_tensor(k_np, dtype=d.dtype, device=d.device).view(1, 1, -1)
  c = d.shape[1]
  pad = (k.shape[-1] - 1) // 2
  x = tf.pad(d, (pad, pad), mode="reflect")
  return tf.conv1d(x, k.expand(c, 1, -1), groups=c)


@contextlib.contextmanager
def installed(fwhm_hz: float = CUTOFF_FWHM_HZ):
  """Replace the model's sim-to-exp generator call by x + L(G(x) - x) for the duration."""
  from unittest.mock import patch

  from mrsnet.gan_torch.cyclegan_1d import CycleGANTorch
  original = CycleGANTorch._g_sim_to_exp
  k_np = kernel(fwhm_hz)

  def wrapped(model, x, noise_cond=None):
    raw = original(model, x, noise_cond)
    return x + smooth_torch(raw - x, k_np)

  with patch.object(CycleGANTorch, "_g_sim_to_exp", wrapped):
    yield


def low_pass_generator(generator, fwhm_hz: float = CUTOFF_FWHM_HZ):
  """The trained generator module wrapped for inference: x -> x + L(G(x) - x)."""
  import torch

  class LowPassGenerator(torch.nn.Module):
    def __init__(self, g):
      super().__init__()
      self.g = g
      self.k = kernel(fwhm_hz)

    def forward(self, x):
      return x + smooth_torch(self.g(x) - x, self.k)

  return LowPassGenerator(generator).eval()


def self_test(fwhm_hz: float = CUTOFF_FWHM_HZ) -> dict:
  """A delta change becomes a Gaussian of the cut-off width; a smooth change passes almost unchanged."""
  import torch
  d = torch.zeros(1, 2, F)
  d[0, 0, F // 2] = 1.0
  out = smooth_torch(d, kernel(fwhm_hz))[0, 0].numpy()
  half = out.max() / 2
  above = np.flatnonzero(out >= half)
  width_hz = (above[-1] - above[0] + 1) * HZ_PER_BIN
  x = torch.linspace(-1, 1, F)
  smooth = torch.stack([1 + 0.5 * x - 0.3 * x ** 2, 0.2 * x ** 3]).unsqueeze(0)
  kept = float((smooth_torch(smooth, kernel(fwhm_hz))[..., 200:-200] - smooth[..., 200:-200]).abs().max()
               / smooth.abs().max())
  return {"cutoff_fwhm_hz": fwhm_hz, "sigma_bins": sigma_bins(fwhm_hz), "kernel_length": int(len(kernel(fwhm_hz))),
          "delta_output_fwhm_hz": float(width_hz), "smooth_change_rel_error_interior": kept}
