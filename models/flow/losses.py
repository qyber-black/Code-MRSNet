# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Loss utilities for the standalone flow framework."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from models.flow.data import DEFAULT_ROI_WINDOWS, ppm_axis
from models.flow.models import ConditionalRectifiedFlow, FlowCondition


def concentration_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  """Balanced L1/MSE concentration loss."""

  return 0.5 * F.l1_loss(pred, target) + 0.5 * F.mse_loss(pred, target)


def feature_distillation_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
  """Balanced feature distillation loss with safe shape handling."""

  if student.shape != teacher.shape:
    return student.new_zeros(())
  return 0.5 * F.l1_loss(student, teacher) + 0.5 * F.mse_loss(student, teacher)


def roi_weight_mask(
    length: int,
    windows: dict[str, tuple[float, float]] | None = None,
    *,
    boost: float = 4.0,
    boost_per_window: dict[str, float] | None = None,
) -> torch.Tensor:
  """ROI mask that emphasizes metabolite-rich regions.

  `boost_per_window` overrides the global `boost` for specific window names — used for
  metabolite-aware loss weighting (e.g., higher weight on the Cr 3.03 ppm singlet without
  raising the broader GABA region). Per-window overrides take precedence; later windows
  overwrite earlier ones in their bin range, so list narrower targeted windows AFTER broader
  ones if you want the targeted boost to win.
  """

  ppm = ppm_axis(length).astype(np.float32)
  weights = np.ones(length, dtype=np.float32)
  boost_map = boost_per_window or {}
  items = list((windows or DEFAULT_ROI_WINDOWS).items())
  for name, (lo, hi) in items:
    left = min(float(lo), float(hi))
    right = max(float(lo), float(hi))
    w = float(boost_map.get(name, boost))
    weights[(ppm >= left) & (ppm <= right)] = w
  return torch.from_numpy(weights)


def peak_preservation_loss(fake: torch.Tensor, content: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
  """Weighted peak-preservation loss."""

  w = mask.to(fake.device).view(1, 1, -1)
  return torch.mean(torch.abs(fake - content) * w)


def keep_loss(fake: torch.Tensor, content: torch.Tensor) -> torch.Tensor:
  """Soft keep-close regularizer."""

  return F.l1_loss(fake, content)


def residual_reconstruction_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  """Simple residual reconstruction objective."""

  return F.l1_loss(recon, target) + 0.5 * F.mse_loss(recon, target)


def smoothness_loss(delta: torch.Tensor) -> torch.Tensor:
  """Temporal smoothness penalty on generated residuals."""

  if delta.shape[-1] <= 1:
    return delta.new_zeros(())
  return torch.mean(torch.abs(delta[..., 1:] - delta[..., :-1]))


def fft_regularization_loss(delta: torch.Tensor) -> torch.Tensor:
  """Discourage strongly structured residual artifacts."""

  fft = torch.fft.rfft(delta, dim=-1)
  mag = torch.abs(fft)
  return torch.var(mag)


def apply_residual_tanh_clamp(delta: torch.Tensor, content: torch.Tensor, *, ratio: float) -> torch.Tensor:
  """Clamp residual magnitude relative to the content scale."""

  if ratio <= 0.0:
    return delta
  content_scale = torch.abs(content).amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
  limit = float(ratio) * content_scale
  return limit * torch.tanh(delta / limit)


def apply_residual_roi_gate(
    delta: torch.Tensor,
    roi_mask: torch.Tensor,
    *,
    attenuation: float,
) -> torch.Tensor:
  """Attenuate residual updates inside metabolite-rich ROIs."""

  if attenuation >= 1.0:
    return delta
  mask = roi_mask.to(delta.device, dtype=delta.dtype)
  if mask.ndim == 1:
    mask = mask.view(1, 1, -1)
  gate = (1.0 - mask) + (float(attenuation) * mask)
  return delta * gate


def residual_energy_loss(delta: torch.Tensor, content: torch.Tensor) -> torch.Tensor:
  """Penalize residual energy relative to the content amplitude."""

  content_scale = torch.abs(content).amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
  normalized = delta / content_scale
  return torch.mean(normalized**2)


def peak_residual_energy_loss(
    delta: torch.Tensor,
    content: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
  """Penalize generated residual magnitude specifically inside metabolite windows."""

  if mask.ndim == 1:
    mask = mask.view(1, 1, -1)
  mask = mask.to(device=delta.device, dtype=delta.dtype)
  content_scale = torch.abs(content).amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
  normalized = torch.abs(delta / content_scale)
  denom = torch.clamp(torch.sum(mask) * float(delta.shape[0] * delta.shape[1]), min=1.0)
  return torch.sum(normalized * mask) / denom


def style_leakage_loss(style: torch.Tensor, concentrations: torch.Tensor) -> torch.Tensor:
  """Penalize linear concentration leakage into the style token."""

  if style.shape[0] < 2:
    return style.new_zeros(())
  style_c = style - torch.mean(style, dim=0, keepdim=True)
  conc_c = concentrations - torch.mean(concentrations, dim=0, keepdim=True)
  cov = (style_c.T @ conc_c) / max(style.shape[0] - 1, 1)
  return torch.mean(cov**2)


def sliced_wasserstein_loss(x: torch.Tensor, y: torch.Tensor, *, n_projections: int = 32) -> torch.Tensor:
  """Differentiable sliced Wasserstein distance on flattened samples."""

  x_flat = x.flatten(start_dim=1)
  y_flat = y.flatten(start_dim=1)
  if x_flat.shape[0] == 0 or y_flat.shape[0] == 0:
    return x.new_zeros(())
  out_size = max(x_flat.shape[0], y_flat.shape[0])
  total = x.new_zeros(())
  for _ in range(max(int(n_projections), 1)):
    direction = torch.randn(x_flat.shape[1], device=x.device, dtype=x.dtype)
    direction = direction / torch.clamp(torch.norm(direction), min=1e-6)
    proj_x = torch.sort(x_flat @ direction).values
    proj_y = torch.sort(y_flat @ direction).values
    if proj_x.numel() != out_size:
      proj_x = F.interpolate(
          proj_x.view(1, 1, -1),
          size=out_size,
          mode="linear",
          align_corners=True,
      ).view(-1)
    if proj_y.numel() != out_size:
      proj_y = F.interpolate(
          proj_y.view(1, 1, -1),
          size=out_size,
          mode="linear",
          align_corners=True,
      ).view(-1)
    total = total + torch.mean(torch.abs(proj_x - proj_y))
  return total / max(int(n_projections), 1)


def soft_peak_residual_l2_loss(delta: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
  """L2 penalty on residual inside soft-weighted metabolite windows.

  Implements λ_peak · ‖(content + r̂)·M − content·M‖_2 = λ_peak · ‖r̂·M‖_2.
  Uses a soft (boosted) mask, not a binary one — hard ROI suppression hurt
  NAA/Glu in KFold_5-13 export.
  """

  w = mask.to(device=delta.device, dtype=delta.dtype)
  if w.ndim == 1:
    w = w.view(1, 1, -1)
  return torch.mean((delta * w) ** 2)


def smoothness_l2_loss(delta: torch.Tensor) -> torch.Tensor:
  """L2 temporal smoothness penalty on generated residuals."""

  if delta.shape[-1] <= 1:
    return delta.new_zeros(())
  diff = delta[..., 1:] - delta[..., :-1]
  return torch.mean(diff ** 2)


def torch_hilbert(x: torch.Tensor) -> torch.Tensor:
  """Hilbert transform along the last axis (PyTorch / autograd-friendly).

  Returns H{x} = imag(analytic_signal(x)). For an even-length real signal,
  the standard recipe is: FFT → zero negative freqs, double positive freqs,
  keep DC and Nyquist as-is → IFFT → take imag.

  For an MRS spectrum where the FID is one-sided in time, FFT'd spectrum
  satisfies imag = -H{real} (Lorentzian / analytic-signal property).
  """
  n = x.shape[-1]
  X = torch.fft.fft(x, dim=-1)
  h_filter = torch.zeros(n, dtype=X.real.dtype, device=X.device)
  if n % 2 == 0:
    h_filter[0] = 1.0
    h_filter[n // 2] = 1.0
    h_filter[1:n // 2] = 2.0
  else:
    h_filter[0] = 1.0
    h_filter[1:(n + 1) // 2] = 2.0
  analytic = torch.fft.ifft(X * h_filter, dim=-1)
  return analytic.imag


def hilbert_consistency_loss(fake_2ch: torch.Tensor) -> torch.Tensor:
  """Analytic-signal consistency: penalize deviation from imag = -H{real}.

  For MRS spectra (FFT of one-sided FID), the real and imaginary
  channels are linked by the Hilbert transform up to a global sign.
  Empirical sign on clean SIM verified 2026-05-15: imag = -H{real}
  with residual MSE 0.00005 (essentially exact).

  Flow generators damage this Lorentzian structure (especially in
  narrow singlets like Cr 3.03 ppm) — see KFold_5-7 Hilbert-fix
  ablation. This loss pushes generators to preserve analytic
  signal structure during training.

  Args:
      fake_2ch: (B, 2, L) — channel 0 real, channel 1 imag.
  Returns:
      Scalar L1 loss.
  """
  fake_real = fake_2ch[:, 0, :]
  fake_imag = fake_2ch[:, 1, :]
  target_imag = -torch_hilbert(fake_real)  # negative sign per clean-SIM convention
  return F.l1_loss(fake_imag, target_imag)


def quantifier_ensemble_l1_loss(
    quantifier_preds: list[torch.Tensor],
    target: torch.Tensor,
) -> torch.Tensor:
  """Sum of per-quantifier L1 losses on fake predictions.

  `quantifier_preds` is a list of `Q_k(fake)` tensors from K independent
  frozen quantifiers; `target` is the ground-truth concentration. Returns 0
  if the list is empty so the caller can wire a single uniform line whether
  or not auxiliary frozen quantifiers are configured.
  """

  if not quantifier_preds:
    return target.new_zeros(())
  total = target.new_zeros(())
  for pred in quantifier_preds:
    total = total + F.l1_loss(pred, target)
  return total


def rectified_flow_matching_loss(
    model: ConditionalRectifiedFlow,
    z_target: torch.Tensor,
    cond: FlowCondition,
    *,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
  """Standard rectified-flow matching loss."""

  z0 = torch.randn_like(z_target)
  t = torch.rand(z_target.shape[0], 1, device=z_target.device, dtype=z_target.dtype)
  z_t = ((1.0 - t).view(-1, 1, 1) * z0) + (t.view(-1, 1, 1) * z_target)
  v_target = z_target - z0
  v_pred = model(z_t, t, cond)
  per_sample = torch.mean((v_pred - v_target) ** 2, dim=(1, 2))
  if weight is not None:
    w = weight.view(-1).to(per_sample.device)
    return torch.sum(per_sample * w) / torch.clamp(torch.sum(w), min=1e-6)
  return torch.mean(per_sample)
