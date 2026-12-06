# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Configuration dataclasses for the standalone flow framework."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class DataConfig:
  """Dataset paths and export choices."""

  sim_path: str
  biggaba_root: str
  benchmark_path: str = ""
  mode: str = "off"
  target_spec_len: int = 2048
  sim_data: str = "clean"
  val_ratio: float = 0.1
  val_seed: int = 42


@dataclass
class QPMTrainConfig:
  """Teacher quantifier and physics-model training configuration."""

  batch_size: int = 32
  epochs: int = 40
  lr: float = 2e-4
  weight_decay: float = 1e-5
  q_base: int = 64
  physics_ridge: float = 1e-4
  max_train_batches: int = 0
  max_val_batches: int = 0
  output_dir: str = "outputs/flow_runs/qpm"


@dataclass
class AutoencoderTrainConfig:
  """Content autoencoder training configuration."""

  batch_size: int = 32
  epochs: int = 60
  lr: float = 2e-4
  weight_decay: float = 1e-5
  latent_channels: int = 16
  base_channels: int = 32
  lambda_teacher: float = 0.0
  max_train_batches: int = 0
  max_val_batches: int = 0
  output_dir: str = "outputs/flow_runs/content_ae"


@dataclass
class SyntheticResidualConfig:
  """Spectral nuisance synthesis used only for residual warm start."""

  phase0_limit: float = 0.25
  phase1_limit: float = 0.12
  shift_limit: float = 4.0
  gain_limit: float = 0.12
  line_broadening_sigma_min: float = 0.5
  line_broadening_sigma_max: float = 4.0
  baseline_knots: int = 17
  baseline_scale: float = 0.04
  colored_noise_scale: float = 0.03
  white_noise_scale: float = 0.02


@dataclass
class PhysicsPriorConfig:
  """Wider engineered θ-prior for physics-parameter Flow export (v1).

  Each scale field becomes a per-sample uniform draw [min, max]. Positional /
  spectral ranges (phase, shift, gain, line broadening) stay symmetric or
  bracketed as in SyntheticResidualConfig.
  """

  # Positional / spectral ops (same semantics as SyntheticResidualConfig)
  phase0_limit: float = 0.25
  phase1_limit: float = 0.20
  shift_limit: float = 4.0
  gain_limit: float = 0.20
  line_broadening_sigma_min: float = 0.3
  line_broadening_sigma_max: float = 8.0
  baseline_knots: int = 17
  # Per-sample uniform ranges (replace the fixed scales in SyntheticResidualConfig)
  baseline_scale_min: float = 0.005
  baseline_scale_max: float = 0.06
  colored_noise_scale_min: float = 0.005
  colored_noise_scale_max: float = 0.04
  white_noise_scale_min: float = 0.005
  white_noise_scale_max: float = 0.03

  def sample_synthetic_cfg(self, rng) -> "SyntheticResidualConfig":
    """Draw a per-sample SyntheticResidualConfig from this prior."""

    return SyntheticResidualConfig(
        phase0_limit=float(self.phase0_limit),
        phase1_limit=float(self.phase1_limit),
        shift_limit=float(self.shift_limit),
        gain_limit=float(self.gain_limit),
        line_broadening_sigma_min=float(self.line_broadening_sigma_min),
        line_broadening_sigma_max=float(self.line_broadening_sigma_max),
        baseline_knots=int(self.baseline_knots),
        baseline_scale=float(rng.uniform(self.baseline_scale_min, self.baseline_scale_max)),
        colored_noise_scale=float(rng.uniform(self.colored_noise_scale_min, self.colored_noise_scale_max)),
        white_noise_scale=float(rng.uniform(self.white_noise_scale_min, self.white_noise_scale_max)),
    )


@dataclass
class FlowTrainConfig:
  """Residual branch and conditional flow training configuration."""

  batch_size: int = 32
  warmup_epochs: int = 25
  adapt_epochs: int = 25
  lr: float = 2e-4
  weight_decay: float = 1e-5
  residual_latent_dim: int = 256
  style_dim: int = 32
  style_dropout_prob: float = 0.0
  style_center_batch: bool = False
  flow_architecture: str = "mlp"
  hidden_dim: int = 512
  num_flow_layers: int = 3
  sample_steps: int = 4
  max_train_batches: int = 0
  max_val_batches: int = 8
  lambda_conc: float = 8.0
  lambda_peak: float = 4.0
  lambda_keep: float = 2.0
  lambda_residual_recon: float = 2.0
  lambda_flow: float = 1.0
  lambda_real_flow: float = 0.25
  lambda_swd: float = 0.1
  lambda_fft: float = 0.02
  lambda_smooth: float = 0.1
  lambda_style_leakage: float = 0.1
  lambda_residual_energy: float = 0.5
  lambda_peak_residual_energy: float = 0.0
  lambda_teacher_drift: float = 0.0
  lambda_legacy_conc: float = 0.0
  lambda_aux_base: float = 4.0
  lambda_aux_fake: float = 8.0
  lambda_real_aux: float = 2.0
  lambda_aux_feature: float = 1.0
  lambda_legacy_feature: float = 0.5
  residual_tanh_ratio: float = 0.2
  residual_roi_attenuation: float = 1.0
  # Quantification-preserving Flow loss (post-flow_v7 yield-ceiling work)
  lambda_q_ensemble: float = 0.0
  lambda_soft_peak_l2: float = 0.0
  lambda_smooth_l2: float = 0.0
  qpeak_warmup_epochs: int = 10
  qpeak_ramp_epochs: int = 10
  output_dir: str = "outputs/flow_runs/flow"


def ensure_dir(path: str | Path) -> Path:
  """Create a directory and return it as a :class:`Path`."""

  out = Path(path)
  out.mkdir(parents=True, exist_ok=True)
  return out


def save_config(path: str | Path, **payload: Any) -> None:
  """Serialize dataclasses and simple values to JSON."""

  serializable: dict[str, Any] = {}
  for key, value in payload.items():
    if hasattr(value, "__dataclass_fields__"):
      serializable[key] = asdict(value)
    else:
      serializable[key] = value
  Path(path).write_text(json.dumps(serializable, indent=2))
