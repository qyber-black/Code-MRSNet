# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from mrsnet.gan_torch.cyclegan_1d import _as_cl
from sim_quantizer import LinearLCMQuantizer1D, evaluate_quantizer_mae


class ResidualCorrectionNet1D(nn.Module):
  def __init__(self, in_channels: int, out_features: int, base: int = 64):
    super().__init__()
    self.features = nn.Sequential(
        nn.ReflectionPad1d(3),
        nn.Conv1d(in_channels, base, kernel_size=7, stride=1, padding=0, bias=True),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base, base * 2, kernel_size=3, stride=2, padding=0, bias=True),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base * 2, base * 4, kernel_size=3, stride=2, padding=0, bias=True),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base * 4, base * 4, kernel_size=3, stride=2, padding=0, bias=True),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool1d(1),
    )
    self.head = nn.Sequential(
        nn.Flatten(),
        nn.Linear(base * 4, base * 2),
        nn.ReLU(inplace=True),
        nn.Linear(base * 2, out_features),
        nn.Tanh(),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.head(self.features(x))


class ResidualLCMQuantizer1D(nn.Module):
  def __init__(
      self,
      baseline: LinearLCMQuantizer1D,
      in_channels: int,
      out_features: int,
      base: int = 64,
      residual_scale: float = 0.25,
      concentration_min: float = 0.0,
      concentration_max: float = 1.0,
  ):
    super().__init__()
    self.baseline = baseline
    self.residual = ResidualCorrectionNet1D(in_channels, out_features, base=base)
    self.residual_scale = float(residual_scale)
    self.concentration_min = float(concentration_min)
    self.concentration_max = float(concentration_max)
    for param in self.baseline.parameters():
      param.requires_grad = False

  def estimate_concentrations(self, spectra: torch.Tensor) -> torch.Tensor:
    base_pred = self.baseline.estimate_concentrations(spectra)
    delta = self.residual(spectra)
    pred = base_pred + (self.residual_scale * delta)
    return torch.clamp(pred, self.concentration_min, self.concentration_max)

  def reconstruct(self, concentrations: torch.Tensor) -> torch.Tensor:
    return self.baseline.reconstruct(concentrations)

  def forward(self, spectra: torch.Tensor) -> torch.Tensor:
    return self.estimate_concentrations(spectra)


@dataclass
class LearnableQuantizerConfig:
  in_channels: int = 2
  num_metabolites: int = 5
  q_base: int = 64
  residual_scale: float = 0.25
  lr: float = 1e-3
  weight_decay: float = 0.0
  beta1: float = 0.9
  beta2: float = 0.999
  baseline_ridge: float = 1e-4


def _param_count(module: nn.Module) -> int:
  return sum(p.numel() for p in module.parameters())


def _save_history(history: dict, out_path: str | Path) -> None:
  out_path = Path(out_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  with open(out_path, 'w') as f:
    json.dump(history, f, indent=2)


def _save_checkpoint(
    model: ResidualLCMQuantizer1D,
    cfg: LearnableQuantizerConfig,
    out_path: str | Path,
) -> None:
  out_path = Path(out_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
      {
          'model_state': model.state_dict(),
          'config': asdict(cfg),
          'residual_scale': model.residual_scale,
          'concentration_min': model.concentration_min,
          'concentration_max': model.concentration_max,
      },
      out_path,
  )


def load_learnable_quantizer(
    checkpoint_path: str | Path,
    *,
    device: Optional[torch.device] = None,
) -> ResidualLCMQuantizer1D:
  device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  checkpoint = torch.load(checkpoint_path, map_location=device)
  state = checkpoint['model_state']
  cfg_dict = checkpoint.get('config', {})
  cfg = LearnableQuantizerConfig(**cfg_dict)

  basis = state['baseline.basis'].detach().cpu().numpy().astype(np.float32)
  baseline = LinearLCMQuantizer1D(
      basis=basis,
      ridge=cfg.baseline_ridge,
      nonnegative=True,
  )
  baseline.load_state_dict(
      {
          'basis': state['baseline.basis'],
          'quantizer': state['baseline.quantizer'],
      }
  )

  model = ResidualLCMQuantizer1D(
      baseline=baseline,
      in_channels=cfg.in_channels,
      out_features=cfg.num_metabolites,
      base=cfg.q_base,
      residual_scale=float(checkpoint.get('residual_scale', cfg.residual_scale)),
      concentration_min=float(checkpoint.get('concentration_min', 0.0)),
      concentration_max=float(checkpoint.get('concentration_max', 1.0)),
  )
  model.load_state_dict(state)
  model.to(device)
  model.eval()
  for param in model.parameters():
    param.requires_grad = False
  return model


def train_learnable_quantizer_torch(
    train_spectra: np.ndarray,
    train_concentrations: np.ndarray,
    fit_spectra: np.ndarray,
    val_spectra: Optional[np.ndarray],
    val_concentrations: Optional[np.ndarray],
    *,
    epochs: int,
    batch_size: int,
    cfg: LearnableQuantizerConfig,
    out_dir: str | Path,
    prefix: str,
    metabolite_names: Optional[list[str]] = None,
    device: Optional[torch.device] = None,
    val_batch_size: Optional[int] = None,
) -> tuple[ResidualLCMQuantizer1D, dict]:
  device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  val_batch_size = batch_size if val_batch_size is None or val_batch_size <= 0 else val_batch_size

  train_spec = _as_cl(train_spectra).astype(np.float32)
  train_conc = np.asarray(train_concentrations, dtype=np.float32)
  fit_spec = _as_cl(fit_spectra).astype(np.float32)
  if train_spec.shape[0] != train_conc.shape[0] or fit_spec.shape[0] != train_conc.shape[0]:
    raise ValueError('train_spectra, fit_spectra, and train_concentrations must align')

  baseline = LinearLCMQuantizer1D.from_data(
      fit_spec,
      train_conc,
      ridge=cfg.baseline_ridge,
      nonnegative=True,
  )
  model = ResidualLCMQuantizer1D(
      baseline=baseline,
      in_channels=cfg.in_channels,
      out_features=cfg.num_metabolites,
      base=cfg.q_base,
      residual_scale=cfg.residual_scale,
      concentration_min=float(np.min(train_conc)),
      concentration_max=float(np.max(train_conc)),
  ).to(device)

  optimizer = torch.optim.Adam(
      model.residual.parameters(),
      lr=cfg.lr,
      betas=(cfg.beta1, cfg.beta2),
      weight_decay=cfg.weight_decay,
  )
  loss_fn = nn.L1Loss()

  train_ds = TensorDataset(torch.from_numpy(train_spec), torch.from_numpy(train_conc))
  train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

  baseline_train_metrics = evaluate_quantizer_mae(
      model.baseline.to(device),
      train_spec,
      train_conc,
      batch_size,
      device,
      metabolite_names=metabolite_names,
  )
  baseline_val_metrics = None
  if val_spectra is not None and val_concentrations is not None:
    baseline_val_metrics = evaluate_quantizer_mae(
        model.baseline,
        val_spectra,
        val_concentrations,
        val_batch_size,
        device,
        metabolite_names=metabolite_names,
    )

  history = {
      'epoch': [],
      'train_loss': [],
      'train_concentration_mae': [],
      'val_concentration_mae': [],
      'best_val_concentration_mae': [],
      'baseline_train_concentration_mae': float(baseline_train_metrics['concentration_mae']),
      'baseline_val_concentration_mae': None if baseline_val_metrics is None else float(baseline_val_metrics['concentration_mae']),
      'model_parameters': int(_param_count(model.residual)),
      'config': asdict(cfg),
  }

  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  best_val = None
  best_train_metrics = None
  best_val_metrics = None

  for epoch in range(1, epochs + 1):
    model.train()
    loss_sum = 0.0
    num_samples = 0
    for spec_batch, conc_batch in train_loader:
      spec_batch = spec_batch.to(device)
      conc_batch = conc_batch.to(device)
      optimizer.zero_grad(set_to_none=True)
      pred = model(spec_batch)
      loss = loss_fn(pred, conc_batch)
      loss.backward()
      optimizer.step()
      batch_count = spec_batch.shape[0]
      loss_sum += float(loss.item()) * batch_count
      num_samples += batch_count

    train_metrics = evaluate_quantizer_mae(
        model,
        train_spec,
        train_conc,
        batch_size,
        device,
        metabolite_names=metabolite_names,
    )
    val_metrics = None
    current_val = None
    if val_spectra is not None and val_concentrations is not None:
      val_metrics = evaluate_quantizer_mae(
          model,
          val_spectra,
          val_concentrations,
          val_batch_size,
          device,
          metabolite_names=metabolite_names,
      )
      current_val = float(val_metrics['concentration_mae'])

    history['epoch'].append(epoch)
    history['train_loss'].append(loss_sum / max(1, num_samples))
    history['train_concentration_mae'].append(float(train_metrics['concentration_mae']))
    history['val_concentration_mae'].append(None if val_metrics is None else float(val_metrics['concentration_mae']))

    if current_val is not None:
      if best_val is None or current_val < best_val:
        best_val = current_val
        best_train_metrics = train_metrics
        best_val_metrics = val_metrics
        _save_checkpoint(model, cfg, out_dir / f'{prefix}_best.pth')
    else:
      if best_train_metrics is None:
        best_train_metrics = train_metrics
      _save_checkpoint(model, cfg, out_dir / f'{prefix}_best.pth')

    history['best_val_concentration_mae'].append(best_val)
    _save_checkpoint(model, cfg, out_dir / f'{prefix}_latest.pth')
    _save_history(history, out_dir / f'{prefix}_history.json')

    msg = (
        f"[{prefix}] epoch {epoch}/{epochs}"
        f" train_loss={history['train_loss'][-1]:.4f}"
        f" train_mae={train_metrics['concentration_mae']:.4f}"
    )
    if val_metrics is not None:
      msg += f" val_mae={val_metrics['concentration_mae']:.4f}"
      msg += f" best_val_mae={best_val:.4f}"
    print(msg)

  if best_train_metrics is None:
    best_train_metrics = evaluate_quantizer_mae(
        model,
        train_spec,
        train_conc,
        batch_size,
        device,
        metabolite_names=metabolite_names,
    )
  if best_val_metrics is None and val_spectra is not None and val_concentrations is not None:
    best_val_metrics = evaluate_quantizer_mae(
        model,
        val_spectra,
        val_concentrations,
        val_batch_size,
        device,
        metabolite_names=metabolite_names,
    )

  summary = {
      'baseline': {
          'train': baseline_train_metrics,
          'val': baseline_val_metrics,
      },
      'learned': {
          'train': best_train_metrics,
          'val': best_val_metrics,
          'best_val_concentration_mae': best_val,
      },
      'history_file': str(out_dir / f'{prefix}_history.json'),
      'best_checkpoint': str(out_dir / f'{prefix}_best.pth'),
      'latest_checkpoint': str(out_dir / f'{prefix}_latest.pth'),
  }
  with open(out_dir / f'{prefix}_metrics.json', 'w') as f:
    json.dump(summary, f, indent=2)

  return model, summary
