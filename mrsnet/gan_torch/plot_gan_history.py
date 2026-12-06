#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later


import json
import os
from pathlib import Path
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np

LOSS_SERIES = [
    ('G_total', ['G_total']),
    ('D_exp', ['D_exp']),
    ('D_sim', ['D_sim']),
    ('G_sim_to_exp', ['G_sim_to_exp']),
    ('G_exp_to_sim', ['G_exp_to_sim']),
    ('cycle_sim', ['cycle_sim']),
    ('cycle_exp', ['cycle_exp']),
    ('idt_exp', ['idt_exp']),
    ('idt_sim', ['idt_sim']),
    ('adv_exp', ['adv_exp']),
    ('q_sup', ['q_sup']),
    ('q_cycle', ['q_cycle']),
    ('physics_sim', ['physics_sim']),
    ('keep_exp', ['keep_exp']),
    ('smooth_exp', ['smooth_exp']),
]
VAL_SERIES = [
    ('val_total', ['val_total']),
    ('val_cycle_sim', ['val_cycle_sim']),
    ('val_cycle_exp', ['val_cycle_exp']),
    ('val_idt_exp', ['val_idt_exp']),
    ('val_idt_sim', ['val_idt_sim']),
    ('val_adv_exp', ['val_adv_exp']),
    ('val_q_sup', ['val_q_sup']),
    ('val_q_cycle', ['val_q_cycle']),
    ('val_physics_sim', ['val_physics_sim']),
    ('val_keep_exp', ['val_keep_exp']),
    ('val_smooth_exp', ['val_smooth_exp']),
    ('val_pred_concentration_mae', ['val_pred_concentration_mae']),
    ('val_recon_concentration_mae', ['val_recon_concentration_mae']),
    ('best_val_total', ['best_val_total']),
    ('best_val_recon_concentration_mae', ['best_val_recon_concentration_mae']),
]
LR_SERIES = [
    ('lr_G', ['lr_G']),
    ('lr_D_exp', ['lr_D_exp']),
    ('lr_D_sim', ['lr_D_sim']),
]

# ---------------------------------------------------------------------------
# Full CycleGAN tracked-quantity series (additive; see HISTORY_KEYS in
# mrsnet/gan_torch/cyclegan_1d.py). Each entry: (label, [history_key]).
# Series are skipped silently if the key is absent (older histories), so these
# lists can safely be a superset of any single history file.
# ---------------------------------------------------------------------------

# Generator total + per-component losses.
G_COMPONENT_SERIES = [
    ('G_total', ['G_total']),
    ('G_sim_to_exp', ['G_sim_to_exp']),
    ('G_exp_to_sim', ['G_exp_to_sim']),
    ('G_noise', ['G_noise']),
    ('cycle_sim', ['cycle_sim']),
    ('cycle_exp', ['cycle_exp']),
    ('idt_exp', ['idt_exp']),
    ('idt_sim', ['idt_sim']),
]

# Preservation / regulariser losses applied on the sim->exp direction.
PRESERVATION_SERIES = [
    ('keep_sim_to_exp', ['keep_sim_to_exp']),
    ('keep_roi_sim_to_exp', ['keep_roi_sim_to_exp']),
    ('delta_smooth_sim_to_exp', ['delta_smooth_sim_to_exp']),
    ('delta_mag_sim_to_exp', ['delta_mag_sim_to_exp']),
    ('highpass_keep_sim_to_exp', ['highpass_keep_sim_to_exp']),
    ('lowpass_keep_roi_sim_to_exp', ['lowpass_keep_roi_sim_to_exp']),
    ('peak_integral_sim_to_exp', ['peak_integral_sim_to_exp']),
    ('peak_position_sim_to_exp', ['peak_position_sim_to_exp']),
    ('baseline_smooth_sim_to_exp', ['baseline_smooth_sim_to_exp']),
]

# Discriminator scalar losses.
D_LOSS_SERIES = [
    ('D_exp', ['D_exp']),
    ('D_sim', ['D_sim']),
    ('D_noise', ['D_noise']),
]

# Discriminator real/fake mean scores (how each D ranks real vs. generated).
D_SCORE_SERIES = [
    ('D_exp_real', ['D_exp_real_score']),
    ('D_exp_fake', ['D_exp_fake_score']),
    ('D_sim_real', ['D_sim_real_score']),
    ('D_sim_fake', ['D_sim_fake_score']),
    ('D_noise_real', ['D_noise_real_score']),
    ('D_noise_fake', ['D_noise_fake_score']),
]

# Discriminator accuracies.
D_ACC_SERIES = [
    ('D_exp_acc', ['D_exp_acc']),
    ('D_sim_acc', ['D_sim_acc']),
    ('D_noise_acc', ['D_noise_acc']),
]

# All learning rates.
ALL_LR_SERIES = [
    ('lr_G', ['lr_G']),
    ('lr_D_exp', ['lr_D_exp']),
    ('lr_D_sim', ['lr_D_sim']),
    ('lr_D_noise', ['lr_D_noise']),
]


def _val_specs(series_specs: list[tuple[str, list[str]]]) -> list[tuple[str, list[str]]]:
  """Return the val_<key> counterparts of a training-series spec list."""
  return [(f'val_{label}', [f'val_{c}' for c in candidates]) for label, candidates in series_specs]


# Validation counterparts (val_*) for each CycleGAN training group.
VAL_G_COMPONENT_SERIES = _val_specs(G_COMPONENT_SERIES)
VAL_PRESERVATION_SERIES = _val_specs(PRESERVATION_SERIES)
VAL_D_LOSS_SERIES = _val_specs(D_LOSS_SERIES)
VAL_D_SCORE_SERIES = _val_specs(D_SCORE_SERIES)
VAL_D_ACC_SERIES = _val_specs(D_ACC_SERIES)


def _series(history: dict, key: str) -> np.ndarray:
  values = history.get(key, [])
  arr = []
  for v in values:
    arr.append(np.nan if v is None else float(v))
  return np.asarray(arr, dtype=np.float64)


def _has_finite(arr: np.ndarray) -> bool:
  return arr.size > 0 and np.isfinite(arr).any()


def _moving_average(arr: np.ndarray, window: int) -> np.ndarray:
  """NaN-aware centred rolling mean.

  Points that are NaN (e.g. validation only logged some epochs) are masked
  out of the average rather than poisoning the window. Degrades gracefully:
  for histories shorter than ``window`` the effective window shrinks, and a
  window <= 1 returns the input unchanged.
  """
  n = arr.size
  if window <= 1 or n == 0:
    return arr.astype(np.float64, copy=True)
  window = min(window, n)
  half = window // 2
  out = np.full(n, np.nan, dtype=np.float64)
  finite = np.isfinite(arr)
  for i in range(n):
    lo = max(0, i - half)
    hi = min(n, i + half + 1)
    seg = arr[lo:hi]
    m = finite[lo:hi]
    if m.any():
      out[i] = float(np.mean(seg[m]))
  return out


def _plot_group(ax, history: dict, series_specs: list[tuple[str, list[str]]], title: str, ylabel: str,
                ma_window: int = 0) -> bool:
  epochs = None
  plotted = False
  for idx, (label, candidates) in enumerate(series_specs):
    arr = _series(history, candidates[0])
    if not _has_finite(arr):
      continue
    if epochs is None or len(arr) != len(epochs):
      epochs = np.arange(1, len(arr) + 1)
    color = f'C{idx % 10}'
    # When overlaying a moving average, draw the raw series faintly so the
    # smoothed trend stands out; otherwise draw the raw series normally.
    if ma_window and ma_window > 1:
      ax.plot(epochs, arr, color=color, linewidth=1.0, alpha=0.30)
      ma = _moving_average(arr, ma_window)
      ax.plot(epochs, ma, color=color, linewidth=1.8, label=label)
    else:
      ax.plot(epochs, arr, color=color, label=label, linewidth=1.6)
    plotted = True
  ax.set_title(title)
  ax.set_xlabel('Epoch')
  ax.set_ylabel(ylabel)
  ax.grid(True, alpha=0.25)
  if plotted:
    ax.legend(fontsize=8)
  else:
    ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
  return plotted


def plot_cyclegan_history_file(history_path: str, save_path: Optional[str] = None,
                               title: Optional[str] = None, ma_window: int = 5) -> str:
  """Dedicated multi-panel figure for ALL tracked CycleGAN quantities.

  Panels: generator components, preservation/regulariser losses, discriminator
  losses, discriminator real/fake scores, discriminator accuracies, and
  learning rates -- each training panel paired with its validation
  counterpart where logged. A window-``ma_window`` rolling-mean overlay is
  drawn on top of the raw per-epoch series (set ``ma_window<=1`` to disable).
  Missing keys are skipped silently, so older histories will not crash.

  Saved next to the history JSON as ``<stem>_cyclegan.png`` by default.
  """
  history_path = str(history_path)
  with open(history_path, 'r') as f:
    history = json.load(f)

  if save_path is None:
    src = Path(history_path)
    save_path = str(src.with_name(f'{src.stem}_cyclegan.png'))

  # (train_specs, val_specs, title, ylabel) per panel row.
  panels = [
      (G_COMPONENT_SERIES, VAL_G_COMPONENT_SERIES, 'Generator components', 'Loss'),
      (PRESERVATION_SERIES, VAL_PRESERVATION_SERIES, 'Preservation / regulariser losses', 'Loss'),
      (D_LOSS_SERIES, VAL_D_LOSS_SERIES, 'Discriminator losses', 'Loss'),
      (D_SCORE_SERIES, VAL_D_SCORE_SERIES, 'Discriminator real/fake scores', 'Score'),
      (D_ACC_SERIES, VAL_D_ACC_SERIES, 'Discriminator accuracy', 'Accuracy'),
      (ALL_LR_SERIES, None, 'Learning rates', 'LR'),
  ]

  nrows = len(panels)
  fig, axes = plt.subplots(nrows, 2, figsize=(16, 3.0 * nrows), dpi=130)
  base_title = title if title else Path(history_path).stem
  suffix = f'  (MA window={ma_window})' if ma_window and ma_window > 1 else ''
  fig.suptitle(f'CycleGAN history -- {base_title}{suffix}')

  for row, (train_specs, val_specs, ptitle, ylabel) in enumerate(panels):
    _plot_group(axes[row, 0], history, train_specs, f'{ptitle} (train)', ylabel, ma_window=ma_window)
    if val_specs is None:
      # LR has no validation counterpart; hide the spare axis.
      axes[row, 1].axis('off')
    else:
      _plot_group(axes[row, 1], history, val_specs, f'{ptitle} (val)', ylabel, ma_window=ma_window)

  fig.tight_layout(rect=(0, 0, 1, 0.98))
  os.makedirs(os.path.dirname(os.path.abspath(save_path)) or '.', exist_ok=True)
  fig.savefig(save_path, bbox_inches='tight')
  plt.close(fig)
  return save_path


def plot_history_file(history_path: str, save_path: Optional[str] = None, title: Optional[str] = None,
                      ma_window: int = 5) -> str:
  history_path = str(history_path)
  with open(history_path, 'r') as f:
    history = json.load(f)

  if save_path is None:
    src = Path(history_path)
    save_path = str(src.with_name(f'{src.stem}_summary.png'))

  fig, axes = plt.subplots(3, 1, figsize=(11, 12), dpi=130)
  base_title = title if title else Path(history_path).stem
  fig.suptitle(base_title)

  _plot_group(axes[0], history, LOSS_SERIES, 'Training Losses', 'Loss')
  _plot_group(axes[1], history, VAL_SERIES, 'Validation Metrics', 'Metric')
  _plot_group(axes[2], history, LR_SERIES, 'Learning Rates', 'LR')

  fig.tight_layout(rect=(0, 0, 1, 0.97))
  os.makedirs(os.path.dirname(os.path.abspath(save_path)) or '.', exist_ok=True)
  fig.savefig(save_path, bbox_inches='tight')
  plt.close(fig)

  # Additionally emit the full multi-panel CycleGAN figure next to the JSON.
  # Wrapped defensively so the (pre-existing) summary plot is never lost if
  # the richer figure hits an unexpected history shape.
  try:
    src = Path(save_path)
    cyc_path = str(src.with_name(f'{Path(history_path).stem}_cyclegan.png'))
    plot_cyclegan_history_file(history_path, save_path=cyc_path, title=title, ma_window=ma_window)
  except Exception as exc:  # pragma: no cover - defensive
    print(f'Warning: CycleGAN history figure failed for {history_path}: {exc}')

  return save_path


def _collect_history_files(files: Iterable[str], folders: Iterable[str]) -> list[str]:
  result = [str(Path(f)) for f in files if Path(f).is_file()]
  for folder in folders:
    root = Path(folder)
    if not root.is_dir():
      continue
    for path in sorted(root.rglob('*_history.json')):
      result.append(str(path))
  return result


def plot_history(files: list[str], folders: list[str], save_dir: Optional[str], title: Optional[str]) -> int:
  history_files = _collect_history_files(files, folders)
  if not history_files:
    print('No history JSON files found to plot.')
    return 1

  for history_file in history_files:
    if save_dir:
      out = Path(save_dir) / f'{Path(history_file).stem}_summary.png'
      saved = plot_history_file(history_file, save_path=str(out), title=title)
    else:
      saved = plot_history_file(history_file, save_path=None, title=title)
    print(f'Saved: {saved}')
  return 0
