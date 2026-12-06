#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
DEPRECATED (2026-05-13): every profile here passes `--domain_norm`, which
no longer exists. All routes are now MRSNet-equivalent normalised. The
discriminator-strength axes are still valid; rewrite without
`domain_norm` keys before re-running.

Run a small set of CycleGAN ablations focused on discriminator dominance.

Each profile launches `cyclegan_train_torch.py` with a different combination of
domain normalization and discriminator-strength settings, then summarizes the
resulting history files into one JSON/CSV report for easy comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


PROFILE_OVERRIDES: dict[str, dict[str, str]] = {
    'baseline_legacy': {
        'domain_norm': 'legacy',
    },
    'legacy_lowd_smallD': {
        'domain_norm': 'legacy',
        'pool_size': '50',
        'lr_D_exp': '1e-4',
        'lr_D_sim': '1e-4',
        'd_base': '32',
    },
    'legacy_weakd_highpass_k17': {
        'domain_norm': 'legacy',
        'cyc_weak_discriminator': 'true',
        'cyc_exp_discriminator_view': 'highpass',
        'cyc_exp_disc_smooth_kernel': '17',
    },
    'legacy_weakd_highpass_k33': {
        'domain_norm': 'legacy',
        'cyc_weak_discriminator': 'true',
        'cyc_exp_discriminator_view': 'highpass',
        'cyc_exp_disc_smooth_kernel': '33',
    },
    'legacy_weakd_highpass_k65': {
        'domain_norm': 'legacy',
        'cyc_weak_discriminator': 'true',
        'cyc_exp_discriminator_view': 'highpass',
        'cyc_exp_disc_smooth_kernel': '65',
    },
    'aligned_max': {
        'domain_norm': 'max',
    },
    'aligned_max_lowd': {
        'domain_norm': 'max',
        'pool_size': '50',
        'lr_D_exp': '1e-4',
        'lr_D_sim': '1e-4',
    },
    'aligned_max_lowd_smallD': {
        'domain_norm': 'max',
        'pool_size': '50',
        'lr_D_exp': '1e-4',
        'lr_D_sim': '1e-4',
        'd_base': '32',
    },
}


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description='Run CycleGAN domain-normalization / low-D ablations.')
  parser.add_argument('--mode', choices=['on', 'off', 'paired'], default='off', help='CycleGAN lane mode.')
  parser.add_argument('--sim_path', type=str, required=True, help='Path to simulated dataset root.')
  parser.add_argument('--sim_data', choices=['clean', 'noise'], default='clean', help='Choose simulation variant.')
  parser.add_argument('--phantom_benchmark_path', type=str, default='', help='Benchmark root; pass "" to disable.')
  parser.add_argument('--biggaba_root', type=str, default='', help='BigGABA root; pass "" to disable.')
  parser.add_argument('--biggaba_remove_water_peak', action='store_true', help='Apply BigGABA water suppression.')
  parser.add_argument('--biggaba_water_ppm', type=float, default=4.7, help='Water peak center for suppression.')
  parser.add_argument('--biggaba_water_window_ppm', type=float, default=1.3, help='Water suppression window width.')
  parser.add_argument('--target_spec_len', type=int, default=2048, help='Spectrum length.')
  parser.add_argument('--target_train_len', type=int, default=256, help='Training samples per run.')
  parser.add_argument('--n_epochs', type=int, default=10, help='Epochs per run.')
  parser.add_argument('--batch_size', type=int, default=8, help='Batch size per run.')
  parser.add_argument('--val_ratio', type=float, default=0.1, help='Validation split ratio.')
  parser.add_argument('--val_every', type=int, default=1, help='Validation interval.')
  parser.add_argument('--save_epoch_freq', type=int, default=10, help='Checkpoint save interval.')
  parser.add_argument('--profiles', nargs='*', default=['baseline_legacy', 'aligned_max', 'aligned_max_lowd'],
                      choices=sorted(PROFILE_OVERRIDES.keys()), help='Named ablation profiles to run.')
  parser.add_argument('--base_out_dir', type=str, required=True, help='Root directory for all ablation outputs.')
  parser.add_argument('--dry_run', action='store_true', help='Print commands without executing them.')
  return parser.parse_args()


def _append_flag(args: list[str], flag: str, enabled: bool) -> None:
  if enabled:
    args.append(flag)


def _history_last(history: dict, key: str):
  values = history.get(key, [])
  if not values:
    return None
  return values[-1]


def _history_min_numeric(history: dict, key: str):
  vals = [float(v) for v in history.get(key, []) if v is not None]
  if not vals:
    return None
  return min(vals)


def _history_mean_last(history: dict, key: str, n: int = 5):
  vals = [float(v) for v in history.get(key, []) if v is not None]
  if not vals:
    return None
  tail = vals[-min(n, len(vals)) :]
  return sum(tail) / len(tail)


def _summarize_lane(history: dict, lane: str, run_dir: Path) -> dict[str, object]:
  return {
      'lane': lane,
      'run_dir': str(run_dir),
      'final_G_total': _history_last(history, 'G_total'),
      'final_D_exp': _history_last(history, 'D_exp'),
      'final_D_sim': _history_last(history, 'D_sim'),
      'min_D_exp': _history_min_numeric(history, 'D_exp'),
      'min_D_sim': _history_min_numeric(history, 'D_sim'),
      'mean_last5_D_exp': _history_mean_last(history, 'D_exp'),
      'mean_last5_D_sim': _history_mean_last(history, 'D_sim'),
      'mean_last5_G_total': _history_mean_last(history, 'G_total'),
      'best_val_total': _history_min_numeric(history, 'val_total'),
      'final_val_total': _history_last(history, 'val_total'),
  }


def _load_history(run_dir: Path, prefix: str) -> dict:
  path = run_dir / f'{prefix}_history.json'
  with open(path, 'r') as f:
    return json.load(f)


def _write_csv(rows: List[dict[str, object]], path: Path) -> None:
  if not rows:
    return
  fieldnames = list(rows[0].keys())
  with open(path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)


def _effective_d_metadata(profile: str) -> dict[str, str]:
  overrides = PROFILE_OVERRIDES[profile]
  weak = str(overrides.get('cyc_weak_discriminator', 'false')).lower() == 'true'
  d_base = str(overrides.get('d_base', '64'))
  lr_d_exp = str(overrides.get('lr_D_exp', 'default'))
  lr_d_sim = str(overrides.get('lr_D_sim', 'default'))
  pool_size = str(overrides.get('pool_size', '0'))
  if weak:
    if d_base == '64':
      d_base = '32'
    if lr_d_exp == 'default':
      lr_d_exp = '1e-4'
    if lr_d_sim == 'default':
      lr_d_sim = '1e-4'
    if pool_size == '0':
      pool_size = '50'
  return {
      'pool_size': pool_size,
      'lr_D_exp': lr_d_exp,
      'lr_D_sim': lr_d_sim,
      'd_base': d_base,
  }


def _build_command(opt: argparse.Namespace, profile: str, run_dir: Path) -> list[str]:
  cmd = [
      sys.executable,
      'models/cyclegan/cyclegan_train_torch.py',
      '--mode', opt.mode,
      '--sim_path', opt.sim_path,
      '--sim_data', opt.sim_data,
      '--phantom_benchmark_path', opt.phantom_benchmark_path,
      '--biggaba_root', opt.biggaba_root,
      '--biggaba_water_ppm', str(opt.biggaba_water_ppm),
      '--biggaba_water_window_ppm', str(opt.biggaba_water_window_ppm),
      '--target_spec_len', str(opt.target_spec_len),
      '--target_train_len', str(opt.target_train_len),
      '--n_epochs', str(opt.n_epochs),
      '--batch_size', str(opt.batch_size),
      '--val_ratio', str(opt.val_ratio),
      '--val_every', str(opt.val_every),
      '--save_epoch_freq', str(opt.save_epoch_freq),
      '--train_result', str(run_dir),
      '--no_plot_history_after_train',
  ]
  _append_flag(cmd, '--biggaba_remove_water_peak', opt.biggaba_remove_water_peak)

  for key, value in PROFILE_OVERRIDES[profile].items():
    if str(value).lower() == 'true':
      cmd.append(f'--{key}')
    else:
      cmd.extend([f'--{key}', str(value)])
  return cmd


def main() -> None:
  opt = _parse_args()
  base_out_dir = Path(opt.base_out_dir)
  base_out_dir.mkdir(parents=True, exist_ok=True)

  rows: list[dict[str, object]] = []
  commands: dict[str, list[str]] = {}

  for profile in opt.profiles:
    run_dir = base_out_dir / profile
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = _build_command(opt, profile, run_dir)
    commands[profile] = cmd

    print(f'[{profile}]')
    print(' '.join(cmd))
    if opt.dry_run:
      continue

    subprocess.run(cmd, check=True)

    prefixes = ['ON', 'OFF'] if opt.mode == 'paired' else [opt.mode.upper()]
    for prefix in prefixes:
      history = _load_history(run_dir, prefix)
      row = _summarize_lane(history, prefix, run_dir)
      d_meta = _effective_d_metadata(profile)
      row['profile'] = profile
      row['domain_norm'] = PROFILE_OVERRIDES[profile].get('domain_norm', 'legacy')
      row['pool_size'] = d_meta['pool_size']
      row['lr_D_exp'] = d_meta['lr_D_exp']
      row['lr_D_sim'] = d_meta['lr_D_sim']
      row['d_base'] = d_meta['d_base']
      row['cyc_weak_discriminator'] = PROFILE_OVERRIDES[profile].get('cyc_weak_discriminator', 'false')
      row['cyc_exp_discriminator_view'] = PROFILE_OVERRIDES[profile].get('cyc_exp_discriminator_view', 'full')
      row['cyc_exp_disc_smooth_kernel'] = PROFILE_OVERRIDES[profile].get('cyc_exp_disc_smooth_kernel', '')
      rows.append(row)

  payload = {
      'profiles': opt.profiles,
      'commands': commands,
      'results': rows,
  }
  with open(base_out_dir / 'ablation_summary.json', 'w') as f:
    json.dump(payload, f, indent=2)
  _write_csv(rows, base_out_dir / 'ablation_summary.csv')

  if rows:
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
  main()
