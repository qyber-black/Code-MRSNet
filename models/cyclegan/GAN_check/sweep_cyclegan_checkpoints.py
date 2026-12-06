#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Evaluate exported CycleGAN epoch checkpoints with the existing test entry."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch


def _parse_checkpoint(spec: str) -> tuple[str, Path]:
  if '=' not in spec:
    path = Path(spec)
    return path.stem, path
  label, path = spec.split('=', 1)
  label = label.strip()
  if not label:
    raise ValueError(f'Empty checkpoint label in {spec!r}')
  return label, Path(path)


def _load_run_options(run_dir: Path) -> dict:
  config_path = run_dir / 'run_config.json'
  if not config_path.exists():
    raise FileNotFoundError(f'Missing run config: {config_path}')
  with open(config_path) as f:
    payload = json.load(f)
  return dict(payload.get('options') or {})


def _export_checkpoint(checkpoint_path: Path, export_dir: Path, prefix: str) -> None:
  checkpoint = torch.load(checkpoint_path, map_location='cpu')
  model_state = checkpoint.get('model_state')
  if not isinstance(model_state, dict):
    raise RuntimeError(f'Checkpoint has no model_state dict: {checkpoint_path}')
  export_dir.mkdir(parents=True, exist_ok=True)
  torch.save(model_state['G_sim_to_exp'], export_dir / f'{prefix}_EXP_G.pth')
  torch.save(model_state['G_exp_to_sim'], export_dir / f'{prefix}_SIM_G.pth')
  if 'D_exp' in model_state:
    torch.save(model_state['D_exp'], export_dir / f'{prefix}_EXP_D.pth')
  if 'D_sim' in model_state:
    torch.save(model_state['D_sim'], export_dir / f'{prefix}_SIM_D.pth')
  # Copy model config so the test entry can reconstruct the correct architecture.
  run_dir = checkpoint_path.parent.parent
  for cfg_src in [
      run_dir / 'checkpoints' / f'{prefix}_model_config.json',
      run_dir / f'{prefix}_model_config.json',
  ]:
    if cfg_src.exists():
      shutil.copy2(cfg_src, export_dir / f'{prefix}_model_config.json')
      break


def _metric_row(label: str, checkpoint_path: Path, metrics_path: Path) -> dict:
  with open(metrics_path) as f:
    payload = json.load(f)
  metrics = payload['domain_gap_metrics']
  swd = metrics['sliced_wasserstein']
  mmd = metrics['mmd_rbf']
  mean_profile = metrics['mean_profile']
  row = {
      'label': label,
      'checkpoint': str(checkpoint_path),
      'num_samples': int(payload.get('num_samples', 0)),
      'target_count': int(metrics.get('target_count', 0)),
      'swd_sim_vs_real': float(swd['sim_vs_real']),
      'swd_fake_vs_real': float(swd['fake_vs_real']),
      'swd_relative_improvement': float(swd['relative_improvement']),
      'mmd_sim_vs_real': float(mmd['sim_vs_real']),
      'mmd_fake_vs_real': float(mmd['fake_vs_real']),
      'mmd_relative_improvement': float(mmd['relative_improvement']),
      'mean_l1_sim_vs_real': float(mean_profile['sim_vs_real']['l1']),
      'mean_l1_fake_vs_real': float(mean_profile['fake_vs_real']['l1']),
      'mean_l1_relative_improvement': float(mean_profile['relative_l1_improvement']),
  }
  for roi_name, roi_metrics in metrics.get('roi_mean_profile', {}).items():
    row[f'roi_{roi_name}_l1_relative_improvement'] = float(roi_metrics['relative_l1_improvement'])
  return row


def _write_summary(rows: list[dict], out_dir: Path) -> None:
  summary_json = out_dir / 'checkpoint_sweep_summary.json'
  with open(summary_json, 'w') as f:
    json.dump({'results': rows}, f, indent=2)

  fieldnames: list[str] = []
  for row in rows:
    for key in row:
      if key not in fieldnames:
        fieldnames.append(key)
  with open(out_dir / 'checkpoint_sweep_summary.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
  run_dir = Path(args.run_dir)
  out_dir = Path(args.out_dir) if args.out_dir else run_dir / 'checkpoint_sweep'
  export_root = out_dir / 'exports'
  out_dir.mkdir(parents=True, exist_ok=True)

  options = _load_run_options(run_dir)
  mode = str(args.mode or options.get('mode') or 'off')
  prefix = mode.upper()
  sim_data = str(args.sim_data or options.get('sim_data') or 'clean')
  sim_path = str(args.sim_path or options.get('sim_path') or '')
  biggaba_root = str(args.biggaba_root if args.biggaba_root is not None else options.get('biggaba_root') or '')
  phantom_path = str(args.phantom_benchmark_path if args.phantom_benchmark_path is not None else options.get('phantom_benchmark_path') or '')
  target_spec_len = int(args.target_spec_len or options.get('target_spec_len') or 2048)
  batch_size = int(args.batch_size or options.get('batch_size') or 16)

  if not sim_path:
    raise RuntimeError('sim_path is required; pass --sim_path or use a run_dir with run_config.json')
  if not biggaba_root and not phantom_path:
    raise RuntimeError('At least one real-domain source is required: --biggaba_root or --phantom_benchmark_path')

  checkpoints = [_parse_checkpoint(spec) for spec in args.checkpoint]
  rows: list[dict] = []
  for label, checkpoint_path in checkpoints:
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.exists():
      raise FileNotFoundError(checkpoint_path)
    export_dir = export_root / label
    result_dir = out_dir / label
    print(f'[{label}] exporting {checkpoint_path} -> {export_dir}', flush=True)
    _export_checkpoint(checkpoint_path, export_dir, prefix)

    cmd = [
        sys.executable,
        'models/cyclegan/gan_main.py',
        '--entry', 'test',
        '--mode', mode,
        '--sim_path', sim_path,
        '--sim_data', sim_data,
        '--phantom_benchmark_path', phantom_path,
        '--biggaba_root', biggaba_root,
        '--target_spec_len', str(target_spec_len),
        '--batch_size', str(batch_size),
        '--ckpt_dir', str(export_dir),
        '--test_result', str(result_dir),
        '--compute_domain_gap_metrics',
    ]
    if args.indices:
      cmd.extend(['--indices', args.indices])
    else:
      cmd.extend(['--idx', str(args.idx), '--num', str(args.num)])
    if args.save_npy:
      cmd.append('--save_npy')

    print(f'[{label}] running evaluation', flush=True)
    subprocess.run(cmd, cwd=Path.cwd(), check=True)
    metrics_path = result_dir / f'{sim_data}_{mode}_domain_gap_metrics.json'
    # Domain-gap metrics are optional: gan_main skips them when GAN_check.reg_metrics
    # is unavailable. The generator weights are already exported above, so a missing
    # metrics file must not abort the sweep (only the comparison summary is affected).
    if metrics_path.exists():
      rows.append(_metric_row(label, checkpoint_path, metrics_path))
      _write_summary(rows, out_dir)
    else:
      print(f'[{label}] domain-gap metrics not found ({metrics_path.name}); '
            'skipping summary row (weights exported OK)', flush=True)

  print(f'Wrote sweep summary to {out_dir / "checkpoint_sweep_summary.json"}', flush=True)


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description='Sweep CycleGAN epoch checkpoints with the existing test metrics.')
  parser.add_argument('--run_dir', required=True, help='Training run directory containing run_config.json')
  parser.add_argument('--out_dir', default='', help='Sweep output directory')
  parser.add_argument('--checkpoint', action='append', required=True, help='Checkpoint spec: label=/path/to/OFF_epochXXX.pt')
  parser.add_argument('--indices', default='0,500,2000,5000', help='Sample indices for metrics and sample figures')
  parser.add_argument('--idx', type=int, default=0, help='Fallback start index when --indices is empty')
  parser.add_argument('--num', type=int, default=10, help='Fallback sample count when --indices is empty')
  parser.add_argument('--mode', default='', choices=['', 'on', 'off'], help='Override run mode')
  parser.add_argument('--sim_path', default='', help='Override simulated dataset path')
  parser.add_argument('--sim_data', default='', choices=['', 'clean', 'noise'], help='Override simulation data variant')
  parser.add_argument('--phantom_benchmark_path', default=None, help='Override phantom benchmark path')
  parser.add_argument('--biggaba_root', default=None, help='Override BigGABA root')
  parser.add_argument('--target_spec_len', type=int, default=0, help='Override spectrum length')
  parser.add_argument('--batch_size', type=int, default=0, help='Override inference batch size')
  parser.add_argument('--save_npy', action='store_true', help='Save per-sample arrays from test entry')
  return parser


def main() -> None:
  run(build_parser().parse_args())


if __name__ == '__main__':
  main()
