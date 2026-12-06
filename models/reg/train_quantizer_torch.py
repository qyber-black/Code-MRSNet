#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Train a learnable simulation-only quantizer.

This entry keeps the current simulation pipeline fixed and only trains a
residual correction on top of the best fixed data-fitted LCM baseline.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import sys as _sys, pathlib as _pathlib  # repo-root on path (file moved to models/reg/)
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

from mrsnet.generative_data import build_sim_reg_arrays
from GAN_options import GANOptions
from learnable_quantizer_1d import LearnableQuantizerConfig, train_learnable_quantizer_torch

__all__ = ['run_train_quantizer']


def _write_opt_report(opt, out_dir: Path) -> None:
  args = vars(opt)
  with open(out_dir / 'opt.txt', 'w') as f:
    f.write('------------ Options -------------\n')
    for k, v in sorted(args.items()):
      f.write(f'{k}: {v}\n')
    f.write('-------------- End ----------------\n')


def _write_run_config(out_dir: Path, opt, dataset_summary: dict, lane_cfg: dict) -> None:
  payload = {
      'timestamp': datetime.now().isoformat(),
      'options': {k: str(v) if isinstance(v, Path) else v for k, v in sorted(vars(opt).items())},
      'dataset_summary': dataset_summary,
      'lanes': lane_cfg,
  }
  with open(out_dir / 'run_config.json', 'w') as f:
    json.dump(payload, f, indent=2)


def _split_aligned(
    sp_eval: np.ndarray,
    sp_fit: np.ndarray,
    c_sim: np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray | None, np.ndarray | None, np.ndarray | None,
]:
  if not (sp_eval.shape[0] == sp_fit.shape[0] == c_sim.shape[0]):
    raise ValueError('sp_eval, sp_fit, and c_sim must have the same number of samples')
  if val_ratio <= 0.0 or sp_eval.shape[0] < 2:
    return sp_eval, sp_fit, c_sim, None, None, None
  val_count = int(round(sp_eval.shape[0] * val_ratio))
  val_count = max(1, min(val_count, sp_eval.shape[0] - 1))
  rng = np.random.default_rng(seed)
  idx = rng.permutation(sp_eval.shape[0])
  val_idx = idx[:val_count]
  train_idx = idx[val_count:]
  return (
      sp_eval[train_idx],
      sp_fit[train_idx],
      c_sim[train_idx],
      sp_eval[val_idx],
      sp_fit[val_idx],
      c_sim[val_idx],
  )


def _resolve_output_dir(opt) -> Path:
  dest = getattr(opt, 'train_result', '') or getattr(opt, 'test_result', '')
  if not dest:
    raise RuntimeError('Please specify --train_result for train_quantizer outputs.')
  out_dir = Path(dest)
  out_dir.mkdir(parents=True, exist_ok=True)
  return out_dir


def _print_summary(prefix: str, summary: dict) -> None:
  baseline_train = summary['baseline']['train']['concentration_mae']
  baseline_val = None if summary['baseline']['val'] is None else summary['baseline']['val']['concentration_mae']
  learned_train = summary['learned']['train']['concentration_mae']
  learned_val = None if summary['learned']['val'] is None else summary['learned']['val']['concentration_mae']
  print(
      f"{prefix} baseline(data_lcm): train_mae={baseline_train:.4f}"
      + ('' if baseline_val is None else f" val_mae={baseline_val:.4f}")
  )
  print(
      f"{prefix} learned(residual_lcm): train_mae={learned_train:.4f}"
      + ('' if learned_val is None else f" val_mae={learned_val:.4f}")
  )
  train_pm = summary['learned']['train'].get('per_metabolite_mae')
  val_pm = None if summary['learned']['val'] is None else summary['learned']['val'].get('per_metabolite_mae')
  if train_pm:
    print(f"{prefix} learned train per-metabolite MAE:")
    for metabolite, mae in train_pm.items():
      print(f"  {metabolite}: {mae:.4f}")
  if val_pm:
    print(f"{prefix} learned val per-metabolite MAE:")
    for metabolite, mae in val_pm.items():
      print(f"  {metabolite}: {mae:.4f}")


def run_train_quantizer(opt) -> None:
  mode = opt.mode
  target_len = opt.target_spec_len
  target_train_len = opt.target_train_len
  force_clean = (opt.sim_data == 'clean')
  print(f"Training learnable quantizer... MODE={mode} L={target_len} sim_data={opt.sim_data}")

  eval_ds, eval_on, conc_on, eval_off, conc_off = build_sim_reg_arrays(
      opt.sim_path,
      mode,
      target_len,
      force_clean=force_clean,
      normalise=False,
      norm='none',
  )
  try:
    _fit_ds, fit_on, fit_conc_on, fit_off, fit_conc_off = build_sim_reg_arrays(
        opt.sim_path,
        mode,
        target_len,
        force_clean=True,
        normalise=False,
        norm='none',
    )
  except Exception:
    _fit_ds, fit_on, fit_conc_on, fit_off, fit_conc_off = build_sim_reg_arrays(
        opt.sim_path,
        mode,
        target_len,
        force_clean=force_clean,
        normalise=False,
        norm='none',
    )

  out_dir = _resolve_output_dir(opt)
  _write_opt_report(opt, out_dir)

  dataset_summary = {
      'mode': mode,
      'target_spec_len': target_len,
      'target_train_len': target_train_len,
      'sim_data': opt.sim_data,
      'val_ratio': opt.val_ratio,
      'sim_path': opt.sim_path,
      'metabolites': list(eval_ds.metabolites),
  }
  lane_cfg: dict[str, dict] = {}
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

  cfg = LearnableQuantizerConfig(
      in_channels=opt.in_channels,
      num_metabolites=len(eval_ds.metabolites),
      q_base=opt.q_base,
      residual_scale=opt.q_residual_scale,
      lr=opt.q_lr,
      weight_decay=opt.q_weight_decay,
      beta1=opt.beta1,
      beta2=opt.beta2,
      baseline_ridge=opt.sim_quantizer_ridge,
  )

  def _train_lane(prefix: str, sp_eval: np.ndarray, sp_fit: np.ndarray, c_sim: np.ndarray) -> None:
    lane_len = min(sp_eval.shape[0], sp_fit.shape[0], c_sim.shape[0], target_train_len)
    if lane_len <= 0:
      raise RuntimeError(f'No simulation data available for {prefix}')
    sp_eval = np.asarray(sp_eval[:lane_len], dtype=np.float32)
    sp_fit = np.asarray(sp_fit[:lane_len], dtype=np.float32)
    c_sim = np.asarray(c_sim[:lane_len], dtype=np.float32)
    sp_eval_train, sp_fit_train, c_train, sp_eval_val, _sp_fit_val, c_val = _split_aligned(
        sp_eval,
        sp_fit,
        c_sim,
        opt.val_ratio,
        opt.val_seed,
    )
    lane_cfg[prefix] = {
        'eval_shape': list(sp_eval.shape),
        'fit_shape': list(sp_fit.shape),
        'c_sim_shape': list(c_sim.shape),
        'train_eval_shape': list(sp_eval_train.shape),
        'val_eval_shape': None if sp_eval_val is None else list(sp_eval_val.shape),
    }
    _write_run_config(out_dir, opt, dataset_summary, lane_cfg)
    model, summary = train_learnable_quantizer_torch(
        sp_eval_train,
        c_train,
        sp_fit_train,
        sp_eval_val,
        c_val,
        epochs=opt.n_epochs,
        batch_size=opt.batch_size,
        cfg=cfg,
        out_dir=out_dir,
        prefix=prefix,
        metabolite_names=list(eval_ds.metabolites),
        device=device,
        val_batch_size=opt.val_batch_size,
    )
    _print_summary(prefix, summary)
    del model

  if mode in ('on', 'paired'):
    _train_lane('ON_QNET', eval_on, fit_on, fit_conc_on)
  if mode in ('off', 'paired'):
    _train_lane('OFF_QNET', eval_off, fit_off, fit_conc_off)

  _write_run_config(out_dir, opt, dataset_summary, lane_cfg)
  print(f'Learnable quantizer training saved to: {out_dir}')


def main():
  opt = GANOptions().parse()
  run_train_quantizer(opt)


if __name__ == '__main__':
  main()
