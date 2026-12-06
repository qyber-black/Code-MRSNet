#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Train a minimal REG-style GAN on MRS spectra.

This path keeps the existing repo data-preparation utilities, but replaces the
vanilla spectrum-to-spectrum CycleGAN objective with:

  simulation_spectrum -> Quantifier -> concentrations -> Physics basis -> ideal spectrum
             -> Style generator -> fake target-domain spectrum

The model is supervised by simulation concentrations and adversarially matched
to experiment/benchmark target spectra.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import sys as _sys, pathlib as _pathlib  # repo-root on path (file moved to models/reg/)
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

from mrsnet.generative_data import (
    load_route_data,
    tile_to_target_np,
)
from GAN_options import GANOptions
from mrsnet.gan_torch.plot_gan_history import plot_history_file
from mrsnet.gan_torch.reg_cyclegan_1d import REGCycleGANConfig, train_reg_cyclegan_torch

__all__ = ['train_with_args']


def _resolve_reg_d_settings(opt) -> dict:
  effective = {
      'lambda_adv': opt.lambda_adv,
      'd_base': opt.d_base,
      'lr_D_exp': opt.lr if opt.lr_D_exp is None else opt.lr_D_exp,
      'pool_size': opt.pool_size,
  }
  if not getattr(opt, 'reg_weak_discriminator', False):
    return effective

  updates = {}
  if opt.lambda_adv == 1.0:
    updates['lambda_adv'] = 0.1
  if opt.d_base == 64:
    updates['d_base'] = 32
  if opt.lr_D_exp is None:
    updates['lr_D_exp'] = 1e-4
  if opt.pool_size == 0:
    updates['pool_size'] = 50

  effective.update(updates)
  if updates:
    parts = [f'{k}={v}' for k, v in updates.items()]
    print(f"Applying REG weak-discriminator preset: {' '.join(parts)}")
  return effective


def _resolve_reg_metabolite_loss_weights(opt, metabolites: list[str]) -> list[float] | None:
  profile = str(getattr(opt, 'reg_metabolite_loss_profile', 'none') or 'none').lower()
  if profile == 'none':
    return None
  if profile not in ('gaba_glx', 'primary5'):
    raise ValueError(f'Unsupported reg_metabolite_loss_profile: {profile}')
  if profile == 'gaba_glx':
    boost = float(getattr(opt, 'reg_metabolite_loss_boost', 2.0))
    if boost <= 0:
      raise ValueError('reg_metabolite_loss_boost must be > 0')
    emphasized = {'GABA', 'Gln', 'Glu'}
    return [boost if str(met) in emphasized else 1.0 for met in metabolites]

  background = float(getattr(opt, 'reg_background_loss_weight', 0.05))
  if background < 0:
    raise ValueError('reg_background_loss_weight must be >= 0')
  primary = {'Cr', 'GABA', 'Gln', 'Glu', 'NAA'}
  weights = [1.0 if str(met) in primary else background for met in metabolites]
  mean_weight = float(np.mean(weights))
  if mean_weight <= 0:
    raise ValueError('At least one metabolite must have positive loss weight')
  return [float(w / mean_weight) for w in weights]


def _split_reg_aligned_optional_aux(
    sim_in: np.ndarray,
    conc: np.ndarray,
    sim_basis: np.ndarray,
    sim_aux: np.ndarray | None,
    val_ratio: float,
    seed: int,
    paired_sim_on: np.ndarray | None = None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray | None, np.ndarray | None,
    np.ndarray | None, np.ndarray | None,
    np.ndarray | None, np.ndarray | None,
    np.ndarray | None,
]:
  train_sim, train_conc, train_basis, val_sim, val_conc, val_basis = _split_reg_aligned(
      sim_in,
      conc,
      sim_basis,
      val_ratio,
      seed,
  )
  if sim_aux is not None and sim_aux.shape[0] != sim_in.shape[0]:
    raise ValueError('sim_aux must align with sim_in')
  if paired_sim_on is not None and paired_sim_on.shape[0] != sim_in.shape[0]:
    raise ValueError('paired_sim_on must align with sim_in')
  if val_ratio <= 0.0 or sim_in.shape[0] < 2:
    return (
        train_sim,
        train_conc,
        train_basis,
        sim_aux,
        paired_sim_on,
        val_sim,
        val_conc,
        val_basis,
        None,
        None,
    )
  val_count = int(round(sim_in.shape[0] * val_ratio))
  val_count = max(1, min(val_count, sim_in.shape[0] - 1))
  rng = np.random.default_rng(seed)
  idx = rng.permutation(sim_in.shape[0])
  val_idx = idx[:val_count]
  train_idx = idx[val_count:]
  train_aux = None if sim_aux is None else sim_aux[train_idx]
  val_aux = None if sim_aux is None else sim_aux[val_idx]
  train_paired = None if paired_sim_on is None else paired_sim_on[train_idx]
  val_paired = None if paired_sim_on is None else paired_sim_on[val_idx]
  return (
      train_sim,
      train_conc,
      train_basis,
      train_aux,
      train_paired,
      val_sim,
      val_conc,
      val_basis,
      val_aux,
      val_paired,
  )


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


def _resolve_resume_path(opt, ckpt_dir: Path, prefix: str) -> str | None:
  if not getattr(opt, 'resume', False):
    return None
  resume_dir = Path(opt.resume_checkpoint_dir) if getattr(opt, 'resume_checkpoint_dir', '') else ckpt_dir
  path = resume_dir / f'{prefix}_latest.pt'
  if not path.exists():
    raise FileNotFoundError(f'Resume requested but checkpoint not found: {path}')
  return str(path)


def _split_reg_aligned(
    sim_in: np.ndarray,
    conc: np.ndarray,
    sim_basis: np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
  if sim_in.shape[0] != conc.shape[0] or sim_in.shape[0] != sim_basis.shape[0]:
    raise ValueError('sim_in, conc, and sim_basis must have the same number of samples')
  if val_ratio <= 0.0 or sim_in.shape[0] < 2:
    return sim_in, conc, sim_basis, None, None, None
  val_count = int(round(sim_in.shape[0] * val_ratio))
  val_count = max(1, min(val_count, sim_in.shape[0] - 1))
  rng = np.random.default_rng(seed)
  idx = rng.permutation(sim_in.shape[0])
  val_idx = idx[:val_count]
  train_idx = idx[val_count:]
  return (
      sim_in[train_idx],
      conc[train_idx],
      sim_basis[train_idx],
      sim_in[val_idx],
      conc[val_idx],
      sim_basis[val_idx],
  )


def _split_holdout(arr: np.ndarray, val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
  arr = np.asarray(arr)
  if val_ratio <= 0.0 or arr.shape[0] < 2:
    return arr, None
  val_count = int(round(arr.shape[0] * val_ratio))
  val_count = max(1, min(val_count, arr.shape[0] - 1))
  rng = np.random.default_rng(seed)
  idx = rng.permutation(arr.shape[0])
  return arr[idx[val_count:]], arr[idx[:val_count]]


def _save_reg_weights(model, dest_dir: Path, prefix: str) -> None:
  torch.save(model.netQ.state_dict(), dest_dir / f'{prefix}_Q.pth')
  torch.save(model.netStyle.state_dict(), dest_dir / f'{prefix}_Style.pth')
  torch.save(model.netG.state_dict(), dest_dir / f'{prefix}_G.pth')
  torch.save(model.D_exp.state_dict(), dest_dir / f'{prefix}_D.pth')
  if getattr(model, 'netQ_paired', None) is not None:
    torch.save(model.netQ_paired.state_dict(), dest_dir / f'{prefix}_Q_paired.pth')
  torch.save(
      {
          'basis': model.physics.basis.detach().cpu(),
          'q_min': model.physics.q_min.detach().cpu(),
          'q_scale': model.physics.q_scale.detach().cpu(),
          'style_mean': model.style_mean.detach().cpu(),
          'style_mean_initialized': model.style_mean_initialized,
      },
      dest_dir / f'{prefix}_physics.pth',
  )


def train_with_args(opt) -> None:
  mode = opt.mode
  target_len = opt.target_spec_len
  target_train_len = opt.target_train_len
  force_clean = (opt.sim_data == 'clean')

  print(f"Preparing REG datasets... MODE={mode} L={target_len} N={target_train_len}")

  want_difference = (opt.reg_quantifier_input == 'off_diff')
  want_paired_sim_on = bool(getattr(opt, 'reg_paired_joint_q', False))
  if getattr(opt, 'reg_q_ensemble', False) and not want_paired_sim_on:
    raise RuntimeError('--reg_q_ensemble requires --reg_paired_joint_q (joint head is the second ensemble member)')

  data = load_route_data(
      sim_path=opt.sim_path,
      mode=mode,
      target_len=target_len,
      force_clean=force_clean,
      benchmark_root=opt.phantom_benchmark_path,
      biggaba_root=opt.biggaba_root,
      biggaba_remove_water_peak=opt.biggaba_remove_water_peak,
      biggaba_water_ppm=opt.biggaba_water_ppm,
      biggaba_water_window_ppm=opt.biggaba_water_window_ppm,
      want_basis=True,
      want_benchmark=True,
      want_difference=want_difference,
      want_paired_sim_on=want_paired_sim_on,
  )
  sim_ds = data.ds
  sim_on, sim_off = data.sim_on, data.sim_off
  conc_on, conc_off = data.conc_on, data.conc_off
  sim_on_basis, sim_off_basis = data.sim_on_basis, data.sim_off_basis
  bench_on_arr, bench_off_arr = data.bench_on, data.bench_off
  bg_on, bg_off = data.biggaba_on, data.biggaba_off

  if mode in ('on', 'paired') and bench_on_arr.size == 0 and bg_on.size == 0:
    raise RuntimeError('No experiment-domain ON data for REG training.')
  if mode in ('off', 'paired') and bench_off_arr.size == 0 and bg_off.size == 0:
    raise RuntimeError('No experiment-domain OFF data for REG training.')

  effective_d_settings = _resolve_reg_d_settings(opt)
  q_loss_weights = _resolve_reg_metabolite_loss_weights(opt, list(sim_ds.metabolites))
  q_aux_on = None
  q_aux_off = data.diff if want_difference else None
  paired_sim_on_arr = data.sim_on_paired

  cfg = REGCycleGANConfig(
      in_channels=opt.in_channels,
      out_channels=opt.out_channels,
      num_metabolites=len(sim_ds.metabolites),
      q_aux_channels=0 if q_aux_off is None else int(q_aux_off.shape[1]),
      q_base=opt.q_base,
      style_base=opt.reg_style_base,
      style_dim=opt.reg_style_dim,
      style_ema_decay=opt.reg_style_ema_decay,
      g_base=opt.g_base,
      d_base=effective_d_settings['d_base'],
      g_blocks=opt.g_blocks,
      generator_mode=opt.reg_generator_mode,
      style_source=opt.reg_style_source,
      residual_scale=opt.residual_scale,
      gan_mode=opt.gan_mode,
      lambda_adv=effective_d_settings['lambda_adv'],
      lambda_q_sup=opt.lambda_conc_sup,
      lambda_q_cycle=opt.lambda_conc_cycle,
      q_loss_weights=q_loss_weights,
      lambda_physics=opt.lambda_physics,
      lambda_keep=opt.lambda_keep,
      lambda_keep_roi=opt.lambda_keep_roi,
      roi_keep_ppm_low=opt.reg_keep_roi_ppm_low,
      roi_keep_ppm_high=opt.reg_keep_roi_ppm_high,
      lambda_delta_smooth=opt.lambda_delta_smooth,
      lr=opt.lr,
      lr_G=opt.lr_G,
      lr_D_exp=effective_d_settings['lr_D_exp'],
      beta1=opt.beta1,
      beta2=opt.beta2,
      pool_size=effective_d_settings['pool_size'],
      lr_policy=opt.lr_policy,
      lr_warmup_epochs=opt.lr_warmup_epochs,
      lr_decay_start_epoch=opt.lr_decay_start_epoch,
      min_lr_scale=opt.min_lr_scale,
      lr_step_size=opt.lr_step_size,
      lr_step_gamma=opt.lr_step_gamma,
      physics_ridge=opt.physics_ridge,
      physics_normalize_output=(not opt.reg_disable_physics_output_normalization),
      exp_discriminator_view=opt.reg_exp_discriminator_view,
      exp_disc_smooth_kernel=opt.reg_exp_disc_smooth_kernel,
      exp_disc_edge_ratio=opt.reg_exp_disc_edge_ratio,
      paired_joint_q=bool(getattr(opt, 'reg_paired_joint_q', False)),
      lambda_q_ensemble=float(getattr(opt, 'lambda_q_ensemble', 0.0)),
      lambda_q_paired_sup=float(getattr(opt, 'lambda_q_paired_sup', 10.0)),
      lambda_q_paired_cycle=float(getattr(opt, 'lambda_q_paired_cycle', 10.0)),
  )

  if not getattr(opt, 'train_result', ''):
    raise RuntimeError('Please specify --train_result for REG training artifacts.')
  unified_out = Path(opt.train_result)
  unified_out.mkdir(parents=True, exist_ok=True)
  ckpt_dir = unified_out / 'checkpoints'
  ckpt_dir.mkdir(parents=True, exist_ok=True)

  dataset_summary = {
      'mode': mode,
      'target_spec_len': target_len,
      'target_train_len': target_train_len,
      'val_ratio': opt.val_ratio,
      'val_every': opt.val_every,
      'metabolites': list(sim_ds.metabolites),
      'sim_path': opt.sim_path,
      'phantom_benchmark_path': opt.phantom_benchmark_path,
      'biggaba_root': opt.biggaba_root,
      'reg_weak_discriminator': opt.reg_weak_discriminator,
      'effective_d_settings': effective_d_settings,
      'reg_style_source': opt.reg_style_source,
      'reg_style_base': opt.reg_style_base,
      'reg_style_dim': opt.reg_style_dim,
      'reg_style_ema_decay': opt.reg_style_ema_decay,
      'reg_exp_discriminator_view': opt.reg_exp_discriminator_view,
      'reg_exp_disc_smooth_kernel': opt.reg_exp_disc_smooth_kernel,
      'reg_exp_disc_edge_ratio': opt.reg_exp_disc_edge_ratio,
      'reg_disable_physics_output_normalization': opt.reg_disable_physics_output_normalization,
      'reg_metabolite_loss_profile': opt.reg_metabolite_loss_profile,
      'reg_metabolite_loss_boost': opt.reg_metabolite_loss_boost,
      'reg_background_loss_weight': opt.reg_background_loss_weight,
      'effective_q_loss_weights': q_loss_weights,
      'reg_quantifier_input': opt.reg_quantifier_input,
      'reg_paired_joint_q': bool(getattr(opt, 'reg_paired_joint_q', False)),
      'reg_q_ensemble': bool(getattr(opt, 'reg_q_ensemble', False)),
      'lambda_q_ensemble': float(getattr(opt, 'lambda_q_ensemble', 0.0)),
      'lambda_q_paired_sup': float(getattr(opt, 'lambda_q_paired_sup', 10.0)),
      'lambda_q_paired_cycle': float(getattr(opt, 'lambda_q_paired_cycle', 10.0)),
  }
  lane_cfg: dict[str, dict] = {}

  def _train_lane(
      prefix: str,
      sim_data: np.ndarray,
      sim_quantities: np.ndarray,
      physics_fit_spectra: np.ndarray,
      exp_data: np.ndarray,
      sim_aux_data: np.ndarray | None = None,
      paired_sim_on_data: np.ndarray | None = None,
  ) -> None:
    if sim_data.size == 0 or sim_quantities.size == 0:
      raise RuntimeError(f'No simulation data for {prefix}')
    if exp_data.size == 0:
      raise RuntimeError(f'No experiment-domain data for {prefix}')
    train_len = min(target_train_len, sim_data.shape[0], sim_quantities.shape[0], physics_fit_spectra.shape[0])
    sim_data = np.asarray(sim_data[:train_len], dtype=np.float32)
    sim_quantities = np.asarray(sim_quantities[:train_len], dtype=np.float32)
    physics_fit_spectra = np.asarray(physics_fit_spectra[:train_len], dtype=np.float32)
    if sim_aux_data is not None:
      sim_aux_data = np.asarray(sim_aux_data[:train_len], dtype=np.float32)
    if paired_sim_on_data is not None:
      paired_sim_on_data = np.asarray(paired_sim_on_data[:train_len], dtype=np.float32)
    exp_data = np.asarray(exp_data, dtype=np.float32)
    exp_train_raw, exp_val = _split_holdout(exp_data, opt.val_ratio, opt.val_seed + 101)
    if exp_train_raw.shape[0] == 0:
      raise RuntimeError(f'No experiment-domain training data for {prefix} after holdout split')
    exp_target = exp_train_raw if exp_train_raw.shape[0] >= opt.batch_size else tile_to_target_np(exp_train_raw, opt.batch_size)

    (
        sim_train,
        sim_q_train,
        basis_train,
        sim_aux_train,
        paired_on_train,
        sim_val,
        sim_q_val,
        _basis_val,
        sim_aux_val,
        paired_on_val,
    ) = _split_reg_aligned_optional_aux(
        sim_data,
        sim_quantities,
        physics_fit_spectra,
        sim_aux_data,
        opt.val_ratio,
        opt.val_seed,
        paired_sim_on=paired_sim_on_data,
    )
    exp_train = exp_target
    lane_cfg[prefix] = {
        'sim_shape': list(sim_data.shape),
        'exp_shape': list(exp_data.shape),
        'train_sim_shape': list(sim_train.shape),
        'train_exp_shape': list(exp_train.shape),
        'train_exp_unique_shape': list(exp_train_raw.shape),
        'train_sim_aux_shape': None if sim_aux_train is None else list(sim_aux_train.shape),
        'train_paired_sim_on_shape': None if paired_on_train is None else list(paired_on_train.shape),
        'val_sim_shape': None if sim_val is None else list(sim_val.shape),
        'val_exp_shape': None if exp_val is None else list(exp_val.shape),
        'val_sim_aux_shape': None if sim_aux_val is None else list(sim_aux_val.shape),
        'val_paired_sim_on_shape': None if paired_on_val is None else list(paired_on_val.shape),
        'resume_from': _resolve_resume_path(opt, ckpt_dir, prefix),
    }
    _write_opt_report(opt, unified_out)
    _write_run_config(unified_out, opt, dataset_summary, lane_cfg)
    print(f'Training REG lane {prefix}...')
    model, history = train_reg_cyclegan_torch(
        sim_train,
        sim_q_train,
        exp_train,
        physics_fit_spectra=basis_train,
        physics_fit_quantities=sim_q_train,
        sim_aux_data=sim_aux_train,
        paired_sim_on_data=paired_on_train,
        epochs=opt.n_epochs,
        batch_size=opt.batch_size,
        cfg=cfg,
        out_dir=str(ckpt_dir),
        checkpoint_prefix=prefix,
        save_every=opt.save_epoch_freq,
        resume_from=lane_cfg[prefix]['resume_from'],
        val_sim=sim_val,
        val_sim_q=sim_q_val,
        val_exp=exp_val,
        val_sim_aux=sim_aux_val,
        val_paired_sim_on=paired_on_val,
        val_every=opt.val_every,
        val_batch_size=opt.val_batch_size,
        verbose=1,
    )
    _save_reg_weights(model, unified_out, prefix)
    with open(unified_out / f'{prefix}_history.json', 'w') as f:
      json.dump(history, f, indent=2)
    if opt.plot_history_after_train:
      plot_history_file(str(unified_out / f'{prefix}_history.json'), title=f'{prefix} REG Training History')

  if mode in ('on', 'paired'):
    exp_on = np.concatenate([arr for arr in (bench_on_arr, bg_on) if arr.size > 0], axis=0)
    _train_lane('ON_REG', sim_on, conc_on, sim_on_basis, exp_on, sim_aux_data=q_aux_on)
  if mode in ('off', 'paired'):
    exp_off = np.concatenate([arr for arr in (bench_off_arr, bg_off) if arr.size > 0], axis=0)
    _train_lane(
        'OFF_REG',
        sim_off,
        conc_off,
        sim_off_basis,
        exp_off,
        sim_aux_data=q_aux_off,
        paired_sim_on_data=paired_sim_on_arr,
    )


def main() -> None:
  opt = GANOptions().parse()
  train_with_args(opt)


if __name__ == '__main__':
  main()
