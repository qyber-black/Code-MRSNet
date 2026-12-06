#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Train a 1D CycleGAN (PyTorch) on MRS spectra using MRSNet datasets,
aligned with current repo style (on/off/paired; Dataset.export; ppm resample).

Preprocessing is unified with MRSNet quantification: SIM and benchmark both go
through `export_sim_mrsnet_style` (single ds.export with normalise=True so
on/off share denom = max(|edit_off|), real/imag share complex-magnitude denom).
BigGABA stays on the CSV path with its existing real/imag-independent max norm
inside `build_biggaba`.

This file does not import external helpers (GAN_train/GAN_test/mrs_io); it
reuses mrsnet.dataset only.
"""

import os
import json
import glob
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

import sys as _sys, pathlib as _pathlib  # repo-root on path (file moved to models/cyclegan/)
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import mrsnet.dataset as dataset
from mrsnet.gan_torch.cyclegan_1d import CycleGANConfig, train_cyclegan_torch
from mrsnet.gan_torch.plot_gan_history import plot_history_file
from GAN_options import GANOptions
from mrsnet.generative_data import (
    load_route_data,
    tile_to_target_np,
    save_lane_weights_unified,
)
from models.cyclegan.peakshape_source_io import load_peakshape_source
__all__ = ['train_with_args']


"""All GAN preprocessing helpers moved to generative_data.py to avoid duplication."""


def _resolve_cyclegan_d_settings(opt) -> dict[str, float | int | None]:
  settings = {
      'd_base': opt.d_base,
      'lr_D_exp': opt.lr_D_exp,
      'lr_D_sim': opt.lr_D_sim,
      'pool_size': opt.pool_size,
      'exp_discriminator_view': opt.cyc_exp_discriminator_view,
      'exp_residual_projection_path': str(opt.cyc_exp_residual_projection_path),
      'exp_disc_smooth_kernel': opt.cyc_exp_disc_smooth_kernel,
      'applied': False,
  }
  if not getattr(opt, 'cyc_weak_discriminator', False):
    return settings

  settings['applied'] = True
  if opt.d_base == 64:
    settings['d_base'] = 32
  if opt.lr_D_exp is None:
    settings['lr_D_exp'] = 1e-4
  if opt.lr_D_sim is None:
    settings['lr_D_sim'] = 1e-4
  if opt.pool_size == 0:
    settings['pool_size'] = 50
  return settings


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
      'argv': sys.argv,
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


def _split_holdout(arr: np.ndarray, val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
  arr = np.asarray(arr)
  if val_ratio <= 0.0 or arr.shape[0] < 2:
    return arr, None
  val_count = int(round(arr.shape[0] * val_ratio))
  val_count = max(1, min(val_count, arr.shape[0] - 1))
  rng = np.random.default_rng(seed)
  idx = rng.permutation(arr.shape[0])
  val_idx = idx[:val_count]
  train_idx = idx[val_count:]
  return arr[train_idx], arr[val_idx]


def _split_exp_train_val_no_val_tile(
    exp_all: np.ndarray,
    train_target_len: int,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
  exp_all = _dedup_rows(exp_all)  # drop exact-duplicate raw spectra so the holdout split is leak-free
  exp_train_raw, exp_val = _split_holdout(exp_all, val_ratio, seed)
  if exp_train_raw.shape[0] <= 0:
    raise RuntimeError('No experiment-domain training data after holdout split')
  exp_train = tile_to_target_np(exp_train_raw, train_target_len)
  return exp_train, exp_val, exp_train_raw


def _split_exp_train_val_legacy_tile_split(
    exp_all: np.ndarray,
    target_len: int,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
  exp_tiled = tile_to_target_np(exp_all, target_len)
  exp_train, exp_val = _split_holdout(exp_tiled, val_ratio, seed)
  return exp_train, exp_val, exp_tiled


def _row_content_ids(arr: np.ndarray) -> list[str]:
  import hashlib
  a = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
  return [hashlib.sha1(a[i].tobytes()).hexdigest()[:16] for i in range(a.shape[0])]


def _dedup_rows(arr: np.ndarray) -> np.ndarray:
  """Drop exact-duplicate raw spectra (by content) so a duplicate cannot be split
  across train and val. Order-preserving."""
  a = np.asarray(arr)
  if a.shape[0] <= 1:
    return a
  seen: set[str] = set()
  keep: list[int] = []
  for i, h in enumerate(_row_content_ids(a)):
    if h not in seen:
      seen.add(h)
      keep.append(i)
  if len(keep) < a.shape[0]:
    print(f"[dedup] removed {a.shape[0] - len(keep)} duplicate raw spectra "
          f"({a.shape[0]} -> {len(keep)})")
  return a[keep]


def _check_raw_id_overlap(lane_entry: dict, train_arr, val_arr, lane: str, legacy: bool) -> None:
  """Track raw-spectrum identity across the train/val split; fail loudly on a leak.

  A raw spectrum appearing in both the train and val splits (the tile-then-split
  legacy path, or a spectrum present in both the benchmark and BigGABA sources) is a
  validation leak. Each row is hashed by content; counts and the intersection size go
  into the run config. For the safe (non-legacy) split, any overlap is a hard error.
  """
  train_n = 0 if train_arr is None else int(np.asarray(train_arr).shape[0])
  val_n = 0 if val_arr is None else int(np.asarray(val_arr).shape[0])
  overlap = 0
  if val_n > 0 and train_n > 0:
    train_ids = set(_row_content_ids(train_arr))
    overlap = sum(1 for h in _row_content_ids(val_arr) if h in train_ids)
  lane_entry['raw_train_count'] = train_n
  lane_entry['raw_val_count'] = val_n
  lane_entry['raw_id_overlap'] = int(overlap)
  print(f"[{lane}] raw-ID train/val overlap = {overlap} "
        f"(train={train_n}, val={val_n}, legacy_tile_split={legacy})")
  if overlap > 0 and not legacy:
    raise RuntimeError(
        f"{lane} lane: {overlap} validation spectra duplicate training spectra "
        f"(raw-ID leak); refusing to train on a leaky split.")


def _derive_auto_roi_from_sim_path(sim_path: str, k_fwhm: float) -> str:
  """Parse basis params + metabolites from a sim-spectra path and return the
  parameter-free ROI ppm-ranges string (peak+/-k*FWHM footprint rule).

  Path layout: .../sim-spectra/<source>_<sample_rate>_<fid_pts>/<manufacturer>/
  <omega>/<linewidth>/<MET1-MET2-...>/<pulse_sequence>/<sampler>/...
  """
  from pathlib import Path as _P
  parts = _P(sim_path).parts
  if 'sim-spectra' not in parts:
    raise ValueError(f"--cyc_keep_roi_auto: no 'sim-spectra' segment in {sim_path}")
  seg = parts[parts.index('sim-spectra') + 1:]
  if len(seg) < 6:
    raise ValueError(f"--cyc_keep_roi_auto: unexpected sim path layout: {sim_path}")
  source, sample_rate, _fid = seg[0].rsplit('_', 2)
  manufacturer, omega, linewidth = seg[1], float(seg[2]), float(seg[3])
  metabolites, pulse_sequence = seg[4].split('-'), seg[5]
  from models.cyclegan.GAN_check.analysis.build_auto_roi import derive_roi_ranges
  return derive_roi_ranges(
      metabolites, source=source, manufacturer=manufacturer, omega=omega,
      linewidth=linewidth, pulse_sequence=pulse_sequence, sample_rate=int(sample_rate),
      samples=2048, method='fwhm', k_fwhm=k_fwhm)


def train_with_args(opt, *, matched_off: dict | None = None,
                    matched_on: dict | None = None) -> None:
  MODE = opt.mode
  TARGET_SPEC_LEN = opt.target_spec_len
  TARGET_TRAIN_LEN = opt.target_train_len

  SIM_NOISY_PATH = opt.sim_path
  PHANTOM_BENCHMARK_PATH = opt.phantom_benchmark_path
  BIGGABA_ROOT = opt.biggaba_root

  if matched_off is not None and matched_on is not None:
    raise ValueError('supply at most one explicit matched acquisition lane')
  matched_entry = matched_off if matched_off is not None else matched_on
  matched_lane = 'OFF' if matched_off is not None else 'ON'

  if matched_entry is not None and getattr(opt, 'cyc_keep_roi_auto', False):
    raise ValueError('matched acquisition entry uses the fixed protected windows')

  if getattr(opt, 'cyc_keep_roi_auto', False):
    auto_ranges = _derive_auto_roi_from_sim_path(SIM_NOISY_PATH, float(opt.cyc_keep_roi_auto_k))
    print(f"[auto-roi] derived cyc_keep_roi_ppm_ranges = '{auto_ranges}' "
          f"(peak+/-{opt.cyc_keep_roi_auto_k}xFWHM footprint, from basis parsed from sim_path; "
          f"was '{opt.cyc_keep_roi_ppm_ranges}')")
    opt.cyc_keep_roi_ppm_ranges = auto_ranges

  print(f"Preparing datasets (PyTorch)... MODE={MODE} L={TARGET_SPEC_LEN} N={TARGET_TRAIN_LEN}")
  force_clean = (opt.sim_data == 'clean')
  if matched_entry is None:
    data = load_route_data(
        sim_path=SIM_NOISY_PATH,
        mode=MODE,
        target_len=TARGET_SPEC_LEN,
        force_clean=force_clean,
        benchmark_root=PHANTOM_BENCHMARK_PATH,
        biggaba_root=BIGGABA_ROOT,
        biggaba_remove_water_peak=opt.biggaba_remove_water_peak,
        biggaba_water_ppm=opt.biggaba_water_ppm,
        biggaba_water_window_ppm=opt.biggaba_water_window_ppm,
        biggaba_off_sources=getattr(opt, 'biggaba_off_sources', 'mp+press'),
        want_basis=False,
        want_benchmark=True,
        want_difference=False,
        want_paired_sim_on=False,
    )
    sim_ds = data.ds
    sim_on, sim_off = data.sim_on, data.sim_off
    bench_on_arr, bench_off_arr = data.bench_on, data.bench_off
    bg_on, bg_off = data.biggaba_on, data.biggaba_off
  else:
    from models.cyclegan.matched_inputs import validate_gan_off, validate_gan_on
    if matched_off is not None:
      validate_gan_off(matched_off, TARGET_SPEC_LEN)
    else:
      validate_gan_on(matched_on, TARGET_SPEC_LEN)
    if (MODE != matched_lane.lower() or force_clean or opt.cyc_legacy_exp_tile_split
            or getattr(opt, 'resume', False) or getattr(opt, 'cyc_keep_roi_auto', False)
            or getattr(opt, 'cyc_sim_prebaseline_npy', '')
            or os.environ.get('CYC_PEAKSHAPE_SIM_JOBLIB', '').strip()
            or TARGET_TRAIN_LEN != len(matched_entry[f'sim_{matched_lane.lower()}'])):
      raise ValueError('matched acquisition entry forbids truncation, legacy split, clean replacement or resume')
    empty = np.empty((0, 2, TARGET_SPEC_LEN), dtype=np.float32)
    sim_on = sim_off = bench_on_arr = bench_off_arr = bg_on = bg_off = empty
    if matched_off is not None:
      sim_off = matched_off['sim_off']
      bg_off = np.concatenate((matched_off['donor_train'], matched_off['donor_validation']))
    else:
      sim_on = matched_on['sim_on']
      bg_on = np.concatenate((matched_on['donor_train'], matched_on['donor_validation']))
  peakshape_source_summary = None
  peakshape_source_path = os.environ.get("CYC_PEAKSHAPE_SIM_JOBLIB", "").strip()
  if peakshape_source_path:
    peakshape_source, peakshape_source_summary = load_peakshape_source(
        peakshape_source_path,
        target_len=TARGET_SPEC_LEN,
        expected_count=len(sim_ds.spectra),
    )
    if MODE in ("on", "paired"):
      sim_on = peakshape_source["edit_on"]
    if MODE in ("off", "paired"):
      sim_off = peakshape_source["edit_off"]
    print(
        "[peakshape-source] replaced SIM main lane from "
        f"{peakshape_source_summary['path']} "
        f"(sha256={peakshape_source_summary['sha256']})"
    )

  # Phase-2 pre-baseline test: add a fixed (2,L) template to the SIM domain (A)
  # so G_sim_to_exp only has to learn the sample-dependent residual. The template
  # is zero in the ROI (label windows), so labelled peaks are untouched. Export
  # must apply the SAME template via --sim_prebaseline_npy.
  if getattr(opt, 'cyc_sim_prebaseline_npy', ''):
    m_tpl = np.load(opt.cyc_sim_prebaseline_npy).astype(np.float32)   # (2, L)
    print(f"[prebaseline] adding template {opt.cyc_sim_prebaseline_npy} "
          f"shape={m_tpl.shape} RMS={float(np.sqrt((m_tpl**2).mean())):.5f} to sim domain")
    sim_on = np.asarray(sim_on, dtype=np.float32) + m_tpl[None] if len(sim_on) else sim_on
    sim_off = np.asarray(sim_off, dtype=np.float32) + m_tpl[None] if len(sim_off) else sim_off

  if MODE in ("on", "paired") and bench_on_arr.size == 0 and bg_on.size == 0:
    raise RuntimeError("No experiment-domain ON data. Provide --phantom_benchmark_path and/or --biggaba_root (pass \"\" to disable one)")
  if MODE in ("off", "paired") and bench_off_arr.size == 0 and bg_off.size == 0:
    raise RuntimeError("No experiment-domain OFF data. Provide --phantom_benchmark_path and/or --biggaba_root (pass \"\" to disable one)")

  if MODE == 'on':
    max_len = len(sim_on)
  elif MODE == 'off':
    max_len = len(sim_off)
  else:
    max_len = min(len(sim_on), len(sim_off))
  train_len = min(TARGET_TRAIN_LEN, max_len)

  bench_on_count = bench_on_arr.shape[0] + bg_on.shape[0]
  bench_off_count = bench_off_arr.shape[0] + bg_off.shape[0]
  srcs = []
  if PHANTOM_BENCHMARK_PATH:
    srcs.append("benchmark")
  if BIGGABA_ROOT:
    srcs.append("biggaba")
  print(f"sim_on={len(sim_on)} sim_off={len(sim_off)} bench_on~{bench_on_count} bench_off~{bench_off_count} train_len={train_len} sources_B={'+'.join(srcs) if srcs else 'none'}")

  d_cfg = _resolve_cyclegan_d_settings(opt)
  if d_cfg['applied']:
    print(
        "Applying CycleGAN weak-discriminator preset: "
        f"d_base={d_cfg['d_base']} pool_size={d_cfg['pool_size']} "
        f"lr_D_exp={d_cfg['lr_D_exp']} lr_D_sim={d_cfg['lr_D_sim']}"
    )
  if d_cfg['exp_discriminator_view'] == 'highpass':
    print(
        "Using CycleGAN experiment discriminator high-pass view: "
        f"kernel={d_cfg['exp_disc_smooth_kernel']}"
    )

  if d_cfg['exp_discriminator_view'] == 'basis_residual_patch':
    print(
        "Using CycleGAN experiment discriminator basis-residual patch view: "
        f"projection={d_cfg['exp_residual_projection_path']} kernel={opt.cyc_noise_disc_kernel} "
        f"patch_len={opt.cyc_noise_disc_patch_len}"
    )
  cfg = CycleGANConfig(
      in_channels=opt.in_channels,
      out_channels=opt.out_channels,
      g_base=opt.g_base,
      d_base=int(d_cfg['d_base']),
      g_steps_start=int(opt.cyc_g_steps_start),
      g_steps_warmup_epochs=int(opt.cyc_g_steps_warmup_epochs),
      d_spectral_norm=bool(opt.cyc_d_spectral_norm),
      d_no_norm=bool(opt.cyc_d_no_norm),
      g_blocks=opt.g_blocks,
      gan_mode=opt.gan_mode,
      lambda_cycle=opt.lambda_cycle,
      lambda_cycle_exp=float(opt.cyc_lambda_cycle_exp),
      detach_cycle_exp=bool(opt.cyc_detach_cycle_exp),
      lambda_peak_integral=float(opt.cyc_lambda_peak_integral),
      lambda_peak_position=float(opt.cyc_lambda_peak_position),
      peak_position_softmax_tau=float(opt.cyc_peak_position_softmax_tau),
      lambda_baseline_smooth=float(opt.cyc_lambda_baseline_smooth),
      lambda_lowpass_keep_roi=float(opt.cyc_lambda_lowpass_keep_roi),
      lowpass_keep_smooth_kernel=int(opt.cyc_lowpass_keep_smooth_kernel),
      lambda_adv=float(opt.cyc_lambda_adv),
      lambda_adv_exp_to_sim=float(opt.cyc_lambda_adv_exp_to_sim),
      lambda_noise_adv=float(opt.cyc_lambda_noise_adv),
      noise_disc_kernel=int(opt.cyc_noise_disc_kernel),
      noise_disc_patch_len=int(opt.cyc_noise_disc_patch_len),
      noise_disc_patches=int(opt.cyc_noise_disc_patches),
      noise_disc_patch_normalize=bool(opt.cyc_noise_disc_patch_normalize),
      noise_disc_patch_fixed_seed=int(opt.cyc_noise_disc_patch_fixed_seed),
      baseline_ppm_ranges=str(opt.cyc_baseline_ppm_ranges),
      baseline_target_rms=float(opt.cyc_baseline_target_rms),
      baseline_rms_factor=float(opt.cyc_baseline_rms_factor),
      lambda_identity=opt.lambda_identity,
      lr=opt.lr,
      lr_G=opt.lr_G,
      lr_D_exp=d_cfg['lr_D_exp'],
      lr_D_sim=d_cfg['lr_D_sim'],
      beta1=opt.beta1,
      beta2=opt.beta2,
      pool_size=int(d_cfg['pool_size']),
      exp_discriminator_view=str(d_cfg['exp_discriminator_view']),
      exp_residual_projection_path=str(d_cfg['exp_residual_projection_path']),
      exp_disc_smooth_kernel=int(d_cfg['exp_disc_smooth_kernel']),
      residual_sim_to_exp=bool(opt.cyc_residual_sim_to_exp),
      residual_delta_scale=float(opt.cyc_residual_delta_scale),
      g_sim_to_exp_arch=str(getattr(opt, 'cyc_g_sim_to_exp_arch', 'resnet')),
      fcae_bottleneck=int(getattr(opt, 'cyc_fcae_bottleneck', 128)),
      fcae_length=int(TARGET_SPEC_LEN),
      fcae_pretrained_path=str(getattr(opt, 'cyc_fcae_pretrained_path', '') or ''),
      g_sim_to_exp_noise_cond=bool(opt.cyc_g_sim_to_exp_noise_cond),
      noise_cond_kernel=int(opt.cyc_noise_cond_kernel),
      g_sim_to_exp_latent_dim=int(getattr(opt, 'cyc_g_sim_to_exp_latent_dim', 0)),
      g_sim_to_exp_latent_inject=str(getattr(opt, 'cyc_g_sim_to_exp_latent_inject', 'film')),
      lambda_latent_div=float(getattr(opt, 'cyc_lambda_latent_div', 0.0)),
      lambda_latent_inv=float(getattr(opt, 'cyc_lambda_latent_inv', 0.0)),
      lambda_latent_sub=float(getattr(opt, 'cyc_lambda_latent_sub', 0.0)),
      latent_sub_k=int(getattr(opt, 'cyc_latent_sub_k', 11)),
      latent_smooth_kernel=int(getattr(opt, 'cyc_latent_smooth_kernel', 9)),
      lambda_latent_wmean=float(getattr(opt, 'cyc_lambda_latent_wmean', 0.0)),
      latent_wmean_k=int(getattr(opt, 'cyc_latent_wmean_k', 100)),
      latent_wmean_ema=float(getattr(opt, 'cyc_latent_wmean_ema', 0.05)),
      latent_wmean_null=float(getattr(opt, 'cyc_latent_wmean_null', 0.0)),
      lambda_latent_wvar=float(getattr(opt, 'cyc_lambda_latent_wvar', 0.0)),
      roi_noise_inject=bool(opt.cyc_roi_noise_inject),
      roi_noise_alpha=float(opt.cyc_roi_noise_alpha),
      roi_noise_kernel=int(opt.cyc_roi_noise_kernel),
      nonroi_noise_alpha=float(opt.cyc_nonroi_noise_alpha),
      nonroi_noise_kernel=int(opt.cyc_nonroi_noise_kernel),
      nonroi_baseline_anchor=bool(opt.cyc_nonroi_baseline_anchor),
      lambda_keep=float(opt.cyc_lambda_keep),
      lambda_keep_roi=float(opt.cyc_lambda_keep_roi),
      keep_roi_ppm_low=float(opt.cyc_keep_roi_ppm_low),
      keep_roi_ppm_high=float(opt.cyc_keep_roi_ppm_high),
      lambda_delta_smooth=float(opt.cyc_lambda_delta_smooth),
      lambda_delta_mag=float(opt.cyc_lambda_delta_mag),
      keep_roi_ppm_ranges=str(opt.cyc_keep_roi_ppm_ranges),
      lambda_highpass_keep=float(opt.cyc_lambda_highpass_keep),
      highpass_keep_smooth_kernel=int(opt.cyc_highpass_keep_smooth_kernel),
      g_steps=opt.cyc_g_steps,
      best_min_D_exp=opt.cyc_best_min_d_exp,
      best_min_D_sim=opt.cyc_best_min_d_sim,
      best_max_D_exp=opt.cyc_best_max_d_exp,
      best_max_D_sim=opt.cyc_best_max_d_sim,
      lr_policy=opt.lr_policy,
      lr_warmup_epochs=opt.lr_warmup_epochs,
      lr_decay_start_epoch=opt.lr_decay_start_epoch,
      min_lr_scale=opt.min_lr_scale,
      lr_step_size=opt.lr_step_size,
      lr_step_gamma=opt.lr_step_gamma,
  )

  if not getattr(opt, 'train_result', ''):
    raise RuntimeError("Please specify a single output directory via --train_result for training artifacts.")
  unified_out = Path(opt.train_result)
  unified_out.mkdir(parents=True, exist_ok=True)
  ckpt_dir = unified_out / 'checkpoints'
  ckpt_dir.mkdir(parents=True, exist_ok=True)

  dataset_summary = {
      'mode': MODE,
      'target_spec_len': TARGET_SPEC_LEN,
      'target_train_len': TARGET_TRAIN_LEN,
      'cyc_weak_discriminator': bool(opt.cyc_weak_discriminator),
      'cyc_g_steps_start': int(opt.cyc_g_steps_start),
      'cyc_g_steps_warmup_epochs': int(opt.cyc_g_steps_warmup_epochs),
      'cyc_d_spectral_norm': bool(opt.cyc_d_spectral_norm),
      'cyc_d_no_norm': bool(opt.cyc_d_no_norm),
      'cyc_legacy_exp_tile_split': bool(opt.cyc_legacy_exp_tile_split),
      'cyc_residual_sim_to_exp': bool(opt.cyc_residual_sim_to_exp),
      'cyc_residual_delta_scale': float(opt.cyc_residual_delta_scale),
      'cyc_g_sim_to_exp_arch': str(getattr(opt, 'cyc_g_sim_to_exp_arch', 'resnet')),
      'cyc_fcae_bottleneck': int(getattr(opt, 'cyc_fcae_bottleneck', 128)),
      'cyc_fcae_pretrained_path': str(getattr(opt, 'cyc_fcae_pretrained_path', '') or ''),
      'cyc_g_sim_to_exp_noise_cond': bool(opt.cyc_g_sim_to_exp_noise_cond),
      'cyc_noise_cond_kernel': int(opt.cyc_noise_cond_kernel),
      'cyc_g_sim_to_exp_latent_dim': int(getattr(opt, 'cyc_g_sim_to_exp_latent_dim', 0)),
      'cyc_g_sim_to_exp_latent_inject': str(getattr(opt, 'cyc_g_sim_to_exp_latent_inject', 'film')),
      'cyc_lambda_latent_div': float(getattr(opt, 'cyc_lambda_latent_div', 0.0)),
      'cyc_lambda_latent_inv': float(getattr(opt, 'cyc_lambda_latent_inv', 0.0)),
      'cyc_lambda_latent_sub': float(getattr(opt, 'cyc_lambda_latent_sub', 0.0)),
      'cyc_latent_sub_k': int(getattr(opt, 'cyc_latent_sub_k', 11)),
      'cyc_latent_smooth_kernel': int(getattr(opt, 'cyc_latent_smooth_kernel', 9)),
      'cyc_lambda_latent_wmean': float(getattr(opt, 'cyc_lambda_latent_wmean', 0.0)),
      'cyc_latent_wmean_k': int(getattr(opt, 'cyc_latent_wmean_k', 100)),
      'cyc_latent_wmean_ema': float(getattr(opt, 'cyc_latent_wmean_ema', 0.05)),
      'cyc_latent_wmean_null': float(getattr(opt, 'cyc_latent_wmean_null', 0.0)),
      'cyc_lambda_latent_wvar': float(getattr(opt, 'cyc_lambda_latent_wvar', 0.0)),
      'cyc_roi_noise_inject': bool(opt.cyc_roi_noise_inject),
      'cyc_roi_noise_alpha': float(opt.cyc_roi_noise_alpha),
      'cyc_roi_noise_kernel': int(opt.cyc_roi_noise_kernel),
      'cyc_nonroi_noise_alpha': float(opt.cyc_nonroi_noise_alpha),
      'cyc_nonroi_noise_kernel': int(opt.cyc_nonroi_noise_kernel),
      'cyc_nonroi_baseline_anchor': bool(opt.cyc_nonroi_baseline_anchor),
      'cyc_lambda_cycle_exp': float(opt.cyc_lambda_cycle_exp),
      'cyc_detach_cycle_exp': bool(opt.cyc_detach_cycle_exp),
      'cyc_lambda_peak_integral': float(opt.cyc_lambda_peak_integral),
      'cyc_lambda_peak_position': float(opt.cyc_lambda_peak_position),
      'cyc_peak_position_softmax_tau': float(opt.cyc_peak_position_softmax_tau),
      'cyc_lambda_baseline_smooth': float(opt.cyc_lambda_baseline_smooth),
      'cyc_lambda_lowpass_keep_roi': float(opt.cyc_lambda_lowpass_keep_roi),
      'cyc_lowpass_keep_smooth_kernel': int(opt.cyc_lowpass_keep_smooth_kernel),
      'cyc_lambda_adv': float(opt.cyc_lambda_adv),
      'cyc_lambda_adv_exp_to_sim': float(opt.cyc_lambda_adv_exp_to_sim),
      'cyc_lambda_noise_adv': float(opt.cyc_lambda_noise_adv),
      'cyc_noise_disc_kernel': int(opt.cyc_noise_disc_kernel),
      'cyc_noise_disc_patch_len': int(opt.cyc_noise_disc_patch_len),
      'cyc_noise_disc_patches': int(opt.cyc_noise_disc_patches),
      'cyc_noise_disc_patch_normalize': bool(opt.cyc_noise_disc_patch_normalize),
      'cyc_noise_disc_patch_fixed_seed': int(opt.cyc_noise_disc_patch_fixed_seed),
      'cyc_exp_residual_projection_path': str(opt.cyc_exp_residual_projection_path),
      'cyc_baseline_ppm_ranges': str(opt.cyc_baseline_ppm_ranges),
      'cyc_baseline_target_rms': float(opt.cyc_baseline_target_rms),
      'cyc_baseline_rms_factor': float(opt.cyc_baseline_rms_factor),
      'cyc_lambda_keep': float(opt.cyc_lambda_keep),
      'cyc_lambda_keep_roi': float(opt.cyc_lambda_keep_roi),
      'cyc_keep_roi_ppm_low': float(opt.cyc_keep_roi_ppm_low),
      'cyc_keep_roi_ppm_high': float(opt.cyc_keep_roi_ppm_high),
      'cyc_keep_roi_ppm_ranges': str(opt.cyc_keep_roi_ppm_ranges),
      'cyc_lambda_delta_smooth': float(opt.cyc_lambda_delta_smooth),
      'cyc_lambda_delta_mag': float(opt.cyc_lambda_delta_mag),
      'cyc_lambda_highpass_keep': float(opt.cyc_lambda_highpass_keep),
      'cyc_highpass_keep_smooth_kernel': int(opt.cyc_highpass_keep_smooth_kernel),
      'effective_d_settings': d_cfg,
      'train_len': train_len,
      'val_ratio': opt.val_ratio,
      'val_every': opt.val_every,
      'sim_on_count': len(sim_on),
      'sim_off_count': len(sim_off),
      'domain_b_on_count': int(bench_on_count),
      'domain_b_off_count': int(bench_off_count),
      'sources_B': srcs,
      'sim_path': SIM_NOISY_PATH,
      'peakshape_sim_source': peakshape_source_summary,
      'phantom_benchmark_path': PHANTOM_BENCHMARK_PATH,
      'biggaba_root': BIGGABA_ROOT,
      'biggaba_off_sources': getattr(opt, 'biggaba_off_sources', 'mp+press'),
  }
  lane_cfg: dict[str, dict] = {}
  if matched_entry is not None:
    dataset_summary[f'matched_{matched_lane.lower()}'] = matched_entry['ledger']
    dataset_summary['sources_B'] = ['explicit_donor_manifest']
    dataset_summary['val_ratio'] = 'explicit_manifest; CLI ratio ignored'

  if MODE in ("on", "paired"):
    sim_on_arr = np.asarray(sim_on[:train_len], dtype=np.float32)
    exp_on_parts = []
    if bench_on_arr.size > 0:
      exp_on_parts.append(bench_on_arr)
    if bg_on.size > 0:
      exp_on_parts.append(bg_on)
    exp_on_all = np.concatenate(exp_on_parts, axis=0) if exp_on_parts else np.empty((0, 2, TARGET_SPEC_LEN), dtype=np.float32)
    if matched_on is not None:
      sim_on_train = sim_on_arr[matched_on['train_indices']]
      sim_on_val = sim_on_arr[matched_on['validation_indices']]
      exp_on_train_raw = matched_on['donor_train']
      exp_on_val = matched_on['donor_validation']
      exp_on_train = tile_to_target_np(exp_on_train_raw, len(sim_on_train))
    else:
      sim_on_train, sim_on_val = _split_holdout(sim_on_arr, opt.val_ratio, opt.val_seed)
    if matched_on is not None:
      lane_cfg['ON'] = {
          'sim_shape': list(sim_on_arr.shape),
          'train_sim_shape': list(sim_on_train.shape),
          'val_sim_shape': list(sim_on_val.shape),
          'train_exp_shape': list(exp_on_train.shape),
          'train_exp_raw_shape': list(exp_on_train_raw.shape),
          'val_exp_shape': list(exp_on_val.shape),
          'exp_split_order': 'explicit_manifest_then_tile_train_only',
          'sim_split_order': 'explicit_shared_source_manifest',
          'normalisation': 'shared protected complex OFF scalar for paired ON/OFF',
          'manifest': matched_on['ledger'],
          'checkpoint_prefix': 'ON',
          'resume_from': None,
      }
      _check_raw_id_overlap(lane_cfg['ON'], exp_on_train_raw, exp_on_val, 'ON', False)
    elif opt.cyc_legacy_exp_tile_split:
      exp_on_train, exp_on_val, exp_on_arr = _split_exp_train_val_legacy_tile_split(
          exp_on_all,
          sim_on_arr.shape[0],
          opt.val_ratio,
          opt.val_seed + 101,
      )
      lane_cfg['ON'] = {
          'sim_shape': list(sim_on_arr.shape),
          'exp_shape': list(exp_on_arr.shape),
          'train_sim_shape': list(sim_on_train.shape),
          'train_exp_shape': list(exp_on_train.shape),
          'val_sim_shape': None if sim_on_val is None else list(sim_on_val.shape),
          'val_exp_shape': None if exp_on_val is None else list(exp_on_val.shape),
          'exp_split_order': 'tile_then_split_legacy',
          'checkpoint_prefix': 'ON',
          'resume_from': _resolve_resume_path(opt, ckpt_dir, 'ON'),
      }
      _check_raw_id_overlap(lane_cfg['ON'], exp_on_train, exp_on_val, 'ON', True)
    else:
      exp_on_train, exp_on_val, exp_on_train_raw = _split_exp_train_val_no_val_tile(
          exp_on_all,
          sim_on_train.shape[0],
          opt.val_ratio,
          opt.val_seed + 101,
      )
      lane_cfg['ON'] = {
          'sim_shape': list(sim_on_arr.shape),
          'exp_raw_shape': list(exp_on_all.shape),
          'train_sim_shape': list(sim_on_train.shape),
          'train_exp_shape': list(exp_on_train.shape),
          'train_exp_raw_shape': list(exp_on_train_raw.shape),
          'val_sim_shape': None if sim_on_val is None else list(sim_on_val.shape),
          'val_exp_shape': None if exp_on_val is None else list(exp_on_val.shape),
          'exp_split_order': 'split_raw_then_tile_train_only',
          'checkpoint_prefix': 'ON',
          'resume_from': _resolve_resume_path(opt, ckpt_dir, 'ON'),
      }
      _check_raw_id_overlap(lane_cfg['ON'], exp_on_train_raw, exp_on_val, 'ON', False)
    print('Training CycleGAN (ON, PyTorch)...')
    _write_opt_report(opt, unified_out)
    _write_run_config(unified_out, opt, dataset_summary, lane_cfg)
    model_on, hist_on = train_cyclegan_torch(
        sim_on_train,
        exp_on_train,
        epochs=opt.n_epochs,
        batch_size=opt.batch_size,
        cfg=cfg,
        out_dir=str(ckpt_dir),
        checkpoint_prefix='ON',
        save_every=opt.save_epoch_freq,
        resume_from=lane_cfg['ON']['resume_from'],
        val_sim=sim_on_val,
        val_exp=exp_on_val,
        val_every=opt.val_every,
        val_batch_size=opt.val_batch_size,
        seed=opt.seed,
        verbose=1,
    )
    save_lane_weights_unified(model_on, str(unified_out), prefix='ON')
    with open(unified_out / 'ON_history.json', 'w') as f:
      json.dump(hist_on, f, indent=2)
    if opt.plot_history_after_train:
      plot_history_file(str(unified_out / 'ON_history.json'), title='ON Training History')

  if MODE in ("off", "paired"):
    sim_off_arr = np.asarray(sim_off[:train_len], dtype=np.float32)
    exp_off_parts = []
    if bench_off_arr.size > 0:
      exp_off_parts.append(bench_off_arr)
    if bg_off.size > 0:
      exp_off_parts.append(bg_off)
    exp_off_all = np.concatenate(exp_off_parts, axis=0) if exp_off_parts else np.empty((0, 2, TARGET_SPEC_LEN), dtype=np.float32)
    if matched_off is not None:
      sim_off_train = sim_off_arr[matched_off['train_indices']]
      sim_off_val = sim_off_arr[matched_off['validation_indices']]
      exp_off_train_raw = matched_off['donor_train']
      exp_off_val = matched_off['donor_validation']
      exp_off_train = tile_to_target_np(exp_off_train_raw, len(sim_off_train))
    else:
      sim_off_train, sim_off_val = _split_holdout(sim_off_arr, opt.val_ratio, opt.val_seed)
    if matched_off is not None:
      lane_cfg['OFF'] = {
          'sim_shape': list(sim_off_arr.shape),
          'train_sim_shape': list(sim_off_train.shape),
          'val_sim_shape': list(sim_off_val.shape),
          'train_exp_shape': list(exp_off_train.shape),
          'train_exp_raw_shape': list(exp_off_train_raw.shape),
          'val_exp_shape': list(exp_off_val.shape),
          'exp_split_order': 'explicit_manifest_then_tile_train_only',
          'sim_split_order': 'explicit_shared_source_manifest',
          'manifest': matched_off['ledger'],
          'checkpoint_prefix': 'OFF', 'resume_from': None,
      }
      _check_raw_id_overlap(lane_cfg['OFF'], exp_off_train_raw, exp_off_val, 'OFF', False)
    elif opt.cyc_legacy_exp_tile_split:
      exp_off_train, exp_off_val, exp_off_arr = _split_exp_train_val_legacy_tile_split(
          exp_off_all,
          sim_off_arr.shape[0],
          opt.val_ratio,
          opt.val_seed + 101,
      )
      lane_cfg['OFF'] = {
          'sim_shape': list(sim_off_arr.shape),
          'exp_shape': list(exp_off_arr.shape),
          'train_sim_shape': list(sim_off_train.shape),
          'train_exp_shape': list(exp_off_train.shape),
          'val_sim_shape': None if sim_off_val is None else list(sim_off_val.shape),
          'val_exp_shape': None if exp_off_val is None else list(exp_off_val.shape),
          'exp_split_order': 'tile_then_split_legacy',
          'checkpoint_prefix': 'OFF',
          'resume_from': _resolve_resume_path(opt, ckpt_dir, 'OFF'),
      }
      _check_raw_id_overlap(lane_cfg['OFF'], exp_off_train, exp_off_val, 'OFF', True)
    else:
      exp_off_train, exp_off_val, exp_off_train_raw = _split_exp_train_val_no_val_tile(
          exp_off_all,
          sim_off_train.shape[0],
          opt.val_ratio,
          opt.val_seed + 101,
      )
      lane_cfg['OFF'] = {
          'sim_shape': list(sim_off_arr.shape),
          'exp_raw_shape': list(exp_off_all.shape),
          'train_sim_shape': list(sim_off_train.shape),
          'train_exp_shape': list(exp_off_train.shape),
          'train_exp_raw_shape': list(exp_off_train_raw.shape),
          'val_sim_shape': None if sim_off_val is None else list(sim_off_val.shape),
          'val_exp_shape': None if exp_off_val is None else list(exp_off_val.shape),
          'exp_split_order': 'split_raw_then_tile_train_only',
          'checkpoint_prefix': 'OFF',
          'resume_from': _resolve_resume_path(opt, ckpt_dir, 'OFF'),
      }
      _check_raw_id_overlap(lane_cfg['OFF'], exp_off_train_raw, exp_off_val, 'OFF', False)
    _write_opt_report(opt, unified_out)
    _write_run_config(unified_out, opt, dataset_summary, lane_cfg)
    print('Training CycleGAN (OFF, PyTorch)...')
    model_off, hist_off = train_cyclegan_torch(
        sim_off_train,
        exp_off_train,
        epochs=opt.n_epochs,
        batch_size=opt.batch_size,
        cfg=cfg,
        out_dir=str(ckpt_dir),
        checkpoint_prefix='OFF',
        save_every=opt.save_epoch_freq,
        resume_from=lane_cfg['OFF']['resume_from'],
        val_sim=sim_off_val,
        val_exp=exp_off_val,
        val_every=opt.val_every,
        val_batch_size=opt.val_batch_size,
        seed=opt.seed,
        verbose=1,
    )
    save_lane_weights_unified(model_off, str(unified_out), prefix='OFF')
    with open(unified_out / 'OFF_history.json', 'w') as f:
      json.dump(hist_off, f, indent=2)
    if opt.plot_history_after_train:
      plot_history_file(str(unified_out / 'OFF_history.json'), title='OFF Training History')

  print('Done (PyTorch).')


def main():
  opt = GANOptions().parse()
  train_with_args(opt)


if __name__ == '__main__':
  main()
