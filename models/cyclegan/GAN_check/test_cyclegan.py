#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Lightweight CycleGAN test/debug entry.

This keeps the useful parts of the original debug script:
- load one sim sample and one unpaired real-domain sample
- run A->B, B->A, and both cycle reconstructions
- print compact tensor statistics
- optionally save arrays / one fake-B joblib sample

Removed from the old script:
- duplicate benchmark exports
- dead branches and unused variables
- interactive plotting and Matplotlib dependency during test
- hard dependency on --template_joblib unless joblib export is requested
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

import mrsnet.dataset as dataset
from mrsnet.generative_data import build_benchmark_arrays, build_biggaba, export_sim_mrsnet_style
try:
  from models.cyclegan.GAN_check.reg_metrics import build_ppm_axis, summarize_domain_gap_metrics
except ModuleNotFoundError:  # optional domain-gap diagnostic; module absent in this checkout
  build_ppm_axis = summarize_domain_gap_metrics = None
from mrsnet.gan_torch.cyclegan_1d import CycleGANConfig, ResidualGenerator1D, ResnetGenerator1D

__all__ = ['run_test']


def _stats(name: str, arr: np.ndarray, ch_names: list[str] | None = None) -> str:
  def neg_ratio(x: np.ndarray) -> float:
    return float(np.mean(x < 0.0))

  lines = [f"[{name}] shape={tuple(arr.shape)} dtype={arr.dtype}"]
  if arr.ndim == 2:
    for c in range(arr.shape[0]):
      x = arr[c]
      nm = ch_names[c] if ch_names and c < len(ch_names) else f"ch{c}"
      lines.append(
          f"  {nm}: min={x.min():.6g} max={x.max():.6g} "
          f"mean={x.mean():.6g} std={x.std():.6g} neg%={neg_ratio(x):.3f}"
      )
  elif arr.ndim == 3:
    for c in range(arr.shape[1]):
      x = arr[:, c, :].reshape(-1)
      nm = ch_names[c] if ch_names and c < len(ch_names) else f"ch{c}"
      lines.append(
          f"  {nm} (flat): min={x.min():.6g} max={x.max():.6g} "
          f"mean={x.mean():.6g} std={x.std():.6g} neg%={neg_ratio(x):.3f}"
      )
  else:
    x = arr.reshape(-1)
    lines.append(
        f"  min={x.min():.6g} max={x.max():.6g} "
        f"mean={x.mean():.6g} std={x.std():.6g} neg%={neg_ratio(x):.3f}"
    )
  return "\n".join(lines)


def _load_lane_model_config(ckpt_dir: Path, mode_up: str) -> dict:
  candidates = [
      ckpt_dir / 'checkpoints' / f'{mode_up}_model_config.json',
      ckpt_dir / f'{mode_up}_model_config.json',
  ]
  for path in candidates:
    if path.exists():
      with open(path) as f:
        return json.load(f)
  return {}


def _load_run_config(ckpt_dir: Path) -> dict:
  candidates = [
      ckpt_dir / 'run_config.json',
      ckpt_dir.parent / 'run_config.json' if ckpt_dir.name == 'checkpoints' else ckpt_dir / 'checkpoints' / 'run_config.json',
  ]
  for path in candidates:
    if path.exists():
      with open(path) as f:
        return json.load(f)
  return {}


def _build_generator_from_config(model_cfg: dict, direction: str) -> torch.nn.Module:
  cfg = CycleGANConfig(
      in_channels=int(model_cfg.get('in_channels', 2)),
      out_channels=int(model_cfg.get('out_channels', 2)),
      g_base=int(model_cfg.get('g_base', 64)),
      g_blocks=int(model_cfg.get('g_blocks', 6)),
      residual_sim_to_exp=bool(model_cfg.get('residual_sim_to_exp', False)),
      residual_delta_scale=float(model_cfg.get('residual_delta_scale', 0.25)),
      g_sim_to_exp_noise_cond=bool(model_cfg.get('g_sim_to_exp_noise_cond', False)),
      noise_cond_kernel=int(model_cfg.get('noise_cond_kernel', 33)),
  )
  if direction == 'sim_to_exp' and cfg.residual_sim_to_exp:
    return ResidualGenerator1D(
        cfg.in_channels,
        cfg.out_channels,
        n_blocks=cfg.g_blocks,
        base=cfg.g_base,
        delta_scale=cfg.residual_delta_scale,
    )
  if direction == 'sim_to_exp' and cfg.g_sim_to_exp_noise_cond:
    from mrsnet.gan_torch.cyclegan_1d import NoiseConditionedGenerator1D
    return NoiseConditionedGenerator1D(
        cfg.in_channels, cfg.in_channels, cfg.out_channels,
        n_blocks=cfg.g_blocks, base=cfg.g_base,
    )
  return ResnetGenerator1D(cfg.in_channels, cfg.out_channels, n_blocks=cfg.g_blocks, base=cfg.g_base)


def _array_stats(arr: np.ndarray) -> dict[str, float | list[int]]:
  x = np.asarray(arr, dtype=np.float32)
  return {
      'shape': list(x.shape),
      'min': float(np.min(x)),
      'max': float(np.max(x)),
      'mean': float(np.mean(x)),
      'std': float(np.std(x)),
      'neg_ratio': float(np.mean(x < 0.0)),
  }


def _parse_roi_ranges(spec: str) -> list[tuple[str, float, float]]:
  text = (spec or '').strip()
  if not text:
    return [
        ('naa_2p0', -2.12, -1.85),
        ('glx_2p3', -2.55, -2.15),
        ('cr_gaba_3p0', -3.35, -2.85),
        ('glx_myi_3p75', -3.90, -3.65),
    ]
  ranges: list[tuple[str, float, float]] = []
  for part in text.split(','):
    part = part.strip()
    if not part:
      continue
    if ':' in part:
      lo_s, hi_s = part.split(':', 1)
    elif '-' in part[1:]:
      split_at = part[1:].find('-') + 1
      lo_s, hi_s = part[:split_at], part[split_at + 1:]
    else:
      raise ValueError(f'Invalid ROI range: {part!r}')
    lo = float(lo_s.strip())
    hi = float(hi_s.strip())
    if lo > 0.0 and hi > 0.0:
      lo, hi = -lo, -hi
    lo, hi = min(lo, hi), max(lo, hi)
    ranges.append((f'{lo:g}:{hi:g}', lo, hi))
  return ranges


def _to_complex(two_ch: np.ndarray) -> np.ndarray:
  return np.asarray(two_ch[0], dtype=np.float32) + 1j * np.asarray(two_ch[1], dtype=np.float32)


def _delta_relative_metrics(fake_arr: np.ndarray, input_arr: np.ndarray) -> dict[str, float]:
  fake_c = _to_complex(fake_arr)
  input_c = _to_complex(input_arr)
  delta_c = fake_c - input_c
  eps = 1e-8
  input_abs = np.abs(input_c)
  delta_abs = np.abs(delta_c)
  return {
      'delta_mean_abs_over_input_mean_abs': float(np.mean(delta_abs) / (np.mean(input_abs) + eps)),
      'delta_max_abs_over_input_max_abs': float(np.max(delta_abs) / (np.max(input_abs) + eps)),
      'delta_l2_over_input_l2': float(np.linalg.norm(delta_abs) / (np.linalg.norm(input_abs) + eps)),
  }


def _roi_peak_preservation_metrics(
    fake_arr: np.ndarray,
    input_arr: np.ndarray,
    ppm_axis: np.ndarray,
    roi_ranges: list[tuple[str, float, float]],
) -> dict[str, dict[str, float | int]]:
  fake_mag = np.abs(_to_complex(fake_arr))
  input_mag = np.abs(_to_complex(input_arr))
  delta_mag = np.abs(_to_complex(fake_arr - input_arr))
  eps = 1e-8
  metrics: dict[str, dict[str, float | int]] = {}
  for name, lo, hi in roi_ranges:
    mask = (ppm_axis >= lo) & (ppm_axis <= hi)
    if not np.any(mask):
      metrics[name] = {'points': 0, 'l1': 0.0, 'peak_height_ratio': 0.0, 'delta_peak_over_input_peak': 0.0}
      continue
    input_peak = float(np.max(input_mag[mask]))
    fake_peak = float(np.max(fake_mag[mask]))
    metrics[name] = {
        'points': int(np.sum(mask)),
        'l1': float(np.mean(np.abs(fake_mag[mask] - input_mag[mask]))),
        'peak_height_ratio': float(fake_peak / (input_peak + eps)),
        'delta_peak_over_input_peak': float(np.max(delta_mag[mask]) / (input_peak + eps)),
    }
  return metrics


def _normalise_complex_for_plot(x: np.ndarray) -> np.ndarray:
  arr = np.asarray(x, dtype=np.complex128)
  scale = float(np.max(np.abs(arr))) if arr.size else 1.0
  if scale <= 0.0:
    scale = 1.0
  return arr / scale


def _parse_indices(indices: str, max_n: int) -> list[int]:
  spec = (indices or '').strip().lower()
  if not spec:
    return []
  if spec == 'all':
    return list(range(max_n))
  out: list[int] = []
  for part in spec.split(','):
    part = part.strip()
    if not part:
      continue
    if '-' in part:
      a, b = part.split('-', 1)
      a_i = int(a.strip())
      b_i = int(b.strip())
      if a_i > b_i:
        a_i, b_i = b_i, a_i
      out.extend([idx for idx in range(a_i, b_i + 1) if 0 <= idx < max_n])
    else:
      idx = int(part)
      if 0 <= idx < max_n:
        out.append(idx)
  deduped: list[int] = []
  seen: set[int] = set()
  for idx in out:
    if idx not in seen:
      deduped.append(idx)
      seen.add(idx)
  return deduped


def _save_debug_figure(
    out_path: Path,
    ppm_axis: np.ndarray,
    sim_arr: np.ndarray,
    gen_input_arr: np.ndarray,
    exp_arr: np.ndarray,
    fake_sim_arr: np.ndarray,
    fake_exp_arr: np.ndarray,
    rec_sim_arr: np.ndarray,
    rec_exp_arr: np.ndarray,
) -> None:
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  curves = [
      ('SIM', _normalise_complex_for_plot(_to_complex(sim_arr))),
      ('G_INPUT', _normalise_complex_for_plot(_to_complex(gen_input_arr))),
      ('F_EXP', _normalise_complex_for_plot(_to_complex(fake_exp_arr))),
      ('DELTA', _normalise_complex_for_plot(_to_complex(fake_exp_arr - gen_input_arr))),
      ('R_SIM', _normalise_complex_for_plot(_to_complex(rec_sim_arr))),
      ('EXP', _normalise_complex_for_plot(_to_complex(exp_arr))),
      ('F_SIM', _normalise_complex_for_plot(_to_complex(fake_sim_arr))),
      ('R_EXP', _normalise_complex_for_plot(_to_complex(rec_exp_arr))),
  ]
  fig, axs = plt.subplots(3, 8, figsize=(40, 9), dpi=130)
  for col, (label, vals) in enumerate(curves):
    axs[0, col].plot(ppm_axis, np.abs(vals))
    axs[0, col].set_title(f'{label} mag')
    axs[1, col].plot(ppm_axis, np.real(vals))
    axs[1, col].set_title(f'{label} real')
    axs[2, col].plot(ppm_axis, np.imag(vals))
    axs[2, col].set_title(f'{label} imag')
  fig.tight_layout()
  fig.savefig(out_path, dpi=130)
  plt.close(fig)


def _write_sample_outputs(
    out_dir: Path,
    sim_data: str,
    mode: str,
    idx: int,
    b_idx: int,
    ckpt_dir: str,
    target_spec_len: int,
    source_counts: dict[str, int],
    sim_arr: np.ndarray,
    gen_input_arr: np.ndarray,
    exp_arr: np.ndarray,
    fake_sim_arr: np.ndarray,
    fake_exp_arr: np.ndarray,
    rec_sim_arr: np.ndarray,
    rec_exp_arr: np.ndarray,
    save_npy: bool,
    template_joblib: str,
    roi_ranges: list[tuple[str, float, float]],
) -> list[Path]:
  written_files: list[Path] = []
  summary_path = out_dir / f'{sim_data}_{mode}_{idx}_summary.json'
  ppm_axis = np.linspace(-4.5, -1.0, int(target_spec_len), dtype=np.float32)
  with open(summary_path, 'w') as f:
    json.dump(
        {
            'entry': 'test',
            'mode': mode,
            'sim_data': sim_data,
            'idx': idx,
            'real_b_idx': b_idx,
            'ckpt_dir': str(ckpt_dir),
            'target_spec_len': int(target_spec_len),
            'source_counts': source_counts,
            'arrays': {
                'SIM': _array_stats(sim_arr),
                'G_INPUT': _array_stats(gen_input_arr),
                'EXP': _array_stats(exp_arr),
                'F_SIM': _array_stats(fake_sim_arr),
                'F_EXP': _array_stats(fake_exp_arr),
                'DELTA_F_EXP_MINUS_G_INPUT': _array_stats(fake_exp_arr - gen_input_arr),
                'R_SIM': _array_stats(rec_sim_arr),
                'R_EXP': _array_stats(rec_exp_arr),
            },
            'delta_metrics': {
                'relative': _delta_relative_metrics(fake_exp_arr, gen_input_arr),
                'roi_peak_preservation': _roi_peak_preservation_metrics(
                    fake_exp_arr,
                    gen_input_arr,
                    ppm_axis,
                    roi_ranges,
                ),
            },
        },
        f,
        indent=2,
    )
  written_files.append(summary_path)

  fig_path = out_dir / f'{sim_data}_{mode}_{idx}.png'
  _save_debug_figure(
      fig_path,
      ppm_axis,
      sim_arr,
      gen_input_arr,
      exp_arr,
      fake_sim_arr,
      fake_exp_arr,
      rec_sim_arr,
      rec_exp_arr,
  )
  written_files.append(fig_path)

  if save_npy:
    np.save(out_dir / f'SIM_{mode}_{idx}.npy', sim_arr)
    np.save(out_dir / f'G_INPUT_{mode}_{idx}.npy', gen_input_arr)
    np.save(out_dir / f'EXP_{mode}_{idx}.npy', exp_arr)
    np.save(out_dir / f'F_SIM_{mode}_{idx}.npy', fake_sim_arr)
    np.save(out_dir / f'F_EXP_{mode}_{idx}.npy', fake_exp_arr)
    np.save(out_dir / f'DELTA_F_EXP_MINUS_G_INPUT_{mode}_{idx}.npy', fake_exp_arr - gen_input_arr)
    np.save(out_dir / f'R_SIM_{mode}_{idx}.npy', rec_sim_arr)
    np.save(out_dir / f'R_EXP_{mode}_{idx}.npy', rec_exp_arr)
    written_files.extend([
        out_dir / f'SIM_{mode}_{idx}.npy',
        out_dir / f'G_INPUT_{mode}_{idx}.npy',
        out_dir / f'EXP_{mode}_{idx}.npy',
        out_dir / f'F_SIM_{mode}_{idx}.npy',
        out_dir / f'F_EXP_{mode}_{idx}.npy',
        out_dir / f'DELTA_F_EXP_MINUS_G_INPUT_{mode}_{idx}.npy',
        out_dir / f'R_SIM_{mode}_{idx}.npy',
        out_dir / f'R_EXP_{mode}_{idx}.npy',
    ])
  if template_joblib:
    if _save_joblib_sample(template_joblib, mode, idx, fake_exp_arr, out_dir):
      written_files.append(out_dir / f'{mode}_F_EXP_{idx}.joblib')
  return written_files


def _save_joblib_sample(template_joblib: str, mode: str, sample_idx: int, fake_B: np.ndarray, out_dir: Path) -> bool:
  spectra = joblib.load(template_joblib)
  if not isinstance(spectra, (list, tuple)) or sample_idx >= len(spectra):
    return False
  key = 'edit_on' if mode == 'on' else 'edit_off'
  if key not in spectra[sample_idx]:
    return False
  spec_obj = spectra[sample_idx][key]
  spec_obj.set_f(
      fake_B[0] + 1j * fake_B[1],
      spec_obj.sample_rate,
      center_ppm=spec_obj.center_ppm,
      b0_shift_ppm=spec_obj.b0_shift_ppm,
      scale=1.0,
      remove_water_peak=False,
      phase_correct=False,
  )
  joblib.dump([spectra[sample_idx]], out_dir / f'{mode}_F_EXP_{sample_idx}.joblib')
  return True


def run_test(args) -> None:
  if args.mode == 'paired':
    raise RuntimeError('test supports --mode on/off only')
  if not args.ckpt_dir:
    raise RuntimeError('--ckpt_dir must point to a CycleGAN result directory')

  device_name = ('cuda' if torch.cuda.is_available() else 'cpu') if getattr(args, 'device', 'auto') == 'auto' else args.device
  device = torch.device(device_name)
  mode_up = args.mode.upper()
  run_cfg = _load_run_config(Path(args.ckpt_dir))

  ds_sim = dataset.Dataset.load(args.sim_path, force_clean=(args.sim_data == 'clean'))
  metabolites = ds_sim.metabolites
  acq = 'edit_on' if args.mode == 'on' else 'edit_off'

  bench_on_arr, bench_off_arr = build_benchmark_arrays(
      getattr(args, 'phantom_benchmark_path', ''),
      metabolites,
      args.mode,
      args.target_spec_len,
  )
  bg_on, bg_off = build_biggaba(
      getattr(args, 'biggaba_root', ''),
      args.mode,
      args.target_spec_len,
      remove_water_peak=getattr(args, 'biggaba_remove_water_peak', False),
      water_ppm=getattr(args, 'biggaba_water_ppm', 4.7),
      window_ppm=getattr(args, 'biggaba_water_window_ppm', 0.6),
  )
  real_exp_pool = np.concatenate(
      [arr for arr in ((bench_on_arr if args.mode == 'on' else bench_off_arr), (bg_on if args.mode == 'on' else bg_off)) if arr.size > 0],
      axis=0,
  ) if any(arr.size > 0 for arr in ((bench_on_arr if args.mode == 'on' else bench_off_arr), (bg_on if args.mode == 'on' else bg_off))) else np.empty((0, 2, args.target_spec_len), dtype=np.float32)
  if real_exp_pool.size == 0:
    raise RuntimeError('No real-B data found. Provide --phantom_benchmark_path or --biggaba_root.')

  # Unified MRSNet-style normalisation: single ds.export(normalise=True) with
  # both acquisitions so the per-sample denom (max(|edit_off|)) is shared
  # between on and off and between real/imag (complex magnitude). This is the
  # exact pipeline that fed the generator at training time.
  sim_on, sim_off, _, _ = export_sim_mrsnet_style(
      ds_sim, 'paired', args.target_spec_len, with_concentrations=False,
  )
  A_n = (sim_on if args.mode == 'on' else sim_off).astype(np.float32)
  A_gen = A_n

  explicit_indices = _parse_indices(getattr(args, 'indices', ''), A_n.shape[0])
  if explicit_indices:
    sel_indices = np.asarray(explicit_indices, dtype=np.int64)
  else:
    start_idx = int(args.idx)
    if start_idx < 0 or start_idx >= A_n.shape[0]:
      raise IndexError(f'idx={start_idx} is out of range for sim inputs: {A_n.shape[0]}')
    if int(getattr(args, 'num', 1)) <= 0:
      end_idx = A_n.shape[0]
    else:
      end_idx = min(A_n.shape[0], start_idx + int(args.num))
    sel_indices = np.arange(start_idx, end_idx, dtype=np.int64)
  if sel_indices.size == 0:
    raise RuntimeError('No samples selected for test export')
  b_indices = np.mod(sel_indices, real_exp_pool.shape[0]).astype(np.int64)
  first_idx = int(sel_indices[0])
  first_b_idx = int(b_indices[0])
  infer_batch_size = max(1, int(getattr(args, 'batch_size', 16)))

  print(
      f"Debug dataset sizes: sim={A_n.shape[0]} real_B={real_exp_pool.shape[0]} "
      f"(benchmark={(bench_on_arr if args.mode == 'on' else bench_off_arr).shape[0]}, "
      f"biggaba={(bg_on if args.mode == 'on' else bg_off).shape[0]})"
  )
  print('Using MRSNet-equivalent normalisation for SIM test inputs')
  if explicit_indices:
    print(f'Selected {sel_indices.size} sample(s) from --indices: {explicit_indices}, batch_size={infer_batch_size}')
  else:
    print(f'Selected {sel_indices.size} sample(s): idx {int(sel_indices[0])}..{int(sel_indices[-1])}, batch_size={infer_batch_size}')
  if first_b_idx != first_idx:
    print(f'Using real_B sample {first_b_idx} for requested idx={first_idx} (unpaired pool size={real_exp_pool.shape[0]})')
  print(_stats('SIM display-normalized, channels=[real,imag]', A_n[first_idx], ch_names=['real', 'imag']))
  print(_stats('G_INPUT (real A fed to G), channels=[real,imag]', A_gen[first_idx], ch_names=['real', 'imag']))
  print(_stats('EXP (real B), channels=[real,imag]', real_exp_pool[first_b_idx], ch_names=['real', 'imag']))

  model_cfg = _load_lane_model_config(Path(args.ckpt_dir), mode_up)
  G_A = _build_generator_from_config(model_cfg, 'sim_to_exp')
  G_B = _build_generator_from_config(model_cfg, 'exp_to_sim')
  G_A.to(device).eval()
  G_B.to(device).eval()

  ga_path = Path(args.ckpt_dir) / f'{mode_up}_EXP_G.pth'
  gb_path = Path(args.ckpt_dir) / f'{mode_up}_SIM_G.pth'
  if not ga_path.exists() or not gb_path.exists():
    raise FileNotFoundError(f'Missing checkpoints under {args.ckpt_dir}: {ga_path}, {gb_path}')
  print(f'Loading G_A from {ga_path}')
  print(f'Loading G_B from {gb_path}')
  G_A.load_state_dict(torch.load(ga_path, map_location=device))
  G_B.load_state_dict(torch.load(gb_path, map_location=device))
  roi_ranges = _parse_roi_ranges(str(model_cfg.get('keep_roi_ppm_ranges', '') or ''))

  fake_sim_all = np.empty((sel_indices.size, 2, args.target_spec_len), dtype=np.float32)
  fake_exp_all = np.empty((sel_indices.size, 2, args.target_spec_len), dtype=np.float32)
  rec_sim_all = np.empty((sel_indices.size, 2, args.target_spec_len), dtype=np.float32)
  rec_exp_all = np.empty((sel_indices.size, 2, args.target_spec_len), dtype=np.float32)

  noise_cond_enabled = bool(model_cfg.get('g_sim_to_exp_noise_cond', False))
  noise_cond_kernel = int(model_cfg.get('noise_cond_kernel', 33))
  roi_noise_inject_enabled = bool(model_cfg.get('roi_noise_inject', False))
  roi_noise_alpha = float(model_cfg.get('roi_noise_alpha', 0.5))
  roi_noise_kernel = int(model_cfg.get('roi_noise_kernel', 33))
  nonroi_noise_alpha = float(model_cfg.get('nonroi_noise_alpha', 0.0))
  nonroi_noise_kernel = int(model_cfg.get('nonroi_noise_kernel', 33))
  roi_ppm_ranges_str = str(model_cfg.get('keep_roi_ppm_ranges', '') or '')

  def _lowpass_inference(x: torch.Tensor, kernel: int) -> torch.Tensor:
    pad = kernel // 2
    return F.avg_pool1d(F.pad(x, (pad, pad), mode='reflect'), kernel_size=kernel, stride=1)

  def _highpass_inference(x: torch.Tensor, kernel: int) -> torch.Tensor:
    return x - _lowpass_inference(x, kernel)

  def _build_roi_mask_inference(length: int, device: torch.device) -> torch.Tensor:
    ppm = torch.linspace(-4.5, -1.0, steps=length, device=device)
    mask = torch.zeros(length, dtype=torch.bool, device=device)
    if not roi_ppm_ranges_str.strip():
      return mask
    for part in roi_ppm_ranges_str.split(','):
      part = part.strip()
      if not part:
        continue
      if ':' in part:
        lo_s, hi_s = part.split(':', 1)
      else:
        continue
      lo = float(lo_s.strip())
      hi = float(hi_s.strip())
      if lo > 0.0 and hi > 0.0:
        lo, hi = -lo, -hi
      lo, hi = min(lo, hi), max(lo, hi)
      mask = mask | ((ppm >= lo) & (ppm <= hi))
    return mask

  def _call_ga(content: torch.Tensor, noise_ref: torch.Tensor) -> torch.Tensor:
    if noise_cond_enabled:
      cond = _highpass_inference(noise_ref, noise_cond_kernel)
      if cond.shape[0] != content.shape[0]:
        cond = cond[:1].expand(content.shape[0], -1, -1)
      out = G_A(content, cond)
    else:
      out = G_A(content)
    if roi_noise_inject_enabled:
      mask = _build_roi_mask_inference(out.shape[-1], out.device).to(out.dtype)
      if noise_ref.shape[0] != content.shape[0]:
        noise_ref_b = noise_ref[:1].expand(content.shape[0], -1, -1)
      else:
        # shuffle within batch to avoid trivial pairing
        perm = torch.randperm(noise_ref.shape[0], device=noise_ref.device)
        noise_ref_b = noise_ref[perm]
      roi_noise = _highpass_inference(noise_ref_b, roi_noise_kernel)
      roi_part = (content + roi_noise_alpha * roi_noise) * mask
      if nonroi_noise_alpha > 0.0:
        nonroi_noise = _highpass_inference(noise_ref_b, nonroi_noise_kernel)
        fake_low = _lowpass_inference(out, nonroi_noise_kernel)
        non_roi_part = (fake_low + nonroi_noise_alpha * nonroi_noise) * (1.0 - mask)
      else:
        non_roi_part = out * (1.0 - mask)
      out = roi_part + non_roi_part
    return out

  with torch.no_grad():
    for batch_start in range(0, sel_indices.size, infer_batch_size):
      batch_end = min(sel_indices.size, batch_start + infer_batch_size)
      batch_sample_idx = sel_indices[batch_start:batch_end]
      batch_real_idx = b_indices[batch_start:batch_end]

      xb = torch.from_numpy(real_exp_pool[batch_real_idx]).to(device)
      yA = G_B(xb)
      if yA.shape[-1] != xb.shape[-1]:
        yA = F.interpolate(yA, size=xb.shape[-1], mode='nearest')

      xa = torch.from_numpy(A_gen[batch_sample_idx]).to(device)
      yB = _call_ga(xa, xb)
      if yB.shape[-1] != xa.shape[-1]:
        yB = F.interpolate(yB, size=xa.shape[-1], mode='nearest')

      rec_A = G_B(yB)
      if rec_A.shape[-1] != yB.shape[-1]:
        rec_A = F.interpolate(rec_A, size=yB.shape[-1], mode='nearest')

      rec_B = _call_ga(yA, xb)
      if rec_B.shape[-1] != yA.shape[-1]:
        rec_B = F.interpolate(rec_B, size=yA.shape[-1], mode='nearest')

      fake_sim_all[batch_start:batch_end] = yA.cpu().numpy().astype(np.float32)
      fake_exp_all[batch_start:batch_end] = yB.cpu().numpy().astype(np.float32)
      rec_sim_all[batch_start:batch_end] = rec_A.cpu().numpy().astype(np.float32)
      rec_exp_all[batch_start:batch_end] = rec_B.cpu().numpy().astype(np.float32)

  print(_stats('F_SIM (fake A), channels=[real,imag]', fake_sim_all[0], ch_names=['real', 'imag']))
  print(_stats('F_EXP (fake B), channels=[real,imag]', fake_exp_all[0], ch_names=['real', 'imag']))
  print(_stats('R_SIM (recon A), channels=[real,imag]', rec_sim_all[0], ch_names=['real', 'imag']))
  print(_stats('R_EXP (recon B), channels=[real,imag]', rec_exp_all[0], ch_names=['real', 'imag']))
  first_delta_metrics = _delta_relative_metrics(fake_exp_all[0], A_gen[first_idx])
  print(
      "DELTA relative amplitude: "
      f"mean_abs={first_delta_metrics['delta_mean_abs_over_input_mean_abs']:.6g} "
      f"max_abs={first_delta_metrics['delta_max_abs_over_input_max_abs']:.6g} "
      f"l2={first_delta_metrics['delta_l2_over_input_l2']:.6g}"
  )

  domain_gap_summary = None
  if getattr(args, 'compute_domain_gap_metrics', False) and summarize_domain_gap_metrics is None:
    print('[warn] --compute_domain_gap_metrics set but models.cyclegan.GAN_check.reg_metrics is unavailable; '
          'skipping domain-gap metrics.')
  if getattr(args, 'compute_domain_gap_metrics', False) and summarize_domain_gap_metrics is not None:
    ppm_axis = build_ppm_axis(args.target_spec_len)
    domain_gap_summary = summarize_domain_gap_metrics(
        A_gen[sel_indices].astype(np.float32),
        fake_exp_all,
        real_exp_pool,
        ppm_axis=ppm_axis,
    )
    swd = domain_gap_summary['sliced_wasserstein']
    mmd = domain_gap_summary['mmd_rbf']
    mean_profile = domain_gap_summary['mean_profile']
    print('Domain-gap metrics (lower is better; positive relative_improvement means fake is closer to real than sim):')
    print(
        f"  SWD sim={swd['sim_vs_real']:.6g} fake={swd['fake_vs_real']:.6g} "
        f"rel_improve={swd['relative_improvement']:.6g}"
    )
    print(
        f"  MMD sim={mmd['sim_vs_real']:.6g} fake={mmd['fake_vs_real']:.6g} "
        f"rel_improve={mmd['relative_improvement']:.6g}"
    )
    print(
        f"  mean L1 sim={mean_profile['sim_vs_real']['l1']:.6g} "
        f"fake={mean_profile['fake_vs_real']['l1']:.6g} "
        f"rel_improve={mean_profile['relative_l1_improvement']:.6g}"
    )

  if getattr(args, 'test_result', ''):
    out_dir = Path(args.test_result)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_counts = {
        'benchmark': int((bench_on_arr if args.mode == 'on' else bench_off_arr).shape[0]),
        'biggaba': int((bg_on if args.mode == 'on' else bg_off).shape[0]),
        'real_exp_pool_size': int(real_exp_pool.shape[0]),
    }
    written_files: list[Path] = []
    for local_pos, sample_idx in enumerate(sel_indices.tolist()):
      written_files.extend(
          _write_sample_outputs(
              out_dir=out_dir,
              sim_data=args.sim_data,
              mode=args.mode,
              idx=int(sample_idx),
              b_idx=int(b_indices[local_pos]),
              ckpt_dir=str(args.ckpt_dir),
              target_spec_len=int(args.target_spec_len),
              source_counts=source_counts,
              sim_arr=A_n[int(sample_idx)],
              gen_input_arr=A_gen[int(sample_idx)],
              exp_arr=real_exp_pool[int(b_indices[local_pos])],
              fake_sim_arr=fake_sim_all[local_pos],
              fake_exp_arr=fake_exp_all[local_pos],
              rec_sim_arr=rec_sim_all[local_pos],
              rec_exp_arr=rec_exp_all[local_pos],
              save_npy=bool(getattr(args, 'save_npy', False)),
              template_joblib=str(getattr(args, 'template_joblib', '') or ''),
              roi_ranges=roi_ranges,
          )
      )
    if domain_gap_summary is not None:
      metrics_path = out_dir / f'{args.sim_data}_{args.mode}_domain_gap_metrics.json'
      with open(metrics_path, 'w') as f:
        json.dump(
            {
                'mode': args.mode,
                'sim_data': args.sim_data,
                'selected_indices': sel_indices.tolist(),
                'ckpt_dir': str(args.ckpt_dir),
                'num_samples': int(sel_indices.size),
                'domain_gap_metrics': domain_gap_summary,
            },
            f,
            indent=2,
        )
      written_files.append(metrics_path)
    if written_files:
      print(f'Saved {len(written_files)} debug output(s) to: {out_dir}')
