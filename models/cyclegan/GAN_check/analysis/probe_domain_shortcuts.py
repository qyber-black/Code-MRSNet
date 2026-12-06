#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
DEPRECATED (2026-05-13): This script targets the removed `--domain_norm`
flag and `resolve_domain_norm_settings` helper. All SIM/benchmark
preprocessing now goes through the unified MRSNet-equivalent path
(`export_sim_mrsnet_style`), so the domain-shortcut sweep this script
was designed to run is no longer meaningful. Left in place for git
history; rewrite against the unified pipeline before re-running.

Probe low-level domain shortcuts between simulation and experiment spectra.

This script reuses the same preprocessing paths as CycleGAN training and
summarizes which per-sample statistics are most separable between the two
domains. The goal is to identify easy cues a discriminator can exploit.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np

from mrsnet.generative_data import build_benchmark_arrays, build_biggaba, build_sim_noisy, resolve_domain_norm_settings


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description='Probe easy sim/exp domain shortcuts for CycleGAN.')
  parser.add_argument('--mode', choices=['on', 'off'], default='off', help='Which acquisition lane to analyze.')
  parser.add_argument('--sim_path', type=str, required=True, help='Path to simulated dataset root.')
  parser.add_argument('--sim_data', choices=['clean', 'noise'], default='clean', help='Choose simulation variant.')
  parser.add_argument('--phantom_benchmark_path', type=str, default='', help='Benchmark root; pass "" to disable.')
  parser.add_argument('--biggaba_root', type=str, default='', help='BigGABA root; pass "" to disable.')
  parser.add_argument('--biggaba_remove_water_peak', action='store_true', help='Apply BigGABA water suppression.')
  parser.add_argument('--biggaba_water_ppm', type=float, default=4.7, help='Water peak center for suppression.')
  parser.add_argument('--biggaba_water_window_ppm', type=float, default=1.3, help='Water suppression window width.')
  parser.add_argument('--target_spec_len', type=int, default=2048, help='Resampled spectrum length.')
  parser.add_argument('--domain_norm', type=str, default='legacy', choices=['legacy', 'none', 'max', 'sumabs'],
                      help='Use the same domain normalization policy as training.')
  parser.add_argument('--max_per_domain', type=int, default=2000, help='Max samples per domain; 0 keeps all.')
  parser.add_argument('--seed', type=int, default=42, help='Sampling seed when subsetting.')
  parser.add_argument('--top_k', type=int, default=12, help='How many strongest features to highlight.')
  parser.add_argument('--out_dir', type=str, required=True, help='Output directory for JSON/CSV/plots.')
  return parser.parse_args()


def _take_subset(arr: np.ndarray, max_n: int, rng: np.random.Generator) -> np.ndarray:
  if max_n <= 0 or arr.shape[0] <= max_n:
    return arr
  idx = rng.choice(arr.shape[0], size=max_n, replace=False)
  idx.sort()
  return arr[idx]


def _load_domains(opt: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
  norm_cfg = resolve_domain_norm_settings(opt.domain_norm)
  sim_ds, sim_on, sim_off = build_sim_noisy(
      opt.sim_path,
      opt.mode,
      opt.target_spec_len,
      force_clean=(opt.sim_data == 'clean'),
      post_norm=norm_cfg['sim_post_norm'],
  )
  bench_on, bench_off = build_benchmark_arrays(
      opt.phantom_benchmark_path,
      sim_ds.metabolites,
      opt.mode,
      opt.target_spec_len,
      export_normalise=bool(norm_cfg['benchmark_export_normalise']),
      post_norm=str(norm_cfg['benchmark_post_norm']),
  )
  bg_on, bg_off = build_biggaba(
      opt.biggaba_root,
      opt.mode,
      opt.target_spec_len,
      remove_water_peak=opt.biggaba_remove_water_peak,
      water_ppm=opt.biggaba_water_ppm,
      window_ppm=opt.biggaba_water_window_ppm,
      post_norm=str(norm_cfg['biggaba_post_norm']),
  )

  if opt.mode == 'on':
    sim_arr = np.asarray(sim_on, dtype=np.float32)
    exp_parts = [x for x in (bench_on, bg_on) if x.size > 0]
    counts = {
        'sim': int(len(sim_on)),
        'benchmark_exp': int(bench_on.shape[0]),
        'biggaba_exp': int(bg_on.shape[0]),
    }
  else:
    sim_arr = np.asarray(sim_off, dtype=np.float32)
    exp_parts = [x for x in (bench_off, bg_off) if x.size > 0]
    counts = {
        'sim': int(len(sim_off)),
        'benchmark_exp': int(bench_off.shape[0]),
        'biggaba_exp': int(bg_off.shape[0]),
    }

  exp_arr = np.concatenate(exp_parts, axis=0) if exp_parts else np.empty((0, 2, opt.target_spec_len), dtype=np.float32)
  counts['exp'] = int(exp_arr.shape[0])
  counts['domain_norm'] = opt.domain_norm
  return sim_arr, exp_arr, counts


def _safe_div(num: np.ndarray, den: np.ndarray, eps: float = 1e-8) -> np.ndarray:
  return num / np.maximum(den, eps)


def _flatten_stats(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
  flat = x.reshape(x.shape[0], -1)
  return np.mean(flat, axis=1), np.std(flat, axis=1)


def _compute_features(samples: np.ndarray) -> Dict[str, np.ndarray]:
  arr = np.asarray(samples, dtype=np.float32)
  if arr.ndim != 3 or arr.shape[1] != 2:
    raise ValueError(f'Expected shape (N, 2, L), got {arr.shape}')
  real = arr[:, 0, :]
  imag = arr[:, 1, :]
  comp = real.astype(np.float64) + 1j * imag.astype(np.float64)
  mag = np.abs(comp)
  phase = np.angle(comp)

  max_abs = np.max(np.abs(arr), axis=(1, 2))
  mean_flat, std_flat = _flatten_stats(arr)
  rms = np.sqrt(np.mean(arr ** 2, axis=(1, 2)))
  abs_mean = np.mean(np.abs(arr), axis=(1, 2))
  peak_to_rms = _safe_div(max_abs, rms)

  real_mean = np.mean(real, axis=1)
  imag_mean = np.mean(imag, axis=1)
  real_std = np.std(real, axis=1)
  imag_std = np.std(imag, axis=1)
  channel_std_ratio = _safe_div(real_std, imag_std)

  real_diff = np.diff(real, axis=1)
  imag_diff = np.diff(imag, axis=1)
  mag_diff = np.diff(mag, axis=1)
  grad_l1 = np.mean(np.abs(real_diff), axis=1) + np.mean(np.abs(imag_diff), axis=1)
  grad_l2 = np.mean(real_diff ** 2 + imag_diff ** 2, axis=1)
  mag_grad_l1 = np.mean(np.abs(mag_diff), axis=1)

  zero_cross_real = np.mean((real[:, :-1] * real[:, 1:]) < 0.0, axis=1)
  zero_cross_imag = np.mean((imag[:, :-1] * imag[:, 1:]) < 0.0, axis=1)

  phase_unwrap = np.unwrap(phase, axis=1)
  phase_std = np.std(phase_unwrap, axis=1)
  phase_grad = np.mean(np.abs(np.diff(phase_unwrap, axis=1)), axis=1)

  left = mag[:, : mag.shape[1] // 4]
  center = mag[:, mag.shape[1] // 3 : (2 * mag.shape[1]) // 3]
  right = mag[:, (3 * mag.shape[1]) // 4 :]
  edge_energy = np.mean(left ** 2, axis=1) + np.mean(right ** 2, axis=1)
  center_energy = np.mean(center ** 2, axis=1)
  edge_center_ratio = _safe_div(edge_energy, center_energy)

  real_zm = real - real_mean[:, None]
  imag_zm = imag - imag_mean[:, None]
  real_imag_corr = np.mean(real_zm * imag_zm, axis=1) / np.sqrt(
      np.maximum(np.mean(real_zm ** 2, axis=1) * np.mean(imag_zm ** 2, axis=1), 1e-8)
  )

  norm = arr / np.maximum(max_abs[:, None, None], 1e-8)
  norm_real = norm[:, 0, :]
  norm_imag = norm[:, 1, :]
  norm_comp = norm_real.astype(np.float64) + 1j * norm_imag.astype(np.float64)
  norm_mag = np.abs(norm_comp)
  norm_real_diff = np.diff(norm_real, axis=1)
  norm_imag_diff = np.diff(norm_imag, axis=1)
  norm_mag_diff = np.diff(norm_mag, axis=1)
  norm_phase = np.unwrap(np.angle(norm_comp), axis=1)

  features = {
      'max_abs': max_abs,
      'rms': rms,
      'peak_to_rms': peak_to_rms,
      'flat_mean': mean_flat,
      'flat_std': std_flat,
      'abs_mean': abs_mean,
      'real_mean': real_mean,
      'imag_mean': imag_mean,
      'real_std': real_std,
      'imag_std': imag_std,
      'channel_std_ratio': channel_std_ratio,
      'grad_l1': grad_l1,
      'grad_l2': grad_l2,
      'mag_grad_l1': mag_grad_l1,
      'zero_cross_real': zero_cross_real,
      'zero_cross_imag': zero_cross_imag,
      'phase_std': phase_std,
      'phase_grad': phase_grad,
      'edge_center_ratio': edge_center_ratio,
      'real_imag_corr': real_imag_corr,
      'norm_flat_std': np.std(norm.reshape(norm.shape[0], -1), axis=1),
      'norm_real_std': np.std(norm_real, axis=1),
      'norm_imag_std': np.std(norm_imag, axis=1),
      'norm_grad_l1': np.mean(np.abs(norm_real_diff), axis=1) + np.mean(np.abs(norm_imag_diff), axis=1),
      'norm_grad_l2': np.mean(norm_real_diff ** 2 + norm_imag_diff ** 2, axis=1),
      'norm_mag_grad_l1': np.mean(np.abs(norm_mag_diff), axis=1),
      'norm_phase_std': np.std(norm_phase, axis=1),
      'norm_phase_grad': np.mean(np.abs(np.diff(norm_phase, axis=1)), axis=1),
  }
  return {k: np.asarray(v, dtype=np.float64) for k, v in features.items()}


def _average_ranks(values: np.ndarray) -> np.ndarray:
  order = np.argsort(values, kind='mergesort')
  sorted_vals = values[order]
  ranks = np.empty(values.shape[0], dtype=np.float64)
  start = 0
  while start < sorted_vals.shape[0]:
    end = start + 1
    while end < sorted_vals.shape[0] and sorted_vals[end] == sorted_vals[start]:
      end += 1
    avg_rank = 0.5 * (start + end - 1) + 1.0
    ranks[order[start:end]] = avg_rank
    start = end
  return ranks


def _roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
  values = np.concatenate([pos, neg], axis=0)
  labels = np.concatenate([
      np.ones(pos.shape[0], dtype=np.int64),
      np.zeros(neg.shape[0], dtype=np.int64),
  ])
  ranks = _average_ranks(values)
  n_pos = float(pos.shape[0])
  n_neg = float(neg.shape[0])
  rank_sum_pos = float(np.sum(ranks[labels == 1]))
  return (rank_sum_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
  var_a = float(np.var(a, ddof=1)) if a.shape[0] > 1 else 0.0
  var_b = float(np.var(b, ddof=1)) if b.shape[0] > 1 else 0.0
  denom = max(1, a.shape[0] + b.shape[0] - 2)
  pooled = np.sqrt(max(((a.shape[0] - 1) * var_a + (b.shape[0] - 1) * var_b) / denom, 1e-8))
  return float((np.mean(a) - np.mean(b)) / pooled)


def _summarize_feature(name: str, sim_vals: np.ndarray, exp_vals: np.ndarray) -> Dict[str, float | str]:
  auc_exp_gt_sim = _roc_auc(exp_vals, sim_vals)
  return {
      'feature': name,
      'sim_mean': float(np.mean(sim_vals)),
      'sim_std': float(np.std(sim_vals)),
      'sim_median': float(np.median(sim_vals)),
      'exp_mean': float(np.mean(exp_vals)),
      'exp_std': float(np.std(exp_vals)),
      'exp_median': float(np.median(exp_vals)),
      'mean_delta_exp_minus_sim': float(np.mean(exp_vals) - np.mean(sim_vals)),
      'cohens_d_exp_minus_sim': _cohens_d(exp_vals, sim_vals),
      'auc_exp_gt_sim': float(auc_exp_gt_sim),
      'auc_separability': float(max(auc_exp_gt_sim, 1.0 - auc_exp_gt_sim)),
      'higher_domain': 'exp' if np.mean(exp_vals) >= np.mean(sim_vals) else 'sim',
  }


def _write_csv(rows: Iterable[Dict[str, object]], path: Path) -> None:
  rows = list(rows)
  if not rows:
    return
  fieldnames = list(rows[0].keys())
  with open(path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)


def _plot_top_features(rows: list[Dict[str, object]], sim_features: Dict[str, np.ndarray], exp_features: Dict[str, np.ndarray], out_path: Path) -> None:
  try:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
  except Exception:
    return

  top_rows = rows[: min(8, len(rows))]
  if not top_rows:
    return
  fig, axes = plt.subplots(len(top_rows), 1, figsize=(10, 2.5 * len(top_rows)), dpi=140)
  if len(top_rows) == 1:
    axes = [axes]
  for ax, row in zip(axes, top_rows):
    name = str(row['feature'])
    sim_vals = sim_features[name]
    exp_vals = exp_features[name]
    bins = 50
    ax.hist(sim_vals, bins=bins, density=True, alpha=0.55, label='sim')
    ax.hist(exp_vals, bins=bins, density=True, alpha=0.55, label='exp')
    ax.set_title(
        f"{name} | AUC={float(row['auc_separability']):.3f} | higher={row['higher_domain']}"
    )
    ax.legend(loc='upper right')
  fig.tight_layout()
  fig.savefig(out_path, dpi=140)
  plt.close(fig)


def main() -> None:
  opt = _parse_args()
  out_dir = Path(opt.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  sim_arr, exp_arr, counts = _load_domains(opt)
  if sim_arr.shape[0] == 0:
    raise RuntimeError('No simulation samples found.')
  if exp_arr.shape[0] == 0:
    raise RuntimeError('No experiment samples found.')

  rng = np.random.default_rng(opt.seed)
  sim_arr = _take_subset(sim_arr, opt.max_per_domain, rng)
  exp_arr = _take_subset(exp_arr, opt.max_per_domain, rng)

  sim_features = _compute_features(sim_arr)
  exp_features = _compute_features(exp_arr)

  rows = [
      _summarize_feature(name, sim_features[name], exp_features[name])
      for name in sorted(sim_features.keys())
  ]
  rows.sort(key=lambda row: float(row['auc_separability']), reverse=True)

  top_rows = rows[: min(opt.top_k, len(rows))]
  payload = {
      'mode': opt.mode,
      'sim_data': opt.sim_data,
      'target_spec_len': int(opt.target_spec_len),
      'counts_before_subset': counts,
      'counts_after_subset': {
          'sim': int(sim_arr.shape[0]),
          'exp': int(exp_arr.shape[0]),
      },
      'top_features': top_rows,
  }

  with open(out_dir / 'domain_shortcuts_summary.json', 'w') as f:
    json.dump(payload, f, indent=2)
  _write_csv(rows, out_dir / 'domain_shortcuts_features.csv')
  _plot_top_features(top_rows, sim_features, exp_features, out_dir / 'domain_shortcuts_top_features.png')

  print(json.dumps(payload, indent=2))


if __name__ == '__main__':
  main()
