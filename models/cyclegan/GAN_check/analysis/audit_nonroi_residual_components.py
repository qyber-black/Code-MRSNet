#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Audit what the CycleGAN generator adds in the non-ROI region.

This is a diagnostic script for Probe T-style exports.  It treats the no-generator
ROI-only export as the structural baseline, so:

    learned_nonroi_delta = fake_probe_t - fake_no_g

With the same ROI noise seed, this isolates G_sim_to_exp's contribution in the
non-ROI region while canceling the structural ROI injection.
"""
from __future__ import annotations
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root

import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mrsnet.generative_data import build_biggaba  # noqa: E402
from mrsnet import dataset  # noqa: E402

try:
  from scipy.stats import wasserstein_distance as _w1
except Exception:  # pragma: no cover
  def _w1(u, v):
    u = np.sort(np.asarray(u).reshape(-1))
    v = np.sort(np.asarray(v).reshape(-1))
    n = min(len(u), len(v))
    if n == 0:
      return float("nan")
    uq = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(u)), u)
    vq = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(v)), v)
    return float(np.mean(np.abs(uq - vq)))


DEFAULT_SIM = (
    f"{ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/"
    "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
)
DEFAULT_BG = _REPO + "/data/data-biggaba/processed_big_gaba"
DEFAULT_ROI = "3.95:3.65, 3.35:2.85, 2.55:1.80"


def _load_joblib(path: str, key: str) -> np.ndarray:
  arr = np.asarray(joblib.load(path)[key], dtype=np.float32)
  while arr.ndim > 3:
    arr = arr[:, 0]
  if arr.ndim != 3:
    raise ValueError(f"{path}:{key} has unexpected shape {arr.shape}")
  return arr


def _build_roi_mask(length: int, ranges: str) -> np.ndarray:
  ppm = np.linspace(-4.5, -1.0, length)
  mask = np.zeros(length, dtype=bool)
  for part in (ranges or "").split(","):
    part = part.strip()
    if ":" not in part:
      continue
    lo, hi = (float(x.strip()) for x in part.split(":", 1))
    if lo > 0.0 and hi > 0.0:
      lo, hi = -lo, -hi
    lo, hi = min(lo, hi), max(lo, hi)
    mask |= (ppm >= lo) & (ppm <= hi)
  return mask


def _lowpass(x: np.ndarray, kernel: int, batch: int = 512) -> np.ndarray:
  pad = int(kernel) // 2
  out = np.empty_like(x)
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  with torch.no_grad():
    for start in range(0, x.shape[0], batch):
      xb = torch.from_numpy(x[start:start + batch]).to(device)
      low = F.avg_pool1d(F.pad(xb, (pad, pad), mode="reflect"), kernel_size=int(kernel), stride=1)
      out[start:start + batch] = low.cpu().numpy()
  return out


def _highpass(x: np.ndarray, kernel: int) -> np.ndarray:
  return x - _lowpass(x, kernel)


def _pooled(x: np.ndarray, mask: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
  vals = x[:, :, mask].reshape(-1)
  if vals.size > cap:
    vals = vals[rng.choice(vals.size, cap, replace=False)]
  return vals


def _rms(x: np.ndarray, mask: np.ndarray) -> float:
  return float(np.sqrt(np.mean(x[:, :, mask] ** 2)))


def _energy_fraction(part: np.ndarray, whole_a: np.ndarray, whole_b: np.ndarray, mask: np.ndarray) -> float:
  num = float(np.mean(part[:, :, mask] ** 2))
  den = float(np.mean(whole_a[:, :, mask] ** 2) + np.mean(whole_b[:, :, mask] ** 2))
  return num / den if den > 0 else float("nan")


def _autocorr_len(x: np.ndarray, mask: np.ndarray, max_lag: int = 40) -> float:
  seg = x[:, :, mask].reshape(-1, int(mask.sum()))
  seg = seg - seg.mean(axis=-1, keepdims=True)
  var = float(np.mean(seg ** 2))
  if var <= 1e-12:
    return 0.0
  n = seg.shape[-1]
  for lag in range(1, min(max_lag, n)):
    ac = float(np.mean(seg[:, :n - lag] * seg[:, lag:]) / var)
    if ac < 1.0 / np.e:
      return float(lag)
  return float(min(max_lag, n))


def _rate_energy(x: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
  seg = x[:, :, mask].reshape(-1, int(mask.sum()))
  if seg.shape[-1] < 8:
    return float("nan"), float("nan")
  power = (np.abs(np.fft.rfft(seg, axis=-1)) ** 2).mean(axis=0)
  power = power / (power.sum() + 1e-12)
  q = max(1, len(power) // 4)
  return float(power[:q].sum()), float(power[-q:].sum())


def _ridge_leakage_r2(delta: np.ndarray, conc: np.ndarray, mask: np.ndarray, seed: int) -> dict[str, float]:
  rng = np.random.default_rng(seed)
  x = delta[:, :, mask].reshape(delta.shape[0], -1)
  # Random projection keeps the leakage probe cheap and deterministic.
  proj_dim = min(128, x.shape[1])
  rp = rng.normal(0.0, 1.0 / np.sqrt(proj_dim), size=(x.shape[1], proj_dim)).astype(np.float32)
  feats = x @ rp
  energies = np.stack([
      np.sqrt(np.mean(delta[:, :, mask] ** 2, axis=(1, 2))),
      np.mean(delta[:, :, mask], axis=(1, 2)),
      np.std(delta[:, :, mask], axis=(1, 2)),
  ], axis=1)
  feats = np.concatenate([feats, energies], axis=1).astype(np.float64)
  feats = (feats - feats.mean(axis=0, keepdims=True)) / (feats.std(axis=0, keepdims=True) + 1e-8)
  y = conc.astype(np.float64)
  y = (y - y.mean(axis=0, keepdims=True)) / (y.std(axis=0, keepdims=True) + 1e-8)

  idx = rng.permutation(feats.shape[0])
  split = int(0.8 * len(idx))
  tr, te = idx[:split], idx[split:]
  lam = 10.0
  xtx = feats[tr].T @ feats[tr] + lam * np.eye(feats.shape[1])
  w = np.linalg.solve(xtx, feats[tr].T @ y[tr])
  pred = feats[te] @ w
  ss_res = ((y[te] - pred) ** 2).sum(axis=0)
  ss_tot = ((y[te] - y[te].mean(axis=0, keepdims=True)) ** 2).sum(axis=0) + 1e-12
  r2 = 1.0 - ss_res / ss_tot
  return {f"leakage_r2_met_{i}": float(v) for i, v in enumerate(r2)}


def _load_sim_and_conc(args: argparse.Namespace, n: int) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
  ds = dataset.Dataset.load(args.sim_path, force_clean=True)
  acq = "edit_on" if args.mode == "on" else "edit_off"
  sim_arr, conc = ds.export(
      high_ppm=-4.5,
      low_ppm=-1.0,
      n_fft_pts=args.target_spec_len,
      acquisitions=[acq],
      datatype=["real", "imaginary"],
      normalise=True,
      export_concentrations=True,
      verbose=0,
      norm="none",
  )
  sim = sim_arr[:, 0].astype(np.float32)[:n]
  conc_np = None if conc is None or len(conc) == 0 else np.asarray(conc, dtype=np.float32)[:n]
  return sim, conc_np, list(ds.metabolites or [])


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
  keys: list[str] = []
  for row in rows:
    for key in row:
      if key not in keys:
        keys.append(key)
  with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--fake_joblib", default="cycle_gan_run/probe_t_ep020/probe_t_ep020_off.joblib")
  p.add_argument("--baseline_joblib", default="cycle_gan_run/roi_only_noG/roi_only_noG_off.joblib")
  p.add_argument("--joblib_key", default="edit_off")
  p.add_argument("--sim_path", default=DEFAULT_SIM)
  p.add_argument("--biggaba_root", default=DEFAULT_BG)
  p.add_argument("--mode", default="off", choices=["off", "on"])
  p.add_argument("--target_spec_len", type=int, default=2048)
  p.add_argument("--roi_ppm", default=DEFAULT_ROI)
  p.add_argument("--hp_kernel", type=int, default=33)
  p.add_argument("--n", type=int, default=2000)
  p.add_argument("--cap", type=int, default=300000)
  p.add_argument("--out_prefix", default="models/cyclegan/GAN_check/nonroi_residual_audit_probe_t_ep020")
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()

  rng = np.random.default_rng(args.seed)
  fake = _load_joblib(args.fake_joblib, args.joblib_key)
  base = _load_joblib(args.baseline_joblib, args.joblib_key)
  n = min(args.n, fake.shape[0], base.shape[0])
  fake = fake[:n]
  base = base[:n]
  sim, conc, metabolites = _load_sim_and_conc(args, n)
  sim = sim[:n]

  bg_on, bg_off = build_biggaba(args.biggaba_root, mode=args.mode, target_len=args.target_spec_len, post_norm="max")
  real = (bg_on if args.mode == "on" else bg_off).astype(np.float32)
  roi = _build_roi_mask(args.target_spec_len, args.roi_ppm)
  nonroi = ~roi

  fake_delta = fake - sim
  learned_delta = fake - base
  baseline_delta = base - sim
  learned_delta[:, :, roi] = 0.0
  fake_delta[:, :, roi] = 0.0
  baseline_delta[:, :, roi] = 0.0

  arrays = {
      "clean_sim": sim,
      "real_biggaba": real,
      "fake_full": fake,
      "baseline_noG": base,
  }
  hp = {name: _highpass(arr, args.hp_kernel) for name, arr in arrays.items()}
  lp = {name: _lowpass(arr, args.hp_kernel) for name, arr in arrays.items()}

  deltas = {
      "fake_minus_clean": fake_delta,
      "baseline_noG_minus_clean": baseline_delta,
      "learned_G_nonroi_delta": learned_delta,
  }
  delta_rows: list[dict[str, object]] = []
  for name, delta in deltas.items():
    low = _lowpass(delta, args.hp_kernel)
    high = delta - low
    slow_e, fast_e = _rate_energy(delta, nonroi)
    row: dict[str, object] = {
        "component": name,
        "nonroi_rms_total": _rms(delta, nonroi),
        "nonroi_rms_lowpass": _rms(low, nonroi),
        "nonroi_rms_highpass": _rms(high, nonroi),
        "nonroi_highpass_energy_fraction": _energy_fraction(high, low, high, nonroi),
        "nonroi_autocorr_1e_bins": _autocorr_len(delta, nonroi),
        "nonroi_rate_slow_quartile_energy": slow_e,
        "nonroi_rate_fast_quartile_energy": fast_e,
        "roi_max_abs_delta": float(np.max(np.abs(delta[:, :, roi]))),
    }
    if name == "learned_G_nonroi_delta" and conc is not None and conc.shape[0] == n:
      leak = _ridge_leakage_r2(delta, conc, nonroi, args.seed)
      row.update(leak)
      row["leakage_r2_mean"] = float(np.mean(list(leak.values())))
      for i, met in enumerate(metabolites[:conc.shape[1]]):
        key = f"leakage_r2_met_{i}"
        row[f"leakage_r2_{met}"] = row.get(key)
    delta_rows.append(row)

  dist_rows: list[dict[str, object]] = []
  for view_name, view_arrays in (("raw", arrays), ("lowpass", lp), ("highpass", hp)):
    sim_real = _w1(_pooled(view_arrays["clean_sim"], nonroi, args.cap, rng),
                   _pooled(view_arrays["real_biggaba"], nonroi, args.cap, rng))
    for name in ("fake_full", "baseline_noG"):
      fake_real = _w1(_pooled(view_arrays[name], nonroi, args.cap, rng),
                      _pooled(view_arrays["real_biggaba"], nonroi, args.cap, rng))
      fake_sim = _w1(_pooled(view_arrays[name], nonroi, args.cap, rng),
                     _pooled(view_arrays["clean_sim"], nonroi, args.cap, rng))
      dist_rows.append({
          "view": view_name,
          "sample": name,
          "w1_sim_real_nonroi": float(sim_real),
          "w1_sample_real_nonroi": float(fake_real),
          "w1_sample_sim_nonroi": float(fake_sim),
          "sample_real_over_sim_real": float(fake_real / sim_real) if sim_real > 0 else float("nan"),
      })

  out_prefix = Path(args.out_prefix)
  out_prefix.parent.mkdir(parents=True, exist_ok=True)
  json_path = out_prefix.with_suffix(".json")
  csv_path = out_prefix.with_suffix(".csv")
  dist_csv_path = Path(f"{args.out_prefix}_distances.csv")
  payload = {
      "inputs": vars(args),
      "n_samples": int(n),
      "roi_fraction": float(roi.mean()),
      "nonroi_fraction": float(nonroi.mean()),
      "metabolites": metabolites,
      "delta_components": delta_rows,
      "distribution_distances": dist_rows,
  }
  json_path.write_text(json.dumps(payload, indent=2))
  _write_csv(csv_path, delta_rows)
  _write_csv(dist_csv_path, dist_rows)

  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  ppm = -np.linspace(-4.5, -1.0, args.target_spec_len)
  learned_low = _lowpass(learned_delta, args.hp_kernel)
  learned_high = learned_delta - learned_low
  fig, ax = plt.subplots(2, 2, figsize=(14, 8.5))
  ax[0, 0].plot(ppm, np.sqrt((learned_delta.std(axis=0) ** 2).mean(axis=0)), label="G nonROI delta")
  ax[0, 0].plot(ppm, np.sqrt((baseline_delta.std(axis=0) ** 2).mean(axis=0)), label="noG baseline delta")
  ax[0, 0].set_title("Residual std across samples")
  ax[0, 0].invert_xaxis()
  ax[0, 0].legend()
  ax[0, 1].plot(ppm, np.mean(np.abs(learned_low), axis=(0, 1)), label="lowpass")
  ax[0, 1].plot(ppm, np.mean(np.abs(learned_high), axis=(0, 1)), label="highpass")
  ax[0, 1].set_title("Mean |G nonROI delta| decomposition")
  ax[0, 1].invert_xaxis()
  ax[0, 1].legend()
  for label, arr in (("fake", fake), ("noG", base), ("sim", sim)):
    ax[1, 0].hist(_pooled(_highpass(arr, args.hp_kernel), nonroi, 150000, rng), bins=180,
                  range=(-0.06, 0.06), histtype="step", density=True, label=label)
  ax[1, 0].set_yscale("log")
  ax[1, 0].set_title("Non-ROI high-pass amplitude distribution")
  ax[1, 0].legend()
  names = [r["component"] for r in delta_rows]
  lows = [float(r["nonroi_rms_lowpass"]) for r in delta_rows]
  highs = [float(r["nonroi_rms_highpass"]) for r in delta_rows]
  x = np.arange(len(names))
  ax[1, 1].bar(x - 0.18, lows, width=0.36, label="lowpass RMS")
  ax[1, 1].bar(x + 0.18, highs, width=0.36, label="highpass RMS")
  ax[1, 1].set_xticks(x)
  ax[1, 1].set_xticklabels(names, rotation=20, ha="right")
  ax[1, 1].set_title("Residual component RMS in non-ROI")
  ax[1, 1].legend()
  fig.tight_layout()
  png_path = out_prefix.with_suffix(".png")
  fig.savefig(png_path, dpi=120)

  print(f"[audit] n={n} ROI={roi.mean()*100:.1f}% nonROI={nonroi.mean()*100:.1f}%")
  print(f"[audit] wrote {json_path}")
  print(f"[audit] wrote {csv_path}")
  print(f"[audit] wrote {dist_csv_path}")
  print(f"[audit] wrote {png_path}")
  print("\nDelta component summary:")
  for row in delta_rows:
    print(
        f"  {row['component']:<26} rms={row['nonroi_rms_total']:.5f} "
        f"low={row['nonroi_rms_lowpass']:.5f} high={row['nonroi_rms_highpass']:.5f} "
        f"hf_frac={row['nonroi_highpass_energy_fraction']:.3f}"
    )
  print("\nNon-ROI distribution distance summary:")
  for row in dist_rows:
    print(
        f"  {row['view']:<8} {row['sample']:<13} "
        f"sample/real over sim/real={row['sample_real_over_sim_real']:.3f} "
        f"move_from_sim={row['w1_sample_sim_nonroi']:.5f}"
    )


if __name__ == "__main__":
  main()
