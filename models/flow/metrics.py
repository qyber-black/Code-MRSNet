# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Evaluation metrics for the flow framework."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from models.flow.data import DEFAULT_ROI_WINDOWS, ppm_axis


def _safe_corrcoef(x: np.ndarray, y: np.ndarray) -> float | None:
  x = np.asarray(x, dtype=np.float64).ravel()
  y = np.asarray(y, dtype=np.float64).ravel()
  if x.size < 2 or y.size < 2:
    return None
  if np.std(x) < 1e-12 or np.std(y) < 1e-12:
    return None
  return float(np.corrcoef(x, y)[0, 1])


def vector_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float | None]:
  """Compute global vector metrics between spectra."""

  x = np.asarray(a, dtype=np.float64).reshape(-1)
  y = np.asarray(b, dtype=np.float64).reshape(-1)
  denom = np.linalg.norm(x) * np.linalg.norm(y)
  cosine = None if denom < 1e-12 else float(np.dot(x, y) / denom)
  return {
      "l1": float(np.mean(np.abs(x - y))),
      "rmse": float(np.sqrt(np.mean(np.square(x - y)))),
      "cosine": cosine,
  }


def concentration_summary(target_q: np.ndarray, pred_q: np.ndarray, metabolites: list[str]) -> dict[str, object]:
  """Summarize concentration preservation."""

  target = np.asarray(target_q, dtype=np.float64)
  pred = np.asarray(pred_q, dtype=np.float64)
  err = pred - target
  out: dict[str, object] = {
      "mae": float(np.mean(np.abs(err))),
      "rmse": float(np.sqrt(np.mean(np.square(err)))),
      "per_metabolite": {},
  }
  per_met = out["per_metabolite"]
  for idx, met in enumerate(metabolites):
    met_err = err[:, idx]
    per_met[met] = {
        "mae": float(np.mean(np.abs(met_err))),
        "rmse": float(np.sqrt(np.mean(np.square(met_err)))),
        "bias": float(np.mean(met_err)),
        "pearson_r": _safe_corrcoef(target[:, idx], pred[:, idx]),
    }
  return out


def roi_pair_metrics(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    axis: np.ndarray | None = None,
    windows: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, object]:
  """Evaluate global and ROI-specific spectral gaps."""

  ppm = ppm_axis(reference.shape[-1]) if axis is None else np.asarray(axis, dtype=np.float64)
  rois = dict(DEFAULT_ROI_WINDOWS if windows is None else windows)
  out: dict[str, object] = {
      "overall": vector_metrics(candidate, reference),
      "roi": {},
  }
  roi_metrics = out["roi"]
  for name, (lo, hi) in rois.items():
    left = min(float(lo), float(hi))
    right = max(float(lo), float(hi))
    mask = (ppm >= left) & (ppm <= right)
    if not np.any(mask):
      continue
    roi_metrics[name] = {
        "ppm_range": [float(lo), float(hi)],
        **vector_metrics(candidate[..., mask], reference[..., mask]),
    }
  return out


def _flatten(x: np.ndarray) -> np.ndarray:
  arr = np.asarray(x, dtype=np.float64)
  return arr.reshape(arr.shape[0], -1)


def sliced_wasserstein_distance(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_projections: int = 64,
    max_samples: int = 1024,
    seed: int = 0,
) -> float | None:
  """Numpy SWD used only for offline evaluation."""

  x = _flatten(a)
  y = _flatten(b)
  if x.shape[0] == 0 or y.shape[0] == 0:
    return None
  rng = np.random.default_rng(seed)
  if x.shape[0] > max_samples:
    x = x[rng.choice(x.shape[0], size=max_samples, replace=False)]
  if y.shape[0] > max_samples:
    y = y[rng.choice(y.shape[0], size=max_samples, replace=False)]
  out_size = max(x.shape[0], y.shape[0])
  distances = []
  for _ in range(max(int(n_projections), 1)):
    direction = rng.normal(size=x.shape[1])
    direction /= max(np.linalg.norm(direction), 1e-12)
    proj_x = np.sort(x @ direction)
    proj_y = np.sort(y @ direction)
    src_x = np.linspace(0.0, 1.0, proj_x.size, dtype=np.float64)
    src_y = np.linspace(0.0, 1.0, proj_y.size, dtype=np.float64)
    dst = np.linspace(0.0, 1.0, out_size, dtype=np.float64)
    proj_x = np.interp(dst, src_x, proj_x)
    proj_y = np.interp(dst, src_y, proj_y)
    distances.append(float(np.mean(np.abs(proj_x - proj_y))))
  return float(np.mean(distances))


def domain_gap_summary(sim_like: np.ndarray, fake_like: np.ndarray, real_like: np.ndarray) -> dict[str, object]:
  """Quantify whether fake samples close the gap to the real domain."""

  swd_sim = sliced_wasserstein_distance(sim_like, real_like)
  swd_fake = sliced_wasserstein_distance(fake_like, real_like)
  sim_mean = np.mean(sim_like, axis=0)
  fake_mean = np.mean(fake_like, axis=0)
  real_mean = np.mean(real_like, axis=0)
  return {
      "target_count": int(real_like.shape[0]),
      "sliced_wasserstein": {
          "sim_vs_real": swd_sim,
          "fake_vs_real": swd_fake,
          "relative_improvement": None if swd_sim is None or swd_fake is None else float((swd_sim - swd_fake) / max(abs(swd_sim), 1e-12)),
      },
      "mean_profile": {
          "sim_vs_real": vector_metrics(sim_mean, real_mean),
          "fake_vs_real": vector_metrics(fake_mean, real_mean),
      },
  }
