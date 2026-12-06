#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Localise stable training-domain ROI MMD gaps and their constraint overlap.

This diagnostic uses two disjoint halves of the exact seed-143 BigGABA training
split and fresh SIM identities.  It combines exact per-feature MMD deletion maps
with structured-LCM input saliency and fixed Cr/NAA FWHM neighbourhoods.  It
never reads the official held-out split, phantom data, MRSNet, or downstream
metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import (  # noqa: E402
    split_biggaba,
)
from models.cyclegan.GAN_check.analysis.probe_roi_physics_peak_delta import (  # noqa: E402
    BASE_CANDIDATE,
    DONOR_PARAMS,
    SIM_CACHE,
    SIM_DIR,
    load_truth,
    roi_taper_mask,
    sample_empirical_params,
)
from models.cyclegan.GAN_check.analysis.probe_roi_quantifier_surrogate import (  # noqa: E402
    COMPONENT_SCALES,
    METABOLITES,
    build_structured_quantifier,
)
from models.cyclegan.GAN_check.analysis.probe_roi_residual_generator import (  # noqa: E402
    TRAIN_REAL_CACHE,
    build_physical_base,
)
from realism.lcm_probe import load_basis_matrix  # noqa: E402
from realism.two_sample_panel import (  # noqa: E402
    ROI_WINDOWS_PPM,
    apply_view,
    mmd2_bin_deletion,
    mmd2_multiscale,
    reference_bandwidths,
    roi_mask,
)


SCALES = (0.25, 1.0, 4.0)
FWHM_HALF_WINDOW_PPM = 0.12


def sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def positive_normalise(values: np.ndarray) -> np.ndarray:
  positive = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
  return positive / (positive.sum() + 1e-30)


def top_mask(values: np.ndarray, percentile: float) -> np.ndarray:
  threshold = np.percentile(values, percentile)
  return values >= threshold


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
  from scipy.stats import spearmanr

  if np.all(x == x[0]) or np.all(y == y[0]):
    return None
  value = float(spearmanr(x, y).statistic)
  return value if np.isfinite(value) else None


def q_saliency(
    spectra: np.ndarray,
    basis: np.ndarray,
    sigma_grid: np.ndarray,
    sigma_ref: float,
    device_name: str,
) -> np.ndarray:
  import torch

  quantifier, device = build_structured_quantifier(
      basis, sigma_grid, sigma_ref, COMPONENT_SCALES, device_name
  )
  quantifier.eval()
  batch = torch.tensor(
      np.asarray(spectra, dtype=np.float32), device=device, requires_grad=True
  )
  fractions = quantifier(batch)
  accumulated = torch.zeros_like(batch)
  for metabolite_idx in range(fractions.shape[1]):
    gradient = torch.autograd.grad(
        fractions[:, metabolite_idx].sum(),
        batch,
        retain_graph=metabolite_idx + 1 < fractions.shape[1],
    )[0]
    accumulated += gradient.square()
  return torch.sqrt(accumulated).mean(dim=0).detach().cpu().numpy()


def half_attribution(real: np.ndarray, fake: np.ndarray) -> tuple[dict, np.ndarray]:
  real_view = apply_view(real.reshape(len(real), -1), "roi", real.shape[-1])
  fake_view = apply_view(fake.reshape(len(fake), -1), "roi", fake.shape[-1])
  bandwidths = reference_bandwidths(real_view, SCALES)
  contribution = mmd2_bin_deletion(real_view, fake_view, bandwidths)
  return (
      {
          "n": int(len(real)),
          "bandwidths": bandwidths.tolist(),
          "mmd2": mmd2_multiscale(real_view, fake_view, bandwidths).tolist(),
      },
      contribution,
  )


def aggregate_channels(contribution: np.ndarray, n_bins: int) -> np.ndarray:
  return contribution[:, :n_bins] + contribution[:, n_bins:]


def band_rows(
    ppm_roi: np.ndarray,
    score: np.ndarray,
    channel_scores: np.ndarray,
    q_score: np.ndarray,
    fwhm_mask: np.ndarray,
    width: float,
) -> list[dict]:
  rows = []
  for low in np.arange(1.80, 3.95, width):
    high = min(low + width, 3.95)
    mask = (ppm_roi >= low) & (ppm_roi < high)
    if not np.any(mask):
      continue
    rows.append(
        {
            "ppm_high": float(high),
            "ppm_low": float(low),
            "stable_score_fraction": float(score[mask].sum()),
            "channel0_fraction": float(channel_scores[0, mask].sum()),
            "channel1_fraction": float(channel_scores[1, mask].sum()),
            "q_saliency_fraction": float(q_score[mask].sum()),
            "fwhm_overlap_fraction": float(fwhm_mask[mask].mean()),
        }
    )
  return sorted(rows, key=lambda row: row["stable_score_fraction"], reverse=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sim_dir", default=SIM_DIR)
  parser.add_argument("--sim_cache", default=SIM_CACHE)
  parser.add_argument("--base_candidate", default=BASE_CANDIDATE)
  parser.add_argument("--donor_params", default=DONOR_PARAMS)
  parser.add_argument("--train_real_cache", default=TRAIN_REAL_CACHE)
  parser.add_argument("--joblib_key", default="edit_off")
  parser.add_argument("--identity_seed", type=int, default=20260927)
  parser.add_argument("--identity_offset", type=int, default=6620)
  parser.add_argument("--n_per_half", type=int, default=128)
  parser.add_argument("--real_split_seed", type=int, default=20260929)
  parser.add_argument("--assignment_seed", type=int, default=1)
  parser.add_argument("--q_saliency_n", type=int, default=32)
  parser.add_argument("--q_high_percentile", type=float, default=80.0)
  parser.add_argument("--top_percentile", type=float, default=90.0)
  parser.add_argument("--band_width_ppm", type=float, default=0.05)
  parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  parser.add_argument(
      "--out_json",
      default="outputs/roi_design/roi_mmd_localization_seed20260929.json",
  )
  parser.add_argument(
      "--out_npz",
      default="outputs/roi_design/roi_mmd_localization_seed20260929.npz",
  )
  args = parser.parse_args()

  clean = np.load(ROOT / args.sim_cache, mmap_mode="r")
  base_obj = joblib.load(ROOT / args.base_candidate, mmap_mode="r")
  base = np.asarray(base_obj[args.joblib_key][:, 0], dtype=np.float32)
  truth = load_truth(ROOT / args.sim_dir, METABOLITES)
  if len(clean) != len(base) or len(clean) != len(truth):
    raise ValueError("clean/base/truth length mismatch")

  sim_order = np.random.default_rng(args.identity_seed).permutation(len(clean))
  stop = args.identity_offset + 2 * args.n_per_half
  if args.identity_offset < 6620 or stop > len(sim_order):
    raise ValueError("diagnostic identities must be fresh and within the SIM corpus")
  sim_selected = sim_order[args.identity_offset:stop]
  sim_halves = np.split(sim_selected, 2)

  raw_real = np.asarray(np.load(ROOT / args.train_real_cache), dtype=np.float32)
  real_train = split_biggaba(raw_real, "train", seed=143)
  real_order = np.random.default_rng(args.real_split_seed).permutation(len(real_train))
  real_partition = np.array_split(real_order, 2)
  if min(len(part) for part in real_partition) < args.n_per_half:
    raise ValueError("not enough real donors for the requested half size")
  real_halves = [real_train[part[: args.n_per_half]] for part in real_partition]

  params, sigma_ref, sampler_diagnostics = sample_empirical_params(
      ROOT / args.donor_params,
      truth,
      METABOLITES,
      "stratified",
      args.assignment_seed,
      32,
      150,
      0.357473843547298,
  )
  basis = load_basis_matrix(METABOLITES, clean.shape[-1])
  taper = roi_taper_mask(clean.shape[-1], 16).astype(np.float32)
  fake_halves = [
      build_physical_base(
          indices, clean, base, truth, params, sigma_ref, basis, taper
      )
      for indices in sim_halves
  ]

  half_summaries = []
  contributions = []
  for half_idx, (real_half, fake_half) in enumerate(
      zip(real_halves, fake_halves, strict=True)
  ):
    summary, contribution = half_attribution(real_half, fake_half)
    summary["half"] = half_idx
    summary["real_index_sha1"] = hashlib.sha1(
        real_partition[half_idx][: args.n_per_half].tobytes()
    ).hexdigest()
    summary["sim_identity_sha1"] = hashlib.sha1(
        sim_halves[half_idx].tobytes()
    ).hexdigest()
    half_summaries.append(summary)
    contributions.append(contribution)
    print(f"[half {half_idx}] mmd={summary['mmd2']}", flush=True)

  roi = roi_mask(clean.shape[-1])
  ppm = np.linspace(4.5, 1.0, clean.shape[-1])
  ppm_roi = ppm[roi]
  n_bins = int(roi.sum())
  per_half_maps = [aggregate_channels(value, n_bins) for value in contributions]
  normalised = np.stack(
      [[positive_normalise(row) for row in value] for value in per_half_maps]
  )
  stable_per_scale = np.sqrt(normalised[0] * normalised[1])
  stable_per_scale /= stable_per_scale.sum(axis=1, keepdims=True) + 1e-30
  stable_score = stable_per_scale.mean(axis=0)
  stable_score /= stable_score.sum() + 1e-30

  scale_stability = []
  for scale_idx, scale in enumerate(SCALES):
    positive_available = bool(
        np.maximum(per_half_maps[0][scale_idx], 0.0).sum() > 0.0
        and np.maximum(per_half_maps[1][scale_idx], 0.0).sum() > 0.0
    )
    top_a = top_mask(normalised[0, scale_idx], args.top_percentile) if positive_available else None
    top_b = top_mask(normalised[1, scale_idx], args.top_percentile) if positive_available else None
    union = 0 if not positive_available else np.logical_or(top_a, top_b).sum()
    scale_stability.append(
        {
            "scale": scale,
            "positive_signal_available": positive_available,
            "positive_feature_counts": [
                int(np.sum(per_half_maps[half_idx][scale_idx] > 0.0))
                for half_idx in range(2)
            ],
            "positive_map_spearman": (
                spearman(normalised[0, scale_idx], normalised[1, scale_idx])
                if positive_available else None
            ),
            "top_decile_jaccard": (
                float(np.logical_and(top_a, top_b).sum() / max(union, 1))
                if positive_available else None
            ),
        }
    )

  saliency = q_saliency(
      np.concatenate(fake_halves)[: args.q_saliency_n],
      basis,
      np.asarray(np.load(ROOT / args.donor_params)["sigma_grid"], dtype=np.float64),
      sigma_ref,
      args.device,
  )
  q_roi_channels = saliency[:, roi].astype(np.float64)
  q_score = q_roi_channels.sum(axis=0)
  q_score /= q_score.sum() + 1e-30
  q_high = top_mask(q_score, args.q_high_percentile)
  fwhm_mask = (np.abs(ppm_roi - 3.03) <= FWHM_HALF_WINDOW_PPM) | (
      np.abs(ppm_roi - 2.01) <= FWHM_HALF_WINDOW_PPM
  )
  unsafe = q_high | fwhm_mask
  top_stable = top_mask(stable_score, args.top_percentile)

  channel_stable = []
  for channel_idx in range(2):
    channel_halves = []
    for contribution in contributions:
      start = channel_idx * n_bins
      channel_halves.append(
          np.mean(
              [positive_normalise(row[start : start + n_bins]) for row in contribution],
              axis=0,
          )
      )
    score = np.sqrt(channel_halves[0] * channel_halves[1])
    channel_stable.append(score)
  channel_stable = np.asarray(channel_stable)
  channel_stable /= channel_stable.sum() + 1e-30

  window_rows = []
  for low, high in ROI_WINDOWS_PPM:
    mask = (ppm_roi >= low) & (ppm_roi <= high)
    window_rows.append(
        {
            "ppm_high": high,
            "ppm_low": low,
            "stable_score_fraction": float(stable_score[mask].sum()),
            "q_saliency_fraction": float(q_score[mask].sum()),
            "fwhm_overlap_fraction": float(fwhm_mask[mask].mean()),
        }
    )

  top_bands = band_rows(
      ppm_roi,
      stable_score,
      channel_stable,
      q_score,
      fwhm_mask,
      args.band_width_ppm,
  )[:12]
  all_positive_available = all(row["positive_signal_available"] for row in scale_stability)
  rho_values = [row["positive_map_spearman"] for row in scale_stability if row["positive_map_spearman"] is not None]
  jaccard_values = [row["top_decile_jaccard"] for row in scale_stability if row["top_decile_jaccard"] is not None]
  min_rho = min(rho_values) if all_positive_available and rho_values else -np.inf
  min_jaccard = min(jaccard_values) if all_positive_available and jaccard_values else -np.inf
  safe_mass = float(stable_score[~unsafe].sum())
  checks = {
      "positive_deletion_signal_available_at_all_scales": all_positive_available,
      "all_scale_positive_map_spearman_ge_0p50": min_rho >= 0.50,
      "all_scale_top_decile_jaccard_ge_0p30": min_jaccard >= 0.30,
      "stable_score_outside_qhigh_or_fwhm_ge_0p50": safe_mass >= 0.50,
  }

  json_path = ROOT / args.out_json
  npz_path = ROOT / args.out_npz
  for path in (json_path, npz_path):
    if ROOT / "outputs" not in path.parents:
      raise ValueError("diagnostic artifacts must be written under outputs/")
    path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
      npz_path,
      ppm_roi=ppm_roi,
      contribution_half0=contributions[0],
      contribution_half1=contributions[1],
      stable_per_scale=stable_per_scale,
      stable_score=stable_score,
      q_saliency_channels=q_roi_channels,
      q_score=q_score,
      q_high_mask=q_high,
      fwhm_mask=fwhm_mask,
      safe_mask=~unsafe,
  )
  payload = {
      "status": "training_only_roi_mmd_localization",
      "uses_official_heldout": False,
      "uses_phantom": False,
      "uses_mrsnet_or_downstream": False,
      "args": vars(args),
      "scales": list(SCALES),
      "half_summaries": half_summaries,
      "scale_stability": scale_stability,
      "constraint_overlap": {
          "stable_score_in_q_high": float(stable_score[q_high].sum()),
          "stable_score_in_fwhm_windows": float(stable_score[fwhm_mask].sum()),
          "stable_score_in_either_unsafe_region": float(stable_score[unsafe].sum()),
          "stable_score_outside_both": safe_mass,
          "top_decile_bin_fraction_outside_both": float((~unsafe)[top_stable].mean()),
      },
      "roi_windows": window_rows,
      "top_0p05ppm_bands": top_bands,
      "acceptance_checks": checks,
      "safe_local_target_supported": all(checks.values()),
      "interpretation": (
          "A safe local reward is supported only when all three maps are stable across "
          "halves, each scale has positive single-feature deletion signal, and at least "
          "half of stable positive deletion score lies outside both "
          "high-Q-saliency and Cr/NAA FWHM neighbourhoods. Deletion scores are local "
          "attributions, not additive causal shares. All-negative single-bin deletion at "
          "a scale means the discrepancy is not positively localisable one bin at a time; "
          "it does not mean the full-scale MMD is absent."
      ),
      "sampler_diagnostics": sampler_diagnostics,
      "input_sha256": {
          "sim_cache": sha256(ROOT / args.sim_cache),
          "base_candidate": sha256(ROOT / args.base_candidate),
          "donor_params": sha256(ROOT / args.donor_params),
          "train_real_cache": sha256(ROOT / args.train_real_cache),
          "structured_quantifier_source": sha256(
              ROOT / "models/cyclegan/GAN_check/analysis/probe_roi_quantifier_surrogate.py"
          ),
      },
      "npz_path": args.out_npz,
      "implementation_sha256": sha256(Path(__file__)),
  }
  json_path.write_text(json.dumps(payload, indent=2) + "\n")
  print(f"[gate] safe_local_target_supported={payload['safe_local_target_supported']}")
  print(f"[gate] checks={checks}")
  print(f"[write] {json_path}")
  print(f"[write] {npz_path}")


if __name__ == "__main__":
  main()
