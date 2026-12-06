#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Training-only pilot for a concentration-constrained ROI residual generator.

The generator is rewarded for matching low-rank ROI mean/covariance structure from
the exact seed-143 BigGABA training donors.  A frozen structured component-LCM
penalises per-sample concentration changes.  The script never loads the official
BigGABA held-out split, phantom data, MRSNet, or downstream metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from mrsnet.gan_torch.cyclegan_1d import ResidualGenerator1D  # noqa: E402
from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import (  # noqa: E402
    split_biggaba,
)
from models.cyclegan.GAN_check.analysis.probe_roi_physics_peak_delta import (  # noqa: E402
    BASE_CANDIDATE,
    DONOR_PARAMS,
    SIM_CACHE,
    SIM_DIR,
    MMD_SCALES,
    _composition_features,
    fwhm_gate,
    load_truth,
    render_componentwise_basis_peaks,
    roi_taper_mask,
    sample_empirical_params,
)
from models.cyclegan.GAN_check.analysis.probe_roi_quantifier_surrogate import (  # noqa: E402
    COMPONENT_SCALES,
    METABOLITES,
    agreement_summary,
    build_structured_quantifier,
)
from realism.lcm_probe import load_basis_matrix  # noqa: E402
from realism.two_sample_panel import (  # noqa: E402
    apply_view,
    frechet_pca,
    mmd2_multiscale,
    reference_bandwidths,
    roi_mask,
    spread_ratio,
)


TRAIN_REAL_CACHE = "outputs/cache/two_sample_panel/biggaba_processed_big_gaba_off_2048.npy"


def sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def count_parameters(model) -> int:
  return int(sum(parameter.numel() for parameter in model.parameters()))


def set_seed(seed: int) -> None:
  import torch

  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.benchmark = False
  torch.backends.cudnn.deterministic = True


def build_internal_splits(args: argparse.Namespace) -> dict[str, np.ndarray]:
  rng = np.random.default_rng(args.identity_seed)
  order = rng.permutation(args.n_available_sim)
  start = args.identity_offset
  train_stop = start + args.n_train_sim
  val_stop = train_stop + args.n_val_sim
  if start < 1500:
    raise ValueError("identity_offset must be >=1500 to avoid prior quantifier cohorts")
  if val_stop > len(order):
    raise ValueError("requested SIM identity span exceeds the available corpus")
  return {
      "train": order[start:train_stop],
      "val": order[train_stop:val_stop],
  }


def build_physical_base(
    selected: np.ndarray,
    clean: np.ndarray,
    base: np.ndarray,
    truth: np.ndarray,
    params: np.ndarray,
    sigma_ref: float,
    basis: np.ndarray,
    taper: np.ndarray,
) -> np.ndarray:
  physical = render_componentwise_basis_peaks(
      truth[selected], basis, params[selected], sigma_ref, COMPONENT_SCALES
  )
  return (
      np.asarray(base[selected], dtype=np.float32)
      + (physical - np.asarray(clean[selected], dtype=np.float32))
      * taper[None, None, :]
  ).astype(np.float32)


def pooled_features(spectra, taper, pool: int):
  import torch.nn.functional as functional

  masked = spectra * taper[None, None, :]
  pooled = functional.avg_pool1d(masked, kernel_size=pool, stride=pool)
  return pooled.flatten(1)


def fit_real_pca(real_train: np.ndarray, taper: np.ndarray, pool: int, rank: int):
  import torch

  spectra = torch.from_numpy(np.asarray(real_train, dtype=np.float32))
  mask = torch.from_numpy(taper.astype(np.float32))
  features = pooled_features(spectra, mask, pool).numpy().astype(np.float64)
  mean = features.mean(axis=0)
  centered = features - mean
  _, singular, vt = np.linalg.svd(centered, full_matrices=False)
  used_rank = min(rank, len(real_train) - 1, vt.shape[0])
  basis = vt[:used_rank].T
  scale = singular[:used_rank] / np.sqrt(max(len(real_train) - 1, 1))
  scale = np.maximum(scale, 1e-6)
  return (
      mean.astype(np.float32),
      basis.astype(np.float32),
      scale.astype(np.float32),
  )


def standardised_scores(features, mean, basis, scale):
  return ((features - mean) @ basis) / scale


def moment_losses(spectra, taper, pool, mean, basis, scale):
  import torch

  features = pooled_features(spectra, taper, pool)
  scores = standardised_scores(features, mean, basis, scale)
  score_mean = scores.mean(dim=0)
  centered = scores - score_mean
  covariance = centered.T @ centered / max(len(scores) - 1, 1)
  identity = torch.eye(covariance.shape[0], device=spectra.device)
  return score_mean.square().mean(), (covariance - identity).square().mean()


def differentiable_mmd(real, fake, roi_indices, bandwidths):
  """Unbiased ROI MMD at frozen real-training bandwidths."""
  import torch

  real_view = real[:, :, roi_indices].flatten(1)
  fake_view = fake[:, :, roi_indices].flatten(1)
  n = len(real_view)
  if n < 2 or len(fake_view) != n:
    raise ValueError("MMD batches must have the same size and at least two rows")

  def squared_distances(left, right):
    return (
        left.square().sum(1, keepdim=True)
        + right.square().sum(1).unsqueeze(0)
        - 2.0 * left @ right.T
    ).clamp_min(0.0)

  d_rr = squared_distances(real_view, real_view)
  d_ff = squared_distances(fake_view, fake_view)
  d_rf = squared_distances(real_view, fake_view)
  values = []
  for bandwidth in bandwidths:
    k_rr = torch.exp(-d_rr / bandwidth)
    k_ff = torch.exp(-d_ff / bandwidth)
    k_rf = torch.exp(-d_rf / bandwidth)
    values.append(
        (k_rr.sum() - k_rr.diagonal().sum()) / (n * (n - 1))
        + (k_ff.sum() - k_ff.diagonal().sum()) / (n * (n - 1))
        - 2.0 * k_rf.mean()
    )
  return torch.stack(values).mean()


def quantify_numpy(model, spectra: np.ndarray, device, batch_size: int) -> np.ndarray:
  import torch

  rows = []
  with torch.no_grad():
    for start in range(0, len(spectra), batch_size):
      batch = torch.from_numpy(
          np.asarray(spectra[start : start + batch_size], dtype=np.float32)
      ).to(device)
      rows.append(model(batch).cpu().numpy())
  return np.concatenate(rows, axis=0)


def generate_numpy(generator, base: np.ndarray, taper: np.ndarray, device, batch_size: int):
  import torch

  mask = torch.from_numpy(taper.astype(np.float32)).to(device)
  outputs = []
  generator.eval()
  with torch.no_grad():
    for start in range(0, len(base), batch_size):
      batch = torch.from_numpy(
          np.asarray(base[start : start + batch_size], dtype=np.float32)
      ).to(device)
      raw = generator(batch)
      outputs.append((batch + (raw - batch) * mask[None, None]).cpu().numpy())
  return np.concatenate(outputs, axis=0)


def realism_rows(real: np.ndarray, arms: dict[str, np.ndarray]) -> dict:
  real_view = apply_view(real.reshape(len(real), -1), "roi", real.shape[-1])
  bandwidths = reference_bandwidths(real_view, MMD_SCALES)
  rows = {}
  for label, spectra in arms.items():
    view = apply_view(spectra.reshape(len(spectra), -1), "roi", spectra.shape[-1])
    fd = frechet_pca(real_view, view)
    rows[label] = {
        "mmd2": mmd2_multiscale(real_view, view, bandwidths).tolist(),
        "spread_ratio": spread_ratio(real_view, view, bandwidths).tolist(),
        **fd,
        "fd_pca_covariance_part": float(fd["fd_pca"] - fd["fd_pca_mean_part"]),
    }
  return {
      "n": int(len(real)),
      "scales": list(MMD_SCALES),
      "bandwidths": bandwidths.tolist(),
      "rows": rows,
  }


def matching_diagnostic(donor_conc: np.ndarray, truth: np.ndarray) -> dict:
  from sklearn.neighbors import NearestNeighbors

  donor_features = _composition_features(donor_conc)
  sim_features = _composition_features(truth)
  donor_nn = NearestNeighbors(n_neighbors=2).fit(donor_features).kneighbors(
      donor_features, return_distance=True
  )[0][:, 1]
  sim_dist, sim_idx = NearestNeighbors(n_neighbors=1).fit(sim_features).kneighbors(
      donor_features, return_distance=True
  )
  threshold = float(np.percentile(donor_nn, 95))
  distances = sim_dist[:, 0]
  return {
      "donor_leave_one_out_p95": threshold,
      "donor_to_sim_nearest_distance_percentiles": np.percentile(
          distances, [0, 25, 50, 75, 95, 100]
      ).tolist(),
      "outside_donor_p95_fraction": float(np.mean(distances > threshold)),
      "unique_nearest_sim_identities": int(len(np.unique(sim_idx[:, 0]))),
      "decision": (
          "Do not use an unconditional discriminator or concentration-matched pairs; "
          "optimise fixed low-rank training moments under an explicit per-sample Q constraint."
      ),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sim_dir", default=SIM_DIR)
  parser.add_argument("--sim_cache", default=SIM_CACHE)
  parser.add_argument("--base_candidate", default=BASE_CANDIDATE)
  parser.add_argument("--donor_params", default=DONOR_PARAMS)
  parser.add_argument("--train_real_cache", default=TRAIN_REAL_CACHE)
  parser.add_argument("--joblib_key", default="edit_off")
  parser.add_argument("--identity_seed", type=int, default=20260927)
  parser.add_argument("--identity_offset", type=int, default=1500)
  parser.add_argument("--n_train_sim", type=int, default=2048)
  parser.add_argument("--n_val_sim", type=int, default=512)
  parser.add_argument("--n_available_sim", type=int, default=10000)
  parser.add_argument("--real_split_seed", type=int, default=20260927)
  parser.add_argument("--real_train_fraction", type=float, default=0.8)
  parser.add_argument("--assignment_seed", type=int, default=1)
  parser.add_argument("--train_seed", type=int, default=20260927)
  parser.add_argument("--epochs", type=int, default=80)
  parser.add_argument("--batch_size", type=int, default=64)
  parser.add_argument("--lr", type=float, default=1e-4)
  parser.add_argument("--g_base", type=int, default=8)
  parser.add_argument("--g_blocks", type=int, default=1)
  parser.add_argument("--delta_scale", type=float, default=0.10)
  parser.add_argument("--roi_taper_bins", type=int, default=16)
  parser.add_argument("--feature_pool", type=int, default=8)
  parser.add_argument("--pca_rank", type=int, default=32)
  parser.add_argument("--q_tolerance", type=float, default=0.005)
  parser.add_argument("--lambda_q", type=float, default=2.0)
  parser.add_argument("--lambda_delta", type=float, default=0.01)
  parser.add_argument("--lambda_highpass", type=float, default=0.10)
  parser.add_argument("--lambda_train_mmd", type=float, default=0.0)
  parser.add_argument("--train_mmd_scales", default="0.25,1,4")
  parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  parser.add_argument(
      "--out_json",
      default="outputs/roi_design/roi_residual_generator_pilot_seed20260927.json",
  )
  parser.add_argument(
      "--out_checkpoint",
      default="outputs/roi_design/roi_residual_generator_pilot_seed20260927.pt",
  )
  args = parser.parse_args()

  import torch
  import torch.nn.functional as functional

  set_seed(args.train_seed)
  device = torch.device(
      args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
  )

  clean = np.load(ROOT / args.sim_cache, mmap_mode="r")
  base_obj = joblib.load(ROOT / args.base_candidate, mmap_mode="r")
  base = np.asarray(base_obj[args.joblib_key][:, 0], dtype=np.float32)
  truth = load_truth(ROOT / args.sim_dir, METABOLITES)
  if len(clean) != len(base) or len(clean) != len(truth):
    raise ValueError("clean/base/truth length mismatch")
  if len(clean) != args.n_available_sim:
    raise ValueError(f"expected {args.n_available_sim} SIM rows, found {len(clean)}")

  splits = build_internal_splits(args)
  donor = np.load(ROOT / args.donor_params)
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
  taper = roi_taper_mask(clean.shape[-1], args.roi_taper_bins).astype(np.float32)
  train_base = build_physical_base(
      splits["train"], clean, base, truth, params, sigma_ref, basis, taper
  )
  val_base = build_physical_base(
      splits["val"], clean, base, truth, params, sigma_ref, basis, taper
  )

  raw_real = np.asarray(np.load(ROOT / args.train_real_cache), dtype=np.float32)
  real = split_biggaba(raw_real, "train", seed=143)
  real_order = np.random.default_rng(args.real_split_seed).permutation(len(real))
  real_train_n = int(np.floor(len(real) * args.real_train_fraction))
  real_train_idx = real_order[:real_train_n]
  real_val_idx = real_order[real_train_n:]
  real_train = real[real_train_idx]
  real_val = real[real_val_idx]

  feature_mean_np, feature_basis_np, feature_scale_np = fit_real_pca(
      real_train, taper, args.feature_pool, args.pca_rank
  )
  taper_t = torch.from_numpy(taper).to(device)
  feature_mean = torch.from_numpy(feature_mean_np).to(device)
  feature_basis = torch.from_numpy(feature_basis_np).to(device)
  feature_scale = torch.from_numpy(feature_scale_np).to(device)
  train_mmd_scales = np.asarray(
      [float(value) for value in args.train_mmd_scales.split(",")], dtype=np.float64
  )
  if not np.all(np.isin(train_mmd_scales, np.asarray(MMD_SCALES))):
    raise ValueError("train MMD scales must be selected from the frozen evaluation scales")
  real_train_view = apply_view(
      real_train.reshape(len(real_train), -1), "roi", real_train.shape[-1]
  )
  all_train_bandwidths = reference_bandwidths(real_train_view, MMD_SCALES)
  train_mmd_indices = [MMD_SCALES.index(float(scale)) for scale in train_mmd_scales]
  train_mmd_bandwidths_np = all_train_bandwidths[train_mmd_indices]
  train_mmd_bandwidths = torch.from_numpy(
      train_mmd_bandwidths_np.astype(np.float32)
  ).to(device)
  roi_indices = torch.from_numpy(roi_mask(clean.shape[-1])).to(device)

  donor_grid = np.load(ROOT / args.donor_params)
  q_model, _ = build_structured_quantifier(
      basis,
      np.asarray(donor_grid["sigma_grid"], dtype=np.float64),
      sigma_ref,
      COMPONENT_SCALES,
      str(device),
  )
  q_model.eval()
  for parameter in q_model.parameters():
    parameter.requires_grad_(False)
  q_train_target = quantify_numpy(q_model, train_base, device, args.batch_size)

  generator = ResidualGenerator1D(
      2,
      2,
      n_blocks=args.g_blocks,
      base=args.g_base,
      delta_scale=args.delta_scale,
      zero_init=True,
  ).to(device)
  optimiser = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))

  with torch.no_grad():
    initial = torch.from_numpy(train_base).to(device)
    init_mean, init_cov = moment_losses(
        initial,
        taper_t,
        args.feature_pool,
        feature_mean,
        feature_basis,
        feature_scale,
    )
    mean_normaliser = float(max(init_mean.item(), 1e-8))
    cov_normaliser = float(max(init_cov.item(), 1e-8))

  history = []
  train_rng = np.random.default_rng(args.train_seed)
  for epoch in range(args.epochs):
    generator.train()
    order = train_rng.permutation(len(train_base))
    totals = {
        key: 0.0
        for key in ("total", "mean", "cov", "mmd", "q", "delta", "highpass")
    }
    n_seen = 0
    for start in range(0, len(order), args.batch_size):
      indices = order[start : start + args.batch_size]
      batch = torch.from_numpy(train_base[indices]).to(device)
      q_target = torch.from_numpy(q_train_target[indices]).to(device)
      raw = generator(batch)
      delta = (raw - batch) * taper_t[None, None]
      fake = batch + delta
      mean_loss, cov_loss = moment_losses(
          fake,
          taper_t,
          args.feature_pool,
          feature_mean,
          feature_basis,
          feature_scale,
      )
      q_loss = (q_model(fake) - q_target).square().mean()
      delta_loss = delta.square().mean() / (args.delta_scale**2)
      smooth = functional.avg_pool1d(
          functional.pad(delta, (8, 8), mode="reflect"), 17, stride=1
      )
      highpass_loss = (delta - smooth).square().mean() / (args.delta_scale**2)
      if args.lambda_train_mmd > 0.0:
        real_indices = train_rng.choice(len(real_train), size=len(indices), replace=False)
        real_batch = torch.from_numpy(real_train[real_indices]).to(device)
        mmd_loss = differentiable_mmd(
            real_batch, fake, roi_indices, train_mmd_bandwidths
        )
      else:
        mmd_loss = torch.zeros((), device=device)
      loss = (
          mean_loss / mean_normaliser
          + cov_loss / cov_normaliser
          + args.lambda_train_mmd * mmd_loss
          + args.lambda_q * q_loss / (args.q_tolerance**2)
          + args.lambda_delta * delta_loss
          + args.lambda_highpass * highpass_loss
      )
      optimiser.zero_grad(set_to_none=True)
      loss.backward()
      optimiser.step()
      count = len(indices)
      n_seen += count
      for key, value in (
          ("total", loss),
          ("mean", mean_loss / mean_normaliser),
          ("cov", cov_loss / cov_normaliser),
          ("mmd", mmd_loss),
          ("q", q_loss),
          ("delta", delta_loss),
          ("highpass", highpass_loss),
      ):
        totals[key] += float(value.detach().cpu()) * count
    row = {"epoch": epoch + 1, **{key: value / n_seen for key, value in totals.items()}}
    history.append(row)
    if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
      print(
          f"[epoch {epoch + 1:03d}] total={row['total']:.5f} "
          f"mean={row['mean']:.5f} cov={row['cov']:.5f} mmd={row['mmd']:.5f} "
          f"q_rmse={np.sqrt(row['q']):.6f}",
          flush=True,
      )

  generated_val = generate_numpy(generator, val_base, taper, device, args.batch_size)
  n_eval = min(len(real_val), len(generated_val))
  eval_rng = np.random.default_rng(args.real_split_seed)
  sim_eval_idx = eval_rng.permutation(len(generated_val))[:n_eval]
  real_eval = real_val[:n_eval]
  base_eval = val_base[sim_eval_idx]
  generated_eval = generated_val[sim_eval_idx]
  truth_eval = truth[splits["val"][sim_eval_idx]]
  truth_fraction = truth_eval / (truth_eval.sum(axis=1, keepdims=True) + 1e-12)

  q_base = quantify_numpy(q_model, base_eval, device, args.batch_size)
  q_generated = quantify_numpy(q_model, generated_eval, device, args.batch_size)
  q_base_agreement = agreement_summary(q_base, truth_fraction)
  q_generated_agreement = agreement_summary(q_generated, truth_fraction)
  q_change_rmse = float(np.sqrt(np.mean(np.square(q_generated - q_base))))

  realism = realism_rows(real_eval, {"base": base_eval, "generated": generated_eval})
  fwhm = fwhm_gate(
      {"BigGABA_internal_val": real_eval, "base": base_eval, "generated": generated_eval},
      n_eval,
  )
  delta = generated_eval - base_eval
  nonroi = taper <= 0.0
  nonroi_max_abs = float(np.max(np.abs(delta[:, :, nonroi])))
  roi_rms = float(np.sqrt(np.mean(np.square(delta[:, :, ~nonroi], dtype=np.float64))))

  base_row = realism["rows"]["base"]
  generated_row = realism["rows"]["generated"]
  mmd_improved = int(
      np.sum(np.asarray(generated_row["mmd2"]) < np.asarray(base_row["mmd2"]))
  )
  spread_improved = int(
      np.sum(
          np.abs(np.log(np.asarray(generated_row["spread_ratio"])))
          < np.abs(np.log(np.asarray(base_row["spread_ratio"])))
      )
  )
  width_checks = {}
  for metabolite in ("Cr", "NAA"):
    real_width = fwhm["BigGABA_internal_val"][metabolite]["median_ppm"]
    base_gap = abs(fwhm["base"][metabolite]["median_ppm"] - real_width)
    generated_gap = abs(fwhm["generated"][metabolite]["median_ppm"] - real_width)
    width_checks[metabolite] = bool(generated_gap <= base_gap + 0.005)

  checks = {
      "nonroi_exact": nonroi_max_abs <= 1e-7,
      "q_change_rmse_le_0p005": q_change_rmse <= 0.005,
      "q_mean4_r_loss_le_0p02": (
          q_base_agreement["mean4_r"] - q_generated_agreement["mean4_r"] <= 0.02
      ),
      "q_gaba_r_loss_le_0p03": (
          q_base_agreement["gaba_r"] - q_generated_agreement["gaba_r"] <= 0.03
      ),
      "fd_total_improves": generated_row["fd_pca"] < base_row["fd_pca"],
      "fd_mean_improves": (
          generated_row["fd_pca_mean_part"] < base_row["fd_pca_mean_part"]
      ),
      "fd_covariance_not_worse_5pct": (
          generated_row["fd_pca_covariance_part"]
          <= 1.05 * base_row["fd_pca_covariance_part"]
      ),
      "mmd_improves_at_least_4_of_5": mmd_improved >= 4,
      "spread_closer_at_least_3_of_5": spread_improved >= 3,
      "cr_fwhm_not_worse_by_0p005ppm": width_checks["Cr"],
      "naa_fwhm_not_worse_by_0p005ppm": width_checks["NAA"],
      "roi_change_nontrivial": roi_rms >= 1e-4,
  }

  checkpoint_path = ROOT / args.out_checkpoint
  json_path = ROOT / args.out_json
  for path in (checkpoint_path, json_path):
    if ROOT / "outputs" not in path.parents:
      raise ValueError("pilot artifacts must be written under outputs/")
    path.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
      {
          "state_dict": generator.cpu().state_dict(),
          "architecture": "ResidualGenerator1D(base=8, blocks=1), ROI-tapered output",
          "args": vars(args),
          "feature_mean": feature_mean_np,
          "feature_basis": feature_basis_np,
          "feature_scale": feature_scale_np,
          "taper": taper,
      },
      checkpoint_path,
  )

  payload = {
      "status": "training_only_roi_residual_generator_pilot",
      "uses_official_heldout": False,
      "uses_phantom": False,
      "uses_mrsnet_or_downstream": False,
      "selection_rule": "fixed final epoch; internal validation inspected once after training",
      "objective": (
          "low-rank ROI mean/covariance matching on BigGABA training donors plus "
          "frozen per-sample structured-LCM concentration preservation"
      ),
      "args": vars(args),
      "device": str(device),
      "generator_parameters": count_parameters(generator),
      "sim_split": {
          "train_count": int(len(splits["train"])),
          "val_count": int(len(splits["val"])),
          "train_sha1": hashlib.sha1(splits["train"].tobytes()).hexdigest(),
          "val_sha1": hashlib.sha1(splits["val"].tobytes()).hexdigest(),
          "overlap_count": int(len(np.intersect1d(splits["train"], splits["val"]))),
          "prior_quantifier_span_overlap_count": int(
              np.sum(np.isin(np.r_[splits["train"], splits["val"]],
                             np.random.default_rng(args.identity_seed).permutation(
                                 args.n_available_sim
                             )[:1500]))
          ),
      },
      "real_split": {
          "source": "exact unique seed-143 training split only",
          "train_count": int(len(real_train_idx)),
          "internal_val_count": int(len(real_val_idx)),
          "train_index_sha1": hashlib.sha1(real_train_idx.tobytes()).hexdigest(),
          "val_index_sha1": hashlib.sha1(real_val_idx.tobytes()).hexdigest(),
          "overlap_count": int(len(np.intersect1d(real_train_idx, real_val_idx))),
      },
      "concentration_prior_diagnostic": matching_diagnostic(donor["conc"], truth),
      "sampler_diagnostics": sampler_diagnostics,
      "sigma_ref": float(sigma_ref),
      "pca_rank_used": int(feature_basis_np.shape[1]),
      "moment_normalisers": {
          "mean": mean_normaliser,
          "covariance": cov_normaliser,
      },
      "training_mmd": {
          "scales": train_mmd_scales.tolist(),
          "bandwidths_from_real_train": train_mmd_bandwidths_np.tolist(),
      },
      "history": history,
      "evaluation": {
          "n": int(n_eval),
          "concentration": {
              "base": q_base_agreement,
              "generated": q_generated_agreement,
              "per_sample_change_rmse": q_change_rmse,
          },
          "realism": realism,
          "fwhm": fwhm,
          "delta": {
              "roi_rms": roi_rms,
              "nonroi_max_abs": nonroi_max_abs,
          },
          "mmd_improved_count": mmd_improved,
          "spread_closer_count": spread_improved,
          "acceptance_checks": checks,
          "passes": all(checks.values()),
      },
      "checkpoint_path": args.out_checkpoint,
      "input_sha256": {
          "sim_cache": sha256(ROOT / args.sim_cache),
          "base_candidate": sha256(ROOT / args.base_candidate),
          "donor_params": sha256(ROOT / args.donor_params),
          "train_real_cache": sha256(ROOT / args.train_real_cache),
          "structured_quantifier_source": sha256(
              ROOT
              / "models/cyclegan/GAN_check/analysis/probe_roi_quantifier_surrogate.py"
          ),
      },
      "implementation_sha256": sha256(Path(__file__)),
  }
  json_path.write_text(json.dumps(payload, indent=2) + "\n")
  print(f"[gate] passes={payload['evaluation']['passes']} checks={checks}")
  print(f"[write] {checkpoint_path}")
  print(f"[write] {json_path}")


if __name__ == "__main__":
  main()
