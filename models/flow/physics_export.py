# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Physics-parameter Flow export (v1).

Replaces the learned 4096-d residual generator with a known physics forward
operator (``flow.data.apply_synthetic_residual``) over an engineered θ-prior.
Cr quantitative content is invariant by construction modulo numerical
conservation of the underlying ops; see ``--probe-cr-invariance``.

Output joblib format matches ``flow.export_mrsnet_gan`` so MRSNet KFold
launcher reads it unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from models.flow.config import DataConfig, PhysicsPriorConfig
from models.flow.data import (
    apply_synthetic_residual,
    load_biggaba_data,
    load_sim_data,
    roi_mask,
    to_torch,
)
from models.flow.io import load_qpm_bundle
from models.flow.metrics import concentration_summary


def _highpass_np(x: np.ndarray, kernel_size: int) -> np.ndarray:
  """High-pass = x - uniform_smooth(x) along the spectral axis (reflect pad)."""
  k = max(3, int(kernel_size) | 1)  # force odd >= 3
  pad = k // 2
  kern = np.ones(k, dtype=np.float32) / float(k)
  flat = x.reshape(-1, x.shape[-1]).astype(np.float32)
  sm = np.empty_like(flat)
  for i in range(flat.shape[0]):
    sm[i] = np.convolve(np.pad(flat[i], (pad, pad), mode="reflect"), kern, mode="valid")
  return (x - sm.reshape(x.shape)).astype(np.float32)


def _device_from_arg(name: str) -> torch.device:
  if name == "auto":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
  return torch.device(name)


def _resolve_ckpt(path_like: str, default_name: str) -> Path:
  path = Path(path_like)
  if path.is_dir():
    candidate = path / default_name
    if candidate.exists():
      return candidate
  return path


def _log(message: str) -> None:
  print(message, flush=True)


def _magnitude_phase_view(x: np.ndarray) -> np.ndarray:
  real = np.asarray(x[:, 0, :], dtype=np.float32)
  imag = np.asarray(x[:, 1, :], dtype=np.float32)
  mag = np.sqrt(np.maximum(real**2 + imag**2, 0.0)).astype(np.float32)
  mag_scale = np.maximum(np.max(mag, axis=1, keepdims=True), 1e-8).astype(np.float32)
  mag = (mag / mag_scale).astype(np.float32)
  phase = ((np.arctan2(imag, real).astype(np.float32) / np.float32(np.pi)) + 1.0) / 2.0
  return np.stack([mag, phase.astype(np.float32)], axis=1).astype(np.float32)


def _metric_summary(values: np.ndarray, selected: np.ndarray) -> dict[str, float | None]:
  quantiles = [0.5, 0.75, 0.9, 0.95, 0.99]
  selected_values = values[selected]
  rejected_values = values[~selected]
  return {
      "all_mean": float(np.mean(values)),
      "all_quantiles": {str(q): float(np.quantile(values, q)) for q in quantiles},
      "selected_mean": float(np.mean(selected_values)) if selected_values.size else None,
      "selected_quantiles": (
          {str(q): float(np.quantile(selected_values, q)) for q in quantiles}
          if selected_values.size
          else None
      ),
      "rejected_mean": float(np.mean(rejected_values)) if rejected_values.size else None,
  }


def _prior_from_args(args: argparse.Namespace) -> PhysicsPriorConfig:
  return PhysicsPriorConfig(
      phase0_limit=args.phase0_limit,
      phase1_limit=args.phase1_limit,
      shift_limit=args.shift_limit,
      gain_limit=args.gain_limit,
      line_broadening_sigma_min=args.lb_sigma_min,
      line_broadening_sigma_max=args.lb_sigma_max,
      baseline_knots=args.baseline_knots,
      baseline_scale_min=args.baseline_scale_min,
      baseline_scale_max=args.baseline_scale_max,
      colored_noise_scale_min=args.colored_noise_scale_min,
      colored_noise_scale_max=args.colored_noise_scale_max,
      white_noise_scale_min=args.white_noise_scale_min,
      white_noise_scale_max=args.white_noise_scale_max,
  )


def _sample_theta_batch(
    contents: np.ndarray,
    prior: PhysicsPriorConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
  """Apply physics to each content sample with a freshly-drawn θ.

  Returns (fakes, residuals, theta_records) where theta_records logs the
  actually-realized scalars for diagnostic purposes.
  """

  fakes = np.empty_like(contents, dtype=np.float32)
  residuals = np.empty_like(contents, dtype=np.float32)
  theta_records: list[dict[str, float]] = []
  for idx in range(contents.shape[0]):
    synth_cfg = prior.sample_synthetic_cfg(rng)
    fake_np, residual_np = apply_synthetic_residual(contents[idx], synth_cfg, rng)
    fakes[idx] = fake_np
    residuals[idx] = residual_np
    theta_records.append(
        {
            "line_broadening_sigma_min": float(synth_cfg.line_broadening_sigma_min),
            "line_broadening_sigma_max": float(synth_cfg.line_broadening_sigma_max),
            "baseline_scale": float(synth_cfg.baseline_scale),
            "colored_noise_scale": float(synth_cfg.colored_noise_scale),
            "white_noise_scale": float(synth_cfg.white_noise_scale),
        }
    )
  return fakes, residuals, theta_records


def _probe_cr_invariance(
    target_spec_len: int,
    prior: PhysicsPriorConfig,
    seed: int,
    n_trials: int = 32,
    cr_window_ppm: tuple[float, float] = (-3.2, -2.8),
) -> dict[str, float]:
  """Numerical operator-correctness probe for line-broadening and shift on Cr.

  Tests ONLY the channel-independent integral-preserving ops:
    - ``_smooth_channel`` (Gaussian convolution): integral-preserving by construction
    - ``_apply_shift`` (linear-interp resampling): integral-preserving away from edges

  The other ops are deliberately NOT tested here because their "conservation"
  is downstream-dependent, not a numerical implementation property:
    - ``_apply_complex_phase``: rotates real↔imag per position; per-channel
      integral is NOT preserved (and need not be). Phase-aware quantifiers
      and amplitude-normalized inputs both handle this; the teacher MAE
      filter at export time is the right gate.
    - gain: pure multiplicative scalar; downstream MRSNet input is
      max-normalized, so global gain is an invariance, not a bug.
    - baseline / colored / white noise: additive by construction.

  If this probe fails, there is a numerical bug in either ``_smooth_channel``
  or ``_apply_shift`` (e.g. unnormalized kernel, interpolation past spectrum
  boundary). Threshold defaults to 0.5% — comfortable headroom over the
  expected ~0.01% drift from healthy implementations.
  """

  rng = np.random.default_rng(seed)
  ppm = np.linspace(-4.5, -1.0, target_spec_len, dtype=np.float32)
  cr_position = -3.0
  cr_fwhm_ppm = 0.018  # phantom-tight; hardest case for shift / smoothing
  cr_hwhm_idx = (cr_fwhm_ppm / 2.0) * (target_spec_len / 3.5)
  grid = np.arange(target_spec_len, dtype=np.float32)
  cr_peak_idx = float((cr_position + 4.5) / 3.5 * target_spec_len)
  lorentz = (cr_hwhm_idx**2) / ((grid - cr_peak_idx) ** 2 + cr_hwhm_idx**2)
  real = lorentz.astype(np.float32)
  imag = np.zeros_like(real)
  cr_spectrum = np.stack([real, imag], axis=0)

  window_lo = min(cr_window_ppm)
  window_hi = max(cr_window_ppm)
  window_mask = (ppm >= window_lo) & (ppm <= window_hi)
  integral_clean = float(np.sum(cr_spectrum[0, window_mask]))

  drifts: list[float] = []
  detail: list[dict[str, float]] = []
  for _ in range(n_trials):
    synth_cfg = prior.sample_synthetic_cfg(rng)
    # Test ONLY shift + line broadening; zero everything else.
    synth_cfg.phase0_limit = 0.0
    synth_cfg.phase1_limit = 0.0
    synth_cfg.gain_limit = 0.0
    synth_cfg.baseline_scale = 0.0
    synth_cfg.colored_noise_scale = 0.0
    synth_cfg.white_noise_scale = 0.0
    fake_np, _ = apply_synthetic_residual(cr_spectrum, synth_cfg, rng)
    integral_fake = float(np.sum(fake_np[0, window_mask]))
    drift_pct = (integral_fake - integral_clean) / max(integral_clean, 1e-8) * 100.0
    drifts.append(float(drift_pct))
    detail.append(
        {
            "drift_pct": float(drift_pct),
            "line_broadening_sigma_min": float(synth_cfg.line_broadening_sigma_min),
            "line_broadening_sigma_max": float(synth_cfg.line_broadening_sigma_max),
            "shift_limit": float(synth_cfg.shift_limit),
        }
    )

  drift_arr = np.asarray(drifts, dtype=np.float32)
  return {
      "tested_ops": ["line_broadening", "shift"],
      "untested_ops_reason": {
          "phase": "rotates real<->imag; per-channel integral not a conservation law",
          "gain": "multiplicative scalar; downstream input is amplitude-normalized",
          "baseline/noise": "additive by construction",
      },
      "n_trials": int(n_trials),
      "integral_clean": float(integral_clean),
      "abs_drift_mean_pct": float(np.mean(np.abs(drift_arr))),
      "abs_drift_max_pct": float(np.max(np.abs(drift_arr))),
      "abs_drift_p95_pct": float(np.quantile(np.abs(drift_arr), 0.95)),
      "signed_drift_mean_pct": float(np.mean(drift_arr)),
      "worst_case_detail": detail[int(np.argmax(np.abs(drift_arr)))],
  }


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Physics-parameter Flow export (v1): θ ~ engineered prior + apply_synthetic_residual."
  )
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--biggaba-root", default="", help="Unused in physics v1; accepted for CLI parity.")
  parser.add_argument("--mode", choices=["on", "off"], default="off")
  parser.add_argument("--target-spec-len", type=int, default=2048)
  parser.add_argument("--batch-size", type=int, default=256)
  parser.add_argument("--num-candidates", type=int, default=4,
                      help="Number of θ draws per SIM content; best-by-selection-score kept.")
  parser.add_argument("--num-samples", type=int, default=0)
  parser.add_argument("--seed", type=int, default=42)

  # Selection filters (same semantics as flow.export_mrsnet_gan)
  parser.add_argument("--keep-ratio", type=float, default=0.2,
                      help="Fraction of SIM samples to replace with physics-generated fakes.")
  parser.add_argument("--max-teacher-mae", type=float, default=0.08,
                      help="Hard filter on per-sample teacher concentration MAE; 0 disables.")
  parser.add_argument("--max-roi-l1", type=float, default=0.0)
  parser.add_argument("--max-downstream-l1", type=float, default=0.0)
  parser.add_argument("--base-sim-data", choices=["noisy", "clean"], default="noisy")
  parser.add_argument("--score-roi-weight", type=float, default=1.0)
  parser.add_argument("--score-downstream-weight", type=float, default=1.0)

  # Cr-protect: reduce physics perturbation inside the Cr singlet window by
  # blending the fake back toward the clean content there. This is a per-region
  # prior-strength choice (NOT CycleGAN's BigGABA ROI-injection mechanism).
  parser.add_argument("--cr-protect-ratio", type=float, default=0.0,
                      help="0=off. In the Cr window, fake = (1-r)*fake + r*clean_content. r=1 fully clean Cr.")
  parser.add_argument("--cr-protect-ppm", type=str, default="-3.1:-2.9",
                      help="ppm range protected (Cr singlet ~3.0 ppm).")

  # BigGABA ROI high-pass injection (HYBRID: route-independence lifted 2026-05-23 for this validation).
  # fake = physics_fake + alpha * highpass(BigGABA) inside metabolite ROIs. physics handles low-freq
  # (lineshape/baseline); BigGABA high-pass adds REAL high-freq texture only. Tests "BigGABA locally useful".
  parser.add_argument("--roi-highpass-alpha", type=float, default=0.0,
                      help="0=off. Scale for BigGABA ROI high-pass texture injected onto physics fake.")
  parser.add_argument("--roi-highpass-kernel", type=int, default=33,
                      help="Odd smoothing kernel for BigGABA high-pass.")
  parser.add_argument("--biggaba-root-real", type=str, default="",
                      help="BigGABA root for ROI high-pass injection (required if --roi-highpass-alpha>0).")
  parser.add_argument("--roi-anchor", choices=["add", "clean"], default="add",
                      help="add: fake+alpha*hp in ROI (double-perturbs). clean: ROI=clean_content+alpha*hp "
                           "(CycleGAN-faithful: clean Cr + real texture), physics fake kept in non-ROI.")
  parser.add_argument("--nonroi-biggaba-alpha", type=float, default=0.0,
                      help="0=off. REPLACE non-ROI synthetic noise with real BigGABA non-ROI highpass texture, "
                           "per-sample normalized to this std (dose-match). non-ROI = complement of the cr-protect "
                           "ranges. Requires --biggaba-root-real + --cr-protect-ratio>0 (defines ROI). Tests "
                           "'real baseline/noise texture vs synthetic' in the load-bearing non-ROI region.")
  parser.add_argument("--nonroi-biggaba-blend", type=float, default=0.0,
                      help="0=off (use replace/alpha mode). >0=BLEND: non-ROI noise = equal-std mix of "
                           "(1-beta)*synthetic + beta*BigGABA, renormalized to the synthetic noise std "
                           "(keeps total noise constant; isolates 'mixing in BigGABA character'). Requires "
                           "--biggaba-root-real + --cr-protect-ratio>0.")

  # Cr invariance probe
  parser.add_argument("--probe-cr-invariance", action="store_true",
                      help="Run the Cr-singlet integral conservation probe before export.")
  parser.add_argument("--cr-probe-trials", type=int, default=32)
  parser.add_argument("--cr-invariance-max-drift", type=float, default=0.5,
                      help="Abort export if LB+shift drift Cr integral more than this percent (operator-correctness gate).")

  # Prior (engineered) — defaults match PhysicsPriorConfig
  parser.add_argument("--phase0-limit", type=float, default=0.25)
  parser.add_argument("--phase1-limit", type=float, default=0.20)
  parser.add_argument("--shift-limit", type=float, default=4.0)
  parser.add_argument("--gain-limit", type=float, default=0.20)
  parser.add_argument("--lb-sigma-min", type=float, default=0.3)
  parser.add_argument("--lb-sigma-max", type=float, default=8.0)
  parser.add_argument("--baseline-knots", type=int, default=17)
  parser.add_argument("--baseline-scale-min", type=float, default=0.005)
  parser.add_argument("--baseline-scale-max", type=float, default=0.06)
  parser.add_argument("--colored-noise-scale-min", type=float, default=0.005)
  parser.add_argument("--colored-noise-scale-max", type=float, default=0.04)
  parser.add_argument("--white-noise-scale-min", type=float, default=0.005)
  parser.add_argument("--white-noise-scale-max", type=float, default=0.03)

  parser.add_argument("--qpm-ckpt", required=True)
  parser.add_argument("--output-joblib", required=True)
  parser.add_argument("--output-summary", default="")
  parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  args = parser.parse_args()

  device = _device_from_arg(args.device)
  prior = _prior_from_args(args)

  if args.probe_cr_invariance:
    _log("[probe] running Cr invariance probe ...")
    probe = _probe_cr_invariance(
        args.target_spec_len, prior, seed=args.seed,
        n_trials=int(args.cr_probe_trials),
    )
    _log(json.dumps({"cr_invariance_probe": probe}, indent=2))
    if probe["abs_drift_max_pct"] > float(args.cr_invariance_max_drift):
      raise RuntimeError(
          f"Cr invariance probe FAILED: max drift {probe['abs_drift_max_pct']:.3f}% "
          f"> threshold {args.cr_invariance_max_drift:.3f}%. "
          f"Worst case: {probe['worst_case_detail']}. "
          "Consider switching _apply_shift to FID-space phase ramp."
      )
    _log(f"[probe] PASSED (max drift {probe['abs_drift_max_pct']:.3f}%, "
         f"mean {probe['abs_drift_mean_pct']:.3f}%)")

  qpm_bundle = load_qpm_bundle(_resolve_ckpt(args.qpm_ckpt, "qpm_best.pt"), device)
  teacher = qpm_bundle["teacher"]
  physics = qpm_bundle["physics"]
  metabolites = list(qpm_bundle["metabolites"])

  data_cfg = DataConfig(
      sim_path=args.sim_path,
      biggaba_root=args.biggaba_root or "/dev/null",
      benchmark_path="",
      mode=args.mode,
      target_spec_len=args.target_spec_len,
      sim_data="clean",
      val_ratio=0.0,
      val_seed=args.seed,
  )

  _log(f"[export] loading full SIM from {args.sim_path}")
  sim_clean, conc, _ = load_sim_data(data_cfg, normalise=True, force_clean=True)
  if args.num_samples > 0:
    sim_clean = sim_clean[: args.num_samples]
    conc = conc[: args.num_samples]
  _log(f"[export] sim samples={sim_clean.shape[0]}")
  if args.base_sim_data == "clean":
    sim_base = sim_clean.copy()
  else:
    _log(f"[export] loading base SIM ({args.base_sim_data}) from {args.sim_path}")
    sim_base, _, _ = load_sim_data(data_cfg, normalise=True, force_clean=False)
    if args.num_samples > 0:
      sim_base = sim_base[: args.num_samples]
    if sim_base.shape[0] != sim_clean.shape[0]:
      raise RuntimeError(
          f"Base SIM sample count mismatch: clean={sim_clean.shape[0]} base={sim_base.shape[0]}"
      )

  # Build the physics-anchored content (physics-recomputed clean spectrum from conc).
  # We generate from this anchor rather than sim_clean directly, matching the
  # invariant used in flow training (content = physics(quantity_to_param(q))).
  content_full = np.empty_like(sim_clean, dtype=np.float32)
  with torch.no_grad():
    for start in range(0, sim_clean.shape[0], args.batch_size):
      stop = min(start + args.batch_size, sim_clean.shape[0])
      q_batch = to_torch(conc[start:stop], device)
      content_batch = physics(physics.quantity_to_param(q_batch))
      content_full[start:stop] = content_batch.detach().cpu().numpy().astype(np.float32)

  roi_binary_np = roi_mask(args.target_spec_len, invert=False).astype(np.float32).reshape(1, 1, -1)

  # Cr-protect window mask (over spectral axis). Built whenever cr-protect ratio>0 OR a
  # non-ROI BigGABA option is on (the mask defines ROI/non-ROI; lock only applied if ratio>0).
  cr_protect_ratio = float(args.cr_protect_ratio)
  _need_mask = (cr_protect_ratio > 0.0
                or float(args.nonroi_biggaba_alpha) > 0.0
                or float(args.nonroi_biggaba_blend) > 0.0)
  cr_mask = None
  if _need_mask:
    ppm = np.linspace(-4.5, -1.0, args.target_spec_len, dtype=np.float32)
    cr_mask = np.zeros(args.target_spec_len, dtype=bool)
    for rng_str in args.cr_protect_ppm.split(","):
      lo_s, hi_s = rng_str.strip().split(":")
      lo, hi = float(lo_s), float(hi_s)
      cr_mask |= (ppm >= min(lo, hi)) & (ppm <= max(lo, hi))
    _mode_str = f"LOCK ratio={cr_protect_ratio}" if cr_protect_ratio > 0.0 else "MASK-ONLY (no lock; defines non-ROI for blend)"
    _log(f"[export] ROI mask {_mode_str}: ranges='{args.cr_protect_ppm}' ({int(cr_mask.sum())} bins)")

  # BigGABA ROI high-pass injection setup
  roi_hp_alpha = float(args.roi_highpass_alpha)
  biggaba_bank = None
  roi_inject_mask = None
  if roi_hp_alpha > 0.0:
    if not args.biggaba_root_real:
      raise RuntimeError("--roi-highpass-alpha>0 requires --biggaba-root-real")
    # Prefer cr-protect mask (CycleGAN ROI if specified) so cr-protect lock + ROI injection align.
    # Fallback to hardcoded Flow DEFAULT_ROI_WINDOWS for backward compatibility.
    if cr_mask is not None:
      roi_inject_mask = cr_mask.astype(np.float32).reshape(1, 1, -1)
    else:
      ppm = np.linspace(-4.5, -1.0, args.target_spec_len, dtype=np.float32)
      peak = np.zeros(args.target_spec_len, dtype=np.float32)
      for lo, hi in [(-3.2, -2.8), (-3.9, -3.6), (-2.2, -1.8), (-2.4, -2.1)]:
        peak[(ppm >= lo) & (ppm <= hi)] = 1.0
      roi_inject_mask = peak.reshape(1, 1, -1)
    bg_cfg = DataConfig(sim_path=args.sim_path, biggaba_root=args.biggaba_root_real,
                        benchmark_path="", mode=args.mode, target_spec_len=args.target_spec_len,
                        sim_data="clean", val_ratio=0.0, val_seed=args.seed)
    biggaba_bank = load_biggaba_data(bg_cfg)
    if biggaba_bank.shape[0] == 0:
      raise RuntimeError("No BigGABA samples loaded for ROI high-pass injection")
    _log(f"[export] BigGABA ROI high-pass ON: alpha={roi_hp_alpha} kernel={args.roi_highpass_kernel} "
         f"bank={biggaba_bank.shape[0]} roi_bins={int(roi_inject_mask.sum())} "
         f"(mask source: {'cr-protect ranges' if cr_mask is not None else 'hardcoded Flow ROI'})")

  # Non-ROI BigGABA texture injection: replace non-ROI synthetic noise with real BigGABA highpass texture
  nonroi_bg_alpha = float(args.nonroi_biggaba_alpha)
  nonroi_blend = float(args.nonroi_biggaba_blend)
  nonroi_bg_bank = None
  non_roi_mask = None
  if nonroi_bg_alpha > 0.0 or nonroi_blend > 0.0:
    if not args.biggaba_root_real:
      raise RuntimeError("--nonroi-biggaba-alpha>0 requires --biggaba-root-real")
    if cr_mask is None:
      raise RuntimeError("--nonroi-biggaba-alpha requires --cr-protect-ratio>0 with ranges (defines ROI; non-ROI = complement)")
    non_roi_mask = ~cr_mask
    if biggaba_bank is not None:
      nonroi_bg_bank = biggaba_bank
    else:
      bg_cfg2 = DataConfig(sim_path=args.sim_path, biggaba_root=args.biggaba_root_real,
                           benchmark_path="", mode=args.mode, target_spec_len=args.target_spec_len,
                           sim_data="clean", val_ratio=0.0, val_seed=args.seed)
      nonroi_bg_bank = load_biggaba_data(bg_cfg2)
    if nonroi_bg_bank.shape[0] == 0:
      raise RuntimeError("No BigGABA samples loaded for non-ROI injection")
    _mode = f"BLEND beta={nonroi_blend} (equal-std)" if nonroi_blend > 0.0 else f"REPLACE alpha(std)={nonroi_bg_alpha}"
    _log(f"[export] non-ROI BigGABA texture ON: {_mode} "
         f"bank={nonroi_bg_bank.shape[0]} non_roi_bins={int(non_roi_mask.sum())}")

  rng = np.random.default_rng(args.seed)
  torch.manual_seed(args.seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

  fake_batches: list[np.ndarray] = []
  pred_batches: list[np.ndarray] = []
  teacher_mae_batches: list[np.ndarray] = []
  metabolite_abs_error_batches: list[np.ndarray] = []
  roi_l1_batches: list[np.ndarray] = []
  downstream_l1_batches: list[np.ndarray] = []
  score_batches: list[np.ndarray] = []
  theta_records_all: list[dict[str, float]] = []

  n_candidates = max(1, int(args.num_candidates))

  for start in range(0, sim_clean.shape[0], args.batch_size):
    stop = min(start + args.batch_size, sim_clean.shape[0])
    content_batch = content_full[start:stop]
    sim_batch = sim_clean[start:stop]
    conc_batch = conc[start:stop]
    sim_downstream = _magnitude_phase_view(sim_batch)

    best_fake_np: np.ndarray | None = None
    best_pred_np: np.ndarray | None = None
    best_teacher_mae: np.ndarray | None = None
    best_metabolite_abs_error: np.ndarray | None = None
    best_roi_l1: np.ndarray | None = None
    best_downstream_l1: np.ndarray | None = None
    best_score: np.ndarray | None = None
    best_theta: list[dict[str, float]] | None = None

    for _ in range(n_candidates):
      fake_np, _residual_np, theta_records = _sample_theta_batch(content_batch, prior, rng)
      if cr_mask is not None and cr_protect_ratio > 0.0:
        fake_np[:, :, cr_mask] = (
            (1.0 - cr_protect_ratio) * fake_np[:, :, cr_mask]
            + cr_protect_ratio * content_batch[:, :, cr_mask]
        ).astype(np.float32)
      if nonroi_bg_bank is not None:
        bsz = fake_np.shape[0]
        bidx = rng.choice(nonroi_bg_bank.shape[0], size=bsz, replace=True)
        bg_hp_nr = _highpass_np(nonroi_bg_bank[bidx], int(args.roi_highpass_kernel))  # (B,2,L)
        bg_nr = bg_hp_nr[:, :, non_roi_mask]
        if nonroi_blend > 0.0:
          # equal-std blend: (1-b)*synthetic + b*BigGABA, renormalized to the synthetic std
          synth = (fake_np[:, :, non_roi_mask] - content_batch[:, :, non_roi_mask])
          s = synth.std(axis=(1, 2), keepdims=True) + 1e-8
          bg_s = bg_nr / (bg_nr.std(axis=(1, 2), keepdims=True) + 1e-8) * s
          mix = (1.0 - nonroi_blend) * synth + nonroi_blend * bg_s
          mix = mix / (mix.std(axis=(1, 2), keepdims=True) + 1e-8) * s
          fake_np[:, :, non_roi_mask] = (content_batch[:, :, non_roi_mask] + mix).astype(np.float32)
        else:
          seg = bg_nr / (bg_nr.std(axis=(1, 2), keepdims=True) + 1e-8) * nonroi_bg_alpha
          fake_np[:, :, non_roi_mask] = (content_batch[:, :, non_roi_mask] + seg).astype(np.float32)
      if biggaba_bank is not None:
        bsz = fake_np.shape[0]
        bg_idx = rng.choice(biggaba_bank.shape[0], size=bsz, replace=True)
        bg_hp = _highpass_np(biggaba_bank[bg_idx], int(args.roi_highpass_kernel))
        inject = (roi_hp_alpha * bg_hp * roi_inject_mask).astype(np.float32)
        if args.roi_anchor == "clean":
          # CycleGAN-faithful: ROI = clean content + real texture; physics fake outside ROI.
          fake_np = (
              fake_np * (1.0 - roi_inject_mask)
              + (content_batch + inject) * roi_inject_mask
          ).astype(np.float32)
        else:
          fake_np = (fake_np + inject).astype(np.float32)
      with torch.no_grad():
        fake_t = to_torch(fake_np, device)
        pred_q = teacher(fake_t)
      pred_np = pred_q.detach().cpu().numpy().astype(np.float32)
      metabolite_abs_error = np.abs(pred_np - conc_batch).astype(np.float32)
      teacher_mae = np.mean(metabolite_abs_error, axis=1).astype(np.float32)
      roi_l1 = np.mean(np.abs((fake_np - sim_batch) * roi_binary_np), axis=(1, 2)).astype(np.float32)
      downstream_l1 = np.mean(
          np.abs(_magnitude_phase_view(fake_np) - sim_downstream),
          axis=(1, 2),
      ).astype(np.float32)

      teacher_scale = float(np.mean(teacher_mae)) if float(np.mean(teacher_mae)) > 0 else 1.0
      roi_scale = float(np.mean(roi_l1)) if float(np.mean(roi_l1)) > 0 else 1.0
      ds_scale = float(np.mean(downstream_l1)) if float(np.mean(downstream_l1)) > 0 else 1.0
      score = (
          teacher_mae / teacher_scale
          + float(args.score_roi_weight) * (roi_l1 / roi_scale)
          + float(args.score_downstream_weight) * (downstream_l1 / ds_scale)
      ).astype(np.float32)

      if best_score is None:
        best_fake_np = fake_np
        best_pred_np = pred_np
        best_teacher_mae = teacher_mae
        best_metabolite_abs_error = metabolite_abs_error
        best_roi_l1 = roi_l1
        best_downstream_l1 = downstream_l1
        best_score = score
        best_theta = list(theta_records)
        continue
      better = score < best_score
      if np.any(better):
        assert best_fake_np is not None and best_pred_np is not None
        assert best_metabolite_abs_error is not None and best_teacher_mae is not None
        assert best_roi_l1 is not None and best_downstream_l1 is not None
        assert best_theta is not None
        best_fake_np[better] = fake_np[better]
        best_pred_np[better] = pred_np[better]
        best_metabolite_abs_error[better] = metabolite_abs_error[better]
        best_teacher_mae[better] = teacher_mae[better]
        best_roi_l1[better] = roi_l1[better]
        best_downstream_l1[better] = downstream_l1[better]
        best_score[better] = score[better]
        for i, flag in enumerate(better):
          if bool(flag):
            best_theta[i] = theta_records[i]

    assert best_fake_np is not None and best_pred_np is not None
    assert best_metabolite_abs_error is not None and best_teacher_mae is not None
    assert best_roi_l1 is not None and best_downstream_l1 is not None
    assert best_score is not None and best_theta is not None
    fake_batches.append(best_fake_np)
    pred_batches.append(best_pred_np)
    metabolite_abs_error_batches.append(best_metabolite_abs_error)
    teacher_mae_batches.append(best_teacher_mae)
    roi_l1_batches.append(best_roi_l1)
    downstream_l1_batches.append(best_downstream_l1)
    score_batches.append(best_score)
    theta_records_all.extend(best_theta)

  fake_full = np.concatenate(fake_batches, axis=0)
  pred_full = np.concatenate(pred_batches, axis=0)
  metabolite_abs_error_full = np.concatenate(metabolite_abs_error_batches, axis=0)
  teacher_mae_full = np.concatenate(teacher_mae_batches, axis=0)
  roi_l1_full = np.concatenate(roi_l1_batches, axis=0)
  downstream_l1_full = np.concatenate(downstream_l1_batches, axis=0)
  score_full = np.concatenate(score_batches, axis=0)

  eligible = np.ones(fake_full.shape[0], dtype=bool)
  if args.max_teacher_mae > 0:
    eligible &= teacher_mae_full <= float(args.max_teacher_mae)
  if args.max_roi_l1 > 0:
    eligible &= roi_l1_full <= float(args.max_roi_l1)
  if args.max_downstream_l1 > 0:
    eligible &= downstream_l1_full <= float(args.max_downstream_l1)

  target_count = int(round(float(np.clip(args.keep_ratio, 0.0, 1.0)) * fake_full.shape[0]))
  target_count = max(0, min(target_count, int(fake_full.shape[0])))
  selected = np.zeros(fake_full.shape[0], dtype=bool)
  if target_count > 0:
    candidate_idx = np.flatnonzero(eligible)
    effective_target_count = min(target_count, int(candidate_idx.shape[0]))
    if effective_target_count > 0:
      ranked = candidate_idx[np.argsort(score_full[candidate_idx], kind="stable")]
      selected[ranked[:effective_target_count]] = True

  mixed_full = sim_base.copy()
  mixed_full[selected] = fake_full[selected]
  lane_key = "edit_on" if args.mode == "on" else "edit_off"
  legacy_joblib = {lane_key: mixed_full[:, None, :, :]}

  out_path = Path(args.output_joblib)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  joblib.dump(legacy_joblib, out_path)
  _log(f"[export] wrote gan_path joblib to {out_path}")

  # Aggregate θ statistics for diagnostics.
  theta_stats: dict[str, dict[str, float]] = {}
  for key in [
      "line_broadening_sigma_max",
      "baseline_scale",
      "colored_noise_scale",
      "white_noise_scale",
  ]:
    values = np.asarray([rec[key] for rec in theta_records_all], dtype=np.float32)
    theta_stats[key] = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }

  summary = {
      "mode": args.mode,
      "sim_path": args.sim_path,
      "num_samples": int(fake_full.shape[0]),
      "base_sim_data": args.base_sim_data,
      "joblib_key": lane_key,
      "joblib_shape": list(legacy_joblib[lane_key].shape),
      "num_candidates": int(n_candidates),
      "keep_ratio": float(np.clip(args.keep_ratio, 0.0, 1.0)),
      "selected_count": int(np.sum(selected)),
      "selected_fraction": float(np.mean(selected.astype(np.float32))),
      "prior": {
          "phase0_limit": float(prior.phase0_limit),
          "phase1_limit": float(prior.phase1_limit),
          "shift_limit": float(prior.shift_limit),
          "gain_limit": float(prior.gain_limit),
          "line_broadening_sigma_min": float(prior.line_broadening_sigma_min),
          "line_broadening_sigma_max": float(prior.line_broadening_sigma_max),
          "baseline_knots": int(prior.baseline_knots),
          "baseline_scale_range": [float(prior.baseline_scale_min), float(prior.baseline_scale_max)],
          "colored_noise_scale_range": [
              float(prior.colored_noise_scale_min), float(prior.colored_noise_scale_max),
          ],
          "white_noise_scale_range": [
              float(prior.white_noise_scale_min), float(prior.white_noise_scale_max),
          ],
      },
      "theta_realized_stats": theta_stats,
      "filters": {
          "max_teacher_mae": float(args.max_teacher_mae),
          "max_roi_l1": float(args.max_roi_l1),
          "max_downstream_l1": float(args.max_downstream_l1),
      },
      "score_weights": {
          "roi": float(args.score_roi_weight),
          "downstream": float(args.score_downstream_weight),
      },
      "teacher_concentration_all": concentration_summary(
          conc[: pred_full.shape[0]], pred_full, metabolites
      ),
      "selection_metrics": {
          "teacher_mae": _metric_summary(teacher_mae_full, selected),
          "metabolite_abs_error": {
              met: _metric_summary(metabolite_abs_error_full[:, idx], selected)
              for idx, met in enumerate(metabolites)
          },
          "roi_l1": _metric_summary(roi_l1_full, selected),
          "downstream_l1": _metric_summary(downstream_l1_full, selected),
      },
  }

  summary_path = Path(args.output_summary) if args.output_summary else out_path.with_suffix(".summary.json")
  summary_path.write_text(json.dumps(summary, indent=2))
  _log(f"[export] wrote summary to {summary_path}")
  print(json.dumps({k: v for k, v in summary.items() if k != "selection_metrics"}, indent=2))


if __name__ == "__main__":
  main()
