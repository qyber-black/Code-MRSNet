# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Export full-dataset flow generations in the legacy joblib format used by MRSNet --gan_path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

from models.flow.config import DataConfig
from models.flow.data import build_style_view, load_biggaba_data, load_sim_data, roi_mask, to_torch
from models.flow.io import load_content_ae_bundle, load_flow_bundle, load_qpm_bundle
from models.flow.losses import apply_residual_roi_gate, apply_residual_tanh_clamp
from models.flow.metrics import concentration_summary
from models.flow.models import FlowCondition, sample_rectified_flow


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


def _combined_score(
    teacher_mae: np.ndarray,
    roi_l1: np.ndarray,
    downstream_l1: np.ndarray,
    flat_baseline_rms: np.ndarray | None = None,
    boundary_step_rms: np.ndarray | None = None,
    *,
    roi_weight: float,
    downstream_weight: float,
    flat_baseline_weight: float = 0.0,
    boundary_weight: float = 0.0,
) -> np.ndarray:
  teacher_scale = float(np.mean(teacher_mae)) if float(np.mean(teacher_mae)) > 0 else 1.0
  roi_scale = float(np.mean(roi_l1)) if float(np.mean(roi_l1)) > 0 else 1.0
  downstream_scale = float(np.mean(downstream_l1)) if float(np.mean(downstream_l1)) > 0 else 1.0
  score = (
      (teacher_mae / teacher_scale)
      + (float(roi_weight) * (roi_l1 / roi_scale))
      + (float(downstream_weight) * (downstream_l1 / downstream_scale))
  )
  if flat_baseline_rms is not None and flat_baseline_weight > 0.0:
    flat_scale = float(np.mean(flat_baseline_rms)) if float(np.mean(flat_baseline_rms)) > 0 else 1.0
    score = score + (float(flat_baseline_weight) * (flat_baseline_rms / flat_scale))
  if boundary_step_rms is not None and boundary_weight > 0.0:
    boundary_scale = float(np.mean(boundary_step_rms)) if float(np.mean(boundary_step_rms)) > 0 else 1.0
    score = score + (float(boundary_weight) * (boundary_step_rms / boundary_scale))
  return score


def _magnitude_phase_view(x: np.ndarray) -> np.ndarray:
  real = np.asarray(x[:, 0, :], dtype=np.float32)
  imag = np.asarray(x[:, 1, :], dtype=np.float32)
  mag = np.sqrt(np.maximum(real**2 + imag**2, 0.0)).astype(np.float32)
  mag_scale = np.maximum(np.max(mag, axis=1, keepdims=True), 1e-8).astype(np.float32)
  mag = (mag / mag_scale).astype(np.float32)
  phase = ((np.arctan2(imag, real).astype(np.float32) / np.float32(np.pi)) + 1.0) / 2.0
  return np.stack([mag, phase.astype(np.float32)], axis=1).astype(np.float32)


def _hard_case_info(
    conc: np.ndarray,
    metabolites: list[str],
    hard_metabolites: list[str],
    *,
    min_score: float,
    top_quantile: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
  if len(hard_metabolites) == 0:
    mask = np.ones(conc.shape[0], dtype=bool)
    score = np.zeros(conc.shape[0], dtype=np.float32)
    return mask, score, {
        "enabled": False,
        "metabolites": [],
        "min_score": float(min_score),
        "top_quantile": float(top_quantile),
        "hard_count": int(mask.sum()),
    }
  missing = [name for name in hard_metabolites if name not in metabolites]
  if missing:
    raise RuntimeError(f"Unknown hard-case metabolites: {missing}; available={metabolites}")
  idx = [metabolites.index(name) for name in hard_metabolites]
  score = np.sum(conc[:, idx], axis=1).astype(np.float32)
  mask = np.ones(conc.shape[0], dtype=bool)
  if float(min_score) > 0.0:
    mask &= score >= float(min_score)
  quantile_value = None
  q = float(top_quantile)
  if 0.0 < q < 1.0:
    quantile_value = float(np.quantile(score, q))
    mask &= score >= quantile_value
  return mask, score, {
      "enabled": True,
      "metabolites": list(hard_metabolites),
      "min_score": float(min_score),
      "top_quantile": float(top_quantile),
      "quantile_value": quantile_value,
      "score_mean": float(np.mean(score)),
      "score_std": float(np.std(score)),
      "hard_count": int(mask.sum()),
  }


def _parse_ppm_ranges(items: list[str]) -> list[tuple[float, float]]:
  ranges: list[tuple[float, float]] = []
  for raw in items:
    item = raw.strip()
    if not item:
      continue
    if ":" in item:
      lo_s, hi_s = item.split(":", 1)
    elif "-" in item[1:]:
      split_at = item[1:].find("-") + 1
      lo_s, hi_s = item[:split_at], item[split_at + 1 :]
    else:
      raise RuntimeError(f"Invalid ppm range {raw!r}; expected LO:HI, e.g. -3.08:-2.98")
    lo = float(lo_s.strip())
    hi = float(hi_s.strip())
    if lo > 0.0 and hi > 0.0:
      lo, hi = -lo, -hi
    ranges.append((min(lo, hi), max(lo, hi)))
  return ranges


def _parse_metabolite_thresholds(items: list[str], metabolites: list[str]) -> dict[str, float]:
  thresholds: dict[str, float] = {}
  for raw in items:
    if "=" not in raw:
      raise RuntimeError(
          f"Invalid metabolite threshold {raw!r}; expected NAME=VALUE, e.g. Gln=0.08"
      )
    name, value = raw.split("=", 1)
    name = name.strip()
    if name not in metabolites:
      raise RuntimeError(f"Unknown metabolite {name!r}; available={metabolites}")
    try:
      parsed = float(value)
    except ValueError as exc:
      raise RuntimeError(f"Invalid threshold value in {raw!r}") from exc
    if parsed <= 0.0:
      raise RuntimeError(f"Threshold for {name!r} must be > 0, got {parsed}")
    thresholds[name] = parsed
  return thresholds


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
      "rejected_quantiles": (
          {str(q): float(np.quantile(rejected_values, q)) for q in quantiles}
          if rejected_values.size
          else None
      ),
  }


def _apply_roi_taper(mask: np.ndarray, taper_bins: int) -> np.ndarray:
  if taper_bins <= 0:
    return mask.astype(np.float32, copy=False)
  radius = int(taper_bins)
  kernel = np.ones((2 * radius) + 1, dtype=np.float32)
  kernel /= np.sum(kernel)
  tapered = np.convolve(mask.astype(np.float32), kernel, mode="same")
  return np.clip(tapered, 0.0, 1.0).astype(np.float32)


def _artifact_metrics(
    fake: np.ndarray,
    reference: np.ndarray,
    nonroi_mask: np.ndarray,
    boundary_segments: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
  residual = np.asarray(fake, dtype=np.float32) - np.asarray(reference, dtype=np.float32)
  kernel = np.ones(49, dtype=np.float32) / np.float32(49.0)
  flat = residual.reshape(-1, residual.shape[-1])
  smooth = np.empty_like(flat, dtype=np.float32)
  pad = kernel.shape[0] // 2
  for idx in range(flat.shape[0]):
    smooth[idx] = np.convolve(np.pad(flat[idx], (pad, pad), mode="reflect"), kernel, mode="valid")
  smooth = smooth.reshape(residual.shape)
  flat_rms = np.sqrt(np.mean(np.square(smooth[..., nonroi_mask]), axis=(1, 2))).astype(np.float32)
  jumps = []
  width = 6
  for start, stop in boundary_segments:
    if start - width >= 0 and start + width <= residual.shape[-1]:
      outside = residual[..., start - width : start]
      inside = residual[..., start : start + width]
      jumps.append(np.mean(inside, axis=-1) - np.mean(outside, axis=-1))
    if stop - width + 1 >= 0 and stop + width + 1 <= residual.shape[-1]:
      inside = residual[..., stop - width + 1 : stop + 1]
      outside = residual[..., stop + 1 : stop + width + 1]
      jumps.append(np.mean(outside, axis=-1) - np.mean(inside, axis=-1))
  if not jumps:
    boundary_rms = np.zeros(fake.shape[0], dtype=np.float32)
  else:
    jump_arr = np.stack(jumps, axis=0)
    boundary_rms = np.sqrt(np.mean(np.square(jump_arr), axis=(0, 2))).astype(np.float32)
  return flat_rms, boundary_rms


def _highpass_torch(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
  pad = int(kernel_size) // 2
  smooth = F.avg_pool1d(
      F.pad(x, (pad, pad), mode="reflect"),
      kernel_size=int(kernel_size),
      stride=1,
  )
  return x - smooth


def main() -> None:
  parser = argparse.ArgumentParser(description="Export flow generations for MRSNet --gan_path training")
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--biggaba-root", required=True)
  parser.add_argument("--mode", choices=["on", "off"], default="off")
  parser.add_argument("--target-spec-len", type=int, default=2048)
  parser.add_argument("--sampling-steps", type=int, default=1)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--num-candidates", type=int, default=1)
  parser.add_argument("--style-bank-limit", type=int, default=0)
  parser.add_argument("--num-samples", type=int, default=0)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument(
      "--hard-metabolites",
      nargs="*",
      default=[],
      help="Only replace samples considered hard cases based on the sum of these metabolite concentrations.",
  )
  parser.add_argument(
      "--hard-min-score",
      type=float,
      default=0.0,
      help="Optional minimum summed hard-case metabolite concentration. 0 disables.",
  )
  parser.add_argument(
      "--hard-top-quantile",
      type=float,
      default=0.0,
      help="Optional quantile over the hard-case score; e.g. 0.75 keeps only the top 25%% hardest samples.",
  )
  parser.add_argument(
      "--preserve-roi",
      action="store_true",
      help="Keep metabolite ROI exactly from the original SIM and apply flow only outside the ROI.",
  )
  parser.add_argument(
      "--preserve-roi-source",
      choices=["clean", "base"],
      default="clean",
      help="When --preserve-roi is set, choose whether the ROI is copied from clean SIM or the export base SIM.",
  )
  parser.add_argument(
      "--keep-ratio",
      type=float,
      default=1.0,
      help="Fraction of samples to replace with flow outputs; remaining samples stay as the chosen base SIM.",
  )
  parser.add_argument(
      "--base-sim-data",
      choices=["noisy", "clean"],
      default="noisy",
      help="Background SIM to keep for unselected samples before writing selected flow replacements.",
  )
  parser.add_argument(
      "--max-teacher-mae",
      type=float,
      default=0.0,
      help="Optional hard filter on per-sample teacher concentration MAE; 0 disables.",
  )
  parser.add_argument(
      "--max-metabolite-abs-error",
      nargs="*",
      default=[],
      help=(
          "Optional per-metabolite teacher absolute-error filters, e.g. Gln=0.08. "
          "Samples exceeding any named threshold are not eligible for replacement."
      ),
  )
  parser.add_argument(
      "--max-roi-l1",
      type=float,
      default=0.0,
      help="Optional hard filter on per-sample ROI L1 drift between original SIM and fake; 0 disables.",
  )
  parser.add_argument(
      "--max-downstream-l1",
      type=float,
      default=0.0,
      help="Optional hard filter on per-sample magnitude-phase L1 drift between original SIM and fake; 0 disables.",
  )
  parser.add_argument("--max-flat-baseline-rms", type=float, default=0.0)
  parser.add_argument("--max-boundary-step-rms", type=float, default=0.0)
  parser.add_argument(
      "--score-roi-weight",
      type=float,
      default=1.0,
      help="Relative weight of ROI drift in candidate and subset selection.",
  )
  parser.add_argument(
      "--score-downstream-weight",
      type=float,
      default=1.0,
      help="Relative weight of magnitude-phase drift in candidate and subset selection.",
  )
  parser.add_argument("--score-flat-baseline-weight", type=float, default=0.0)
  parser.add_argument("--score-boundary-weight", type=float, default=0.0)
  parser.add_argument(
      "--balance-metabolites",
      nargs="*",
      default=[],
      help=(
          "Optional concentration-distribution balancing over selected samples. "
          "Use metabolite names, e.g. --balance-metabolites Cr Gln."
      ),
  )
  parser.add_argument(
      "--balance-bins",
      type=int,
      default=0,
      help="Number of equal-width concentration bins per balance metabolite. 0 disables balancing.",
  )
  parser.add_argument(
      "--style-conditioning",
      choices=["real", "zero", "centered"],
      default="real",
      help="Conditioning style token used by the flow: real BigGABA token, zero token, or batch-centered token.",
  )
  parser.add_argument(
      "--style-residual-source",
      choices=["none", "biggaba_highpass"],
      default="none",
      help="Optional export-time physical residual injection source. Default preserves legacy flow output.",
  )
  parser.add_argument(
      "--style-alpha",
      type=float,
      default=0.0,
      help="Scale for --style-residual-source residual injection.",
  )
  parser.add_argument(
      "--style-highpass-kernel",
      type=int,
      default=33,
      help="Odd smoothing kernel used to compute BigGABA high-pass residuals.",
  )
  parser.add_argument(
      "--style-residual-mask",
      choices=["roi", "nonroi", "full"],
      default="roi",
      help="Where to inject the style residual. roi uses anchor + alpha*noise in ROI and keeps flow elsewhere.",
  )
  parser.add_argument(
      "--style-anchor",
      choices=["clean", "base", "fake"],
      default="clean",
      help="Anchor used for ROI style injection before adding high-pass noise.",
  )
  parser.add_argument(
      "--style-nonroi-source",
      choices=["fake", "base", "clean"],
      default="fake",
      help="Non-ROI source when --style-residual-mask roi is active; default keeps legacy fake non-ROI.",
  )
  parser.add_argument(
      "--style-exclude-ppm-ranges",
      nargs="*",
      default=[],
      help=(
          "Optional ppm ranges excluded from ROI style residual injection, e.g. -3.08:-2.98. "
          "Excluded ROI bins keep the style anchor. Only applies with --style-residual-mask roi."
      ),
  )
  parser.add_argument(
      "--residual-roi-attenuation-override",
      type=float,
      default=-1.0,
      help="Override checkpoint residual ROI attenuation for export only. Negative keeps checkpoint value.",
  )
  parser.add_argument(
      "--roi-taper-bins",
      type=int,
      default=0,
      help="Use a soft ROI mask with this many taper bins at ROI boundaries during export gating.",
  )
  parser.add_argument("--qpm-ckpt", required=True)
  parser.add_argument("--ae-ckpt", required=True)
  parser.add_argument("--flow-ckpt", required=True)
  parser.add_argument("--output-joblib", required=True)
  parser.add_argument("--output-summary", default="")
  parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  args = parser.parse_args()

  device = _device_from_arg(args.device)
  qpm_bundle = load_qpm_bundle(_resolve_ckpt(args.qpm_ckpt, "qpm_best.pt"), device)
  ae_bundle = load_content_ae_bundle(_resolve_ckpt(args.ae_ckpt, "content_ae_best.pt"), device)
  flow_bundle = load_flow_bundle(_resolve_ckpt(args.flow_ckpt, "flow_best.pt"), device)

  teacher = qpm_bundle["teacher"]
  physics = qpm_bundle["physics"]
  content_ae = ae_bundle["model"]
  residual_decoder = flow_bundle["residual_decoder"]
  style_encoder = flow_bundle["style_encoder"]
  flow = flow_bundle["flow"]
  metabolites = list(qpm_bundle["metabolites"])
  metabolite_thresholds = _parse_metabolite_thresholds(list(args.max_metabolite_abs_error), metabolites)
  balance_metabolites = list(args.balance_metabolites)
  missing_balance = [name for name in balance_metabolites if name not in metabolites]
  if missing_balance:
    raise RuntimeError(f"Unknown balance metabolites: {missing_balance}; available={metabolites}")
  balance_indices = [metabolites.index(name) for name in balance_metabolites]
  style_exclude_ppm_ranges = _parse_ppm_ranges(list(args.style_exclude_ppm_ranges))
  style_residual_enabled = args.style_residual_source != "none" and float(args.style_alpha) != 0.0
  if style_residual_enabled:
    if int(args.style_highpass_kernel) < 3 or int(args.style_highpass_kernel) % 2 == 0:
      raise RuntimeError("--style-highpass-kernel must be an odd integer >= 3")
    if float(args.style_alpha) < 0.0:
      raise RuntimeError("--style-alpha must be >= 0")
  residual_tanh_ratio = float(flow_bundle["cfg"].get("residual_tanh_ratio", 0.0))
  residual_roi_attenuation = float(flow_bundle["cfg"].get("residual_roi_attenuation", 1.0))
  if args.residual_roi_attenuation_override >= 0.0:
    residual_roi_attenuation = float(args.residual_roi_attenuation_override)

  peak_mask = np.zeros(args.target_spec_len, dtype=np.float32)
  ppm = np.linspace(-4.5, -1.0, args.target_spec_len, dtype=np.float32)
  for lo, hi in {
      "gaba_cr_3ppm": (-3.2, -2.8),
      "glx_3p75ppm": (-3.9, -3.6),
      "naa_2ppm": (-2.2, -1.8),
      "glu_gln_2p25ppm": (-2.4, -2.1),
  }.values():
    left = min(float(lo), float(hi))
    right = max(float(lo), float(hi))
    peak_mask[(ppm >= left) & (ppm <= right)] = 1.0
  peak_mask = _apply_roi_taper(peak_mask, int(args.roi_taper_bins))
  hard_peak_mask = peak_mask > 0.0
  hard_peak_idx = np.flatnonzero(hard_peak_mask)
  boundary_segments: list[tuple[int, int]] = []
  if hard_peak_idx.size:
    cuts = np.where(np.diff(hard_peak_idx) > 1)[0]
    starts = np.r_[hard_peak_idx[0], hard_peak_idx[cuts + 1]]
    stops = np.r_[hard_peak_idx[cuts], hard_peak_idx[-1]]
    boundary_segments = list(zip(starts.tolist(), stops.tolist()))
  peak_binary = torch.from_numpy(peak_mask).to(device=device, dtype=torch.float32).view(1, 1, -1)
  style_exclude_mask = np.zeros(args.target_spec_len, dtype=np.float32)
  for lo, hi in style_exclude_ppm_ranges:
    style_exclude_mask[(ppm >= lo) & (ppm <= hi)] = 1.0
  style_inject_mask = peak_mask * (1.0 - style_exclude_mask)
  style_inject_binary = torch.from_numpy(style_inject_mask.astype(np.float32)).to(
      device=device, dtype=torch.float32
  ).view(1, 1, -1)
  nonpeak_binary = 1.0 - peak_binary
  roi_binary_np = roi_mask(args.target_spec_len, invert=False).astype(np.float32).reshape(1, 1, -1)
  nonroi_np = roi_mask(args.target_spec_len, invert=True).astype(bool)

  data_cfg = DataConfig(
      sim_path=args.sim_path,
      biggaba_root=args.biggaba_root,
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

  _log(f"[export] loading BigGABA style bank from {args.biggaba_root}")
  style_bank = load_biggaba_data(data_cfg)
  if args.style_bank_limit > 0 and style_bank.shape[0] > args.style_bank_limit:
    style_bank = style_bank[: args.style_bank_limit]
  if style_bank.shape[0] == 0:
    raise RuntimeError("No BigGABA samples available for style bank")
  _log(f"[export] style bank samples={style_bank.shape[0]}")
  hard_mask, hard_score, hard_info = _hard_case_info(
      conc,
      metabolites,
      list(args.hard_metabolites),
      min_score=float(args.hard_min_score),
      top_quantile=float(args.hard_top_quantile),
  )
  if hard_info["enabled"]:
    _log(
        "[export] hard-case filter "
        f"metabolites={hard_info['metabolites']} hard_count={hard_info['hard_count']}"
    )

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
  flat_baseline_rms_batches: list[np.ndarray] = []
  boundary_step_rms_batches: list[np.ndarray] = []

  for start in range(0, sim_clean.shape[0], args.batch_size):
    stop = min(start + args.batch_size, sim_clean.shape[0])
    sim_batch = sim_clean[start:stop]
    base_batch = sim_base[start:stop]
    conc_batch = conc[start:stop]
    sim_batch_t = to_torch(sim_batch, device)
    base_batch_t = to_torch(base_batch, device)
    q_batch = to_torch(conc_batch, device)
    with torch.no_grad():
      content = physics(physics.quantity_to_param(q_batch))
      z_c = content_ae.encoder(content)
      base_content = content_ae.decoder(z_c)
    sim_downstream = _magnitude_phase_view(sim_batch)
    best_fake_np: np.ndarray | None = None
    best_pred_np: np.ndarray | None = None
    best_teacher_mae: np.ndarray | None = None
    best_metabolite_abs_error: np.ndarray | None = None
    best_roi_l1: np.ndarray | None = None
    best_downstream_l1: np.ndarray | None = None
    best_flat_baseline_rms: np.ndarray | None = None
    best_boundary_step_rms: np.ndarray | None = None
    best_score: np.ndarray | None = None
    for _ in range(max(1, int(args.num_candidates))):
      style_idx = rng.choice(style_bank.shape[0], size=stop - start, replace=True)
      style_np = style_bank[style_idx]
      with torch.no_grad():
        style_view = to_torch(build_style_view(style_np), device)
        style = style_encoder(style_view)
        if args.style_conditioning == "zero":
          style = torch.zeros_like(style)
        elif args.style_conditioning == "centered" and style.shape[0] > 1:
          style = style - style.mean(dim=0, keepdim=True)
        cond = FlowCondition(z_content=z_c, concentrations=q_batch, style=style)
        z_r = sample_rectified_flow(flow, cond, steps=args.sampling_steps, device=device)
        r_hat = residual_decoder(z_r, z_c)
        r_hat = apply_residual_tanh_clamp(r_hat, base_content, ratio=residual_tanh_ratio)
        r_hat = apply_residual_roi_gate(r_hat, peak_binary, attenuation=residual_roi_attenuation)
        fake = base_content + r_hat
        if args.preserve_roi:
          roi_source = base_batch_t if args.preserve_roi_source == "base" else sim_batch_t
          fake = (roi_source * peak_binary) + (fake * nonpeak_binary)
        if style_residual_enabled:
          noise = _highpass_torch(
              to_torch(style_np, device),
              int(args.style_highpass_kernel),
          )
          alpha = float(args.style_alpha)
          if args.style_residual_mask == "roi":
            if args.style_anchor == "base":
              anchor = base_batch_t
            elif args.style_anchor == "fake":
              anchor = fake
            else:
              anchor = sim_batch_t
            if args.style_nonroi_source == "base":
              nonroi_source = base_batch_t
            elif args.style_nonroi_source == "clean":
              nonroi_source = sim_batch_t
            else:
              nonroi_source = fake
            fake = (anchor * peak_binary) + (alpha * noise * style_inject_binary) + (
                nonroi_source * nonpeak_binary
            )
          elif args.style_residual_mask == "nonroi":
            fake = fake + (alpha * noise * nonpeak_binary)
          else:
            fake = fake + (alpha * noise)
        pred_q = teacher(fake)
      fake_np = fake.detach().cpu().numpy().astype(np.float32)
      pred_np = pred_q.detach().cpu().numpy().astype(np.float32)
      metabolite_abs_error = np.abs(pred_np - conc_batch).astype(np.float32)
      teacher_mae = np.mean(np.abs(pred_np - conc_batch), axis=1).astype(np.float32)
      roi_l1 = np.mean(np.abs((fake_np - sim_batch) * roi_binary_np), axis=(1, 2)).astype(np.float32)
      downstream_l1 = np.mean(
          np.abs(_magnitude_phase_view(fake_np) - sim_downstream),
          axis=(1, 2),
      ).astype(np.float32)
      flat_baseline_rms, boundary_step_rms = _artifact_metrics(
          fake_np,
          sim_batch,
          nonroi_np,
          boundary_segments,
      )
      score = _combined_score(
          teacher_mae,
          roi_l1,
          downstream_l1,
          flat_baseline_rms,
          boundary_step_rms,
          roi_weight=float(args.score_roi_weight),
          downstream_weight=float(args.score_downstream_weight),
          flat_baseline_weight=float(args.score_flat_baseline_weight),
          boundary_weight=float(args.score_boundary_weight),
      ).astype(np.float32)
      if best_score is None:
        best_fake_np = fake_np
        best_pred_np = pred_np
        best_metabolite_abs_error = metabolite_abs_error
        best_teacher_mae = teacher_mae
        best_roi_l1 = roi_l1
        best_downstream_l1 = downstream_l1
        best_flat_baseline_rms = flat_baseline_rms
        best_boundary_step_rms = boundary_step_rms
        best_score = score
        continue
      better = score < best_score
      if np.any(better):
        assert best_fake_np is not None and best_pred_np is not None
        assert best_metabolite_abs_error is not None
        assert best_teacher_mae is not None and best_roi_l1 is not None and best_downstream_l1 is not None
        assert best_flat_baseline_rms is not None and best_boundary_step_rms is not None
        best_fake_np[better] = fake_np[better]
        best_pred_np[better] = pred_np[better]
        best_metabolite_abs_error[better] = metabolite_abs_error[better]
        best_teacher_mae[better] = teacher_mae[better]
        best_roi_l1[better] = roi_l1[better]
        best_downstream_l1[better] = downstream_l1[better]
        best_flat_baseline_rms[better] = flat_baseline_rms[better]
        best_boundary_step_rms[better] = boundary_step_rms[better]
        best_score[better] = score[better]
    assert best_fake_np is not None and best_pred_np is not None
    assert best_metabolite_abs_error is not None
    assert best_teacher_mae is not None and best_roi_l1 is not None and best_downstream_l1 is not None
    assert best_flat_baseline_rms is not None and best_boundary_step_rms is not None
    fake_batches.append(best_fake_np)
    pred_batches.append(best_pred_np)
    metabolite_abs_error_batches.append(best_metabolite_abs_error)
    teacher_mae_batches.append(best_teacher_mae)
    roi_l1_batches.append(best_roi_l1)
    downstream_l1_batches.append(best_downstream_l1)
    flat_baseline_rms_batches.append(best_flat_baseline_rms)
    boundary_step_rms_batches.append(best_boundary_step_rms)

  fake_full = np.concatenate(fake_batches, axis=0)
  pred_full = np.concatenate(pred_batches, axis=0)
  metabolite_abs_error_full = np.concatenate(metabolite_abs_error_batches, axis=0)
  teacher_mae_full = np.concatenate(teacher_mae_batches, axis=0)
  roi_l1_full = np.concatenate(roi_l1_batches, axis=0)
  downstream_l1_full = np.concatenate(downstream_l1_batches, axis=0)
  flat_baseline_rms_full = np.concatenate(flat_baseline_rms_batches, axis=0)
  boundary_step_rms_full = np.concatenate(boundary_step_rms_batches, axis=0)
  target_count = int(round(float(np.clip(args.keep_ratio, 0.0, 1.0)) * fake_full.shape[0]))
  target_count = max(0, min(target_count, int(fake_full.shape[0])))
  eligible = np.ones(fake_full.shape[0], dtype=bool)
  if args.max_teacher_mae > 0:
    eligible &= teacher_mae_full <= float(args.max_teacher_mae)
  for name, threshold in metabolite_thresholds.items():
    eligible &= metabolite_abs_error_full[:, metabolites.index(name)] <= float(threshold)
  if args.max_roi_l1 > 0:
    eligible &= roi_l1_full <= float(args.max_roi_l1)
  if args.max_downstream_l1 > 0:
    eligible &= downstream_l1_full <= float(args.max_downstream_l1)
  if args.max_flat_baseline_rms > 0:
    eligible &= flat_baseline_rms_full <= float(args.max_flat_baseline_rms)
  if args.max_boundary_step_rms > 0:
    eligible &= boundary_step_rms_full <= float(args.max_boundary_step_rms)
  score = _combined_score(
      teacher_mae_full,
      roi_l1_full,
      downstream_l1_full,
      flat_baseline_rms_full,
      boundary_step_rms_full,
      roi_weight=float(args.score_roi_weight),
      downstream_weight=float(args.score_downstream_weight),
      flat_baseline_weight=float(args.score_flat_baseline_weight),
      boundary_weight=float(args.score_boundary_weight),
  )
  selected = np.zeros(fake_full.shape[0], dtype=bool)
  balance_info: dict[str, object] = {
      "enabled": bool(balance_indices and int(args.balance_bins) > 1),
      "metabolites": balance_metabolites,
      "bins": int(args.balance_bins),
  }
  if target_count > 0:
    candidate_pool = eligible & hard_mask
    candidate_idx = np.flatnonzero(candidate_pool)
    if candidate_idx.shape[0] == 0 and not bool(hard_info["enabled"]):
      candidate_idx = np.flatnonzero(eligible)
    effective_target_count = min(target_count, int(candidate_idx.shape[0]))
    if effective_target_count <= 0:
      effective_target_count = 0
    if effective_target_count > 0:
      ranked = candidate_idx[np.argsort(score[candidate_idx], kind="stable")]
      if balance_indices and int(args.balance_bins) > 1:
        bins = int(args.balance_bins)
        balance_values = np.clip(conc[:, balance_indices], 0.0, 1.0 - 1e-7)
        bin_ids = np.floor(balance_values * float(bins)).astype(np.int64)
        powers = (bins ** np.arange(len(balance_indices), dtype=np.int64)).reshape(1, -1)
        codes = np.sum(bin_ids * powers, axis=1)
        unique_codes, counts = np.unique(codes, return_counts=True)
        raw = counts.astype(np.float64) / float(np.sum(counts)) * float(effective_target_count)
        quotas = np.floor(raw).astype(np.int64)
        remaining_quota = int(effective_target_count - int(np.sum(quotas)))
        if remaining_quota > 0:
          order = np.argsort(-(raw - quotas), kind="stable")
          quotas[order[:remaining_quota]] += 1
        quota_by_code = {int(code): int(q) for code, q in zip(unique_codes, quotas)}
        chosen: list[int] = []
        chosen_set: set[int] = set()
        for code in unique_codes:
          q = quota_by_code.get(int(code), 0)
          if q <= 0:
            continue
          in_bin = ranked[codes[ranked] == int(code)]
          take = in_bin[:q].tolist()
          chosen.extend(take)
          chosen_set.update(int(i) for i in take)
        if len(chosen) < effective_target_count:
          fill = [int(i) for i in ranked if int(i) not in chosen_set]
          chosen.extend(fill[: effective_target_count - len(chosen)])
        chosen = chosen[:effective_target_count]
        selected[np.asarray(chosen, dtype=np.int64)] = True
        balance_info.update(
            {
                "target_count": int(effective_target_count),
                "initial_balanced_count": int(len(chosen_set)),
                "filled_count": int(max(0, len(chosen) - len(chosen_set))),
                "unique_bins": int(len(unique_codes)),
            }
        )
      else:
        selected[ranked[:effective_target_count]] = True
  mixed_full = sim_base.copy()
  mixed_full[selected] = fake_full[selected]
  lane_key = "edit_on" if args.mode == "on" else "edit_off"
  legacy_joblib = {lane_key: mixed_full[:, None, :, :]}

  out_path = Path(args.output_joblib)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  joblib.dump(legacy_joblib, out_path)
  _log(f"[export] wrote gan_path joblib to {out_path}")

  summary = {
      "mode": args.mode,
      "sim_path": args.sim_path,
      "biggaba_root": args.biggaba_root,
      "num_samples": int(fake_full.shape[0]),
      "base_sim_data": args.base_sim_data,
      "joblib_key": lane_key,
      "joblib_shape": list(legacy_joblib[lane_key].shape),
      "sampling_steps": int(args.sampling_steps),
      "style_conditioning": args.style_conditioning,
      "num_candidates": int(max(1, int(args.num_candidates))),
      "preserve_roi": bool(args.preserve_roi),
      "preserve_roi_source": args.preserve_roi_source,
      "residual_roi_attenuation": float(residual_roi_attenuation),
      "roi_taper_bins": int(args.roi_taper_bins),
      "keep_ratio": float(np.clip(args.keep_ratio, 0.0, 1.0)),
      "selected_count": int(np.sum(selected)),
      "selected_fraction": float(np.mean(selected.astype(np.float32))),
      "hard_case": {
          **hard_info,
          "selected_in_hard": int(np.sum(selected & hard_mask)),
          "selected_outside_hard": int(np.sum(selected & ~hard_mask)),
      },
      "balance_selection": balance_info,
      "style_residual": {
          "enabled": bool(style_residual_enabled),
          "source": args.style_residual_source,
          "alpha": float(args.style_alpha),
          "highpass_kernel": int(args.style_highpass_kernel),
          "mask": args.style_residual_mask,
          "anchor": args.style_anchor,
          "nonroi_source": args.style_nonroi_source,
          "exclude_ppm_ranges": [[float(lo), float(hi)] for lo, hi in style_exclude_ppm_ranges],
      },
      "filters": {
          "max_teacher_mae": float(args.max_teacher_mae),
          "max_metabolite_abs_error": {k: float(v) for k, v in metabolite_thresholds.items()},
          "max_roi_l1": float(args.max_roi_l1),
          "max_downstream_l1": float(args.max_downstream_l1),
          "max_flat_baseline_rms": float(args.max_flat_baseline_rms),
          "max_boundary_step_rms": float(args.max_boundary_step_rms),
      },
      "score_weights": {
          "roi": float(args.score_roi_weight),
          "downstream": float(args.score_downstream_weight),
          "flat_baseline": float(args.score_flat_baseline_weight),
          "boundary": float(args.score_boundary_weight),
      },
      "teacher_concentration_all": concentration_summary(conc[: pred_full.shape[0]], pred_full, metabolites),
      "selection_metrics": {
          "teacher_mae": _metric_summary(teacher_mae_full, selected),
          "metabolite_abs_error": {
              met: _metric_summary(metabolite_abs_error_full[:, idx], selected)
              for idx, met in enumerate(metabolites)
          },
          "roi_l1": _metric_summary(roi_l1_full, selected),
          "downstream_l1": _metric_summary(downstream_l1_full, selected),
          "flat_baseline_rms": _metric_summary(flat_baseline_rms_full, selected),
          "boundary_step_rms": _metric_summary(boundary_step_rms_full, selected),
      },
  }
  summary_path = Path(args.output_summary) if args.output_summary else out_path.with_suffix(".summary.json")
  summary_path.write_text(json.dumps(summary, indent=2))
  _log(f"[export] wrote summary to {summary_path}")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
