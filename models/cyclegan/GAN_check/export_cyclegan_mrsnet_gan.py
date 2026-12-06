#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Export full-dataset CycleGAN fake_exp generations as MRSNet --gan_path joblib.

Runs G_sim_to_exp on the entire SIM dataset, applies ROI noise injection
(if the checkpoint was trained with it), and writes the result as a joblib
file in the format MRSNet expects via --gan_path.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mrsnet.generative_data import build_biggaba  # noqa: E402
from mrsnet import dataset  # noqa: E402
from models.cyclegan.peakshape_source_io import load_peakshape_source  # noqa: E402
from mrsnet.gan_torch.cyclegan_1d import (  # noqa: E402
    LatentFiLMGenerator1D,
    FCAEGenerator1D,
    NoiseConditionedGenerator1D,
    ResidualGenerator1D,
    ResnetGenerator1D,
)


def _load_run_config(ckpt_root: Path) -> dict:
  candidates = [ckpt_root / "run_config.json"]
  p = ckpt_root
  for _ in range(4):
    p = p.parent
    candidates.append(p / "run_config.json")
  for candidate in candidates:
    if candidate.exists():
      with open(candidate) as f:
        return json.load(f)
  # run_config is optional for export — fall back to empty
  return {}


def _load_model_config(ckpt_dir: Path, prefix: str) -> dict:
  for candidate in (
      ckpt_dir / f"{prefix}_model_config.json",
      ckpt_dir / "checkpoints" / f"{prefix}_model_config.json",
      ckpt_dir.parent / f"{prefix}_model_config.json",
  ):
    if candidate.exists():
      with open(candidate) as f:
        return json.load(f)
  raise FileNotFoundError(f"{prefix}_model_config.json not found near {ckpt_dir}")


def _build_g_sim_to_exp(model_cfg: dict) -> torch.nn.Module:
  in_c = int(model_cfg.get("in_channels", 2))
  out_c = int(model_cfg.get("out_channels", 2))
  g_base = int(model_cfg.get("g_base", 64))
  g_blocks = int(model_cfg.get("g_blocks", 6))
  if str(model_cfg.get("g_sim_to_exp_arch", "resnet")) == "fcae":
    return FCAEGenerator1D(
        in_c, out_c,
        length=int(model_cfg.get("fcae_length", 2048)),
        bottleneck=int(model_cfg.get("fcae_bottleneck", 128)),
    )
  if bool(model_cfg.get("residual_sim_to_exp", False)):
    return ResidualGenerator1D(
        in_c, out_c, n_blocks=g_blocks, base=g_base,
        delta_scale=float(model_cfg.get("residual_delta_scale", 0.25)),
    )
  if bool(model_cfg.get("g_sim_to_exp_noise_cond", False)):
    return NoiseConditionedGenerator1D(in_c, in_c, out_c, n_blocks=g_blocks, base=g_base)
  latent_dim = int(model_cfg.get("g_sim_to_exp_latent_dim", 0))
  if latent_dim > 0:
    if str(model_cfg.get("g_sim_to_exp_latent_inject", "film")) == "concat":
      return NoiseConditionedGenerator1D(in_c, latent_dim, out_c, n_blocks=g_blocks, base=g_base)
    return LatentFiLMGenerator1D(in_c, latent_dim, out_c, n_blocks=g_blocks, base=g_base)
  return ResnetGenerator1D(in_c, out_c, n_blocks=g_blocks, base=g_base)


def _lowpass(x: torch.Tensor, kernel: int) -> torch.Tensor:
  pad = int(kernel) // 2
  return F.avg_pool1d(F.pad(x, (pad, pad), mode="reflect"), kernel_size=int(kernel), stride=1)


def _highpass(x: torch.Tensor, kernel: int) -> torch.Tensor:
  return x - _lowpass(x, kernel)


def _paste_nonroi_baseline(sim_off: np.ndarray | torch.Tensor,
                          donor_off: np.ndarray | torch.Tensor,
                          mean_sim_off: np.ndarray | torch.Tensor,
                          roi_mask: torch.Tensor | None = None):
  """Reuse donor paste while retaining each caller's original arithmetic order.

  The NumPy paired adapter uses (SIM + donor) - mean. The Torch exporter
  subtracts the mean first and optionally masks that delta before adding SIM.
  Keeping these orders avoids changing historical arrays through rounding.
  """
  if isinstance(sim_off, np.ndarray) and roi_mask is None:
    return sim_off + donor_off - mean_sim_off
  delta = donor_off - mean_sim_off
  if roi_mask is not None:
    delta = delta * (1.0 - roi_mask)
  return sim_off + delta


def _assemble_roi_off(sim_off: np.ndarray | torch.Tensor,
                      nonroi_off: np.ndarray | torch.Tensor,
                      roi_mask: np.ndarray | torch.Tensor,
                      roi_noise: np.ndarray | torch.Tensor | None = None,
                      alpha: float = 0.5):
  """Add supplied ROI texture and compose with the supplied non-ROI spectrum.

  Noise/donors are not sampled here. NumPy retains the paired adapter's hard
  selection; Torch retains the exporter's weighted blend, including soft masks.
  With no texture, sim_off supplies an already constructed ROI perturbation.
  """
  roi_off = sim_off if roi_noise is None else sim_off + alpha * roi_noise
  if isinstance(sim_off, np.ndarray):
    return np.where(roi_mask, roi_off, nonroi_off)
  return roi_off * roi_mask + nonroi_off * (1.0 - roi_mask)


def _sim_perturb(sim_b: torch.Tensor, mode: str, strength: float, kernel: int, rng) -> torch.Tensor:
  """Generic 'trivial explanation' controls (Phase-1 item 6), applied to SIM only,
  with NO generator and NO ROI injection. Tests whether a generic perturbation of
  the idealized SIM peaks matches the structured injection's downstream effect.

  smooth       : deterministic mild smoothing -- remove a fraction `strength` of the
                 high-frequency (narrow-feature) content everywhere (fake = sim - s*HP).
  narrow_atten : dropout-like -- randomly (per bin, Bernoulli(strength)) attenuate the
                 narrow-feature (high-freq) content, mimicking stochastic dropout of
                 sharp features.
  """
  hp = _highpass(sim_b, kernel)
  if mode == "smooth":
    return sim_b - float(strength) * hp
  if mode == "narrow_atten":
    drop = (rng.random(size=tuple(sim_b.shape)) < float(strength)).astype(np.float32)
    drop_t = torch.from_numpy(drop).to(sim_b.device)
    return sim_b - hp * drop_t
  raise ValueError(f"unknown sim_perturb mode: {mode}")


def _surrogate_base(real_exp_b: torch.Tensor, source: str, surr_rng) -> torch.Tensor:
  """Build a non-real surrogate of the BigGABA texture (pre-highpass).

  gauss_white : white Gaussian noise (no structure beyond i.i.d.).
  gauss_psd   : phase-randomized surrogate of the real rows -- identical power
                spectrum / autocorrelation, but higher-order ('lineshape') phase
                structure destroyed (Gaussianized). This is the sharp control for
                'does the *realness* matter, or only the second-order spectrum?'.
  """
  B, C, L = real_exp_b.shape
  if source == "gauss_white":
    g = surr_rng.standard_normal(size=(B, C, L)).astype(np.float32)
    return torch.from_numpy(g).to(real_exp_b)
  if source == "gauss_psd":
    X = torch.fft.rfft(real_exp_b, dim=-1)
    mag = X.abs()
    ph = surr_rng.uniform(-np.pi, np.pi, size=tuple(mag.shape)).astype(np.float32)
    ph_t = torch.from_numpy(ph).to(device=real_exp_b.device)
    Xs = mag * torch.exp(1j * ph_t)
    surr = torch.fft.irfft(Xs, n=L, dim=-1)
    return surr.to(real_exp_b.dtype)
  raise ValueError(f"unknown surrogate source: {source}")


def _roi_noise_for(real_exp_b: torch.Tensor, source: str, kernel: int,
                   roi_mask: torch.Tensor, surr_rng) -> torch.Tensor:
  """Return the highpassed ROI-noise component to be scaled by alpha.

  source == 'real' reproduces the verified Probe T identity bit-for-bit (no rescale).
  Surrogates are dose-matched PER ROW to the real injected component inside the ROI,
  so injected energy is never a confound -- only the texture *shape* differs.
  """
  hp_real = _highpass(real_exp_b, kernel)
  if source == "real":
    return hp_real
  base = _surrogate_base(real_exp_b, source, surr_rng)
  hp_s = _highpass(base, kernel)
  m = roi_mask.to(torch.bool)
  rr = torch.sqrt((hp_real[:, :, m] ** 2).mean(dim=(1, 2), keepdim=True))
  rs = torch.sqrt((hp_s[:, :, m] ** 2).mean(dim=(1, 2), keepdim=True)) + 1e-12
  return hp_s * (rr / rs)


def _build_roi_mask(length: int, ranges_str: str, device: torch.device,
                    taper_ppm: float = 0.0) -> torch.Tensor:
  """Build the ROI mask over the fixed ppm axis.

  taper_ppm == 0 returns the hard 0/1 boolean mask (bit-identical to the
  verified Probe T construction). taper_ppm > 0 returns a float32 soft mask
  whose window edges are raised-cosine ramps of total width taper_ppm,
  centred on each hard boundary (weight = 0.5 exactly on the boundary). The
  downstream construction fake = (sim + a*noise)*w + G(sim)*(1-w) then blends
  the ROI-locked and generator outputs across the boundary instead of stepping.
  """
  ppm = torch.linspace(-4.5, -1.0, steps=length, device=device)
  spec = (ranges_str or "").strip()
  windows = []
  for part in spec.split(","):
    part = part.strip()
    if not part or ":" not in part:
      continue
    lo_s, hi_s = part.split(":", 1)
    lo, hi = float(lo_s.strip()), float(hi_s.strip())
    if lo > 0.0 and hi > 0.0:
      lo, hi = -lo, -hi
    lo, hi = min(lo, hi), max(lo, hi)
    windows.append((lo, hi))

  if taper_ppm <= 0.0:
    mask = torch.zeros(length, dtype=torch.bool, device=device)
    for lo, hi in windows:
      mask = mask | ((ppm >= lo) & (ppm <= hi))
    return mask

  h = 0.5 * float(taper_ppm)
  soft = torch.zeros(length, dtype=torch.float32, device=device)
  for lo, hi in windows:
    r_lo = torch.clamp((ppm - (lo - h)) / (2.0 * h), 0.0, 1.0)
    w_lo = 0.5 * (1.0 - torch.cos(math.pi * r_lo))
    r_hi = torch.clamp(((hi + h) - ppm) / (2.0 * h), 0.0, 1.0)
    w_hi = 0.5 * (1.0 - torch.cos(math.pi * r_hi))
    soft = torch.maximum(soft, torch.minimum(w_lo, w_hi))
  return soft


def main() -> None:
  p = argparse.ArgumentParser(description="Export CycleGAN fake_exp for MRSNet --gan_path")
  p.add_argument("--ckpt_dir", required=True, help="Directory with the CycleGAN checkpoint (e.g. exports/ep020)")
  p.add_argument("--mode", default="off", choices=["on", "off"])
  p.add_argument("--sim_path", required=True, help="SIM dataset path")
  p.add_argument("--biggaba_root", required=True, help="BigGABA root for noise sampling")
  p.add_argument("--output_joblib", required=True, help="Output joblib path for MRSNet --gan_path")
  p.add_argument("--target_spec_len", type=int, default=2048)
  p.add_argument("--batch_size", type=int, default=16)
  p.add_argument("--n_samples", type=int, default=0, help="0 = use full SIM dataset")
  p.add_argument("--noise_seed", type=int, default=0, help="Seed for BigGABA noise sampling permutation")
  p.add_argument("--biggaba_off_sources", default="mp+press", choices=["mp+press", "mp", "press"],
                 help="OFF donor/texture pool: historical default mixes 420 MEGA-PRESS OFF with 216 PRESS "
                      "EDIT_OFF; 'mp' / 'press' restrict to one acquisition (2026-08-27 PRESS ablation)")
  p.add_argument("--device", default="auto")
  p.add_argument("--sim_data", default="clean", choices=["clean", "noise"])
  p.add_argument(
      "--peakshape_sim_joblib",
      default="",
      help=(
          "Pre-rendered peak-shape SIM source. If omitted, automatically "
          "inherits dataset_summary.peakshape_sim_source.path from training."
      ),
  )
  p.add_argument("--roi_noise_source", default="real",
                 choices=["real", "gauss_white", "gauss_psd"],
                 help="ROI-injected texture: 'real'=0.5*highpass(BigGABA) (verified Probe T "
                      "identity); 'gauss_psd'=phase-randomized surrogate (PSD-matched, "
                      "Gaussianized); 'gauss_white'=white Gaussian. Surrogates are dose-matched "
                      "per-row to the real component inside the ROI.")
  p.add_argument("--biggaba_conj_imag", action="store_true",
                 help="Negate the imaginary channel of every BigGABA row after loading (complex "
                      "conjugate). 2026-09-03 finding: build_biggaba delivers the dispersive channel "
                      "with the opposite sign to the MRSNet pipeline that makes SIM and the phantom "
                      "benchmark (ROI imag-channel cosine -0.81 vs phantom, all vendors). Applies to "
                      "both uses of the donor (non-ROI paste b_i and ROI highpass texture).")
  p.add_argument("--nonroi_baseline", default="none", choices=["none", "real_mean", "real_sample"],
                 help="With --no_generator: inject a DIRECTLY-COMPUTED non-ROI baseline shift "
                      "in place of G's learned template. 'real_mean' = mean(real BigGABA)-mean(sim) "
                      "(the fixed 98%% template). 'real_sample' = PER-SAMPLE m_i = b_i-mean(sim) with "
                      "b_i a fresh random BigGABA row per spectrum, i.e. non-ROI is pasted from each "
                      "real sample's own baseline (full per-sample variability) instead of the mean.")
  p.add_argument("--nonroi_baseline_rms", type=float, default=0.0,
                 help="If >0, rescale the injected non-ROI baseline to this RMS (e.g. 0.09925 to "
                      "match G's learned template magnitude); 0 = use the full mean(real)-mean(sim).")
  p.add_argument("--nonroi_baseline_augment_strength", type=float, default=0.0,
                 help="real_sample only: if >0, per spectrum draw a SECOND random real baseline b2 and "
                      "extrapolate b' = b1 + s*(b1-b2), s ~ U(-strength, +strength), before pasting "
                      "(b'-mean(sim)) into non-ROI. Expands baseline-manifold coverage beyond the discrete "
                      "real set (richer baseline augmentation). 0 = plain per-sample (single real baseline).")
  p.add_argument("--nonroi_baseline_anchor", action="store_true",
                 help="P3: WITH the generator on, build non-ROI = per-sample paste "
                      "sim + (b_i - mean(sim)) PLUS the generator's residual (G(sim) - sim). "
                      "Mirrors training --cyc_nonroi_baseline_anchor. b_i is the same real donor "
                      "used for ROI texture; mean(sim) is recomputed from the export sim set.")
  p.add_argument("--no_generator", action="store_true",
                 help="Skip G entirely: non-ROI region = clean SIM. With ROI injection on, "
                      "this yields the pure structural baseline fake = sim + alpha*highpass(noise)*roi_mask.")
  p.add_argument("--sim_prebaseline_npy", default="",
                 help="Phase-2 test: path to a fixed (2,L) template added to SIM before G, matching "
                      "--cyc_sim_prebaseline_npy used at training. G then refines sim+template instead "
                      "of sim; the template is zero in the ROI so labelled peaks are untouched.")
  p.add_argument("--roi_ppm_ranges_override", default="",
                 help="If set, override the checkpoint's keep_roi_ppm_ranges (e.g. "
                      "'3.98:3.62, 3.38:2.82, 2.58:1.77'). Used for the ROI-boundary-jitter "
                      "robustness test: perturb the lock windows +/-0.03 ppm (within the "
                      "basis-derived family) and show downstream 5-fold is flat => the ROI "
                      "boundaries are not finely tuned. Export-only, on the frozen Probe T G.")
  p.add_argument("--roi_taper_ppm", type=float, default=0.0,
                 help="If >0, replace the hard ROI mask edges with raised-cosine ramps of this "
                      "total ppm width, centred on each window boundary (0.5 weight on the edge). "
                      "0 = hard mask, bit-identical to Probe T. Tests whether softening the ROI/"
                      "non-ROI boundary recovers a little of the clipped Cr CH2 tail without the "
                      "brittleness of the hard ROI widening (Probe U, 4.05).")
  p.add_argument("--roi_noise_alpha_override", type=float, default=-1.0,
                 help="If >=0, override the checkpoint's roi_noise_alpha. Set 0 to keep the ROI "
                      "mask split (ROI = clean SIM, no injected texture) while still applying the "
                      "non-ROI part (G output or --nonroi_baseline). Used for the Phase-1 "
                      "fixed-template-only (--no_generator --nonroi_baseline real_mean) and "
                      "G-nonROI-only (G, no ROI texture) controls.")
  p.add_argument("--sim_perturb", default="none", choices=["none", "smooth", "narrow_atten"],
                 help="Phase-1 item-6 'trivial explanation' controls: apply a generic SIM "
                      "perturbation with NO generator and NO ROI injection. 'smooth'=mild "
                      "deterministic high-freq attenuation; 'narrow_atten'=dropout-like random "
                      "narrow-feature attenuation. Overrides G/ROI: fake = perturb(sim).")
  p.add_argument("--sim_perturb_strength", type=float, default=0.5,
                 help="Fraction of high-freq (narrow-feature) content removed by --sim_perturb.")
  p.add_argument("--sim_perturb_kernel", type=int, default=9,
                 help="Low/high-pass kernel for --sim_perturb (smaller = only the sharpest features).")
  p.add_argument("--roi_perturb", default="none", choices=["none", "smooth", "narrow_atten"],
                 help="Phase-1 item-6 STRICT PARALLEL to gauss_white/psd: keep the full generator "
                      "for the non-ROI region (G(sim)*(1-mask)) but replace the ROI real-texture "
                      "injection with a generic ROI-scoped SIM perturbation (smooth / narrow_atten). "
                      "Uses --sim_perturb_strength/kernel. Requires ROI injection enabled in the ckpt.")
  args = p.parse_args()

  device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
  device = torch.device(device_name)
  mode_up = args.mode.upper()
  ckpt_dir = Path(args.ckpt_dir)

  run_cfg = _load_run_config(ckpt_dir)
  model_cfg = _load_model_config(ckpt_dir, mode_up)

  roi_noise_inject = bool(model_cfg.get("roi_noise_inject", False))
  roi_noise_alpha = float(model_cfg.get("roi_noise_alpha", 0.5))
  if args.roi_noise_alpha_override >= 0.0:
    print(f"[export] roi_noise_alpha override: {roi_noise_alpha} -> {args.roi_noise_alpha_override}")
    roi_noise_alpha = args.roi_noise_alpha_override
  roi_noise_kernel = int(model_cfg.get("roi_noise_kernel", 33))
  nonroi_noise_alpha = float(model_cfg.get("nonroi_noise_alpha", 0.0))
  nonroi_noise_kernel = int(model_cfg.get("nonroi_noise_kernel", 33))
  # P3 anchored residual: auto-read from the training config so export can't
  # silently drop it; explicit --nonroi_baseline_anchor forces it on.
  nonroi_baseline_anchor = bool(args.nonroi_baseline_anchor) or bool(model_cfg.get("nonroi_baseline_anchor", False))
  noise_cond_enabled = bool(model_cfg.get("g_sim_to_exp_noise_cond", False))
  noise_cond_kernel = int(model_cfg.get("noise_cond_kernel", 33))
  latent_dim = int(model_cfg.get("g_sim_to_exp_latent_dim", 0))
  # Own stream so the ROI donor draws (rng) stay bit-identical to a non-latent export.
  latent_rng = np.random.default_rng(args.noise_seed + 2)
  roi_ppm_ranges = str(model_cfg.get("keep_roi_ppm_ranges", "") or "")
  if args.roi_ppm_ranges_override:
    print(f"[export] ROI ppm override: '{roi_ppm_ranges}' -> '{args.roi_ppm_ranges_override}'")
    roi_ppm_ranges = args.roi_ppm_ranges_override

  print(f"[export] ROI inject: {roi_noise_inject} (alpha={roi_noise_alpha}, k={roi_noise_kernel})")
  print(f"[export] non-ROI inject: alpha={nonroi_noise_alpha}, k={nonroi_noise_kernel}")
  print(f"[export] Noise cond: {noise_cond_enabled} (k={noise_cond_kernel})")
  print(f"[export] Latent z:   dim={latent_dim} (seed {args.noise_seed + 2})")
  print(f"[export] ROI ppm:    {roi_ppm_ranges}")

  if args.no_generator:
    G_A = None
    print("[export] --no_generator: skipping G; non-ROI region = clean SIM (pure structural baseline)")
  else:
    G_A = _build_g_sim_to_exp(model_cfg).to(device).eval()
    ga_path = ckpt_dir / f"{mode_up}_EXP_G.pth"
    if not ga_path.exists():
      raise FileNotFoundError(f"Missing G_sim_to_exp weights: {ga_path}")
    print(f"[export] Loading G_sim_to_exp from {ga_path}")
    G_A.load_state_dict(torch.load(ga_path, map_location=device))

  print(f"[export] Loading SIM dataset: {args.sim_path}")
  force_clean = (args.sim_data == "clean")
  ds = dataset.Dataset.load(args.sim_path, force_clean=force_clean)
  acq = "edit_on" if args.mode == "on" else "edit_off"
  sim_arr, _ = ds.export(
      high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=args.target_spec_len,
      acquisitions=[acq], datatype=["real", "imaginary"],
      normalise=True, export_concentrations=False, verbose=0,
  )
  sim_full = sim_arr[:, 0].astype(np.float32)
  trained_peakshape = (
      run_cfg.get("dataset_summary", {}).get("peakshape_sim_source") or {}
  )
  trained_peakshape_path = str(trained_peakshape.get("path", "") or "")
  peakshape_path = args.peakshape_sim_joblib or trained_peakshape_path
  if (
      args.peakshape_sim_joblib
      and trained_peakshape_path
      and Path(args.peakshape_sim_joblib).expanduser().resolve()
      != Path(trained_peakshape_path).expanduser().resolve()
  ):
    raise ValueError(
        "explicit peak-shape SIM source differs from the training run_config"
    )
  peakshape_summary = None
  if peakshape_path:
    peakshape_source, peakshape_summary = load_peakshape_source(
        peakshape_path,
        target_len=args.target_spec_len,
        expected_count=len(ds.spectra),
    )
    sim_full = peakshape_source[acq]
    if trained_peakshape.get("sha256") and (
        peakshape_summary["sha256"] != trained_peakshape["sha256"]
    ):
      raise ValueError("peak-shape SIM source SHA-256 differs from training")
    print(
        "[export] peak-shape SIM source: "
        f"{peakshape_summary['path']} "
        f"(sha256={peakshape_summary['sha256']})"
    )
  n_total = sim_full.shape[0] if args.n_samples <= 0 else min(args.n_samples, sim_full.shape[0])
  sim_full = sim_full[:n_total]
  print(f"[export] SIM samples to process: {sim_full.shape}")

  if args.sim_prebaseline_npy:
    m_tpl = np.load(args.sim_prebaseline_npy).astype(np.float32)   # (2, L)
    print(f"[export] pre-baseline template {args.sim_prebaseline_npy} shape={m_tpl.shape} "
          f"RMS={float(np.sqrt((m_tpl**2).mean())):.5f} added to SIM before G")
    sim_full = sim_full + m_tpl[None]

  print(f"[export] Loading BigGABA noise pool: {args.biggaba_root}")
  bg_on, bg_off = build_biggaba(args.biggaba_root, mode=args.mode, target_len=args.target_spec_len, post_norm="max",
                                off_sources=args.biggaba_off_sources)
  bg_pool = bg_on if args.mode == "on" else bg_off
  if bg_pool.size == 0:
    raise RuntimeError(f"No BigGABA samples loaded for mode={args.mode}")
  if args.biggaba_conj_imag:
    # build_biggaba now returns donors in the simulation/phantom convention (generative_data.preprocess_csv_to_2ch
    # conjugates the spectrum); negating again would put them back in the conjugated convention.
    raise SystemExit("--biggaba_conj_imag is obsolete: donors are read in the simulation convention already")
  print(f"[export] BigGABA samples available: {bg_pool.shape[0]} (mode={args.mode})")

  rng = np.random.default_rng(args.noise_seed)
  surr_rng = np.random.default_rng(args.noise_seed + 1)  # only used for non-real surrogates
  print(f"[export] ROI noise source: {args.roi_noise_source}")
  bg_pool_t = torch.from_numpy(bg_pool).to(device)

  roi_mask = _build_roi_mask(args.target_spec_len, roi_ppm_ranges, device,
                             taper_ppm=args.roi_taper_ppm).to(torch.float32) if roi_noise_inject else None
  if roi_mask is not None:
    edge = "hard" if args.roi_taper_ppm <= 0.0 else f"cosine taper {args.roi_taper_ppm:g} ppm"
    print(f"[export] ROI mask coverage: {float(roi_mask.mean().item()) * 100:.1f}% of spectrum ({edge})")

  # Directly-computed non-ROI baseline shift = mean(real BigGABA) - mean(sim), masked to non-ROI.
  # This is the hand-built replacement for G's learned 98%-fixed template (the "why CycleGAN?" test).
  nonroi_baseline_vec = None
  if args.nonroi_baseline == "real_mean":
    if not args.no_generator:
      raise ValueError("--nonroi_baseline real_mean requires --no_generator (it replaces G)")
    mu_real = torch.from_numpy(bg_pool.mean(axis=0).astype(np.float32)).to(device)   # (2, L)
    mu_sim = torch.from_numpy(sim_full.mean(axis=0).astype(np.float32)).to(device)   # (2, L)
    delta_mu = (mu_real - mu_sim).unsqueeze(0)                                        # (1, 2, L)
    if roi_mask is not None:
      delta_mu = delta_mu * (1.0 - roi_mask)
    if args.nonroi_baseline_rms > 0.0 and roi_mask is not None:
      n_nonroi = max(1, int((1.0 - roi_mask).sum().item()))
      cur_rms = float(torch.sqrt((delta_mu ** 2).sum() / n_nonroi).item())
      delta_mu = delta_mu * (args.nonroi_baseline_rms / (cur_rms + 1e-12))
      print(f"[export] rescaled non-ROI baseline RMS {cur_rms:.5f} -> {args.nonroi_baseline_rms:.5f}")
    nonroi_baseline_vec = delta_mu
    print(f"[export] non-ROI baseline = mean(real)-mean(sim) injected; "
          f"RMS(non-ROI)={float(torch.sqrt((delta_mu**2).sum()/max(1,int((1.0-roi_mask).sum()))).item()) if roi_mask is not None else float('nan'):.5f}")

  # Per-sample non-ROI baseline: fake_nonroi = sim + (b_i - mean(sim)), b_i fresh per spectrum.
  nonroi_sample_mu_sim = None
  if args.nonroi_baseline == "real_sample":
    if not args.no_generator:
      raise ValueError("--nonroi_baseline real_sample requires --no_generator (it replaces G)")
    nonroi_sample_mu_sim = torch.from_numpy(sim_full.mean(axis=0).astype(np.float32)).to(device)  # (2, L)
    print("[export] non-ROI baseline = PER-SAMPLE (b_i - mean(sim)) injected (full real baseline variability)")

  # P3 anchored-residual: WITH generator, non-ROI = per-sample paste + G residual.
  anchor_mu_sim = None
  if nonroi_baseline_anchor:
    if args.no_generator:
      raise ValueError("--nonroi_baseline_anchor needs the generator; for the no-G paste use "
                       "--no_generator --nonroi_baseline real_sample instead")
    if not (roi_noise_inject and roi_mask is not None):
      raise ValueError("--nonroi_baseline_anchor requires ROI noise injection + a roi_mask")
    anchor_mu_sim = torch.from_numpy(sim_full.mean(axis=0).astype(np.float32)).to(device)  # (2, L)
    print("[export] nonroi_baseline_anchor ON: non-ROI = sim + (b_i - mean(sim)) + G-residual")

  fake_full = np.empty((n_total, 2, args.target_spec_len), dtype=np.float32)
  with torch.no_grad():
    for start in range(0, n_total, args.batch_size):
      end = min(start + args.batch_size, n_total)
      B = end - start
      sim_b = torch.from_numpy(
          np.array(sim_full[start:end], dtype=np.float32, copy=True)
      ).to(device)
      if args.sim_perturb != "none":
        fake = _sim_perturb(sim_b, args.sim_perturb, args.sim_perturb_strength,
                            args.sim_perturb_kernel, surr_rng)
        fake_full[start:end] = fake.cpu().numpy().astype(np.float32)
        continue
      noise_idx = rng.choice(bg_pool.shape[0], B, replace=True)
      real_exp_b = bg_pool_t[noise_idx]

      if args.no_generator:
        if nonroi_sample_mu_sim is not None:
          baseline_b = real_exp_b
          if args.nonroi_baseline_augment_strength > 0.0:
            # Richer baseline sampling: extrapolate between two real baselines per spectrum.
            idx2 = rng.choice(bg_pool.shape[0], B, replace=True)
            b2 = bg_pool_t[idx2]
            s = torch.from_numpy(
                rng.uniform(-args.nonroi_baseline_augment_strength,
                            args.nonroi_baseline_augment_strength,
                            size=(B, 1, 1)).astype(np.float32)
            ).to(device)
            baseline_b = real_exp_b + s * (real_exp_b - b2)
          fake_raw = _paste_nonroi_baseline(
              sim_b, baseline_b, nonroi_sample_mu_sim.unsqueeze(0), roi_mask
          )
        else:
          fake_raw = sim_b if nonroi_baseline_vec is None else sim_b + nonroi_baseline_vec
      elif noise_cond_enabled:
        cond = _highpass(real_exp_b, noise_cond_kernel)
        fake_raw = G_A(sim_b, cond)
      elif latent_dim > 0:
        z = torch.from_numpy(latent_rng.standard_normal((B, latent_dim)).astype(np.float32)).to(device)
        fake_raw = G_A(sim_b, z.unsqueeze(-1).expand(-1, -1, sim_b.shape[-1]))
      else:
        fake_raw = G_A(sim_b)
      if fake_raw.shape[-1] != sim_b.shape[-1]:
        fake_raw = F.interpolate(fake_raw, size=sim_b.shape[-1], mode="nearest")

      if roi_noise_inject and roi_mask is not None:
        if args.roi_perturb != "none":
          # Strict parallel to gauss_white/psd: non-ROI = G(sim), ROI = perturbed SIM
          # (generic degradation) in place of sim + alpha*highpass(real).
          roi_base = _sim_perturb(sim_b, args.roi_perturb, args.sim_perturb_strength,
                                  args.sim_perturb_kernel, surr_rng)
          roi_noise = None
        else:
          roi_base = sim_b
          roi_noise = _roi_noise_for(real_exp_b, args.roi_noise_source,
                                     roi_noise_kernel, roi_mask, surr_rng)
        if anchor_mu_sim is not None:
          paste = _paste_nonroi_baseline(sim_b, real_exp_b, anchor_mu_sim.unsqueeze(0))
          g_residual = fake_raw - sim_b
          nonroi_off = paste + g_residual
        elif nonroi_noise_alpha > 0.0:
          nonroi_noise = _highpass(real_exp_b, nonroi_noise_kernel)
          fake_low = _lowpass(fake_raw, nonroi_noise_kernel)
          nonroi_off = fake_low + nonroi_noise_alpha * nonroi_noise
        else:
          nonroi_off = fake_raw
        fake = _assemble_roi_off(roi_base, nonroi_off, roi_mask, roi_noise, roi_noise_alpha)
      else:
        fake = fake_raw

      fake_full[start:end] = fake.cpu().numpy().astype(np.float32)
      if (start // args.batch_size) % 50 == 0:
        print(f"[export]   batch {start // args.batch_size}: processed {end}/{n_total}", flush=True)

  out_path = Path(args.output_joblib)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  legacy_joblib = {acq: fake_full[:, None, :, :]}
  joblib.dump(legacy_joblib, out_path)
  print(f"[export] Wrote {acq} joblib to {out_path}")
  print(f"[export] Shape: {legacy_joblib[acq].shape}")

  summary_path = out_path.with_suffix(".summary.json")
  summary = {
      "ckpt_dir": str(ckpt_dir),
      "mode": args.mode,
      "sim_path": args.sim_path,
      "biggaba_root": args.biggaba_root,
      "n_samples": int(n_total),
      "target_spec_len": int(args.target_spec_len),
      "output_joblib": str(out_path),
      "joblib_key": acq,
      "joblib_shape": list(legacy_joblib[acq].shape),
      "roi_noise_inject": roi_noise_inject,
      "roi_noise_alpha": roi_noise_alpha,
      "roi_noise_kernel": roi_noise_kernel,
      "nonroi_noise_alpha": nonroi_noise_alpha,
      "nonroi_noise_kernel": nonroi_noise_kernel,
      "noise_cond_enabled": noise_cond_enabled,
      "noise_cond_kernel": noise_cond_kernel,
      "latent_dim": latent_dim,
      "keep_roi_ppm_ranges": roi_ppm_ranges,
      "roi_ppm_ranges_override": args.roi_ppm_ranges_override,
      "roi_taper_ppm": float(args.roi_taper_ppm),
      "noise_seed": args.noise_seed,
      "biggaba_off_sources": args.biggaba_off_sources,
      "biggaba_pool_size": int(bg_pool.shape[0]),
      "roi_noise_source": args.roi_noise_source,
      "nonroi_baseline": args.nonroi_baseline,
      "nonroi_baseline_rms": args.nonroi_baseline_rms,
      "nonroi_baseline_augment_strength": args.nonroi_baseline_augment_strength,
      "sim_data": args.sim_data,
      "peakshape_sim_source": peakshape_summary,
      "no_generator": bool(args.no_generator),
  }
  with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
  print(f"[export] Summary: {summary_path}")


if __name__ == "__main__":
  main()
