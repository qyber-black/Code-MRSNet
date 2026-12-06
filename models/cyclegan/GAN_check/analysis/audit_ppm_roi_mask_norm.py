#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase-0 audit: ppm-axis / ROI-mask / normalisation conventions (READ-ONLY).

This diagnostic verifies, without modifying any pipeline code, that:

  1. The ROI mask built from the window string on the negative-ppm axis
     (ppm = linspace(-4.5, -1.0, L)) lands on the intended metabolite peaks,
     and reports the bin-index range + coverage fraction for each window.
  2. An overlay of the mean magnitude spectra of SIM, BigGABA-real and the
     CycleGAN fake export shows the masks shading the intended peak regions
     in all three domains (deliverable PNG under outputs/analysis/ppm_roi_mask_norm/).
  3. The exported fake OFF spectra are normalised the way MRSNet expects when
     it loads the joblib via --gan_path: per-sample max-of-magnitude on the
     edit_off acquisition == 1. We check both the stored joblib scale AND the
     scale after applying MRSNet's exact load-time renormalisation.

Replicates _build_roi_mask (models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py) and the
load-time normalisation in mrsnet/dataset._export_spectra_with_gan_cache.
Default mode writes an overlay PNG. --t0-output instead runs a small synthetic
paired mask/scale smoke and writes a JSON receipt, without plotting or training.
Its candidate statistic/floor are NOT frozen protocol settings. An optional
--legacy-joblib checks 8 existing OFF rows as a negative control (no ON claim).
--randomization-replay-output explicitly checks a saved view-bank prefix and its
production-scale/cache-coordinate bridge; it performs no training or fitting.
This mode needs the original view bank, SIM cache, basis and hash-verified nuisance
source snapshot under outputs/roi_design/roi_randomization_paired_nuisance_original.py.
Use --nuisance-source for another snapshot location. Only the original algorithm
with SHA256 902ec1c5c6d831986075e192721785d47a0228c0ce40c04e6433038bb56c946d
is executed; changed or arbitrary source is rejected before execution.
--sim-split-outdir writes a candidate shared SIM holdout from a previously
verified identity manifest. Explicit seed/fraction are required; no primary
settings, block counts, training, donors or phantom outcomes are selected.
Run with .venv/bin/python.
"""

from __future__ import annotations
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

FIG_DIR = REPO / "outputs" / "analysis" / "ppm_roi_mask_norm"

# Defaults matching the documented Probe T export.
DEFAULT_SUMMARY = ROOT / "cycle_gan_run" / "probe_t_ep020" / "probe_t_ep020_off.summary.json"
DEFAULT_FAKE_JOBLIB = ROOT / "cycle_gan_run" / "probe_t_ep020" / "probe_t_ep020_off.joblib"
DEFAULT_ROI_RANGES = "3.95:3.65, 3.35:2.85, 2.55:1.80"
DEFAULT_SIM_PATH = (
    ROOT / "data" / "sim-spectra" / "fid-a-2d_2000_4096" / "siemens" / "123.23"
    / "2.0" / "Cr-GABA-Gln-Glu-NAA" / "megapress" / "sobol"
    / "1.0-adc_normal-0.0-0.03" / "10000-1"
)
DEFAULT_BIGGABA_ROOT = Path(_REPO + "/data/data-biggaba/processed_big_gaba")
L = 2048

# Reference peak ppm (positive convention) for assertions / annotation.
PEAK_PPM = {
    "Cr-CH3 / NAA": 2.0,
    "Glu/Gln": 2.35,
    "Cr/GABA": 3.0,
    "Glu/Gln-CH": 3.75,
    "Cr-CH2": 3.9,
}


def _ppm_axis(length: int) -> np.ndarray:
  """Internal negative-ppm axis exactly as the code builds it."""
  return np.linspace(-4.5, -1.0, num=length)


def _parse_ranges(ranges_str: str) -> list[tuple[float, float]]:
  """Replicate _build_roi_mask range parsing (positive spec -> negative axis)."""
  from models.cyclegan.matched_inputs import parse_roi_ranges
  return parse_roi_ranges(ranges_str)


def _build_roi_mask(length: int, ranges_str: str) -> np.ndarray:
  """numpy mirror of models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan._build_roi_mask."""
  from models.cyclegan.matched_inputs import build_roi_mask
  return build_roi_mask(length, ranges_str)


def _ppm_to_pos(neg_ppm: float) -> float:
  return -neg_ppm


def section(title: str) -> None:
  print("\n" + "=" * 72)
  print(title)
  print("=" * 72)


# --------------------------------------------------------------------------- #
# 1. ROI mask -> bin-index mapping + coverage + landing assertions
# --------------------------------------------------------------------------- #
def audit_roi_mask(ranges_str: str) -> np.ndarray:
  section("1. ROI MASK / ppm-axis / bin-index mapping")
  ppm = _ppm_axis(L)
  print(f"ppm axis: linspace(-4.5, -1.0, {L})  (negative-ppm convention)")
  print(f"  bin   0 -> {ppm[0]:+.4f} ppm (== {_ppm_to_pos(ppm[0]):.3f} ppm positive)")
  print(f"  bin {L-1} -> {ppm[-1]:+.4f} ppm (== {_ppm_to_pos(ppm[-1]):.3f} ppm positive)")
  dppm = (ppm[-1] - ppm[0]) / (L - 1)
  print(f"  resolution: {abs(dppm):.5f} ppm/bin")
  print(f"\nROI window string: {ranges_str!r}")

  ranges = _parse_ranges(ranges_str)
  full_mask = _build_roi_mask(L, ranges_str)

  # Expected positive-ppm peak each window should cover (for assertion).
  expected = {
      0: ("Cr-CH2 / Glu-Gln-CH ~3.7-3.9", 3.75),
      1: ("Cr / GABA ~3.0", 3.0),
      2: ("NAA / Cr-CH3 ~2.0", 2.0),
  }

  print("\nper-window bin-index mapping:")
  all_ok = True
  for i, (lo, hi) in enumerate(ranges):
    wmask = (ppm >= lo) & (ppm <= hi)
    idx = np.where(wmask)[0]
    b0, b1 = int(idx[0]), int(idx[-1])
    pos_lo, pos_hi = _ppm_to_pos(hi), _ppm_to_pos(lo)  # positive-ppm display
    label, peak = expected.get(i, ("?", None))
    print(
        f"  window {i}: ppm [{lo:+.3f}, {hi:+.3f}] "
        f"(positive [{pos_lo:.2f}, {pos_hi:.2f}]) -> bins [{b0}, {b1}] "
        f"({b1 - b0 + 1} bins)  | covers {label}"
    )
    if peak is not None:
      neg_peak = -peak
      covered = lo <= neg_peak <= hi
      status = "OK" if covered else "MISS"
      if not covered:
        all_ok = False
      print(f"             assert peak {peak:.2f} ppm inside window: {status}")

  coverage = float(full_mask.mean())
  print(f"\ntotal ROI bins: {int(full_mask.sum())} / {L}")
  print(f"total ROI coverage fraction: {coverage:.4f} ({coverage * 100:.2f}%)")
  cov_ok = 0.40 <= coverage <= 0.48
  print(f"coverage ~44% sanity: {'OK' if cov_ok else 'WARN (off expected ~0.44)'}")

  print("\n[CHECK 1] ROI landing: " + ("PASS" if (all_ok and cov_ok) else "FAIL"))
  return full_mask


# --------------------------------------------------------------------------- #
# 2. Overlay plot of mean magnitude spectra (SIM / BigGABA / fake) + mask
# --------------------------------------------------------------------------- #
def _complex_from_ri(arr_ri: np.ndarray) -> np.ndarray:
  """arr_ri shape (..., 2, L) -> complex (..., L)."""
  return arr_ri[..., 0, :] + 1j * arr_ri[..., 1, :]


def load_sim_mean_mag(sim_path: Path) -> np.ndarray | None:
  if not sim_path.exists():
    print(f"  [skip] SIM dataset not found: {sim_path}")
    return None
  try:
    from mrsnet import dataset
    ds = dataset.Dataset.load(str(sim_path), force_clean=True)
    sim_arr, _ = ds.export(
        high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L,
        acquisitions=["edit_off"], datatype=["real", "imaginary"],
        normalise=True, export_concentrations=False, verbose=0,
    )
    # sim_arr shape (N, 1(acq), 2(datatype), L)
    sim_ri = sim_arr[:, 0].astype(np.float32)  # (N, 2, L)
    mag = np.abs(_complex_from_ri(sim_ri))
    print(f"  [ok]  SIM loaded: {sim_ri.shape[0]} samples")
    return mag.mean(axis=0)
  except Exception as exc:  # noqa: BLE001
    print(f"  [skip] SIM load failed: {exc}")
    return None


def load_biggaba_mean_mag(biggaba_root: Path) -> np.ndarray | None:
  if not biggaba_root.exists():
    print(f"  [skip] BigGABA root not found: {biggaba_root}")
    return None
  try:
    from mrsnet.generative_data import build_biggaba
    _, bg_off = build_biggaba(str(biggaba_root), mode="off", target_len=L, post_norm="max")
    if bg_off is None or getattr(bg_off, "size", 0) == 0:
      print("  [skip] BigGABA pool empty for mode=off")
      return None
    mag = np.abs(_complex_from_ri(bg_off))  # bg_off (N, 2, L)
    print(f"  [ok]  BigGABA loaded: {bg_off.shape[0]} samples")
    return mag.mean(axis=0)
  except Exception as exc:  # noqa: BLE001
    print(f"  [skip] BigGABA load failed: {exc}")
    return None


def load_fake(fake_joblib: Path) -> np.ndarray | None:
  """Return fake OFF spectra as (N, 2, L) real/imag, or None."""
  if not fake_joblib.exists():
    print(f"  [skip] fake export not found: {fake_joblib}")
    return None
  try:
    import joblib
    obj = joblib.load(fake_joblib)
    if isinstance(obj, dict):
      key = "edit_off" if "edit_off" in obj else next(iter(obj))
      arr = obj[key]
    else:
      arr = obj
    arr = np.asarray(arr)
    # expected (N, 1, 2, L) -> squeeze the singleton acq axis
    if arr.ndim == 4 and arr.shape[1] == 1:
      arr = arr[:, 0]
    arr = arr.astype(np.float32)  # (N, 2, L)
    print(f"  [ok]  fake export loaded: shape {arr.shape}")
    return arr
  except Exception as exc:  # noqa: BLE001
    print(f"  [skip] fake load failed: {exc}")
    return None


def overlay_plot(mask: np.ndarray, ranges_str: str,
                 sim_mag, bg_mag, fake_ri, out_png: Path) -> None:
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  out_png.parent.mkdir(parents=True, exist_ok=True)
  section("2. OVERLAY PLOT (mean magnitude spectra + ROI shading)")
  ppm = _ppm_axis(L)
  fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

  series = [
      ("SIM (clean, normalised)", sim_mag, "tab:blue"),
      ("BigGABA real (off, max-norm)", bg_mag, "tab:green"),
      ("CycleGAN fake (off export)", None, "tab:red"),
  ]
  fake_mag = None
  if fake_ri is not None:
    fake_mag = np.abs(_complex_from_ri(fake_ri)).mean(axis=0)
  series[2] = (series[2][0], fake_mag, series[2][2])

  ranges = _parse_ranges(ranges_str)
  for ax, (label, data, color) in zip(axes, series):
    # shade ROI windows
    for lo, hi in ranges:
      ax.axvspan(lo, hi, color="gold", alpha=0.25, lw=0)
    if data is not None:
      ax.plot(ppm, data, color=color, lw=0.9, label=label)
    else:
      ax.text(0.5, 0.5, f"{label}: unavailable", transform=ax.transAxes,
              ha="center", va="center", color="gray")
    # annotate peaks (negative-ppm position)
    for pname, ppos in PEAK_PPM.items():
      ax.axvline(-ppos, color="k", ls=":", lw=0.5, alpha=0.4)
    ax.set_ylabel("mean |spectrum|")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.2)

  axes[-1].set_xlabel("ppm (internal negative-ppm axis; gold = ROI windows)")
  # secondary positive-ppm ticks
  sec = axes[0].secondary_xaxis("top", functions=(lambda x: -x, lambda x: -x))
  sec.set_xlabel("ppm (positive convention)")
  fig.suptitle("Phase-0 audit: ROI mask landing across SIM / BigGABA / fake", y=0.995)
  fig.tight_layout(rect=(0, 0, 1, 0.97))
  fig.savefig(out_png, dpi=130)
  plt.close(fig)
  print(f"  saved overlay PNG -> {out_png}")


# --------------------------------------------------------------------------- #
# 3. Normalisation check (stored scale + MRSNet load-time renormalisation)
# --------------------------------------------------------------------------- #
def mrsnet_renorm(fake_ri: np.ndarray) -> np.ndarray:
  """Replicate mrsnet.dataset._export_spectra_with_gan_cache normalisation.

  For an edit_off-only export, denom = per-sample max(|edit_off complex|),
  and the complex spectrum is divided by it (so per-sample max-mag -> 1).
  Returns the renormalised magnitude (N, L).
  """
  comp = _complex_from_ri(fake_ri)  # (N, L) complex
  mag = np.abs(comp)
  denom = mag.max(axis=1, keepdims=True)
  denom = np.where(denom != 0, denom, 1.0)
  return mag / denom


def audit_normalisation(fake_ri) -> bool:
  section("3. NORMALISATION CHECK (MRSNet --gan_path contract)")
  if fake_ri is None:
    print("  [skip] fake export unavailable -> cannot verify normalisation")
    print("\n[CHECK 3] normalisation: SKIP")
    return False

  comp = _complex_from_ri(fake_ri)
  stored_max = np.abs(comp).max(axis=1)  # per-sample max magnitude as stored
  print(f"stored per-sample max|magnitude|:  "
        f"mean={stored_max.mean():.4f}  min={stored_max.min():.4f}  "
        f"max={stored_max.max():.4f}  std={stored_max.std():.4f}")
  print("  (note: ROI noise injection can push the stored max off 1.0; "
        "MRSNet renormalises at load time, so this only documents the raw scale)")

  renorm = mrsnet_renorm(fake_ri)
  renorm_max = renorm.max(axis=1)
  err = np.abs(renorm_max - 1.0)
  print(f"after MRSNet load-time renorm, per-sample max|mag|:  "
        f"mean={renorm_max.mean():.6f}  max_abs_err={err.max():.2e}")

  # The contract MRSNet enforces: after load, per-sample max == 1.
  contract_ok = err.max() < 1e-5
  print(f"\nMRSNet-input contract (per-sample max-mag == 1 after load): "
        f"{'PASS' if contract_ok else 'FAIL'}")

  # Document whether stored == MRSNet-input (i.e. export already at max-1)
  stored_close = np.abs(stored_max - 1.0).max() < 1e-3
  print(f"stored export already at max-mag==1 (export==MRSNet-input w/o rescale): "
        f"{'YES' if stored_close else 'NO (renormalised at load; values rescaled)'}")
  if not stored_close:
    print("  -> EXPECTED: ROI injection (sim + 0.5*highpass(real)) perturbs the "
          "max bin; SIM was exported at max-1, the injected ROI term shifts it. "
          "MRSNet's per-sample renorm absorbs this, so downstream input is correct.")

  print("\n[CHECK 3] normalisation: " + ("PASS" if contract_ok else "FAIL"))
  return contract_ok


# --------------------------------------------------------------------------- #
def t0_candidate_input(pair: np.ndarray, protected: np.ndarray,
                       restricted: bool, floor: float) -> tuple[np.ndarray, np.ndarray]:
  """Diagnostic ONLY: draft max-|OFF(P)| scale, shared by four channels.

  This is not connected to training or benchmark loading. The protocol must
  choose its statistic/floor and validate the integrated paths separately.
  """
  from models.cyclegan.matched_inputs import finalise_pair
  return finalise_pair(pair, protected, restricted, floor)


def audit_t0_construction(output: Path, legacy_joblib: Path | None = None) -> dict:
  """Small CPU/synthetic numerical gate, plus optional legacy OFF negative control."""
  import torch
  from models.cyclegan.GAN_check import export_cyclegan_mrsnet_gan as exporter

  torch.set_num_threads(1)
  mask = exporter._build_roi_mask(L, DEFAULT_ROI_RANGES, torch.device("cpu")).numpy()
  if not np.array_equal(mask, _build_roi_mask(L, DEFAULT_ROI_RANGES)):
    raise AssertionError("diagnostic mask differs from production exporter")
  rng = np.random.default_rng(20261002)
  # Arbitrary already-built paired spectra, not a replacement for an ADC-noise test.
  z = rng.normal(0, 0.1, (8, 2, 2, L)).astype(np.float32)
  donor = torch.from_numpy(rng.normal(0, 0.05, (8, 2, L)).astype(np.float32))
  texture = exporter._highpass(donor, 33).numpy()
  paste = z.copy()
  paste[:, 0] = (z[:, 0] + 0.5 * texture) * mask + (
      z[:, 0] + donor.numpy() - z[:, 0].mean(axis=0)
  ) * ~mask
  fake = z.copy()
  # D is an assembly stub. No generator is loaded, trained or evaluated.
  g_stub = rng.normal(0, 0.1, (8, 2, L)).astype(np.float32)
  fake[:, 0] = (z[:, 0] + 0.5 * texture) * mask + g_stub * ~mask
  report = {
      "status": "CONSTRUCTION_SMOKE_ONLY", "production_t0_complete": False,
      "seed": 20261002, "n_synthetic_pairs": 8, "length": L,
      "channel_order": ["OFF/ON", "real/imaginary"],
      "candidate_scale": "max complex magnitude of built OFF inside P",
      "candidate_floor": 1e-8, "settings_frozen": False,
      "mask": {"ranges": DEFAULT_ROI_RANGES, "bins": int(mask.sum()),
               "coverage": float(mask.mean()), "matches_exporter": True},
      "checks_by_dtype": {},
  }
  for dtype in (np.float32, np.float64):
    # 8 eps is a smoke tolerance for these elementwise post-build operations,
    # not a bound for FFT/interpolation/G/AMP in an integrated pipeline.
    tol = float(8 * np.finfo(dtype).eps)
    arms = {"A": z.astype(dtype), "B": z.astype(dtype),
            "C": paste.astype(dtype), "E": paste.astype(dtype), "D": fake.astype(dtype)}
    inputs = {a: t0_candidate_input(x, mask, a in ("B", "E"), 1e-8)
              for a, x in arms.items()}
    checks = {"rtol": tol, "atol_normalized_units": tol,
              "zero_nonroi_exact": {}, "paired": {}, "perturb_after_build": {}}
    for a in ("B", "E"):
      err = float(np.max(np.abs(inputs[a][0][..., ~mask])))
      assert err == 0, a
      checks["zero_nonroi_exact"][a] = err
    for full, restricted in (("A", "B"), ("C", "E")):
      u, s = inputs[full]
      v, t = inputs[restricted]
      np.testing.assert_allclose(u[..., mask], v[..., mask], rtol=tol, atol=tol)
      np.testing.assert_allclose(s, t, rtol=tol, atol=0)
      checks["paired"][full + "/" + restricted] = {
          "max_retained_difference": float(np.max(np.abs(u[..., mask] - v[..., mask]))),
          "max_scale_difference": float(np.max(np.abs(s - t))),
      }
    for a, x in arms.items():
      changed = x.copy()
      changed[..., ~mask] += dtype(100)
      v, t = t0_candidate_input(changed, mask, a in ("B", "E"), 1e-8)
      u, s = inputs[a]
      np.testing.assert_allclose(s, t, rtol=tol, atol=0)
      np.testing.assert_allclose(u[..., mask], v[..., mask], rtol=tol, atol=tol)
      # Independently check that ALL acquisitions/channels use the OFF scalar.
      np.testing.assert_allclose(u[..., mask], x[..., mask] / s[:, None, None, None],
                                 rtol=tol, atol=tol)
      checks["perturb_after_build"][a] = {
          "max_scale_difference": float(np.max(np.abs(s - t))),
          "max_retained_difference": float(np.max(np.abs(u[..., mask] - v[..., mask]))),
      }
    rejected = []
    for tag in ("zero_roi", "nonfinite", "below_floor"):
      bad = z.astype(dtype)
      if tag == "nonfinite":
        bad[0, 0, 0, 0] = np.nan
      else:
        bad[:, 0, :, mask] = 0 if tag == "zero_roi" else dtype(1e-10)
      try:
        t0_candidate_input(bad, mask, False, 1e-8)
      except ValueError:
        rejected.append(tag)
    assert len(rejected) == 3
    checks["invalid_exports_rejected"] = rejected
    report["checks_by_dtype"][np.dtype(dtype).name] = checks
  # Upstream filter mixing is deliberately a separate observation, not a failure
  # of post-build input restriction. Perturb only donor bins outside P.
  delta = torch.zeros_like(donor)
  delta[..., ~mask] = 1
  mixed = exporter._highpass(delta, 33).numpy()[..., mask]
  report["upstream_mixing"] = {
      "operator": "exact exporter HP: identity minus 33-bin reflect-padded average",
      "max_roi_change_for_unit_nonroi_donor_perturbation": float(np.max(np.abs(mixed))),
      "affected_roi_bins": int(np.any(mixed != 0, axis=(0, 1)).sum()),
      "not_tested": ["native FID FFT/cropping/interpolation", "donor preprocessing",
                     "global pre-normalisation", "generator input/receptive field", "AMP"],
  }
  if legacy_joblib is not None:
    import joblib
    from mrsnet.dataset import Dataset
    payload = joblib.load(legacy_joblib, mmap_mode="r")
    off = np.asarray(payload["edit_off"][:8, 0], dtype=np.float32).copy()
    if off.shape != (8, 2, L):
      raise ValueError("legacy control expects at least 8 OFF rows of length 2048")
    perturbed = off.copy()
    perturbed[..., ~mask] += 100
    def loaded(x):
      return np.stack([Dataset._export_spectra_with_gan_cache(
          {}, {"edit_off": x}, i, ["edit_off"], ["real", "imaginary"],
          -4.5, -1, L, True)[0] for i in range(8)])
    original, changed = loaded(off), loaded(perturbed)
    err = float(np.max(np.abs(original[..., mask] - changed[..., mask])))
    assert err > 1e-4, "legacy negative control failed to detect global-scale leakage"
    report["legacy_negative_control"] = {
        "path": str(legacy_joblib), "n_rows": 8, "scope": "OFF only, no paired ON",
        "max_retained_difference": err, "expected_nonroi_invariance_failure_detected": True,
    }
  paths = [Path(__file__), Path(exporter.__file__), REPO / "mrsnet" / "dataset.py",
           REPO / "models/cyclegan/matched_inputs.py"]
  report["source_sha256"] = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in paths}
  output = output.resolve()
  if not output.is_relative_to((REPO / "outputs").resolve()):
    raise ValueError("generated report must be under outputs/")
  if output.exists():
    raise FileExistsError("preserve previous receipt; choose a fresh output path")
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(f"T0 construction smoke PASS; production gate remains incomplete -> {output}")
  return report


def audit_t0_source_adapter(outdir: Path, sim_dir: Path, donor_manifest: Path,
                             debug_ckpt: Path, measured_folder: Path) -> dict:
  """Eight source rows + four confirmed TRAIN donors + native measured input.

  No fit/prediction/selection: a fixed historical G is a debug construction
  only. The 8-row SIM mean is not a production-population augmentation mean.
  """
  import gc
  import joblib
  import torch
  from mrsnet import dataset
  from mrsnet.generative_data import preprocess_csv_to_2ch, apply_2ch_normalization
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check import export_cyclegan_mrsnet_gan as exporter

  outdir = outdir.resolve()
  if not outdir.is_relative_to((REPO / "outputs").resolve()) or outdir.exists():
    raise ValueError("select a NEW directory under outputs/; preserve prior receipts")
  outdir.mkdir(parents=True)
  torch.set_num_threads(1)
  torch.use_deterministic_algorithms(True)
  hashes = {}
  def file_hash(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
      for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        digest.update(chunk)
    hashes[str(path)] = digest.hexdigest()
    return hashes[str(path)]

  indices = np.arange(8, dtype=np.int64)
  info_path = sim_dir / "info.joblib"
  file_hash(info_path)
  info = joblib.load(info_path)
  assert info["metabolites"] == list(mi.METABOLITES)
  labels = np.asarray([[info["concentrations"][int(i)][m] for m in mi.METABOLITES] for i in indices])
  cache, identities = {}, {}
  for kind in ("clean", "noisy"):
    source = sim_dir / f"spectra_{kind}.joblib"
    print(f"[source-adapter] reading existing {kind} SIM, no new noise", flush=True)
    before = file_hash(source)
    stat_before = source.stat()
    spectra = joblib.load(source)
    cache[kind] = mi.export_rows(spectra, indices)
    identities[kind] = [[str(spectra[int(i)][a].id) for a in ("edit_off", "edit_on")] for i in indices]
    assert len(spectra) == len(info["concentrations"])
    del spectra
    gc.collect()
    assert source.stat().st_size == stat_before.st_size and source.stat().st_mtime_ns == stat_before.st_mtime_ns
    assert before == file_hash(source), "source changed during read"
  assert identities["clean"] == identities["noisy"]
  for acq in range(2):
    assert np.all(np.max(np.abs(cache["noisy"][:, acq] - cache["clean"][:, acq]), axis=(1, 2)) > 0)
  file_hash(donor_manifest)
  manifest = json.loads(donor_manifest.read_text())
  rows = sorted(manifest["training_rows"], key=lambda r: r["training_rank"])[:4]
  measured_donors, selected = [], []
  for row in rows:
    assert row["training_membership"] == "TRAIN" and row["is_representative"]
    channels, paths = [], []
    for acq in ("off", "on"):
      path = Path(row[f"processed_{acq}"]["path"])
      assert file_hash(path) == row[f"{acq}_csv_sha256"]
      signal = preprocess_csv_to_2ch(str(path), L, remove_water_peak=False)
      if signal is None:
        raise ValueError("donor does not cover declared ppm window")
      channels.append(signal)
      paths.append(str(path))
    measured_donors.append(np.stack(channels))
    selected.append({"name": row["sample_name"], "training_rank": row["training_rank"], "paths_OFF_ON": paths})
  donor_pair = np.stack(measured_donors)
  assignment = np.random.default_rng(20261002).integers(0, len(rows), size=8)
  # Keep the existing exporter's donor convention: separate full-band real
  # and imaginary channel maxima (+eps), NOT one complex-magnitude scalar.
  # This upstream processing is NOT the final quantifier scale.
  # Raw CSV gains vary radically by vendor; never add them straight to SIM.
  raw_donor_scale = np.hypot(donor_pair[:, 0, 0], donor_pair[:, 0, 1]).max(axis=-1)
  if not np.isfinite(raw_donor_scale).all() or np.any(raw_donor_scale < 1e-8):
    raise ValueError("unusable donor scale; stop debug instead of replacing a donor")
  donor_off_pool = apply_2ch_normalization(donor_pair[:, 0], method="max")
  donor_channel_scales = np.max(np.abs(donor_pair[:, 0]), axis=-1) + 1e-8
  np.testing.assert_array_equal(donor_off_pool, donor_pair[:, 0] / donor_channel_scales[..., None])
  donor_off = donor_off_pool[assignment].copy()
  cfg_path = debug_ckpt / "OFF_model_config.json"
  weights_path = debug_ckpt / "OFF_EXP_G.pth"
  file_hash(cfg_path)
  file_hash(weights_path)
  cfg = json.loads(cfg_path.read_text())
  assert cfg["d_spectral_norm"] and cfg["d_no_norm"]
  g = exporter._build_g_sim_to_exp(cfg).cpu().eval()
  g.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
  with torch.no_grad():
    g_off = g(torch.from_numpy(cache["noisy"][:, 0].copy())).numpy()
  pairs = mi.build_matched_pairs(cache["noisy"], donor_off, cache["noisy"][:, 0].mean(axis=0), g_off)
  mask = mi.protected_mask()
  assert np.array_equal(mask, exporter._build_roi_mask(L, mi.ROI_RANGES, torch.device("cpu")).numpy())
  training = {a: mi.training_data(pairs, cache["clean"], labels, a) for a in sorted(mi.ARMS)}
  check = {}
  for a in sorted(mi.ARMS):
    data, scales = training[a]
    eq, s = mi.evaluation_input(pairs[a], a)
    np.testing.assert_array_equal(data[0], eq)
    np.testing.assert_array_equal(scales["input_scale"], s)
    changed = pairs[a].copy()
    changed[..., ~mask] += 100
    perturbed, ps = mi.evaluation_input(changed, a)
    np.testing.assert_array_equal(ps, s)
    np.testing.assert_array_equal(perturbed[..., mask], data[0][..., mask])
    if a in mi.RESTRICTED_ARMS:
      assert np.count_nonzero(data[0][..., ~mask]) == np.count_nonzero(data[1][..., ~mask]) == 0
    np.testing.assert_array_equal(pairs[a][:, 1], cache["noisy"][:, 1])
    check[a] = {"outside_R_zero": a in mi.RESTRICTED_ARMS,
                "postbuild_retained_max_difference": 0.0, "postbuild_scale_max_difference": 0.0,
                "input_scales": s.tolist(), "clean_target_scales": scales["clean_target_scale"].tolist()}
  for a, b in (("A", "B"), ("C", "E"), ("C", "D")):
    for field in (0, 1):
      np.testing.assert_array_equal(training[a][0][field][..., mask], training[b][0][field][..., mask])
    np.testing.assert_array_equal(training[a][1]["input_scale"], training[b][1]["input_scale"])
  for row in selected:
    for path in row["paths_OFF_ON"]:
      expected = hashes[path]
      assert file_hash(path) == expected
  # Native benchmark source -> unnormalised paired data -> same evaluation adapter.
  # Use a declared benchmark folder, no prediction and no reference-error computation.
  seq_path = measured_folder.parent.parent / "benchmark_sequences.json"
  file_hash(seq_path)
  seq = json.loads(seq_path.read_text())
  assert measured_folder.name in seq[measured_folder.parent.name]
  for path in sorted(measured_folder.rglob("*")):
    if path.is_file() and path.suffix.lower() in (".ima", ".csv"):
      file_hash(path)
  measured, names = mi.measured_rows(str(measured_folder), np.array([0], dtype=np.int64))
  for a in sorted(mi.ARMS):
    u, s = mi.evaluation_input(measured, a)
    changed = measured.copy()
    changed[..., ~mask] += 100
    v, t = mi.evaluation_input(changed, a)
    np.testing.assert_array_equal(s, t)
    np.testing.assert_array_equal(u[..., mask], v[..., mask])
    if a in mi.RESTRICTED_ARMS:
      assert not np.count_nonzero(u[..., ~mask])
  delta = torch.zeros_like(torch.from_numpy(donor_off))
  delta[..., ~mask] = 1
  mixing = exporter._highpass(delta, 33).numpy()[..., mask]
  donor_changed = donor_pair[:, 0].copy()
  donor_changed[..., ~mask] += 100 * donor_channel_scales[..., None]
  donor_changed_normalised = apply_2ch_normalization(donor_changed, method="max")
  donor_scale_mixing = float(np.max(np.abs(donor_changed_normalised[..., mask] - donor_off_pool[..., mask])))
  assert donor_scale_mixing > 0, "legacy upstream donor normalization control did not detect mixing"
  arrays = {"clean": cache["clean"], "noisy": cache["noisy"], "labels_raw": labels,
            "source_indices": indices, "donor_pair_raw": donor_pair, "donor_off_pool": donor_off_pool,
            "donor_raw_OFF_complex_max_qc": raw_donor_scale,
            "donor_channel_denominators": donor_channel_scales, "donor_assignment": assignment,
            "measured_raw": measured}
  for a, (data, scales) in training.items():
    arrays.update({f"{a}_input": data[0], f"{a}_target": data[1], f"{a}_labels_sum": data[2],
                   f"{a}_input_scale": scales["input_scale"]})
  np.savez_compressed(outdir / "source_adapter_arrays.npz", **arrays)
  file_hash(outdir / "source_adapter_arrays.npz")
  for path in (Path(__file__), REPO / "models/cyclegan/matched_inputs.py",
               REPO / "mrsnet/dataset.py", REPO / "mrsnet/generative_data.py", REPO / "mrsnet/spectrum.py"):
    file_hash(path)
  report = {
      "status": "SOURCE_ADAPTER_DEBUG_PASS_NOT_PRIMARY_RUN", "production_t0_complete": False,
      "primary_training_authorised_by_this_receipt": False, "source_indices": indices.tolist(),
      "source_OFF_ON_ids": identities, "noise_step": "reuse existing spectra_noisy once; no additional noise",
      "scale": "max complex magnitude of built OFF inside P", "floor": 1e-8,
      "dtype": "float32", "rtol_atol_postbuild": float(8 * np.finfo(np.float32).eps),
      "checks_exact_in_this_sample": check, "shared_pairs_A_B_C_E": True,
      "shared_C_D_E_texture": True, "donor_rows_diagnostic_only": selected,
      "donor_assignment": assignment.tolist(), "augmentation_mean_scope": "eight noisy SIM rows, debug only",
      "units": "native noisy SIM amplitude retained; donor OFF uses legacy per-real/imag-channel full-band max normalization; no per-arm SIM pre-normalisation",
      "donor_pre_normalisation": {"source": "existing apply_2ch_normalization(method=max)",
                                  "raw_OFF_complex_max_qc_not_denominator": raw_donor_scale.tolist(),
                                  "actual_real_imag_denominators": donor_channel_scales.tolist(),
                                  "retained_donor_change_for_nonroi_perturbation": donor_scale_mixing,
                                  "raw_scale_max_min_ratio": float(raw_donor_scale.max() / raw_donor_scale.min()),
                                  "scope": "augmentation donor only, not quantifier s(P*z_a)"},
      "generator": {"purpose": "fixed historical debug only, new noisy raw input not an exact historical replay",
                    "checkpoint": str(debug_ckpt), "retrained": False},
      "measured_entry": {"folder": str(measured_folder), "names": names, "n": len(measured),
                         "source_parser": "shared Dataset.load_dicoms/B0 then export_rows(normalise=False)",
                         "R_s_checks": "PASS all five arms", "predictions_computed": False},
      "mixing_log": ["SIM cached ADC noise FFT predates this run; time-domain RNG not recovered",
                     "shared Spectrum.rescale_fft crops/interpolates before final restriction",
                     "processed donor FID -> FFT -> ppm interpolation; no new ECC/phase/water correction",
                     "legacy independent real/imaginary donor full-band maxima can change complex phase and mix nonROI donor changes into ROI; preserved for debug, not final quantifier scale",
                     "native measured shared B0 correction and resampling occur before final restriction",
                     "G receives raw noisy OFF; upstream receptive-field/InstanceNorm mixing remains debug scope",
                     {"operator": "exact 33-bin donor HP", "affected_roi_bins": int(np.any(mixing != 0, axis=(0, 1)).sum()),
                      "max_roi_change_per_unit_nonroi_donor_change": float(np.max(np.abs(mixing)))}],
      "remaining": ["Freeze complete T1a settings and source/donor amplitude convention",
                    "Use declared full training mean, donor assignments, simulation split and fresh G per block",
                    "Validate actual quantifier compile path and full train/benchmark run integration",
                    "Four-collection overlap/preparation metadata, optional task decisions and challenge/probe settings"],
      "source_sha256": hashes,
  }
  (outdir / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(f"[source-adapter] PASS source/mask/scale/measured wiring, no training or predictions -> {outdir}")
  return report


def check_simulation_ab(clean: np.ndarray, noisy: np.ndarray, labels: np.ndarray) -> dict:
  """Validate full-band OFF scaling and optional A/B masking without donors or models."""
  from models.cyclegan import matched_inputs as mi
  mask = mi.protected_mask(noisy.shape[-1])
  pairs = {"A": noisy, "B": noisy}
  full, fs = mi.training_data(pairs, clean, labels, "A")
  restricted, rs = mi.training_data(pairs, clean, labels, "B")
  for field in (0, 1):
    np.testing.assert_array_equal(full[field][..., mask], restricted[field][..., mask])
    if np.count_nonzero(restricted[field][..., ~mask]):
      raise ValueError("restricted A/B input or clean target contains non-ROI values")
  for key in ("input_scale", "clean_target_scale"):
    np.testing.assert_array_equal(fs[key], rs[key])
  np.testing.assert_array_equal(full[2], restricted[2])
  np.testing.assert_allclose(full[2].sum(axis=1), 1,
                             rtol=8 * np.finfo(np.float32).eps, atol=0)
  changed = noisy.copy()
  changed[..., ~mask] += np.asarray(100, dtype=noisy.dtype)
  expected_scale = np.hypot(changed[:, 0, 0], changed[:, 0, 1]).max(axis=-1)
  retained = changed[:, :, [1, 0], :][..., mask] / expected_scale[:, None, None, None]
  for arm, data in (("A", full), ("B", restricted)):
    evaluated, scale = mi.evaluation_input(noisy, arm)
    perturbed, other_scale = mi.evaluation_input(changed, arm)
    np.testing.assert_array_equal(evaluated, data[0])
    np.testing.assert_array_equal(scale, fs["input_scale"])
    np.testing.assert_array_equal(other_scale, expected_scale)
    np.testing.assert_array_equal(perturbed[..., mask], retained)
  return {"input_scale": fs["input_scale"],
          "clean_target_scale": fs["clean_target_scale"],
          "labels_sum": full[2], "checks_exact": True}


def audit_simulation_contract(outdir: Path, sim_dir: Path, source_cache: Path) -> dict:
  """Full SIM identity/label/A-B validation, not a complete five-arm T0 gate.

  Load only the local source files already hash-bound by source_adapter_v4.
  Keep clean arrays in memory and export noisy rows in bounded batches; do
  not read donors, generator weights, phantom spectra or reference labels.
  """
  import csv
  import gc
  import joblib
  from datetime import datetime, timezone
  from models.cyclegan import matched_inputs as mi

  outdir = outdir.resolve()
  if not outdir.is_relative_to((REPO / "outputs").resolve()) or outdir.exists():
    raise ValueError("select a NEW directory under outputs/; preserve prior receipts")
  prior_path = source_cache / "receipt.json"
  prior = json.loads(prior_path.read_text())
  if prior.get("status") != "SOURCE_ADAPTER_DEBUG_PASS_NOT_PRIMARY_RUN":
    raise ValueError("expected an existing source-backed adapter receipt")
  expected = {str(Path(p).resolve()): v for p, v in prior["source_sha256"].items()}
  hashes = {}
  def file_hash(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
      for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        digest.update(chunk)
    hashes[str(path)] = digest.hexdigest()
    return hashes[str(path)]

  sources = {kind: sim_dir / name for kind, name in (
      ("info", "info.joblib"), ("clean", "spectra_clean.joblib"),
      ("noisy", "spectra_noisy.joblib"))}
  for path in sources.values():
    if expected.get(str(path.resolve())) != file_hash(path):
      raise ValueError(f"SIM source not bound to the preceding receipt: {path}")
  file_hash(prior_path)
  info = joblib.load(sources["info"])
  if info["metabolites"] != list(mi.METABOLITES):
    raise ValueError("SIM metabolite order differs from the declared target order")
  labels = np.asarray([[r[m] for m in mi.METABOLITES]
                       for r in info["concentrations"]], dtype=np.float64)
  if labels.shape != (10000, 5) or not np.isfinite(labels).all() or np.any(labels < 0):
    raise ValueError("expected all 10000 finite nonnegative five-metabolite label rows")
  if np.any(labels.sum(axis=1) <= 0):
    raise ValueError("unusable concentration-target denominator; no row removal")
  n = len(labels)
  print(f"[sim-contract] loading {n} clean source pairs; no training", flush=True)
  spectra = joblib.load(sources["clean"])
  if len(spectra) != n:
    raise ValueError("clean SIM/label count mismatch")
  identities = [[str(row[a].id) for a in ("edit_off", "edit_on")] for row in spectra]
  if any(a != b for a, b in identities) or len({a for a, b in identities}) != n:
    raise ValueError("clean OFF/ON identities mismatch or source row IDs are not unique")
  clean = mi.export_rows(spectra, np.arange(n, dtype=np.int64))
  del spectra
  gc.collect()
  print("[sim-contract] loading existing noisy pairs; no new ADC draws", flush=True)
  spectra = joblib.load(sources["noisy"])
  if len(spectra) != n:
    raise ValueError("noisy SIM/label count mismatch")
  noisy_ids = [[str(row[a].id) for a in ("edit_off", "edit_on")] for row in spectra]
  if noisy_ids != identities:
    raise ValueError("clean/noisy OFF/ON ordered identities do not agree")
  outdir.mkdir(parents=True)
  manifest = outdir / "simulation10000.csv"
  fields = ["source_index", "OFF_id", "ON_id", *mi.METABOLITES,
            "input_scale", "clean_target_scale", "OFF_noise_max_abs",
            "ON_noise_max_abs", "clean_array_sha256", "noisy_array_sha256"]
  noise_counts = np.zeros(2, dtype=np.int64)
  input_range, target_range = [float("inf"), 0.0], [float("inf"), 0.0]
  with manifest.open("x", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for start in range(0, n, 64):
      indices = np.arange(start, min(start + 64, n), dtype=np.int64)
      noisy = mi.export_rows(spectra, indices)
      selected = clean[indices]
      checks = check_simulation_ab(selected, noisy, labels[indices])
      differences = np.abs(noisy - selected).max(axis=(2, 3))
      noise_counts += np.count_nonzero(differences > 0, axis=0)
      for key, bounds in (("input_scale", input_range), ("clean_target_scale", target_range)):
        bounds[0] = min(bounds[0], float(checks[key].min()))
        bounds[1] = max(bounds[1], float(checks[key].max()))
      for j, i in enumerate(indices):
        row = {"source_index": int(i), "OFF_id": identities[int(i)][0],
               "ON_id": identities[int(i)][1],
               "input_scale": float(checks["input_scale"][j]),
               "clean_target_scale": float(checks["clean_target_scale"][j]),
               "OFF_noise_max_abs": float(differences[j, 0]),
               "ON_noise_max_abs": float(differences[j, 1]),
               "clean_array_sha256": hashlib.sha256(selected[j].tobytes()).hexdigest(),
               "noisy_array_sha256": hashlib.sha256(noisy[j].tobytes()).hexdigest()}
        row.update({m: float(labels[int(i), k]) for k, m in enumerate(mi.METABOLITES)})
        writer.writerow(row)
      if start % 1024 == 0:
        print(f"[sim-contract] validated {indices[-1]+1}/{n} A/B rows", flush=True)
  del spectra, clean
  gc.collect()
  for path in sources.values():
    if expected[str(path.resolve())] != file_hash(path):
      raise ValueError("source file changed during the full SIM check")
  for path in (Path(__file__), REPO / "models/cyclegan/matched_inputs.py",
               REPO / "mrsnet/dataset.py", REPO / "mrsnet/spectrum.py"):
    file_hash(path)
  report = {
      "status": "FULL_SIM_IDENTITY_AND_AB_CONTRACT_PASS_PARTIAL_T0_T1A",
      "verified_at": datetime.now(timezone.utc).isoformat(), "rows": n,
      "unique_source_ids": n, "source_sha256": dict(hashes),
      "manifest": str(manifest), "manifest_sha256": file_hash(manifest),
      "metabolite_order": list(mi.METABOLITES), "dtype": "float32",
      "source_export": "native unnormalised OFF/ON real/imaginary, 2048 bins",
      "noise_policy": "reuse spectra_noisy once; no additional ADC draws or per-arm noise",
      "noise_changed_rows_OFF_ON": noise_counts.tolist(),
      "checks": {"ordered_clean_noisy_OFF_ON_ids_equal": True,
                 "A_B_retained_input_and_target_equal": True,
                 "A_B_input_and_clean_scales_equal": True,
                 "B_nonROI_input_and_target_exact_zero": True,
                 "postbuild_nonROI_perturbation_matches_full_band_rescaling": True,
                 "training_evaluation_input_equal": True,
                 "sum_normalised_labels_valid": True},
      "scale": "full-band max complex magnitude of OFF; shared four channels",
      "floor": 1e-8,
      "input_scale_range": input_range, "clean_target_scale_range": target_range,
      "mixing_log": ["Cached ADC FFT predates this validation; RNG reconstruction not claimed",
                     "Native Spectrum.rescale_fft cropping/interpolation occurs before final R/s",
                     "No donors, high-pass operator, generator or measured preprocessing exercised"],
      "production_t0_complete": False, "training_authorised": False,
      "neural_training_performed": False, "phantom_predictions_computed": False,
      "remaining": ["C/E/D full construction, donor decision and assignments, fresh G per block",
                    "Simulation split and declared training-population mean",
                    "Preparation metadata and other T1a settings/protocol freeze"]}
  (outdir / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(f"[sim-contract] PASS full SIM/A-B; production T0/T1a remain open -> {outdir}", flush=True)
  return report


def candidate_simulation_split(rows: list[dict], seed: int, train_fraction: float):
  """Mirror shared Split's seeded shuffle/rounded cut, at source-pair level.

  Return membership and assignment rank in source order, not a training-shuffle
  seed or five independent blocks. Never drop invalid or duplicate identities.
  """
  from models.cyclegan.matched_inputs import METABOLITES
  if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
    raise ValueError("split seed must be an explicit uint32 integer")
  if not np.isfinite(train_fraction) or not 0 < train_fraction < 1:
    raise ValueError("train fraction must be finite and strictly between zero and one")
  n = len(rows)
  cut = int(np.round(n * train_fraction))
  if not 0 < cut < n:
    raise ValueError("both TRAIN and SIM-validation must contain source pairs")
  if [int(row['source_index']) for row in rows] != list(range(n)):
    raise ValueError("source indices must be complete, unique and in source order")
  if any(row['OFF_id'] != row['ON_id'] for row in rows) or len({row['OFF_id'] for row in rows}) != n:
    raise ValueError("source OFF/ON identities must agree and be unique")
  labels = np.asarray([[float(row[m]) for m in METABOLITES] for row in rows])
  if not np.isfinite(labels).all() or np.any(labels < 0) or np.any(labels.sum(axis=1) <= 0):
    raise ValueError("invalid source labels; row removal is not permitted")
  indices = np.arange(n, dtype=np.int64)
  np.random.default_rng(seed).shuffle(indices)
  train = np.zeros(n, dtype=bool)
  train[indices[:cut]] = True
  rank = np.empty(n, dtype=np.int64)
  rank[indices] = np.arange(n)
  for field in ('clean_array_sha256', 'noisy_array_sha256'):
    values = [row[field] for row in rows]
    if any(len(v) != 64 or any(c not in '0123456789abcdef' for c in v) for v in values):
      raise ValueError(f"invalid array content hash: {field}")
    if {v for v, t in zip(values, train) if t} & {v for v, t in zip(values, train) if not t}:
      raise ValueError(f"identical source arrays cross TRAIN/validation: {field}")
  return train, rank


def audit_simulation_split(outdir: Path, contract_dir: Path, seed: int, train_fraction: float) -> dict:
  """Prepare an auditable candidate, not a frozen T1a or formal training run."""
  import csv
  from datetime import datetime, timezone
  outdir = outdir.resolve()
  if not outdir.is_relative_to((REPO / 'outputs').resolve()) or outdir.exists():
    raise ValueError("select a NEW directory under outputs/; preserve prior receipts")
  contract_dir = contract_dir.resolve()
  receipt_path, check_path = contract_dir / 'receipt.json', contract_dir / 'independent_check.json'
  manifest = contract_dir / 'simulation10000.csv'
  def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
  prior = json.loads(receipt_path.read_text())
  independent = json.loads(check_path.read_text())
  if (prior.get('status') != 'FULL_SIM_IDENTITY_AND_AB_CONTRACT_PASS_PARTIAL_T0_T1A'
          or independent.get('status') != 'PASS_FULL_SIM_AB_ONLY_NOT_COMPLETE_T0_T1A'
          or independent.get('receipt_sha256') != sha(receipt_path)
          or independent.get('manifest_sha256') != sha(manifest)
          or prior.get('manifest_sha256') != sha(manifest)):
    raise ValueError("full SIM manifest/receipt is not bound to the independent source check")
  with manifest.open(newline='') as stream:
    reader = csv.DictReader(stream)
    fields, rows = reader.fieldnames, list(reader)
  if len(rows) != 10000 or prior.get('rows') != len(rows):
    raise ValueError("expected the complete verified 10000-row SIM manifest")
  train, rank = candidate_simulation_split(rows, seed, train_fraction)
  extra_fields = ['candidate_split_id', 'role', 'permutation_rank']
  if set(extra_fields) & set(fields):
    raise ValueError("source manifest already contains partition fields")
  source_hashes = {str(p): sha(p) for p in (manifest, receipt_path, check_path)}
  outdir.mkdir(parents=True)
  split_path = outdir / 'simulation_split_candidate.csv'
  with split_path.open('x', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=extra_fields + fields)
    writer.writeheader()
    for i, row in enumerate(rows):
      writer.writerow({'candidate_split_id': 'candidate_holdout_v1',
                       'role': 'TRAIN' if train[i] else 'SIM_VALIDATION',
                       'permutation_rank': int(rank[i]), **row})
  if any(sha(p) != value for p, value in source_hashes.items()):
    raise ValueError("source evidence changed while constructing candidate split")
  report = {
      'status': 'SIM_SHARED_SPLIT_CANDIDATE_PASS_NOT_FROZEN_T1A',
      'verified_at': datetime.now(timezone.utc).isoformat(),
      'candidate_settings': {'split_seed': seed, 'train_fraction': train_fraction,
                             'algorithm': 'default_rng(seed).shuffle(arange(n)); round(n * train_fraction)',
                             'algorithm_reference': 'mrsnet/train.py::Split.train',
                             'seed_scope': 'candidate SIM membership only; not model/donor/G/shuffle seeds',
                             'row_order': 'original source order; permutation_rank records assignment shuffle'},
      'rows': len(rows), 'TRAIN': int(train.sum()), 'SIM_VALIDATION': int((~train).sum()),
      'planned_shared_arms': ['A', 'B', 'C', 'D', 'E'],
      'checks': {'complete_source_identity_coverage': True, 'OFF_ON_kept_together': True,
                 'identity_overlap': 0, 'clean_and_noisy_array_hash_overlap': 0,
                 'all_source_fields_preserved': True, 'source_evidence_unchanged': True},
      'source_evidence_sha256': source_hashes,
      'implementation_sha256': {str(p): sha(p) for p in (
          Path(__file__), REPO / 'mrsnet/train.py', REPO / 'tests/test_cyclegan_matched_inputs.py')},
      'manifest': str(split_path), 'manifest_sha256': sha(split_path),
      'environment': {'python': sys.version, 'numpy': np.__version__, 'bit_generator': 'PCG64'},
      'training_population_candidate': 'TRAIN source indices only; no mean computed or donor decision made',
      'raw_source_arrays_reloaded': False, 'phantom_or_donor_inputs_read': False,
      'neural_training_performed': False, 'primary_settings_frozen': False,
      'production_T0_T1a_completed': False, 'formal_T2_T3_started': False,
      'remaining': ['Confirm primary split policy/seed schedule and budget-based block/repeat counts',
                    'Primary donor/preparation TODO and full C/E/D contracts remain open',
                    'Complete other T1a settings and protocol version/date before formal training']}
  (outdir / 'receipt.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
  print(f"[sim-split] PASS candidate {int(train.sum())}/{int((~train).sum())}; not frozen T1a -> {outdir}", flush=True)
  return report


def audit_execution_preparation(outdir: Path, settings_path: Path) -> dict:
  """Prepare adopted SIM blocks and full-population C/E engineering checks.

  The complete current mixed donor inventory is a technical pool candidate.
  Filename groups are kept together but are not certified person/session IDs.
  No historical G is substituted for the fresh D required by the primary study.
  """
  import csv
  import gc
  import joblib
  import torch
  from mrsnet.generative_data import preprocess_csv_to_2ch
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _highpass

  outdir = outdir.resolve()
  if not outdir.is_relative_to((REPO / 'outputs').resolve()) or outdir.exists():
    raise ValueError('select a NEW execution preparation directory under outputs/')
  settings_path = settings_path.resolve()
  settings_hash = sha256(settings_path)
  settings = json.loads(settings_path.read_text())
  decision = settings['shared_augmentation']['primary_donor_preprocessing_decision']
  if not decision or not decision.get('author_approved') or not settings['execution_authorisation']:
    raise ValueError('core execution and donor scale must be adopted before preparation')
  contract = (REPO / settings['simulation']['full_source_contract_receipt']).parent
  manifest = REPO / settings['simulation']['verified_source_content_manifest']
  prior = json.loads((contract / 'receipt.json').read_text())
  independent = json.loads((contract / 'independent_check.json').read_text())
  if (sha256(manifest) != prior['manifest_sha256']
          or independent['manifest_sha256'] != sha256(manifest)
          or independent['receipt_sha256'] != sha256(contract / 'receipt.json')):
    raise ValueError('SIM identity evidence is not independently bound')
  with manifest.open(newline='') as stream:
    rows = list(csv.DictReader(stream))
  n = len(rows)
  if n != 10000:
    raise ValueError('expected all10000 SIM rows')
  source = REPO / settings['simulation']['directory'] / settings['simulation']['noisy_filename']
  expected_sources = {str(Path(p).resolve()): v for p, v in prior['source_sha256'].items()}
  source_hash = sha256(source)
  if source_hash != expected_sources[str(source.resolve())]:
    raise ValueError('noisy SIM source changed')
  inventory = REPO / settings['metadata']['donor_current_source_inventory']
  donor_receipt = json.loads((inventory.parent / 'receipt.json').read_text())
  # The metadata audit binds generated inventories under output_sha256.
  inventory_hash = sha256(inventory)
  all_bound_hashes = json.dumps(donor_receipt)
  if inventory_hash not in all_bound_hashes:
    raise ValueError('donor source inventory is not bound to its metadata receipt')
  with inventory.open(newline='') as stream:
    donor_rows = list(csv.DictReader(stream))
  from models.cyclegan import donor_pool
  donor_pool.selection_of(donor_rows)
  outdir.mkdir(parents=True)
  (outdir / 'settings_snapshot.json').write_bytes(settings_path.read_bytes())
  torch.set_num_threads(1)
  torch.use_deterministic_algorithms(True)
  noisy = np.lib.format.open_memmap(outdir / 'noisy_native.npy', mode='w+', dtype=np.float32,
                                   shape=(n, 2, 2, L))
  print('[execution-prep] reading native noisy source once for matched construction', flush=True)
  spectra = joblib.load(source)
  if len(spectra) != n:
    raise ValueError('noisy SIM population changed')
  for start in range(0, n, 64):
    indices = np.arange(start, min(start+64, n), dtype=np.int64)
    batch = mi.export_rows(spectra, indices)
    for j, i in enumerate(indices):
      if (str(spectra[int(i)]['edit_off'].id) != rows[i]['OFF_id']
              or str(spectra[int(i)]['edit_on'].id) != rows[i]['ON_id']
              or hashlib.sha256(batch[j].tobytes()).hexdigest() != rows[i]['noisy_array_sha256']):
        raise ValueError('native source row differs from verified source manifest')
    noisy[indices] = batch
    if start % 2048 == 0:
      print(f'[execution-prep] native source {indices[-1]+1}/{n}', flush=True)
  noisy.flush()
  del spectra
  gc.collect()
  if sha256(source) != source_hash:
    raise ValueError('SIM source changed while exporting')
  raw = np.empty((len(donor_rows), 2, L), dtype=np.float32)
  for i, row in enumerate(donor_rows):
    path = Path(row['source_path'])
    if sha256(path) != row['OFF_file_sha256']:
      raise ValueError('donor file changed from inventory')
    value = preprocess_csv_to_2ch(str(path), L, remove_water_peak=False)
    if value is None:
      raise ValueError('donor does not cover requested window; no silent skipping')
    raw[i] = value
    if sha256(path) != row['OFF_file_sha256']:
      raise ValueError('donor changed while processing')
  donors, donor_scale = mi.normalise_donor_off(raw)
  gained, _ = mi.normalise_donor_off(raw*np.float32(3))
  np.testing.assert_allclose(donors, gained, rtol=8*np.finfo(np.float32).eps, atol=8*np.finfo(np.float32).eps)
  np.savez(outdir / 'donor_pool_engineering.npz', raw_off=raw, scaled_off=donors, input_scale=donor_scale)
  mask = mi.protected_mask()
  perturbed_donors = donors.copy()
  perturbed_donors[..., ~mask] += np.float32(1)
  hp_change = (_highpass(torch.from_numpy(perturbed_donors), 33)
               - _highpass(torch.from_numpy(donors.copy()), 33)).numpy()
  mixing_bins = np.flatnonzero(mask & np.any(hp_change != 0, axis=(0, 1))).tolist()
  del raw, gained, perturbed_donors, hp_change
  group_names = np.array([r['named_site_subject_group_candidate'] for r in donor_rows])
  unique_groups = np.unique(group_names)
  summaries = []
  block_manifest = []
  for block in settings['execution_proposal']['replication']['blocks']:
    folder = outdir / block['id']
    audit_simulation_split(folder, contract, int(block['split_seed']), .8)
    split_path = folder / 'simulation_split_candidate.csv'
    ti, vi, ledger = mi.split_manifest_indices(split_path, rows)
    train_members = set(ti.tolist())
    dti, dvi = donor_pool.partition(donor_rows, int(block['donor_assignment_seed']))
    ledger.update({'block': block['id'], 'donor_group_scope': 'filename grouping candidate only; not person/session-certified',
                   'G_input_units': 'native noisy OFF divided by its protected complex maximum',
                   'G_return_units': 'multiply output by recorded source input scalar before assembly'})
    gan_data = mi.prepare_gan_off(noisy, ti, vi, donors[dti], donors[dvi], ledger)
    # Source population mean is native noisy OFF, TRAIN only; float64
    # accumulation avoids a chunk-dependent mean while retaining float32 export.
    mean = noisy[ti, 0].mean(axis=0, dtype=np.float64).astype(np.float32)
    assignment = donor_pool.assignment(dti, int(block['donor_assignment_seed']), n)
    np.savez(folder / 'construction.npz', mean_sim_off=mean, donor_assignment=assignment,
             GAN_input_scale=gan_data['sim_input_scale'], donor_train_indices=dti,
             donor_validation_indices=dvi)
    errors = {'C_E_retained_input_and_scale_equal': True, 'E_nonROI_exact_zero': True,
              'noisy_ON_unchanged': True, 'postbuild_nonROI_invariance': True,
              'all_source_rows_retained': True}
    path = folder / 'construction_checks.csv'
    fields = ['source_index', 'OFF_id', 'role', 'donor_inventory_index', 'donor_OFF_file_sha256',
              'input_scalar', 'native_paste_sha256', 'C_input_sha256', 'E_input_sha256']
    with path.open('x', newline='') as stream:
      writer = csv.DictWriter(stream, fieldnames=fields)
      writer.writeheader()
      for start in range(0, n, 64):
        indices = np.arange(start, min(start+64, n), dtype=np.int64)
        z = np.asarray(noisy[indices])
        pairs = mi.build_matched_pairs(z, donors[assignment[indices]], mean)
        full, scale = mi.finalise_pair(pairs['C'], mask, False)
        restricted, rs = mi.finalise_pair(pairs['E'], mask, True)
        np.testing.assert_array_equal(full[..., mask], restricted[..., mask])
        np.testing.assert_array_equal(scale, rs)
        if np.count_nonzero(restricted[..., ~mask]):
          raise ValueError('restricted input is not zero outside P')
        np.testing.assert_array_equal(pairs['C'][:, 1], z[:, 1])
        changed = pairs['C'].copy(); changed[..., ~mask] += np.float32(100)
        after, after_scale = mi.finalise_pair(changed, mask, True)
        np.testing.assert_array_equal(after, restricted)
        np.testing.assert_array_equal(after_scale, scale)
        for j, i in enumerate(indices):
          donor_i = int(assignment[i])
          writer.writerow({'source_index': int(i), 'OFF_id': rows[i]['OFF_id'],
                           'role': 'TRAIN' if i in train_members else 'SIM_VALIDATION',
                           'donor_inventory_index': donor_i,
                           'donor_OFF_file_sha256': donor_rows[donor_i]['OFF_file_sha256'],
                           'input_scalar': float(scale[j]),
                           'native_paste_sha256': hashlib.sha256(pairs['C'][j].tobytes()).hexdigest(),
                           'C_input_sha256': hashlib.sha256(full[j].tobytes()).hexdigest(),
                           'E_input_sha256': hashlib.sha256(restricted[j].tobytes()).hexdigest()})
    summary = {'block': block['id'], 'source_rows': n, 'TRAIN': len(ti), 'SIM_VALIDATION': len(vi),
               'technical_donor_TRAIN': len(dti), 'technical_donor_validation': len(dvi),
               'filename_group_overlap': 0, 'checks': errors, 'source_ledger': ledger,
               'mean_rule': 'TRAIN noisy native OFF only; float64 accumulation -> float32',
               'construction_manifest_sha256': sha256(path),
               'D_scope': 'manifest ingestion and scale return tested; no fresh generator or D export'}
    summaries.append(summary)
    block_manifest.append({**block, 'SIM_manifest': str(split_path), 'SIM_manifest_sha256': sha256(split_path),
                           'construction_manifest': str(path), 'scope': 'engineering pool candidate; donor grouping not frozen'})
    print(f"[execution-prep] {block['id']} C/E full10000 PASS; donor grouping candidate only", flush=True)
    del gan_data
  if sha256(settings_path) != settings_hash or sha256(inventory) != inventory_hash:
    raise ValueError('settings/inventory changed during preparation')
  (outdir / 'blocks.json').write_text(json.dumps(block_manifest, indent=2, allow_nan=False)+'\n')
  report = {'status': 'PASS_ADOPTED_SPLITS_AND_FULL_CE_ENGINEERING_NOT_PRODUCTION_T0',
            'blocks': summaries, 'current_donor_source_rows': len(donor_rows),
            'adopted_donor_scale': decision, 'upstream_mixing_log':
                {'native_export': 'FFT crop/zero-fill before construction',
                 'highpass_kernel_bins': 33, 'protected_bins_affected_by_nonROI_perturbation': mixing_bins,
                 'highpass_scope': 'signed channel-wise reflect moving-average subtraction'},
            'source_sha256': {str(source): source_hash, str(manifest): sha256(manifest),
                              str(inventory): inventory_hash, str(settings_path): settings_hash,
                              str(Path(__file__)): sha256(Path(__file__)),
                              str(REPO/'models/cyclegan/matched_inputs.py'): sha256(REPO/'models/cyclegan/matched_inputs.py'),
                              str(REPO/'models/cyclegan/cyclegan_train_torch.py'): sha256(REPO/'models/cyclegan/cyclegan_train_torch.py')},
            'output_sha256': {str(p.relative_to(outdir)): sha256(p) for p in outdir.rglob('*') if p.is_file()},
            'neural_training_performed': False, 'phantom_predictions_computed': False,
            'production_T0_complete': False, 'T1a_complete': False,
            'remaining': ['source-backed donor person/session grouping and pool freeze',
                          'fresh D construction per evidential block', 'T1A-PREP-01 retained by author',
                          'final source/environment and protocol date/version; optional task decisions']}
  (outdir/'receipt.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
  return report


def audit_donor_preprocessing(outdir: Path, source_cache: Path) -> dict:
  """Contract checks on the SAME four TRAIN donors, not an accuracy comparison.

  Reuse the source-adapter cache, keeping SIM rows/noise/labels/assignments fixed.
  The protected complex scalar is a proposal, not a frozen primary recipe.
  Legacy diagnostics refer only to OFF: no historical paired-ON claim is made.
  """
  import torch
  from mrsnet.generative_data import apply_2ch_normalization
  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check import export_cyclegan_mrsnet_gan as exporter

  outdir = outdir.resolve()
  if not outdir.is_relative_to((REPO / "outputs").resolve()) or outdir.exists():
    raise ValueError("select a NEW donor audit directory under outputs/")
  source_cache = source_cache.resolve()
  receipt_path = source_cache / "receipt.json"
  cache_path = source_cache / "source_adapter_arrays.npz"
  hashes = {}
  def file_hash(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
      for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        digest.update(chunk)
    hashes[str(path)] = digest.hexdigest()
    return hashes[str(path)]

  file_hash(receipt_path)
  source = json.loads(receipt_path.read_text())
  assert source["status"] == "SOURCE_ADAPTER_DEBUG_PASS_NOT_PRIMARY_RUN"
  assert file_hash(cache_path) == source["source_sha256"][str(cache_path)]
  donor_rows = source["donor_rows_diagnostic_only"]
  for row in donor_rows:
    for path in row["paths_OFF_ON"]:
      assert file_hash(path) == source["source_sha256"][path]
  # Validate cached donor membership against the exact preceding manifest.
  manifest_key = "outputs/roi_design/roi_acquisition_metadata_v3_split_identity.json"
  manifest_path = REPO / manifest_key
  assert file_hash(manifest_path) == source["source_sha256"][manifest_key]
  manifest = json.loads(manifest_path.read_text())
  train_rows = sorted(manifest["training_rows"], key=lambda r: r["training_rank"])[:4]
  assert len(donor_rows) == len(train_rows) == 4
  for saved, row in zip(donor_rows, train_rows):
    assert row["training_membership"] == "TRAIN" and row["is_representative"]
    assert saved["name"] == row["sample_name"] and saved["training_rank"] == row["training_rank"]
    assert saved["paths_OFF_ON"] == [row[f"processed_{a}"]["path"] for a in ("off", "on")]
  with np.load(cache_path, allow_pickle=False) as data:
    raw = data["donor_pair_raw"].copy()
    noisy, clean, labels = (data[k].copy() for k in ("noisy", "clean", "labels_raw"))
    assignment = data["donor_assignment"].copy()
    legacy_saved = data["donor_off_pool"].copy()
    source_indices = data["source_indices"].copy()
  mask = mi.protected_mask(raw.shape[-1])
  full = np.ones_like(mask)
  tol = float(8 * np.finfo(np.float32).eps)
  off = raw[:, 0]
  amplitude = np.hypot(off[:, 0].astype(np.float64), off[:, 1].astype(np.float64))
  # Fixed support is numerical phase hygiene, not donor/sample selection.
  support = amplitude > amplitude.max(axis=-1, keepdims=True) * 1e-6
  assert support.any(axis=1).all()
  phase = np.arctan2(off[:, 1].astype(np.float64), off[:, 0].astype(np.float64))
  def phase_error(array):
    new_phase = np.arctan2(array[:, 1].astype(np.float64), array[:, 0].astype(np.float64))
    error = np.abs(np.angle(np.exp(1j * (new_phase - phase))))
    return [float(error[i, support[i]].max()) for i in range(len(off))]

  shared = {}
  scales = {}
  for name, region in (("shared_complex_full", full), ("shared_complex_protected", mask)):
    shared[name], scales[name] = mi.finalise_pair(raw, region, False)
  legacy = apply_2ch_normalization(off, method="max")
  np.testing.assert_array_equal(legacy, legacy_saved)
  # A positive scalar gain must cancel; phase rotation must commute with a
  # phase-preserving amplitude normalisation. Both use fixed, stated probes.
  gain = np.float32(7.0)
  theta = 0.63
  rotated = raw.copy()
  rotated[:, :, 0] = (raw[:, :, 0].astype(np.float64) * np.cos(theta)
                       - raw[:, :, 1].astype(np.float64) * np.sin(theta)).astype(np.float32)
  rotated[:, :, 1] = (raw[:, :, 0].astype(np.float64) * np.sin(theta)
                       + raw[:, :, 1].astype(np.float64) * np.cos(theta)).astype(np.float32)
  raw_full_scale = scales["shared_complex_full"]
  changed = raw.copy()
  changed[..., ~mask] += np.float32(100) * raw_full_scale[:, None, None, None]
  checks = {}
  arrays = {"source_indices": source_indices, "donor_assignment": assignment}
  for name, region in (("shared_complex_full", full), ("shared_complex_protected", mask)):
    pair, scale = shared[name], scales[name]
    increased, _ = mi.finalise_pair(raw * gain, region, False)
    np.testing.assert_allclose(pair, increased, rtol=tol, atol=tol)
    rotated_pair, _ = mi.finalise_pair(rotated, region, False)
    expected_rotation = pair.copy()
    expected_rotation[:, :, 0] = pair[:, :, 0] * np.cos(theta) - pair[:, :, 1] * np.sin(theta)
    expected_rotation[:, :, 1] = pair[:, :, 0] * np.sin(theta) + pair[:, :, 1] * np.cos(theta)
    np.testing.assert_allclose(rotated_pair, expected_rotation, rtol=tol, atol=tol)
    errors = phase_error(pair[:, 0])
    assert max(errors) < 2e-6
    # Independently confirm a common denominator across OFF/ON and R/I.
    np.testing.assert_array_equal(pair, raw / scale[:, None, None, None])
    perturbed, new_scale = mi.finalise_pair(changed, region, False)
    retained_change = float(np.abs(pair[..., mask] - perturbed[..., mask]).max())
    if name == "shared_complex_protected":
      np.testing.assert_array_equal(scale, new_scale)
      np.testing.assert_array_equal(pair[..., mask], perturbed[..., mask])
    else:
      assert retained_change > 0.1
    checks[name] = {
        "OFF_phase_error_max_rad_by_donor": errors,
        "shared_four_channel_denominator": True,
        "OFF_denominator_by_donor": scale.tolist(),
        "gain7_max_array_difference": float(np.abs(pair - increased).max()),
        "rotation0p63_max_array_difference": float(np.abs(rotated_pair - expected_rotation).max()),
        "nonroi_perturbation_retained_max_difference": retained_change,
        "nonroi_perturbation_scale_max_difference": float(np.abs(scale - new_scale).max()),
    }
    arrays[name] = pair
  legacy_changed = apply_2ch_normalization(changed[:, 0], method="max")
  legacy_phase = phase_error(legacy)
  assert max(legacy_phase) > 1e-4
  legacy_difference = float(np.abs(legacy[..., mask] - legacy_changed[..., mask]).max())
  assert legacy_difference > 0.1
  checks["legacy_per_channel_full_OFF_only"] = {
      "OFF_phase_error_max_rad_by_donor": legacy_phase,
      "shared_four_channel_denominator": False,
      "nonroi_perturbation_retained_max_difference": legacy_difference,
      "scope": "unchanged old OFF helper only; no paired-ON historical claim",
  }
  torch.set_num_threads(1)
  torch.use_deterministic_algorithms(True)
  # Candidate export wiring only. The existing 8-row debug mean is retained;
  # no fresh G, no target-derived preprocessing or new noise is introduced.
  proposed = shared["shared_complex_protected"][:, 0][assignment].copy()
  pairs = mi.build_matched_pairs(noisy, proposed, noisy[:, 0].mean(axis=0))
  assert "D" not in pairs
  training = {a: mi.training_data(pairs, clean, labels, a) for a in sorted(pairs)}
  for a, b in (("A", "B"), ("C", "E")):
    for field in (0, 1):
      np.testing.assert_array_equal(training[a][0][field][..., mask], training[b][0][field][..., mask])
    np.testing.assert_array_equal(training[a][1]["input_scale"], training[b][1]["input_scale"])
    assert not np.count_nonzero(training[b][0][0][..., ~mask])
    assert not np.count_nonzero(training[b][0][1][..., ~mask])
  for a, (data, scale) in training.items():
    np.testing.assert_array_equal(pairs[a][:, 1], noisy[:, 1])
    equivalent, denominator = mi.evaluation_input(pairs[a], a)
    np.testing.assert_array_equal(data[0], equivalent)
    np.testing.assert_array_equal(scale["input_scale"], denominator)
    for tag, array in zip(("input", "target", "labels_sum"), data):
      arrays[f"{a}_{tag}"] = array
    arrays[f"{a}_input_scale"] = denominator
  delta = torch.zeros_like(torch.from_numpy(proposed))
  delta[..., ~mask] = 1
  hp_change = exporter._highpass(delta, 33).numpy()[..., mask]
  hp_log = {"operator": "unchanged 33-bin reflect high-pass",
            "affected_roi_bins": int(np.any(hp_change != 0, axis=(0, 1)).sum()),
            "max_roi_change_per_unit_nonroi_donor_change": float(np.abs(hp_change).max()),
            "not_removed_by_protected_scalar": True}
  assert hp_log["affected_roi_bins"] == 96
  assert all(np.isfinite(array).all() for array in arrays.values())
  outdir.mkdir(parents=True)
  np.savez_compressed(outdir / "donor_contract_arrays.npz", **arrays)
  file_hash(outdir / "donor_contract_arrays.npz")
  for path in (Path(__file__), REPO / "models/cyclegan/matched_inputs.py",
               REPO / "mrsnet/generative_data.py", Path(exporter.__file__)):
    file_hash(path)
  report = {
      "status": "DONOR_PREPROCESSING_CONTRACT_DEBUG_PASS_PRIMARY_UNDECIDED",
      "source_cache_receipt": str(receipt_path), "source_indices": source_indices.tolist(),
      "donor_rows": donor_rows, "donor_assignment": assignment.tolist(),
      "scope": "same four TRAIN donors/eight noisy SIM rows; no new donors, held-out scores or phantom predictions",
      "checks": checks, "rtol_atol_array_checks": tol,
      "phase_support": "raw OFF magnitude > 1e-6 of each donor full-band OFF maximum; only excludes numerically undefined phase bins",
      "phase_max_tolerance_rad": 2e-6,
      "nonroi_probe": "add 100 * raw full-band complex OFF maximum to both R/I and both acquisitions outside P",
      "HP_mixing": hp_log,
      "candidate_C_E_wiring": "PASS shared raw paste, scalar, retained input/target; B/E exact zero outside P; same noisy ON; no D substitute",
      "proposed_policy": "one positive max-|raw donor OFF inside P| scalar shared across OFF/ON/real/imag; retain full donor before unchanged HP",
      "physical_units_calibrated": False,
      "interpretation": "explicit dimensionless donor amplitude convention; alpha0.5 is a numerical dose, not physical concentration calibration",
      "primary_donor_preprocessing_decision": None, "production_t0_complete": False,
      "remaining": ["author primary preprocessing choice", "full training mean/cache and primary donor pool/assignments",
                    "grouped identity overlap and complete T1a settings", "fresh generator/quantifier training and fidelity checks"],
      "source_sha256": hashes,
  }
  (outdir / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(f"Donor preprocessing contract PASS; primary choice remains open -> {outdir}")
  return report


def sha256(path: Path) -> str:
  with path.open("rb") as handle:
    return hashlib.file_digest(handle, "sha256").hexdigest()

def difference(actual: np.ndarray, expected: np.ndarray) -> dict:
  delta = np.asarray(actual, dtype=np.float64) - expected
  return {
      "exact": bool(np.array_equal(actual, expected)),
      "max_abs": float(np.max(np.abs(delta))),
      "rms": float(np.sqrt(np.mean(delta ** 2))),
      "relative_rms": float(np.linalg.norm(delta) / np.linalg.norm(expected)),
      "finite": bool(np.isfinite(actual).all()),
  }

def pack(rendered: dict, acquisitions: list[str]) -> np.ndarray:
  # Renderer: real,imaginary. Production CAEQ: imaginary,real.
  return np.stack([rendered[a][:, ::-1] for a in acquisitions], axis=1)


def load_frozen_nuisance_source(path: Path):
  """Load only the exact historical algorithm used by the saved view bank."""
  import types
  source = path.read_bytes()
  expected = "902ec1c5c6d831986075e192721785d47a0228c0ce40c04e6433038bb56c946d"
  if hashlib.sha256(source).hexdigest() != expected:
    raise ValueError("historical nuisance source hash mismatch")
  module = types.ModuleType("_cyclegan_frozen_nuisance_replay")
  module.__file__ = str(path)
  previous = sys.modules.get(module.__name__)
  sys.modules[module.__name__] = module
  try:
    exec(compile(source, str(path), "exec"), module.__dict__)
  finally:
    if previous is None:
      sys.modules.pop(module.__name__, None)
    else:
      sys.modules[module.__name__] = previous
  return module


def audit_randomization_replay(bank: Path, output: Path, samples: int = 32, *,
                               nuisance_source: Path | None = None) -> dict:
  """Replay a bounded source prefix; no generator, fitting or downstream run."""
  if not output.resolve().is_relative_to((REPO / "outputs").resolve()):
    raise ValueError("randomization replay products belong under outputs/")
  if output.exists() or output.with_suffix(".npz").exists():
    raise FileExistsError(f"Refusing to overwrite replay products for {output}")
  from dataclasses import replace
  from datetime import datetime, timezone
  from mrsnet.basis import Basis
  from mrsnet.cfg import Cfg
  from mrsnet.dataset import Dataset
  from models.cyclegan.peakshape_sim import (
      identity_peakshape_parameters, load_fida_basis_time_domain, render_megapress_batch,
  )
  nuisance_source = (REPO / "outputs/roi_design/roi_randomization_paired_nuisance_original.py"
                     if nuisance_source is None else nuisance_source.resolve())
  frozen_nuisance = load_frozen_nuisance_source(nuisance_source)
  NuisancePrior = frozen_nuisance.NuisancePrior
  generate_view_bank = frozen_nuisance.generate_view_bank

  manifest_path = bank.with_suffix(".json")
  manifest = json.loads(manifest_path.read_text())
  if not 1 <= samples <= manifest["shape"][0]:
    raise ValueError("Invalid prefix size")
  if manifest["acquisitions"] != ["edit_off", "edit_on"] or manifest["datatypes"] != ["imaginary", "real"]:
    raise ValueError("Unexpected production channel contract")
  if manifest["views"] != 2:
    raise ValueError("Expected K=2")
  source = Path(manifest["sim_path"])
  input_paths = [bank, manifest_path, source / "info.joblib", source / "spectra_clean.joblib"]
  input_hashes = {str(p): sha256(p) for p in input_paths}
  if input_hashes[str(bank)] != manifest["sha256"]:
    raise ValueError("Saved bank hash mismatch")
  # Frozen before inspecting metrics; exact old replay is mandatory. These
  # numerical tolerances concern float32 source replay, not biological/Q gates.
  thresholds = {"native_max_abs": 1e-6, "view_max_abs": 5e-6, "raw_relative_rms": 1e-6}
  print("Verified original bank and source hashes", flush=True)
  Cfg.init(str(REPO / "mrsnet.py"))
  ds = Dataset.load(str(source), force_clean=True)
  source_size = len(ds.spectra)
  if source_size != manifest["label_rows"] or len(ds.concentrations) != source_size:
    raise ValueError("Source/label count mismatch")
  # Dataset.load has no prefix API. Slice only its in-memory objects BEFORE
  # Dataset.export; avoid exporting all10000 rows for this bounded CPU check.
  ds.spectra = ds.spectra[:samples]
  ds.concentrations = ds.concentrations[:samples]
  mets, acqs = manifest["metabolites"], manifest["acquisitions"]
  export_args = dict(metabolites=mets, acquisitions=acqs, datatype=manifest["datatypes"],
                     n_fft_pts=manifest["shape"][-1], norm="sum", verbose=0)
  clean, labels = ds.export(**export_args, normalise=True)
  raw, _ = ds.export(**export_args, normalise=False)
  clean, raw = np.asarray(clean, np.float32), np.asarray(raw, np.float32)
  truth = np.asarray([[row[m] for m in mets] for row in ds.concentrations], np.float64)
  old = np.load(bank, mmap_mode="r", allow_pickle=False)[:samples]
  prior = NuisancePrior(**manifest["prior"])

  def views(array: np.ndarray) -> np.ndarray:
    return generate_view_bank(array, views=2, seed=manifest["seed"], prior=prior)

  replay = views(clean)
  old_check = difference(replay, old)
  print("Original export replay:", old_check, flush=True)
  base = load_fida_basis_time_domain(mets)
  identity = identity_peakshape_parameters(samples, len(mets))
  original_native = pack(render_megapress_batch(truth, base, identity,
                         n_freqs=clean.shape[-1], normalise=True), acqs)
  checks = {"old_export_views": old_check,
            "existing_renderer_native": difference(original_native, clean),
            "existing_renderer_views": difference(views(original_native), old)}

  # Diagnostic bridge only: preserve old renderer/A1 semantics. MRSNet's
  # Basis.combine consumes scaled FFTs, whereas the A1 loader ignores scale.
  obj = Basis(metabolites=mets, source="fid-a-2d", manufacturer="siemens",
              omega=123.23, linewidth=2.0, pulse_sequence="megapress",
              sample_rate=2000, samples=4096).setup(Cfg.val["path_basis"], search_basis=Cfg.val["search_basis"])
  scaled = replace(base, acquisitions={
      a: np.asarray([obj.spectra[m][a].get_t()[0] for m in mets]) for a in acqs
  })
  scaled_native = pack(render_megapress_batch(truth, scaled, identity,
                       n_freqs=clean.shape[-1], normalise=True), acqs)
  checks["scaled_basis_fixed_coordinate_native"] = difference(scaled_native, clean)
  candidate_native, candidate_raw, coordinates = [], [], []
  for i, row in enumerate(ds.spectra):
    off, on = row["edit_off"], row["edit_on"]
    for key in ("sample_rate", "omega", "center_ppm", "b0_shift_ppm"):
      if getattr(off, key) != getattr(on, key):
        raise ValueError(f"Unpaired source coordinates at row{i}: {key}")
    local = replace(scaled, sample_rate=float(off.sample_rate), omega=float(off.omega),
                    center_ppm=float(off.center_ppm), b0_shift_ppm=float(off.b0_shift_ppm))
    coords = {k: float(getattr(off, k)) for k in ("sample_rate", "omega", "center_ppm", "b0_shift_ppm")}
    coordinates.append(coords)
    params = identity_peakshape_parameters(1, len(mets))
    for normalise, destination in ((True, candidate_native), (False, candidate_raw)):
      rendered = render_megapress_batch(truth[[i]], local, params,
                                       n_freqs=clean.shape[-1], normalise=normalise)
      destination.append(pack(rendered, acqs)[0])
  candidate_native, candidate_raw = np.asarray(candidate_native), np.asarray(candidate_raw)
  candidate_views = views(candidate_native)
  checks["scaled_basis_cache_coordinate_raw"] = difference(candidate_raw, raw)
  checks["scaled_basis_cache_coordinate_native"] = difference(candidate_native, clean)
  checks["scaled_basis_cache_coordinate_views"] = difference(candidate_views, old)
  # Source amplitudes fixed and labels consistent; NOT an inverse-recovery test.
  expected_labels = truth / truth.sum(axis=1, keepdims=True)
  checks["sum_label_reexport"] = difference(labels, expected_labels)
  native_pass = checks["scaled_basis_cache_coordinate_native"]["max_abs"] <= thresholds["native_max_abs"]
  raw_pass = checks["scaled_basis_cache_coordinate_raw"]["relative_rms"] <= thresholds["raw_relative_rms"]
  view_pass = checks["scaled_basis_cache_coordinate_views"]["max_abs"] <= thresholds["view_max_abs"]
  payload = {
      "run_id": output.parent.name, "created_at": datetime.now(timezone.utc).isoformat(),
      "scope": "bounded identity-source CPU diagnostic; no generator/teacher/downstream training",
      "cohort": {"selection": "fixed prefix, no outcome-based exclusions", "indices": list(range(samples)),
                 "source_rows": source_size, "on_ids": [str(r["edit_on"].id) for r in ds.spectra],
                 "off_ids": [str(r["edit_off"].id) for r in ds.spectra]},
      "thresholds": thresholds, "checks": checks, "input_sha256": input_hashes,
      "historical_nuisance_source": {"path": str(nuisance_source), "sha256": sha256(nuisance_source)},
      "implementation_sha256": {str(p.relative_to(REPO)): sha256(p) for p in (
          Path(__file__), REPO / "models/cyclegan/peakshape_sim.py",
          REPO / "mrsnet/dataset.py", REPO / "mrsnet/basis.py", REPO / "mrsnet/spectrum.py", REPO / "cfg.json")},
      "basis_component_scales": {a: [float(obj.spectra[m][a].scale) for m in mets] for a in acqs},
      "basis_coordinate": {k: float(getattr(base, k)) for k in ("sample_rate", "omega", "center_ppm", "b0_shift_ppm")},
      "source_coordinates": coordinates,
      "candidate_identity_pass": bool(old_check["exact"] and native_pass and raw_pass and view_pass),
      "status": "BOUNDED_IDENTITY_PASS" if old_check["exact"] and native_pass and raw_pass and view_pass else "SOURCE_BRIDGE_HOLD",
      "unresolved": ["all10000 rows replay", "nonzero ROI all-five inverse-recovery/null/positive-control checks including NAA coverage",
                     "learned sampler implementation, train-only bounds/objective/teacher partition and matched C control"],
      "environment": {"python": sys.version, "numpy": np.__version__},
  }
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez(output.with_suffix(".npz"), clean=clean, raw=raw, labels=labels, truth=truth,
           replay=replay, existing_renderer_native=original_native, candidate_native=candidate_native,
           candidate_raw=candidate_raw, candidate_views=candidate_views)
  payload["array_sha256"] = sha256(output.with_suffix(".npz"))
  output.write_text(json.dumps(payload, indent=2) + "\n")
  print(json.dumps({"status": payload["status"], "checks": checks}), flush=True)
  return payload


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--t0-output", type=Path, help="Run synthetic mask/scale checks; skip plots/data loading")
  parser.add_argument("--legacy-joblib", type=Path, help="Optional 8-row legacy OFF negative control")
  parser.add_argument("--source-adapter-outdir", type=Path, help="Run source-backed eight-row adapter debug, no training")
  parser.add_argument("--sim-dir", type=Path)
  parser.add_argument("--donor-manifest", type=Path)
  parser.add_argument("--debug-ckpt-dir", type=Path)
  parser.add_argument("--measured-folder", type=Path)
  parser.add_argument("--donor-audit-outdir", type=Path, help="Check cached TRAIN donor phase/scale contracts; no scoring")
  parser.add_argument("--source-adapter-cache", type=Path, help="Prior source-adapter directory with hash-bound raw arrays")
  parser.add_argument("--sim-contract-outdir", type=Path, help="Full SIM identity/label/A-B checks; no donors/models/training")
  parser.add_argument("--sim-split-outdir", type=Path, help="Candidate shared SIM holdout only; no primary freeze/training")
  parser.add_argument("--sim-contract-dir", type=Path, help="Previously independently verified full SIM contract directory")
  parser.add_argument("--split-seed", type=int, help="Explicit candidate membership seed; not a primary model/G/donor seed")
  parser.add_argument("--train-fraction", type=float, help="Explicit candidate TRAIN fraction")
  parser.add_argument("--execution-prep-outdir", type=Path, help="Adopted block splits and full C/E engineering, no training")
  parser.add_argument("--settings", type=Path, help="Current author-adopted settings for execution preparation")
  parser.add_argument("--randomization-replay-output", type=Path,
                      help="Replay a saved K=2 view-bank prefix through the production source")
  parser.add_argument("--bank", type=Path, help="Saved nuisance view bank for randomization replay")
  parser.add_argument("--samples", type=int, help="Replay prefix size (default 32)")
  parser.add_argument("--nuisance-source", type=Path,
                      help="Hash-verified historical paired_nuisance.py snapshot; default under outputs/roi_design")
  args = parser.parse_args()
  if args.execution_prep_outdir is not None:
    if args.settings is None or any(v is not None for k, v in vars(args).items()
                                    if k not in ('execution_prep_outdir', 'settings')):
      parser.error('execution preparation requires settings and no other audit modes')
    audit_execution_preparation(args.execution_prep_outdir, args.settings)
    return
  if args.settings is not None:
    parser.error('settings requires execution-prep-outdir')
  split_options = {'sim_split_outdir', 'sim_contract_dir', 'split_seed', 'train_fraction'}
  if args.sim_split_outdir is not None:
    if (any(getattr(args, key) is None for key in split_options)
            or any(value is not None for key, value in vars(args).items() if key not in split_options)):
      parser.error("SIM split requires sim-contract-dir, split-seed and train-fraction, with no other modes")
    audit_simulation_split(args.sim_split_outdir, args.sim_contract_dir, args.split_seed, args.train_fraction)
    return
  if any(getattr(args, key) is not None for key in split_options - {'sim_split_outdir'}):
    parser.error("sim-contract-dir/split-seed/train-fraction require sim-split-outdir")
  if args.randomization_replay_output is not None:
    if args.bank is None or any(x is not None for x in (
            args.t0_output, args.legacy_joblib, args.source_adapter_outdir,
            args.sim_dir, args.donor_manifest, args.debug_ckpt_dir, args.measured_folder,
            args.donor_audit_outdir, args.source_adapter_cache, args.sim_contract_outdir)):
      parser.error("randomization replay requires bank and no other audit/source options")
    source_options = {} if args.nuisance_source is None else {"nuisance_source": args.nuisance_source}
    audit_randomization_replay(args.bank, args.randomization_replay_output,
                               32 if args.samples is None else args.samples, **source_options)
    return
  if args.bank is not None or args.samples is not None or args.nuisance_source is not None:
    parser.error("bank/samples/nuisance-source require randomization-replay-output")
  if args.sim_contract_outdir is not None:
    if args.sim_dir is None or args.source_adapter_cache is None or any(x is not None for x in (
            args.t0_output, args.legacy_joblib, args.source_adapter_outdir,
            args.donor_audit_outdir, args.donor_manifest, args.debug_ckpt_dir, args.measured_folder)):
      parser.error("SIM contract requires sim-dir and source-adapter-cache, with no other modes")
    audit_simulation_contract(args.sim_contract_outdir, args.sim_dir, args.source_adapter_cache)
    return
  if args.donor_audit_outdir is not None:
    if args.source_adapter_cache is None or any(x is not None for x in (
            args.t0_output, args.legacy_joblib, args.source_adapter_outdir,
            args.sim_dir, args.donor_manifest, args.debug_ckpt_dir, args.measured_folder)):
      parser.error("donor audit requires source-adapter-cache and no other modes/source options")
    audit_donor_preprocessing(args.donor_audit_outdir, args.source_adapter_cache)
    return
  if args.source_adapter_cache is not None:
    parser.error("source-adapter-cache requires donor-audit-outdir")
  if args.source_adapter_outdir is not None:
    if args.t0_output is not None or args.legacy_joblib is not None or any(
            x is None for x in (args.sim_dir, args.donor_manifest, args.debug_ckpt_dir, args.measured_folder)):
      parser.error("source adapter requires sim-dir, donor-manifest, debug-ckpt-dir, measured-folder and no t0/legacy mode")
    audit_t0_source_adapter(args.source_adapter_outdir, args.sim_dir, args.donor_manifest,
                            args.debug_ckpt_dir, args.measured_folder)
    return
  if any(x is not None for x in (args.sim_dir, args.donor_manifest, args.debug_ckpt_dir, args.measured_folder)):
    parser.error("source options require --source-adapter-outdir")
  if args.t0_output is not None:
    audit_t0_construction(args.t0_output, args.legacy_joblib)
    return
  if args.legacy_joblib is not None:
    parser.error("--legacy-joblib requires --t0-output")
  summary_path = DEFAULT_SUMMARY
  ranges_str = DEFAULT_ROI_RANGES
  sim_path = DEFAULT_SIM_PATH
  biggaba_root = DEFAULT_BIGGABA_ROOT
  fake_joblib = DEFAULT_FAKE_JOBLIB

  # Prefer the exact config recorded in the export summary, if present.
  if summary_path.exists():
    try:
      with open(summary_path) as f:
        summ = json.load(f)
      ranges_str = str(summ.get("keep_roi_ppm_ranges", ranges_str) or ranges_str)
      if summ.get("sim_path"):
        sim_path = Path(summ["sim_path"])
      if summ.get("biggaba_root"):
        biggaba_root = Path(summ["biggaba_root"])
      if summ.get("output_joblib"):
        cand = Path(summ["output_joblib"])
        fake_joblib = cand if cand.is_absolute() else (ROOT / cand)
      print(f"[config] loaded export summary: {summary_path}")
    except Exception as exc:  # noqa: BLE001
      print(f"[config] could not parse summary ({exc}); using defaults")
  else:
    print(f"[config] summary not found ({summary_path}); using documented defaults")
  print(f"[config] ROI ranges : {ranges_str!r}")
  print(f"[config] SIM path   : {sim_path}")
  print(f"[config] BigGABA    : {biggaba_root}")
  print(f"[config] fake joblib: {fake_joblib}")

  mask = audit_roi_mask(ranges_str)

  section("loading spectra for overlay")
  sim_mag = load_sim_mean_mag(sim_path)
  bg_mag = load_biggaba_mean_mag(biggaba_root)
  fake_ri = load_fake(fake_joblib)

  out_png = FIG_DIR / "audit_ppm_roi_mask_norm.png"
  overlay_plot(mask, ranges_str, sim_mag, bg_mag, fake_ri, out_png)

  norm_ok = audit_normalisation(fake_ri)

  section("SUMMARY")
  print(f"ROI coverage fraction : {mask.mean() * 100:.2f}%")
  print(f"overlay PNG           : {out_png}")
  print(f"normalisation verdict : {'PASS' if norm_ok else ('SKIP' if fake_ri is None else 'FAIL')}")


if __name__ == "__main__":
  main()
