#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exp 0 gate: measure peak FWHM (linewidth) of SIM vs BigGABA vs phantom.

Read-only diagnostic. Decides whether the "ROI linewidth realism" direction is
worth pursuing BEFORE spending any training compute.

Hypothesis under test
---------------------
Probe T locks the ROI to `force_clean` SIM peaks (SIM-narrow) + injected real
noise. Known-limit #1 says these peaks lack experimental linewidth broadening.
If the real phantom (the thing KFold is scored on) has *broader* peaks than SIM,
then broadening the ROI peaks toward the phantom linewidth is a defensible next
experiment (same in-ROI injection mechanism that already works). If there is no
gap — or the wrong sign — the direction is dead and we stop here.

What it does
------------
Loads all three domains through the SAME `load_route_data` path used by training
and export (identical normalisation + ppm grid), then measures FWHM at one or
more isolated singlets (default Cr 3.03 ppm; NAA 2.01 ppm as cross-check) on the
magnitude spectrum, per sample, and reports the per-source distribution.

Caveat (does not affect the verdict): magnitude-domain FWHM is a constant factor
(~sqrt(3) for a pure Lorentzian) wider than absorption-domain FWHM. That factor
is identical across all three sources, so the cross-source *comparison* — which
is all the gate needs — is unaffected.

Decision rule (printed at the end)
----------------------------------
  median(phantom) > median(SIM) by a meaningful margin  -> GAP CONFIRMED:
        broaden direction valid; target FWHM ~ median(phantom). Proceed Exp A.
  median(phantom) ~ median(SIM)                          -> NO GAP: kill the
        linewidth direction (don't train).
  median(phantom) < median(SIM)                          -> WRONG SIGN: SIM is
        already broader; freq-domain convolution can only broaden, so this
        approach is infeasible (would need narrower re-simulation instead).

Usage
-----
  .venv/bin/python models/cyclegan/GAN_check/probe_roi_linewidth_fwhm.py            # defaults
  .venv/bin/python models/cyclegan/GAN_check/probe_roi_linewidth_fwhm.py --plot     # + figure
"""

from __future__ import annotations
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mrsnet.generative_data import load_route_data  # noqa: E402
from models.flow.data import _smooth_channel  # noqa: E402

# Negated-ppm convention used throughout the repo: grid = linspace(-4.5, -1, L),
# so a metabolite at real ppm p sits at grid value -p.
PPM_HIGH = -4.5
PPM_LOW = -1.0

DEFAULT_SIM_PATH = (
    _REPO + "/data/sim-spectra/"
    "fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/"
    "megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1"
)
DEFAULT_BIGGABA_ROOT = _REPO + "/data/data-biggaba/processed_big_gaba"
DEFAULT_BENCHMARK_ROOT = str(ROOT / "data" / "benchmark")

# Isolated singlets, real ppm -> measure here. Cr 3.03 is the cleanest anchor;
# NAA 2.01 is a cross-check. Linewidth is a global (T2/shim) property, so the
# Cr reading is a valid proxy for the Glu/Gln region we ultimately care about.
DEFAULT_PEAKS = {"Cr": 3.03, "NAA": 2.01}


def split_biggaba(raw: np.ndarray, split: str, val_ratio: float = 0.1, seed: int = 143) -> np.ndarray:
  """Reproduce the leak-free raw-donor split used by CycleGAN training."""
  if split == "all":
    return raw
  seen: set[str] = set()
  keep: list[int] = []
  for i, row in enumerate(np.ascontiguousarray(raw, dtype=np.float32)):
    key = hashlib.sha1(row.tobytes()).hexdigest()
    if key not in seen:
      seen.add(key)
      keep.append(i)
  unique = raw[keep]
  val_n = max(1, min(int(round(len(unique) * val_ratio)), len(unique) - 1))
  order = np.random.default_rng(seed).permutation(len(unique))
  return unique[order[:val_n] if split == "heldout" else order[val_n:]]


def load_candidate(spec: str, key: str) -> tuple[str, np.ndarray]:
  label, sep, filename = spec.partition("=")
  if not sep or not label or not filename:
    raise ValueError(f"candidate must be LABEL=PATH, got {spec!r}")
  payload = joblib.load(filename)
  arr = np.asarray(payload[key], dtype=np.float32)
  while arr.ndim > 3:
    arr = arr[:, 0]
  if arr.ndim != 3 or arr.shape[1] != 2:
    raise ValueError(f"candidate {label!r} has unexpected shape {arr.shape}")
  return label, arr


def build_roi_mask(length: int, ranges_str: str) -> np.ndarray:
  """Build the same hard ROI mask used by the CycleGAN export path."""
  ppm = np.linspace(PPM_HIGH, PPM_LOW, length)
  mask = np.zeros(length, dtype=bool)
  for part in ranges_str.split(","):
    part = part.strip()
    if not part or ":" not in part:
      continue
    lo_s, hi_s = part.split(":", 1)
    lo, hi = float(lo_s), float(hi_s)
    if lo > 0.0 and hi > 0.0:
      lo, hi = -lo, -hi
    lo, hi = min(lo, hi), max(lo, hi)
    mask |= (ppm >= lo) & (ppm <= hi)
  if not mask.any():
    raise ValueError(f"empty ROI mask from {ranges_str!r}")
  return mask


def roi_broaden_candidate(
    candidate: np.ndarray,
    clean_sim: np.ndarray,
    sigma: float,
    roi_mask: np.ndarray,
    scope: str,
) -> np.ndarray:
  """Broaden a selected ROI component while leaving non-ROI bit-identical.

  ``clean_component`` retains the existing ROI texture and replaces only the
  clean-SIM peak shape. ``full_roi`` broadens the already-composed S2b ROI,
  including its injected texture. Neither path re-normalises the spectrum.
  """
  source = clean_sim if scope == "clean_component" else candidate
  smooth = np.empty_like(source)
  for i, spectrum in enumerate(source):
    smooth[i, 0] = _smooth_channel(spectrum[0], sigma)
    smooth[i, 1] = _smooth_channel(spectrum[1], sigma)
  out = candidate.copy()
  out[:, :, roi_mask] += smooth[:, :, roi_mask] - source[:, :, roi_mask]
  return out


def roi_change_diagnostics(before: np.ndarray, after: np.ndarray, roi_mask: np.ndarray) -> dict:
  """Verify non-ROI identity and quantify hard-mask boundary changes."""
  delta = after - before
  edges = np.flatnonzero(roi_mask[1:] != roi_mask[:-1])

  def jump_summary(x: np.ndarray) -> dict:
    jumps = np.abs(x[:, :, edges + 1] - x[:, :, edges])
    return {
        "rms": float(np.sqrt(np.mean(jumps ** 2))),
        "median": float(np.median(jumps)),
        "max": float(np.max(jumps)),
    }

  before_jump = jump_summary(before)
  after_jump = jump_summary(after)
  roi_before_l1 = float(np.sum(np.abs(before[:, :, roi_mask]))) + 1e-12
  return {
      "nonroi_max_abs_diff": float(np.max(np.abs(delta[:, :, ~roi_mask]))),
      "roi_relative_l1_change": float(np.sum(np.abs(delta[:, :, roi_mask])) / roi_before_l1),
      "boundary_edges": [int(v) for v in edges],
      "boundary_jump_before": before_jump,
      "boundary_jump_after": after_jump,
      "boundary_jump_rms_ratio": float(after_jump["rms"] / (before_jump["rms"] + 1e-12)),
  }


def magnitude(spec_2ch: np.ndarray) -> np.ndarray:
  """(N, 2, L) -> (N, L) magnitude."""
  return np.sqrt(spec_2ch[:, 0, :] ** 2 + spec_2ch[:, 1, :] ** 2)


def measure_fwhm_ppm(
    mag: np.ndarray, ppm_grid: np.ndarray, peak_real_ppm: float, half_window_ppm: float
) -> float:
  """FWHM (in ppm) of the peak nearest `peak_real_ppm`, on a single magnitude
  spectrum. Returns np.nan if no clean half-max crossing is found in window.

  `ppm_grid` is the negated-ppm axis (monotonic increasing). FWHM is a width,
  so its magnitude is identical in negated or real ppm.
  """
  g0 = -float(peak_real_ppm)  # target in negated-ppm space
  in_win = (ppm_grid >= g0 - half_window_ppm) & (ppm_grid <= g0 + half_window_ppm)
  idx = np.nonzero(in_win)[0]
  if idx.size < 5:
    return np.nan
  lo, hi = int(idx[0]), int(idx[-1])
  seg = mag[lo : hi + 1]
  peak_local = int(np.argmax(seg))
  peak_idx = lo + peak_local
  peak_val = float(mag[peak_idx])
  baseline = float(seg.min())
  if peak_val <= baseline:
    return np.nan
  half = baseline + 0.5 * (peak_val - baseline)

  # left crossing: walk down in index from the peak
  li = peak_idx
  while li > lo and mag[li] > half:
    li -= 1
  if mag[li] > half:  # never dropped below half within window
    return np.nan
  denom_l = mag[li + 1] - mag[li]
  frac_l = 0.0 if denom_l == 0 else (half - mag[li]) / denom_l
  ppm_left = ppm_grid[li] + frac_l * (ppm_grid[li + 1] - ppm_grid[li])

  # right crossing: walk up in index from the peak
  ri = peak_idx
  while ri < hi and mag[ri] > half:
    ri += 1
  if mag[ri] > half:
    return np.nan
  denom_r = mag[ri] - mag[ri - 1]
  frac_r = 0.0 if denom_r == 0 else (half - mag[ri - 1]) / denom_r
  ppm_right = ppm_grid[ri - 1] + frac_r * (ppm_grid[ri] - ppm_grid[ri - 1])

  return float(abs(ppm_right - ppm_left))


def fwhm_distribution(
    spec_2ch: np.ndarray,
    ppm_grid: np.ndarray,
    peak_real_ppm: float,
    half_window_ppm: float,
    max_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
  """Per-sample FWHM (ppm) over up to `max_samples` random spectra."""
  if spec_2ch.shape[0] == 0:
    return np.array([], dtype=np.float64)
  n = spec_2ch.shape[0]
  sel = np.arange(n) if n <= max_samples else rng.choice(n, max_samples, replace=False)
  mags = magnitude(spec_2ch[sel])
  out = np.array(
      [measure_fwhm_ppm(m, ppm_grid, peak_real_ppm, half_window_ppm) for m in mags]
  )
  return out[np.isfinite(out)]


def summarize(fwhm_ppm: np.ndarray, tx_mhz: float) -> dict:
  if fwhm_ppm.size == 0:
    return {"n": 0}
  med = float(np.median(fwhm_ppm))
  return {
      "n": int(fwhm_ppm.size),
      "median_ppm": med,
      "mean_ppm": float(np.mean(fwhm_ppm)),
      "std_ppm": float(np.std(fwhm_ppm)),
      "iqr_ppm": [float(np.percentile(fwhm_ppm, 25)), float(np.percentile(fwhm_ppm, 75))],
      "median_hz": med * tx_mhz,
  }


def verdict(
    source_med: float,
    target_med: float,
    rel_thresh: float,
    tx_mhz: float,
    source_label: str = "SIM",
    target_label: str = "phantom",
) -> str:
  if source_med is None or target_med is None:
    return f"INCONCLUSIVE: missing {source_label} or {target_label} measurement."
  gap = target_med - source_med
  rel = gap / source_med if source_med > 0 else float("nan")
  head = (
      f"{target_label}={target_med:.5f} ppm ({target_med * tx_mhz:.2f} Hz), "
      f"{source_label}={source_med:.5f} ppm ({source_med * tx_mhz:.2f} Hz), "
      f"gap={gap:+.5f} ppm ({gap * tx_mhz:+.2f} Hz, {rel:+.1%})"
  )
  if rel > rel_thresh:
    return (
        f"GAP CONFIRMED ({head}). Broaden direction is valid: target FWHM "
        f"~ {target_label} median ({target_med:.5f} ppm). -> Proceed to a fixed-FWHM "
        f"broadening audit of ROI clean peaks."
    )
  if rel < -rel_thresh:
    return (
        f"WRONG SIGN ({head}). {source_label} peaks are already broader than {target_label}. "
        f"Freq-domain convolution can only broaden, so the cheap approach is "
        f"infeasible; narrowing would require re-simulating SIM. Reconsider."
    )
  return (
      f"NO MEANINGFUL GAP ({head}; |rel| <= {rel_thresh:.0%}). Linewidth is not a "
      f"meaningful {source_label}-vs-{target_label} mismatch."
  )


def maybe_plot(results: dict, mean_specs: dict, ppm_grid: np.ndarray, peaks: dict, out_path: Path):
  try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
  except Exception as e:  # pragma: no cover
    print(f"[plot] matplotlib unavailable, skipping figure: {e}")
    return
  real_ppm = -ppm_grid  # 4.5 -> 1.0
  peak_names = list(peaks.keys())
  fig, axes = plt.subplots(2, len(peak_names), figsize=(5 * len(peak_names), 8), squeeze=False)
  colors = {"SIM(clean)": "tab:blue", "BigGABA": "tab:orange", "phantom": "tab:green"}
  for c, pname in enumerate(peak_names):
    p0 = peaks[pname]
    win = (real_ppm >= p0 - 0.25) & (real_ppm <= p0 + 0.25)
    # top: mean magnitude overlay near the peak (peak-normalised for shape compare)
    ax = axes[0][c]
    for src, mag in mean_specs.items():
      seg = mag[win]
      if seg.size and seg.max() > 0:
        ax.plot(real_ppm[win], seg / seg.max(), label=src, color=colors.get(src))
    ax.axvline(p0, ls=":", color="k", lw=0.8)
    ax.set_title(f"{pname} {p0} ppm — peak-normalised mean magnitude")
    ax.set_xlabel("ppm"); ax.invert_xaxis(); ax.legend(fontsize=8)
    # bottom: FWHM histograms
    ax = axes[1][c]
    for src in mean_specs:
      arr = results[pname][src].get("_samples")
      if arr is not None and len(arr):
        ax.hist(np.array(arr) * 1.0, bins=30, alpha=0.5, label=src, color=colors.get(src))
    ax.set_title(f"{pname} — FWHM distribution (ppm)")
    ax.set_xlabel("FWHM (ppm)"); ax.legend(fontsize=8)
  fig.tight_layout()
  fig.savefig(out_path, dpi=130)
  print(f"[plot] saved {out_path}")


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--sim_path", default=DEFAULT_SIM_PATH)
  ap.add_argument("--biggaba_root", default=DEFAULT_BIGGABA_ROOT)
  ap.add_argument("--benchmark_root", default=DEFAULT_BENCHMARK_ROOT)
  ap.add_argument("--mode", default="off", choices=["off", "on"], help="acquisition lane (Probe T = off)")
  ap.add_argument("--target_len", type=int, default=2048)
  ap.add_argument("--tx_mhz", type=float, default=123.23, help="transmitter freq (MHz); 1 ppm = tx_mhz Hz")
  ap.add_argument("--peaks", default="Cr:3.03,NAA:2.01", help="comma list name:ppm of singlets to measure")
  ap.add_argument("--half_window_ppm", type=float, default=0.12, help="search half-window around each peak")
  ap.add_argument("--max_samples", type=int, default=600, help="cap samples per source (SIM is large)")
  ap.add_argument("--rel_thresh", type=float, default=0.15, help="relative gap to call a meaningful difference")
  ap.add_argument("--seed", type=int, default=123)
  ap.add_argument("--candidate", action="append", default=[], metavar="LABEL=PATH",
                  help="exported joblib to compare with clean SIM and BigGABA (repeatable)")
  ap.add_argument("--joblib_key", default="edit_off")
  ap.add_argument("--biggaba_split", choices=["all", "train", "heldout"], default="all",
                  help="raw-ID split; heldout reproduces CycleGAN val seed 143")
  ap.add_argument("--no_phantom", action="store_true",
                  help="exclude benchmark phantom so the gate remains training-domain-only")
  ap.add_argument("--roi_broaden_from", default="", metavar="LABEL",
                  help="candidate label whose clean-SIM ROI component is broadened in-memory")
  ap.add_argument("--roi_broaden_sigmas", default="",
                  help="comma-separated Gaussian sigmas; selected only by target-domain Cr/NAA FWHM")
  ap.add_argument("--roi_broaden_scope", choices=["clean_component", "full_roi"],
                  default="clean_component",
                  help="broaden only clean SIM inside ROI, or the complete composed candidate ROI")
  ap.add_argument("--roi_ppm_ranges", default="3.95:3.65, 3.35:2.85, 2.55:1.80",
                  help="hard ROI windows used by the source CycleGAN export")
  ap.add_argument("--export_selected_joblib", default="",
                  help="optional output path for the FWHM-selected full candidate export")
  ap.add_argument("--plot", action="store_true")
  ap.add_argument("--out_json", default=str(ROOT / "GAN_check" / "roi_linewidth_fwhm.json"))
  ap.add_argument("--out_png", default=str(ROOT / "GAN_check" / "figures" / "roi_linewidth_fwhm.png"))
  args = ap.parse_args()

  peaks: dict[str, float] = {}
  for part in args.peaks.split(","):
    part = part.strip()
    if not part:
      continue
    name, val = part.split(":")
    peaks[name.strip()] = float(val)

  print(f"Loading route domains (mode={args.mode}, L={args.target_len}) via load_route_data ...")
  data = load_route_data(
      sim_path=args.sim_path,
      mode=args.mode,
      target_len=args.target_len,
      force_clean=True,                 # ROI lock uses force_clean SIM peaks
      benchmark_root=args.benchmark_root,
      biggaba_root=args.biggaba_root,
      want_benchmark=True,
  )
  sim = data.sim_off if args.mode == "off" else data.sim_on
  bg = data.biggaba_off if args.mode == "off" else data.biggaba_on
  ph = data.bench_off if args.mode == "off" else data.bench_on
  bg = split_biggaba(bg, args.biggaba_split)
  sources = {"SIM(clean)": sim, f"BigGABA({args.biggaba_split})": bg}
  if not args.no_phantom:
    sources["phantom"] = ph
  candidate_labels: list[str] = []
  for spec in args.candidate:
    label, arr = load_candidate(spec, args.joblib_key)
    if arr.shape[-1] != args.target_len:
      raise ValueError(f"candidate {label!r} length {arr.shape[-1]} != {args.target_len}")
    if label in sources:
      raise ValueError(f"duplicate source label {label!r}")
    sources[label] = arr
    candidate_labels.append(label)

  broaden_diagnostics: dict[str, dict] = {}
  broaden_labels: list[str] = []
  broaden_params: dict[str, float] = {}
  if args.roi_broaden_sigmas:
    base_label = args.roi_broaden_from
    if not base_label or base_label not in sources:
      raise ValueError("--roi_broaden_sigmas requires --roi_broaden_from matching a candidate label")
    base = sources[base_label]
    if base.shape != sim.shape:
      raise ValueError(f"ROI broadening needs candidate/SIM shape parity, got {base.shape} vs {sim.shape}")
    sigmas = [float(v) for v in args.roi_broaden_sigmas.split(",") if v.strip()]
    if any(v <= 0 for v in sigmas):
      raise ValueError("ROI broadening sigmas must all be > 0")
    n = len(sim)
    common_sel = (np.arange(n) if n <= args.max_samples else
                  np.random.default_rng(args.seed).choice(n, args.max_samples, replace=False))
    sim_sel = sim[common_sel]
    base_sel = base[common_sel]
    roi_mask = build_roi_mask(args.target_len, args.roi_ppm_ranges)
    scope_tag = "clean" if args.roi_broaden_scope == "clean_component" else "full"
    for sigma in sigmas:
      label = f"{base_label}+roi_{scope_tag}_lb{sigma:g}"
      broadened = roi_broaden_candidate(
          base_sel, sim_sel, sigma, roi_mask, args.roi_broaden_scope
      )
      sources[label] = broadened
      candidate_labels.append(label)
      broaden_labels.append(label)
      broaden_params[label] = sigma
      broaden_diagnostics[label] = roi_change_diagnostics(base_sel, broadened, roi_mask)

  for name, arr in sources.items():
    print(f"  {name:12s}: shape {arr.shape}")

  ppm_grid = np.linspace(PPM_HIGH, PPM_LOW, args.target_len)
  dppm = (PPM_LOW - PPM_HIGH) / (args.target_len - 1)
  print(f"  grid spacing = {abs(dppm):.5f} ppm/pt ({abs(dppm) * args.tx_mhz:.3f} Hz/pt)\n")

  results: dict[str, dict] = {}
  target_label = "phantom" if not args.no_phantom else f"BigGABA({args.biggaba_split})"
  mean_specs = {name: magnitude(arr).mean(axis=0) if arr.shape[0] else np.zeros(args.target_len)
                for name, arr in sources.items()}

  for pname, p0 in peaks.items():
    print(f"=== Peak {pname} @ {p0} ppm (search ±{args.half_window_ppm} ppm) ===")
    results[pname] = {}
    per_src_med: dict[str, float] = {}
    for src, arr in sources.items():
      # Re-seed per source so equal-length SIM/candidate arrays use identical row indices.
      fw = fwhm_distribution(
          arr, ppm_grid, p0, args.half_window_ppm, args.max_samples,
          np.random.default_rng(args.seed),
      )
      summ = summarize(fw, args.tx_mhz)
      summ["_samples"] = fw.tolist()
      results[pname][src] = summ
      per_src_med[src] = summ.get("median_ppm")
      if summ["n"]:
        print(
            f"  {src:12s} n={summ['n']:4d}  FWHM median={summ['median_ppm']:.5f} ppm "
            f"({summ['median_hz']:.2f} Hz)  mean={summ['mean_ppm']:.5f}  "
            f"IQR=[{summ['iqr_ppm'][0]:.5f},{summ['iqr_ppm'][1]:.5f}]"
        )
      else:
        print(f"  {src:12s} n=0  (no valid measurement — check data/window)")
    v = verdict(
        per_src_med.get("SIM(clean)"), per_src_med.get(target_label),
        args.rel_thresh, args.tx_mhz, "SIM(clean)", target_label,
    )
    results[pname]["verdict"] = v
    print(f"  VERDICT SIM: {v}")
    candidate_verdicts = {}
    for label in candidate_labels:
      cv = verdict(
          per_src_med.get(label), per_src_med.get(target_label),
          args.rel_thresh, args.tx_mhz, label, target_label,
      )
      candidate_verdicts[label] = cv
      print(f"  VERDICT {label}: {cv}")
    results[pname]["candidate_verdicts"] = candidate_verdicts
    print()

  selection = None
  if broaden_labels:
    scored = []
    for label in broaden_labels:
      log_errors = []
      for pname in peaks:
        got = results[pname][label].get("median_ppm")
        target = results[pname][target_label].get("median_ppm")
        if got and target:
          log_errors.append(abs(float(np.log(got / target))))
      score = float(np.mean(log_errors)) if log_errors else float("inf")
      scored.append({"label": label, "mean_abs_log_fwhm_error": score})
    scored.sort(key=lambda row: row["mean_abs_log_fwhm_error"])
    selection = {
        "criterion": f"minimum mean absolute log FWHM error across {','.join(peaks)} vs {target_label}",
        "winner": scored[0]["label"],
        "scores": scored,
    }
    print(f"ROI broadening selection: {selection['winner']} "
          f"(mean |log FWHM ratio|={scored[0]['mean_abs_log_fwhm_error']:.4f})")
    for label in broaden_labels:
      d = broaden_diagnostics[label]
      print(f"  {label}: nonROI max|diff|={d['nonroi_max_abs_diff']:.3g}, "
            f"boundary RMS ratio={d['boundary_jump_rms_ratio']:.3f}, "
            f"ROI relative L1 change={d['roi_relative_l1_change']:.3f}")

    if args.export_selected_joblib:
      winner = selection["winner"]
      sigma = broaden_params[winner]
      base = sources[args.roi_broaden_from]
      roi_mask = build_roi_mask(args.target_len, args.roi_ppm_ranges)
      exported = np.empty_like(base)
      batch_size = 256
      for start in range(0, len(base), batch_size):
        end = min(start + batch_size, len(base))
        exported[start:end] = roi_broaden_candidate(
            base[start:end], sim[start:end], sigma, roi_mask, args.roi_broaden_scope
        )
      out_path = Path(args.export_selected_joblib)
      out_path.parent.mkdir(parents=True, exist_ok=True)
      joblib.dump({args.joblib_key: exported[:, None]}, out_path, compress=0)
      print(f"Exported selected full candidate to {out_path} ({exported.shape})")

  # strip raw sample arrays from JSON (keep file small), keep for plot
  json_results = {
      pk: {src: {k: val for k, val in d.items() if k != "_samples"} if isinstance(d, dict) else d
           for src, d in srcs.items()}
      for pk, srcs in results.items()
  }
  Path(args.out_json).write_text(json.dumps(
      {
          "args": {k: v for k, v in vars(args).items()},
          "results": json_results,
          "roi_broadening_diagnostics": broaden_diagnostics,
          "selection": selection,
      },
      indent=2,
  ))
  print(f"Wrote {args.out_json}")

  if args.plot:
    maybe_plot(results, mean_specs, ppm_grid, peaks, Path(args.out_png))


if __name__ == "__main__":
  main()
