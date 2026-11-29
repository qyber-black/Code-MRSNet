#!/usr/bin/env python3
#
# estimate_benchmark_linewidths.py - Summarize apparent linewidths in benchmark spectra
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Zien Ma, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This script is intentionally independent from noise estimation. It loads the same
# benchmark folders used by estimate_noise.py, reads spectra through Dataset.load_dicoms(),
# and measures apparent peak FWHM from Spectrum.get_f() output without changing the
# repository's signal-processing code paths.

"""Measure apparent benchmark linewidths without changing spectral processing."""

import argparse
import csv
import json
import math
import os
import re
import sys
import warnings
from collections import defaultdict
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

from mrsnet import molecules
from mrsnet.benchmark_data import concentration_source_for
from mrsnet.cfg import Cfg
from mrsnet.dataset import Dataset

PREFERRED_VARIANTS = ("MEGA_Combi_WS_ON", "MEGA_RAW_Combi_WS_ON")
DEFAULT_ACQUISITIONS = ("edit_off", "edit_on")
LINEWIDTH_METHODS = (
  "targeted_peak",
  "spectrum_water_peak",
  "spectrum_metabolite_peak",
  "spectrum_lorentzian",
  "spectrum_auto",
)
PEAKS = {
  "NAA": -2.01,
  "Cr": -3.015,
}


def finite_float(value):
  """Replace missing or non-finite floats with an empty CSV field."""
  if value is None:
    return ""
  if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
    return ""
  return value


def ppm_display(ppm_internal):
  """Convert an internal ppm coordinate to the displayed sign convention."""
  if ppm_internal is None:
    return None
  return -float(ppm_internal)


def peaks_for_acquisition(acquisition):
  """Use NAA and Cr for edit-off and Cr for edit-on (Cr cancels in the difference spectrum)."""
  if acquisition == "edit_off":
    return ("NAA", "Cr")
  if acquisition == "edit_on":
    return ("Cr",)
  raise ValueError(f"No linewidth reference peak for acquisition {acquisition}")


def preferred_peak_for_acquisition(acquisition, estimates):
  """Prefer a valid edit-off NAA measurement, otherwise use Cr."""
  if acquisition == "edit_off" and estimates.get("NAA", {}).get("status") == "ok":
    return "NAA"
  return "Cr"


def spectrum_linewidth_method(linewidth_method):
  """Extract the repository method name from a spectrum-prefixed option."""
  if not linewidth_method.startswith("spectrum_"):
    return None
  return linewidth_method[len("spectrum_") :]


def output_file_prefix(linewidth_method):
  """Keep targeted-peak and repository-method outputs in separate files."""
  if linewidth_method == "targeted_peak":
    return "benchmark_linewidths"
  return f"benchmark_linewidths_{linewidth_method}"


def discover_series(benchmark_dir, requested_series):
  """Use requested series or discover E-prefixed benchmark directories."""
  if requested_series:
    return requested_series
  series = []
  for name in sorted(os.listdir(benchmark_dir)):
    path = os.path.join(benchmark_dir, name)
    if os.path.isdir(path) and name.startswith("E"):
      series.append(name)
  return series


def concentration_metabolites(concentration_file):
  """Collect recognized metabolite short names from a concentration table."""
  metabolites = set()
  with open(concentration_file, encoding="utf-8") as f:
    concentrations = json.load(f)
  if os.path.basename(concentration_file) == "info.json":
    concentrations = concentrations.get("concentrations", {})
  for spectrum_concentrations in concentrations.values():
    for name in spectrum_concentrations:
      try:
        metabolites.add(molecules.short_name(name))
      except RuntimeError:
        pass
  return sorted(metabolites)


def robust_scale(values):
  """Estimate finite-sample scale with MAD, falling back to standard deviation."""
  values = np.asarray(values, dtype=float)
  values = values[np.isfinite(values)]
  if len(values) == 0:
    return None
  median = np.median(values)
  mad = np.median(np.abs(values - median))
  if mad > 0:
    return float(1.4826 * mad)
  std = np.std(values)
  if std > 0:
    return float(std)
  return None


def interpolate_crossing(x0, y0, x1, y1, target_y):
  """Locate a half-height crossing by linear interpolation."""
  if abs(y1 - y0) < 1e-12:
    return float(x0)
  return float(x0 + (target_y - y0) * (x1 - x0) / (y1 - y0))


def estimate_peak_linewidth(
  fft_values,
  ppm_axis,
  omega,
  peak_name,
  target_ppm,
  search_window_ppm,
  crossing_window_ppm,
  baseline_percentile,
  min_snr,
  min_linewidth_hz,
  max_linewidth_hz,
  max_peak_drift_ppm,
):
  """Measure baseline-corrected magnitude FWHM around a named target peak.

  This is the width of the magnitude spectrum. For a Lorentzian line it is
  sqrt(3) times the absorption-mode FWHM, which is what the simulator linewidth
  sets; fwhm_hz_lorentzian_absorption gives that conversion.
  """
  result = {
    "peak": peak_name,
    "target_ppm_internal": float(target_ppm),
    "target_ppm_display": ppm_display(target_ppm),
    "peak_ppm_internal": None,
    "peak_ppm_display": None,
    "drift_ppm": None,
    "baseline": None,
    "peak_height": None,
    "half_height": None,
    "fwhm_ppm": None,
    "fwhm_hz": None,
    "fwhm_hz_lorentzian_absorption": None,
    "snr": None,
    "status": "failed",
    "flags": [],
  }

  ppm_axis = np.asarray(ppm_axis, dtype=float)
  magnitude = np.abs(np.asarray(fft_values))
  order = np.argsort(ppm_axis)
  ppm_axis = ppm_axis[order]
  magnitude = magnitude[order]

  search_mask = np.abs(ppm_axis - target_ppm) <= search_window_ppm
  if not np.any(search_mask):
    result["flags"].append("search_window_outside_ppm_axis")
    return result

  search_indices = np.where(search_mask)[0]
  local_values = magnitude[search_indices]
  baseline = float(np.percentile(local_values, baseline_percentile))
  peak_idx = int(search_indices[np.argmax(local_values)])
  peak_ppm = float(ppm_axis[peak_idx])
  peak_height = float(magnitude[peak_idx] - baseline)
  half_height = baseline + peak_height / 2.0
  result.update(
    {
      "peak_ppm_internal": peak_ppm,
      "peak_ppm_display": ppm_display(peak_ppm),
      "drift_ppm": float(peak_ppm - target_ppm),
      "baseline": baseline,
      "peak_height": peak_height,
      "half_height": float(half_height),
    }
  )

  crossing_mask = np.abs(ppm_axis - target_ppm) <= crossing_window_ppm
  background_mask = np.ones_like(ppm_axis, dtype=bool)
  for exclusion_target in PEAKS.values():
    background_mask &= np.abs(ppm_axis - exclusion_target) > crossing_window_ppm
  background = magnitude[background_mask]
  noise_scale = robust_scale(background)
  if noise_scale is not None and noise_scale > 0:
    result["snr"] = float(peak_height / noise_scale)
    if result["snr"] < min_snr:
      result["flags"].append("low_snr")

  if peak_height <= 0:
    result["flags"].append("non_positive_peak_height")
    return result

  if abs(result["drift_ppm"]) > max_peak_drift_ppm:
    result["flags"].append("large_peak_drift")

  crossing_indices = np.where(crossing_mask)[0]
  if len(crossing_indices) < 3 or peak_idx not in crossing_indices:
    result["flags"].append("crossing_window_invalid")
    return result

  left_ppm = None
  for idx in range(peak_idx - 1, crossing_indices[0] - 1, -1):
    if magnitude[idx] <= half_height:
      left_ppm = interpolate_crossing(
        ppm_axis[idx],
        magnitude[idx],
        ppm_axis[idx + 1],
        magnitude[idx + 1],
        half_height,
      )
      break

  right_ppm = None
  for idx in range(peak_idx + 1, crossing_indices[-1] + 1):
    if magnitude[idx] <= half_height:
      right_ppm = interpolate_crossing(
        ppm_axis[idx - 1],
        magnitude[idx - 1],
        ppm_axis[idx],
        magnitude[idx],
        half_height,
      )
      break

  if left_ppm is None or right_ppm is None:
    result["flags"].append("halfmax_crossing_failed")
    return result

  fwhm_ppm = abs(right_ppm - left_ppm)
  fwhm_hz = fwhm_ppm * float(omega)
  result["fwhm_ppm"] = float(fwhm_ppm)
  result["fwhm_hz"] = float(fwhm_hz)
  result["fwhm_hz_lorentzian_absorption"] = float(fwhm_hz) / np.sqrt(3.0)

  if fwhm_hz < min_linewidth_hz:
    result["flags"].append("linewidth_too_small")
  if fwhm_hz > max_linewidth_hz:
    result["flags"].append("linewidth_too_large")

  blocking_flags = {
    "non_positive_peak_height",
    "crossing_window_invalid",
    "halfmax_crossing_failed",
    "linewidth_too_small",
    "linewidth_too_large",
  }
  result["status"] = "ok" if not any(flag in blocking_flags for flag in result["flags"]) else "failed"
  return result


def estimate_spectrum_linewidth(spectrum, linewidth_method, min_snr, max_peaks, min_linewidth_hz, max_linewidth_hz, verbose):
  """Call a repository estimator and retain its warnings as quality flags."""
  repo_method = spectrum_linewidth_method(linewidth_method)
  result = {
    "peak": linewidth_method,
    "target_ppm_internal": None,
    "target_ppm_display": None,
    "peak_ppm_internal": None,
    "peak_ppm_display": None,
    "drift_ppm": None,
    "baseline": None,
    "peak_height": None,
    "half_height": None,
    "fwhm_ppm": None,
    "fwhm_hz": None,
    "fwhm_hz_lorentzian_absorption": None,
    "snr": None,
    "status": "failed",
    "flags": [f"repo_method:{repo_method}"],
  }
  if repo_method is None:
    result["flags"].append("invalid_repo_method")
    return result
  try:
    with warnings.catch_warnings(record=True) as caught_warnings:
      warnings.simplefilter("always")
      fwhm_hz = spectrum.estimate_linewidth(
        method=repo_method,
        verbose=1 if verbose else 0,
        min_snr=min_snr,
        max_peaks=max_peaks,
      )
    for warning in caught_warnings:
      warning_name = warning.category.__name__
      warning_flag = f"warning:{warning_name}"
      if warning_flag not in result["flags"]:
        result["flags"].append(warning_flag)
  except Exception as exc:
    result["flags"].append(f"estimate_linewidth_error:{type(exc).__name__}")
    result["error"] = str(exc)
    return result

  if fwhm_hz is None:
    result["flags"].append("method_returned_none")
    return result

  result["fwhm_hz"] = float(fwhm_hz)
  result["fwhm_ppm"] = float(fwhm_hz) / float(spectrum.omega)
  if fwhm_hz < min_linewidth_hz:
    result["flags"].append("linewidth_too_small")
  if fwhm_hz > max_linewidth_hz:
    result["flags"].append("linewidth_too_large")
  blocking_flags = {
    "method_returned_none",
    "invalid_repo_method",
    "linewidth_too_small",
    "linewidth_too_large",
  }
  result["status"] = "ok" if not any(flag in blocking_flags for flag in result["flags"]) else "failed"
  return result


def summarize(values):
  """Summarize finite linewidth measurements, including an explicit empty case."""
  arr = np.asarray(values, dtype=float)
  arr = arr[np.isfinite(arr)]
  if len(arr) == 0:
    return {
      "n": 0,
      "mean_hz": None,
      "std_hz": None,
      "median_hz": None,
      "min_hz": None,
      "max_hz": None,
      "p25_hz": None,
      "p75_hz": None,
    }
  return {
    "n": len(arr),
    "mean_hz": float(np.mean(arr)),
    "std_hz": float(np.std(arr)),
    "median_hz": float(np.median(arr)),
    "min_hz": float(np.min(arr)),
    "max_hz": float(np.max(arr)),
    "p25_hz": float(np.percentile(arr, 25)),
    "p75_hz": float(np.percentile(arr, 75)),
  }


def available_variants(series_dir):
  """List supported Combi and RAW directories present in a series."""
  return [variant for variant in PREFERRED_VARIANTS if os.path.isdir(os.path.join(series_dir, variant))]


def write_csv(path, rows, fieldnames):
  """Write the requested columns with non-finite float fields left blank."""
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
      writer.writerow({key: finite_float(row.get(key, "")) for key in fieldnames})


def series_sort_key(series):
  """Sort numbered experiment names naturally, preserving letter suffixes."""
  match = re.match(r"^E(\d+)([a-z]*)$", series)
  if match is None:
    return (series, 0, "")
  return ("E", int(match.group(1)), match.group(2))


def plot_preferred_linewidths(output_dir, preferred_rows, file_prefix, title_suffix):
  """Save a boxplot of valid measurements grouped by series and acquisition."""
  plot_rows = [row for row in preferred_rows if row["status"] == "ok" and row["fwhm_hz"] is not None]
  if not plot_rows:
    return None

  grouped = defaultdict(list)
  for row in plot_rows:
    label = f"{row['series']}\n{row['variant'].replace('MEGA_', '').replace('_Combi_WS_ON', '')}\n{row['acquisition']}"
    grouped[label].append(row["fwhm_hz"])

  labels = []
  data = []
  for label in sorted(grouped):
    labels.append(label)
    data.append(grouped[label])

  width = max(12.0, min(0.45 * len(labels), 36.0))
  fig, ax = plt.subplots(figsize=(width, 6.5), dpi=160)
  ax.boxplot(data, tick_labels=labels, showfliers=True)
  ax.set_ylabel("Apparent FWHM (Hz)")
  ax.set_title(f"Benchmark apparent linewidths, {title_suffix}")
  ax.tick_params(axis="x", labelrotation=90)
  ax.grid(axis="y", alpha=0.25)
  fig.tight_layout()
  plot_path = os.path.join(output_dir, f"{file_prefix}_preferred_boxplot.png")
  fig.savefig(plot_path)
  plt.close(fig)
  return plot_path


def plot_preferred_linewidth_grid(output_dir, preferred_rows, file_prefix, title_suffix):
  """Compare valid linewidth distributions across four variant/acquisition panels."""
  plot_rows = [row for row in preferred_rows if row["status"] == "ok" and row["fwhm_hz"] is not None]
  if not plot_rows:
    return None

  series = sorted({row["series"] for row in plot_rows}, key=series_sort_key)
  if len(series) == 0:
    return None

  fig, axes = plt.subplots(2, 2, figsize=(max(14.0, 0.42 * len(series)), 9.0), dpi=160, sharey=True)
  layout = [
    ("MEGA_Combi_WS_ON", "edit_off", axes[0, 0]),
    ("MEGA_Combi_WS_ON", "edit_on", axes[0, 1]),
    ("MEGA_RAW_Combi_WS_ON", "edit_off", axes[1, 0]),
    ("MEGA_RAW_Combi_WS_ON", "edit_on", axes[1, 1]),
  ]

  for variant, acquisition, ax in layout:
    data = []
    labels = []
    for series_name in series:
      values = [
        row["fwhm_hz"]
        for row in plot_rows
        if row["series"] == series_name and row["variant"] == variant and row["acquisition"] == acquisition
      ]
      if values:
        labels.append(series_name)
        data.append(values)

    if data:
      ax.boxplot(data, tick_labels=labels, showfliers=True)
      ax.tick_params(axis="x", labelrotation=90)
    else:
      ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
      ax.set_xticks([])
    ax.set_title(f"{variant}\n{acquisition}")
    ax.grid(axis="y", alpha=0.25)
    if ax in (axes[0, 0], axes[1, 0]):
      ax.set_ylabel("Apparent FWHM (Hz)")

  fig.suptitle(f"Benchmark apparent linewidth distributions by variant and acquisition, {title_suffix}")
  fig.tight_layout()
  plot_path = os.path.join(output_dir, f"{file_prefix}_preferred_variant_acquisition_grid.png")
  fig.savefig(plot_path)
  plt.close(fig)
  return plot_path


def process_series(
  benchmark_dir,
  series,
  acquisitions,
  linewidth_method,
  search_window_ppm,
  crossing_window_ppm,
  baseline_percentile,
  min_snr,
  max_peaks,
  min_linewidth_hz,
  max_linewidth_hz,
  max_peak_drift_ppm,
  verbose,
):
  """Load supported variants and collect individual and preferred peak measurements."""
  series_dir = os.path.join(benchmark_dir, series)
  if not os.path.isdir(series_dir):
    raise ValueError(f"Series folder not found: {series_dir}")
  # info.json of the series, or concentrations.json in older benchmark data.
  concentration_file = concentration_source_for(series_dir)
  if concentration_file is None:
    raise ValueError(f"Concentrations not found for {series_dir}")

  metabolites = concentration_metabolites(concentration_file)
  variants = available_variants(series_dir)
  if len(variants) == 0:
    raise ValueError(f"No supported variants found in {series_dir}")

  peak_rows = []
  preferred_rows = []
  for variant in variants:
    variant_dir = os.path.join(series_dir, variant)
    if verbose:
      print(f"Loading {series}/{variant} ({', '.join(metabolites)})")
    dataset = Dataset(series)
    dataset.load_dicoms(variant_dir, concentrations=concentration_file, metabolites=metabolites, verbose=0)

    for spectrum_set in dataset.spectra:
      for acquisition in acquisitions:
        if acquisition not in spectrum_set:
          continue
        spectrum = spectrum_set[acquisition]
        fft_values, ppm_axis = spectrum.get_f()
        ppm_axis = np.asarray(ppm_axis, dtype=float)
        base_row = {
          "series": series,
          "variant": variant,
          "spectrum_id": spectrum.id,
          "acquisition": acquisition,
          "source": spectrum.source,
          "omega_mhz": float(spectrum.omega),
          "sample_rate_hz": float(spectrum.sample_rate),
          "samples": len(fft_values),
          "center_ppm": float(spectrum.center_ppm),
          "b0_shift_ppm": float(spectrum.b0_shift_ppm),
          "ppm_min_internal": float(np.min(ppm_axis)),
          "ppm_max_internal": float(np.max(ppm_axis)),
          "ppm_min_display": ppm_display(np.max(ppm_axis)),
          "ppm_max_display": ppm_display(np.min(ppm_axis)),
        }
        if linewidth_method == "targeted_peak":
          estimates = {}
          for peak_name in peaks_for_acquisition(acquisition):
            target_ppm = PEAKS[peak_name]
            estimate = estimate_peak_linewidth(
              fft_values,
              ppm_axis,
              spectrum.omega,
              peak_name,
              target_ppm,
              search_window_ppm,
              crossing_window_ppm,
              baseline_percentile,
              min_snr,
              min_linewidth_hz,
              max_linewidth_hz,
              max_peak_drift_ppm,
            )
            estimates[peak_name] = estimate
            peak_rows.append(
              {
                **base_row,
                **estimate,
                "flags": ",".join(estimate["flags"]),
                "error": estimate.get("error", ""),
              }
            )

          preferred_peak = preferred_peak_for_acquisition(acquisition, estimates)
          preferred = estimates[preferred_peak]
          preferred_measurement = "preferred_by_acquisition"
        else:
          preferred_peak = linewidth_method
          preferred = estimate_spectrum_linewidth(
            spectrum,
            linewidth_method,
            min_snr,
            max_peaks,
            min_linewidth_hz,
            max_linewidth_hz,
            verbose,
          )
          preferred_measurement = linewidth_method
          peak_rows.append(
            {
              **base_row,
              **preferred,
              "flags": ",".join(preferred["flags"]),
              "error": preferred.get("error", ""),
            }
          )
        preferred_rows.append(
          {
            **base_row,
            **preferred,
            "measurement": preferred_measurement,
            "preferred_peak": preferred_peak,
            "flags": ",".join(preferred["flags"]),
            "error": preferred.get("error", ""),
          }
        )
  return peak_rows, preferred_rows


def build_summary(peak_rows, preferred_rows):
  """Group measurements into matching CSV rows and JSON summary entries."""
  summary_rows = []
  json_summary = {
    "peaks": {},
    "preferred": {},
  }

  peak_groups = defaultdict(list)
  peak_total = defaultdict(int)
  for row in peak_rows:
    key = (row["series"], row["variant"], row["acquisition"], row["peak"])
    peak_total[key] += 1
    if row["status"] == "ok" and row["fwhm_hz"] is not None:
      peak_groups[key].append(row["fwhm_hz"])

  for key in sorted(peak_total):
    series, variant, acquisition, peak = key
    stats = summarize(peak_groups[key])
    summary_row = {
      "series": series,
      "variant": variant,
      "acquisition": acquisition,
      "measurement": peak,
      "n_total": peak_total[key],
      "n_ok": stats["n"],
      **{k: v for k, v in stats.items() if k != "n"},
    }
    summary_rows.append(summary_row)
    json_summary["peaks"][f"{series}/{variant}/{acquisition}/{peak}"] = summary_row

  preferred_groups = defaultdict(list)
  preferred_total = defaultdict(int)
  preferred_peak_counts = defaultdict(lambda: defaultdict(int))
  preferred_measurements = {}
  for row in preferred_rows:
    key = (row["series"], row["variant"], row["acquisition"])
    preferred_total[key] += 1
    preferred_peak_counts[key][row["preferred_peak"]] += 1
    preferred_measurements[key] = row["measurement"]
    if row["status"] == "ok" and row["fwhm_hz"] is not None:
      preferred_groups[key].append(row["fwhm_hz"])

  for key in sorted(preferred_total):
    series, variant, acquisition = key
    stats = summarize(preferred_groups[key])
    peak_counts = dict(preferred_peak_counts[key])
    summary_row = {
      "series": series,
      "variant": variant,
      "acquisition": acquisition,
      "measurement": preferred_measurements.get(key, "preferred"),
      "n_total": preferred_total[key],
      "n_ok": stats["n"],
      "preferred_peak_counts": json.dumps(peak_counts, sort_keys=True),
      **{k: v for k, v in stats.items() if k != "n"},
    }
    summary_rows.append(summary_row)
    json_summary["preferred"][f"{series}/{variant}/{acquisition}"] = {
      **summary_row,
      "preferred_peak_counts": peak_counts,
    }

  return summary_rows, json_summary


def main():
  """Measure the requested series and write diagnostic tables and plots."""
  parser = argparse.ArgumentParser(
    description="Measure and summarize apparent NAA/Cr linewidths in benchmark spectra."
  )
  parser.add_argument(
    "series",
    nargs="*",
    help="Benchmark series to process. Defaults to all E* folders under the benchmark directory.",
  )
  parser.add_argument(
    "--benchmark-dir",
    default=None,
    help="Benchmark directory. Defaults to Cfg.val['path_benchmark'].",
  )
  parser.add_argument(
    "--output-dir",
    default=os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "noise-estimation", "benchmark_linewidths"),
    help="Directory for linewidth CSV/JSON/plot outputs.",
  )
  parser.add_argument(
    "--acquisitions",
    nargs="+",
    choices=["edit_off", "edit_on"],
    default=list(DEFAULT_ACQUISITIONS),
    help="Acquisitions to measure (Cr cancels in the difference spectrum). Defaults to edit_off edit_on.",
  )
  parser.add_argument(
    "--linewidth-method",
    choices=LINEWIDTH_METHODS,
    default="targeted_peak",
    help=(
      "Linewidth estimation method. targeted_peak uses this script's NAA/Cr FWHM logic; "
      "spectrum_* methods call Spectrum.estimate_linewidth() with the corresponding method."
    ),
  )
  parser.add_argument("--search-window-ppm", type=float, default=0.2)
  parser.add_argument("--crossing-window-ppm", type=float, default=0.4)
  parser.add_argument("--baseline-percentile", type=float, default=10.0)
  parser.add_argument("--min-snr", type=float, default=5.0)
  parser.add_argument("--max-peaks", type=int, default=3)
  parser.add_argument("--min-linewidth-hz", type=float, default=0.5)
  parser.add_argument("--max-linewidth-hz", type=float, default=80.0)
  parser.add_argument("--max-peak-drift-ppm", type=float, default=0.12)
  parser.add_argument("--no-plot", action="store_true", help="Do not generate the summary boxplot.")
  parser.add_argument("--verbose", action="store_true")
  args = parser.parse_args()

  benchmark_dir = args.benchmark_dir or Cfg.val["path_benchmark"]
  output_dir = args.output_dir
  file_prefix = output_file_prefix(args.linewidth_method)
  title_suffix = args.linewidth_method.replace("_", " ")
  os.makedirs(output_dir, exist_ok=True)

  series_list = discover_series(benchmark_dir, args.series)
  if len(series_list) == 0:
    raise RuntimeError(f"No benchmark series found in {benchmark_dir}")

  all_peak_rows = []
  all_preferred_rows = []
  errors = []
  for series in series_list:
    try:
      peak_rows, preferred_rows = process_series(
        benchmark_dir,
        series,
        args.acquisitions,
        args.linewidth_method,
        args.search_window_ppm,
        args.crossing_window_ppm,
        args.baseline_percentile,
        args.min_snr,
        args.max_peaks,
        args.min_linewidth_hz,
        args.max_linewidth_hz,
        args.max_peak_drift_ppm,
        args.verbose,
      )
      all_peak_rows.extend(peak_rows)
      all_preferred_rows.extend(preferred_rows)
      print(f"{series}: measured {len(preferred_rows)} spectrum/acquisition entries")
    except Exception as exc:
      errors.append({"series": series, "error": str(exc)})
      print(f"{series}: skipped ({exc})", file=sys.stderr)

  summary_rows, json_summary = build_summary(all_peak_rows, all_preferred_rows)
  json_summary["metadata"] = {
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "benchmark_dir": benchmark_dir,
    "series": series_list,
    "variants": list(PREFERRED_VARIANTS),
    "acquisitions": args.acquisitions,
    "linewidth_method": args.linewidth_method,
    "peaks": PEAKS,
    "method": (
      (
        "Apparent FWHM on magnitude spectra from Spectrum.get_f(); local baseline is the "
        "configured percentile inside the target peak search window; edit_off measures NAA and Cr "
        "and prefers NAA when valid, while edit_on uses Cr only."
      )
      if args.linewidth_method == "targeted_peak"
      else (
        f"Repository Spectrum.estimate_linewidth(method='{spectrum_linewidth_method(args.linewidth_method)}') "
        "applied to each benchmark spectrum/acquisition. The repository method does not expose per-peak "
        "diagnostics, so peak location and SNR fields are left blank in the CSV output."
      )
    ),
    "parameters": {
      "max_peaks": args.max_peaks,
      "search_window_ppm": args.search_window_ppm,
      "crossing_window_ppm": args.crossing_window_ppm,
      "baseline_percentile": args.baseline_percentile,
      "min_snr": args.min_snr,
      "min_linewidth_hz": args.min_linewidth_hz,
      "max_linewidth_hz": args.max_linewidth_hz,
      "max_peak_drift_ppm": args.max_peak_drift_ppm,
    },
    "errors": errors,
  }

  peak_fieldnames = [
    "series",
    "variant",
    "spectrum_id",
    "acquisition",
    "source",
    "omega_mhz",
    "sample_rate_hz",
    "samples",
    "center_ppm",
    "b0_shift_ppm",
    "ppm_min_internal",
    "ppm_max_internal",
    "ppm_min_display",
    "ppm_max_display",
    "peak",
    "target_ppm_internal",
    "target_ppm_display",
    "peak_ppm_internal",
    "peak_ppm_display",
    "drift_ppm",
    "baseline",
    "peak_height",
    "half_height",
    "fwhm_ppm",
    "fwhm_hz",
    "fwhm_hz_lorentzian_absorption",
    "snr",
    "status",
    "flags",
    "error",
  ]
  preferred_fieldnames = [*peak_fieldnames[:14], "measurement", "preferred_peak", *peak_fieldnames[14:]]
  summary_fieldnames = [
    "series",
    "variant",
    "acquisition",
    "measurement",
    "n_total",
    "n_ok",
    "preferred_peak_counts",
    "mean_hz",
    "std_hz",
    "median_hz",
    "min_hz",
    "max_hz",
    "p25_hz",
    "p75_hz",
  ]

  peak_csv = os.path.join(output_dir, f"{file_prefix}_by_peak.csv")
  preferred_csv = os.path.join(output_dir, f"{file_prefix}_preferred.csv")
  summary_csv = os.path.join(output_dir, f"{file_prefix}_summary.csv")
  summary_json = os.path.join(output_dir, f"{file_prefix}_summary.json")
  write_csv(peak_csv, all_peak_rows, peak_fieldnames)
  write_csv(preferred_csv, all_preferred_rows, preferred_fieldnames)
  write_csv(summary_csv, summary_rows, summary_fieldnames)
  with open(summary_json, "w", encoding="utf-8") as f:
    json.dump(json_summary, f, indent=2)

  plot_paths = []
  if not args.no_plot:
    plot_paths = [
      path
      for path in [
        plot_preferred_linewidths(output_dir, all_preferred_rows, file_prefix, title_suffix),
        plot_preferred_linewidth_grid(output_dir, all_preferred_rows, file_prefix, title_suffix),
      ]
      if path is not None
    ]

  print(f"Wrote: {peak_csv}")
  print(f"Wrote: {preferred_csv}")
  print(f"Wrote: {summary_csv}")
  print(f"Wrote: {summary_json}")
  for plot_path in plot_paths:
    print(f"Wrote: {plot_path}")
  if errors:
    print(f"Completed with {len(errors)} skipped series.", file=sys.stderr)


if __name__ == "__main__":
  plt.switch_backend("Agg")
  if not os.name == "posix":
    print("**WARNING - MRSNet only runs reliably and is only supported on Linux/POSIX**", file=sys.stderr)
  bin_path = os.path.realpath(__file__)
  if not os.path.isfile(bin_path):
    raise RuntimeError("Cannot find estimate_benchmark_linewidths.py")
  Cfg.init(bin_path)
  main()
