#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Quantify fixed-ROI energy coverage in a five-metabolite FID-A basis lane.

This is a read-only basis diagnostic for the matched A--E experiment.  It loads
the exact FID-A configuration named by the 10,000-spectrum SIM path, resamples
the single-metabolite complex OFF or ON spectra to the production 2048-point analysis
band, and measures |B|^2 inside each fixed protected window.  It does not load
the phantom benchmark, train a model, search for windows, or alter the ROI.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
ROI_RANGES = ((3.95, 3.65), (3.35, 2.85), (2.55, 1.80))
ROI_LABELS = ("ROI 1: 3.95–3.65", "ROI 2: 3.35–2.85", "ROI 3: 2.55–1.80")
NONROI_SEGMENTS = ((4.50, 3.95), (3.65, 3.35), (2.85, 2.55), (1.80, 1.00))
NPTS = 2048
INTERNAL_HIGH_PPM = -4.5
INTERNAL_LOW_PPM = -1.0
SIM_REL = Path(
    "data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/"
    "Cr-GABA-Gln-Glu-NAA/megapress/sobol/"
    "1.0-adc_normal-0.0-0.03/10000-1"
)
DEFAULT_OUTPUT = Path("outputs/analysis/roi_basis_physics_20261016/v1")


def sha256(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def load_style() -> None:
  kernel = Path(__file__).resolve().with_name("figure_style.py")
  if not kernel.is_file():
    raise FileNotFoundError(f"figure-style kernel not found: {kernel}")
  spec = importlib.util.spec_from_file_location("figure_style", kernel)
  if spec is None or spec.loader is None:
    raise RuntimeError(f"could not load figure-style kernel: {kernel}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  module.apply_figure_style(frame="open", sizes=(8, 7, 6), grid=False)


def production_masks() -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
  """Return the exact 2048-point production mask and its three components."""
  from models.cyclegan.matched_inputs import build_roi_mask

  axis_positive = -np.linspace(INTERNAL_HIGH_PPM, INTERNAL_LOW_PPM, NPTS)
  pieces = [
      (axis_positive <= high) & (axis_positive >= low)
      for high, low in ROI_RANGES
  ]
  combined = np.logical_or.reduce(pieces)
  spec = ", ".join(f"{high:.2f}:{low:.2f}" for high, low in ROI_RANGES)
  reference = build_roi_mask(NPTS, spec)
  np.testing.assert_array_equal(combined, reference)
  return axis_positive, pieces, combined


def load_basis(acquisition: str) -> tuple[dict[str, np.ndarray], np.ndarray, dict, list[Path], float, str]:
  import mrsnet.basis as basis_module
  from mrsnet.cfg import Cfg

  Cfg.init(str(ROOT / "mrsnet.py"))
  obj = basis_module.Basis(
      metabolites=list(METABOLITES),
      source="fid-a-2d",
      manufacturer="siemens",
      omega=123.23,
      linewidth=2.0,
      pulse_sequence="megapress",
      sample_rate=2000.0,
      samples=4096,
  ).setup(Cfg.val["path_basis"], search_basis=Cfg.val["search_basis"])

  spectra: dict[str, np.ndarray] = {}
  axes = []
  files = []
  loaded_root = Path(obj.path)
  if not loaded_root.is_absolute():
    loaded_root = ROOT / loaded_root
  for metabolite in METABOLITES:
    spec = obj.spectra[metabolite][acquisition]
    values, internal_ppm = spec.rescale_fft(
        high_ppm=INTERNAL_HIGH_PPM,
        low_ppm=INTERNAL_LOW_PPM,
        npts=NPTS,
    )
    spectra[metabolite] = np.asarray(values, dtype=np.complex128)
    axes.append(np.asarray(internal_ppm, dtype=np.float64))
    source = loaded_root / "basis_files" / f"{spec.id}.mat"
    if not source.is_file():
      raise FileNotFoundError(source)
    files.append(source.resolve())

  for axis in axes[1:]:
    np.testing.assert_array_equal(axis, axes[0])
  metadata = {
      "source": obj.source,
      "manufacturer": obj.manufacturer,
      "omega_MHz": obj.omega,
      "linewidth_Hz": obj.linewidth,
      "pulse_sequence": obj.pulse_sequence,
      "sample_rate_Hz": obj.sample_rate,
      "native_samples": obj.samples,
      "acquisition": acquisition,
      "metabolites": list(obj.metabolites),
  }
  return spectra, axes[0], metadata, files, float(obj.global_normalise), str(obj.path)


def calculate_rows(
    spectra: dict[str, np.ndarray],
    pieces: list[np.ndarray],
    combined: np.ndarray,
) -> list[dict[str, float | str]]:
  rows = []
  for metabolite in METABOLITES:
    energy = np.square(np.abs(spectra[metabolite]), dtype=np.float64)
    total = float(np.sum(energy, dtype=np.float64))
    if not np.isfinite(total) or total <= 0:
      raise ValueError(f"invalid total basis energy for {metabolite}: {total}")
    piece_pct = [100.0 * float(np.sum(energy[m], dtype=np.float64)) / total for m in pieces]
    roi_pct = 100.0 * float(np.sum(energy[combined], dtype=np.float64)) / total
    nonroi_pct = 100.0 * float(np.sum(energy[~combined], dtype=np.float64)) / total
    if not np.isclose(roi_pct + nonroi_pct, 100.0, rtol=0, atol=1e-10):
      raise AssertionError(f"coverage does not close for {metabolite}")
    if not np.isclose(sum(piece_pct), roi_pct, rtol=0, atol=1e-10):
      raise AssertionError(f"ROI pieces do not sum for {metabolite}")
    rows.append(
        {
            "metabolite": metabolite,
            "roi_3.95_3.65_pct": piece_pct[0],
            "roi_3.35_2.85_pct": piece_pct[1],
            "roi_2.55_1.80_pct": piece_pct[2],
            "roi_total_pct": roi_pct,
            "nonroi_pct": nonroi_pct,
            "full_band_energy_raw": total,
        }
    )
  return rows


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
  with path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def nonroi_diagnostics(
    spectra: dict[str, np.ndarray],
    axis_positive: np.ndarray,
    combined: np.ndarray,
) -> list[dict[str, float | str]]:
  rows = []
  for metabolite in METABOLITES:
    magnitude = np.abs(spectra[metabolite])
    energy = np.square(magnitude, dtype=np.float64)
    total = float(np.sum(energy, dtype=np.float64))
    segments = [
        (~combined) & (axis_positive <= high) & (axis_positive >= low)
        for high, low in NONROI_SEGMENTS
    ]
    if not np.array_equal(np.logical_or.reduce(segments), ~combined):
      raise AssertionError("Non-ROI segments do not partition the analysis band")
    peak_idx = int(np.argmax(np.where(~combined, magnitude, -np.inf)))
    segment_pct = [100.0 * float(np.sum(energy[m], dtype=np.float64)) / total for m in segments]
    nonroi_pct = 100.0 * float(np.sum(energy[~combined], dtype=np.float64)) / total
    if not np.isclose(sum(segment_pct), nonroi_pct, rtol=0, atol=1e-10):
      raise AssertionError(f"Non-ROI segments do not close for {metabolite}")
    rows.append(
        {
            "metabolite": metabolite,
            "nonroi_4.50_3.95_pct": segment_pct[0],
            "nonroi_3.65_3.35_pct": segment_pct[1],
            "nonroi_2.85_2.55_pct": segment_pct[2],
            "nonroi_1.80_1.00_pct": segment_pct[3],
            "nonroi_total_pct": nonroi_pct,
            "largest_nonroi_magnitude_ppm": float(axis_positive[peak_idx]),
            "largest_nonroi_magnitude_as_pct_of_global_max": (
                100.0 * float(magnitude[peak_idx]) / float(np.max(magnitude))
            ),
        }
    )
  return rows


def make_figure(
    output: Path,
    spectra: dict[str, np.ndarray],
    axis_positive: np.ndarray,
    rows: list[dict[str, float | str]],
    acquisition: str,
) -> None:
  load_style()
  colors = {"real": "#2166AC", "imaginary": "#D6604D", "magnitude": "#4D4D4D"}
  roi_colors = ("#D9EAF7", "#E8DDF2", "#F7E5C6")
  fig, axes = plt.subplots(5, 1, figsize=(7.1, 7.6), sharex=True, sharey=True)
  for idx, (ax, metabolite, row) in enumerate(zip(axes, METABOLITES, rows)):
    basis = spectra[metabolite]
    display_scale = float(np.max(np.abs(basis)))
    if display_scale <= 0:
      raise ValueError(f"invalid display scale for {metabolite}")
    for (high, low), shade, label in zip(ROI_RANGES, roi_colors, ROI_LABELS):
      ax.axvspan(high, low, color=shade, alpha=0.72, linewidth=0,
                 label=label if idx == 0 else None, zorder=0)
    ax.axhline(0, color="#B0B0B0", lw=0.55, zorder=1)
    ax.plot(axis_positive, np.real(basis) / display_scale,
            color=colors["real"], label="Real" if idx == 0 else None, zorder=3)
    ax.plot(axis_positive, np.imag(basis) / display_scale,
            color=colors["imaginary"], label="Imaginary" if idx == 0 else None, zorder=3)
    ax.plot(axis_positive, np.abs(basis) / display_scale,
            color=colors["magnitude"], lw=0.8, alpha=0.55,
            label="Magnitude" if idx == 0 else None, zorder=2)
    ax.set_ylabel(metabolite, rotation=0, ha="right", va="center", labelpad=15)
    ax.text(0.995, 0.88, f"ROI {float(row['roi_total_pct']):.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=7)
    ax.set_ylim(-1.08, 1.08)
    ax.set_yticks((-1, 0, 1))
    ax.margins(x=0)

  axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.46), ncol=6,
                 columnspacing=1.1, handlelength=1.8)
  axes[-1].set_xlim(4.5, 1.0)
  axes[-1].set_xlabel("Chemical shift (ppm)")
  lane = acquisition.removeprefix("edit_").upper()
  fig.supylabel(f"Complex {lane} basis / per-metabolite display maximum", x=0.012)
  fig.suptitle(f"Five-metabolite FID-A {lane} basis under the fixed protected windows",
               x=0.08, y=0.995, ha="left", fontsize=8)
  fig.subplots_adjust(left=0.13, right=0.985, top=0.91, bottom=0.08, hspace=0.10)
  for suffix in ("png", "pdf"):
    fig.savefig(output / f"{lane.lower()}_basis_fixed_roi.{suffix}", dpi=300)
  plt.close(fig)


def write_summary(
    path: Path,
    rows: list[dict[str, float | str]],
    nonroi_rows: list[dict[str, float | str]],
    axis_note: str,
    acquisition: str,
) -> None:
  lane = acquisition.removeprefix("edit_").upper()
  lines = [
      f"# Fixed-ROI energy in the five-metabolite FID-A {lane} basis",
      "",
      "The calculation uses the exact five-metabolite FID-A configuration of the "
      "10,000-spectrum matched SIM source and the production 2048-point ROI mask. "
      "No per-sample or per-metabolite maximum normalisation is applied before the "
      "energy calculation.",
      "",
      "| Metabolite | 3.95–3.65 ppm | 3.35–2.85 ppm | 2.55–1.80 ppm | ROI total | Non-ROI |",
      "|---|---:|---:|---:|---:|---:|",
  ]
  for row in rows:
    lines.append(
        f"| {row['metabolite']} | {float(row['roi_3.95_3.65_pct']):.3f}% | "
        f"{float(row['roi_3.35_2.85_pct']):.3f}% | "
        f"{float(row['roi_2.55_1.80_pct']):.3f}% | "
        f"{float(row['roi_total_pct']):.3f}% | {float(row['nonroi_pct']):.3f}% |"
    )
  lines.extend(
      [
          "",
          axis_note,
          "",
          "## Interpretation",
          "",
          f"Across metabolites, the fixed windows retain "
          f"{min(float(r['roi_total_pct']) for r in rows):.1f}–"
          f"{max(float(r['roi_total_pct']) for r in rows):.1f}% of complex {lane}-basis energy. "
          "Metabolite-specific retained and residual fractions are reported above; the "
          "windows were not changed or optimised using this diagnostic.",
          "",
          "These fractions describe squared complex-basis energy over the analysed "
          f"{lane} band. They do not measure the fraction of complete concentration "
          "information retained in a spectrum.",
      ]
  )
  path.write_text("\n".join(lines) + "\n")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument("--acquisition", choices=("edit_off", "edit_on"), default="edit_off")
  args = parser.parse_args()
  output = args.output if args.output.is_absolute() else ROOT / args.output
  output.mkdir(parents=True, exist_ok=True)

  sim_dir = ROOT / SIM_REL
  info_path = sim_dir / "info.joblib"
  info = joblib.load(info_path)
  if list(info["metabolites"]) != list(METABOLITES):
    raise AssertionError(f"SIM metabolite order mismatch: {info['metabolites']}")
  if info["pulse_sequence"] != "megapress" or len(info["concentrations"]) != 10000:
    raise AssertionError("SIM metadata does not match the 10,000-row MEGA-PRESS source")

  spectra, rescaled_internal_ppm, basis_metadata, basis_files, global_norm, loaded_path = load_basis(args.acquisition)
  production_positive_ppm, pieces, combined = production_masks()
  if int(np.sum(combined)) != 908:
    raise AssertionError(f"production ROI mask has {combined.sum()} bins, expected 908")
  physical_positive_ppm = -rescaled_internal_ppm
  physical_pieces = [
      (physical_positive_ppm <= high) & (physical_positive_ppm >= low)
      for high, low in ROI_RANGES
  ]
  physical_combined = np.logical_or.reduce(physical_pieces)
  axis_mask_disagreements = int(np.count_nonzero(physical_combined != combined))

  rows = calculate_rows(spectra, pieces, combined)
  nonroi_rows = nonroi_diagnostics(spectra, production_positive_ppm, combined)
  write_csv(output / "roi_basis_energy.csv", rows)
  write_csv(output / "nonroi_segments.csv", nonroi_rows)
  lane = args.acquisition.removeprefix("edit_").lower()
  np.savez_compressed(
      output / f"{lane}_basis_complex.npz",
      metabolites=np.asarray(METABOLITES),
      basis=np.stack([spectra[m] for m in METABOLITES]),
      production_positive_ppm=production_positive_ppm,
      rescaled_positive_ppm=physical_positive_ppm,
      roi_masks=np.stack(pieces),
      roi_mask=combined,
  )
  make_figure(output, spectra, production_positive_ppm, rows, args.acquisition)

  script_snapshot = output / "analyse_roi_basis_energy.py"
  shutil.copy2(Path(__file__), script_snapshot)
  basis_file_rows = [
      {"metabolite": metabolite, "path": str(path), "sha256": sha256(path)}
      for metabolite, path in zip(METABOLITES, basis_files)
  ]
  with (output / "basis_files.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=("metabolite", "path", "sha256"))
    writer.writeheader()
    writer.writerows(basis_file_rows)

  axis_note = (
      f"The production coordinate is a fixed linear axis from 4.5 to 1.0 ppm. "
      f"The project resampler returned {physical_positive_ppm[0]:.9f} to "
      f"{physical_positive_ppm[-1]:.9f} ppm; applying the physical boundaries "
      f"directly changed {axis_mask_disagreements} of {NPTS} mask bins."
  )
  write_summary(output / "summary.md", rows, nonroi_rows, axis_note, args.acquisition)

  receipt = {
      "status": "PASS",
      "scope": f"{lane.upper()}-only fixed-ROI basis-energy diagnostic; no training, benchmark, or ROI search",
      "script": str(Path(__file__).resolve()),
      "script_snapshot": str(script_snapshot.resolve()),
      "script_sha256": sha256(script_snapshot),
      "sim_directory": str(sim_dir.resolve()),
      "sim_info_sha256": sha256(info_path),
      "sim_rows": len(info["concentrations"]),
      "basis_configuration": basis_metadata,
      "basis_loaded_path": loaded_path,
      "basis_setup_global_normalise": global_norm,
      "basis_values_used": "complex output of Spectrum.rescale_fft; no per-sample or per-metabolite maximum normalisation",
      "basis_files": basis_file_rows,
      "analysis_band": {
          "npts": NPTS,
          "production_positive_ppm_first_last": [
              float(production_positive_ppm[0]), float(production_positive_ppm[-1])
          ],
          "rescaled_positive_ppm_first_last": [
              float(physical_positive_ppm[0]), float(physical_positive_ppm[-1])
          ],
      },
      "roi_ranges_positive_ppm": [list(r) for r in ROI_RANGES],
      "roi_bins": int(np.sum(combined)),
      "nonroi_bins": int(np.sum(~combined)),
      "rescaled_axis_vs_production_mask_disagreements": axis_mask_disagreements,
      "formula": "100 * sum_ROI(abs(B_k)^2) / sum_full_analysis_band(abs(B_k)^2)",
      "outputs": {},
  }
  for name in (
      "roi_basis_energy.csv", "nonroi_segments.csv", f"{lane}_basis_complex.npz", f"{lane}_basis_fixed_roi.png",
      f"{lane}_basis_fixed_roi.pdf", "basis_files.csv", "summary.md",
  ):
    receipt["outputs"][name] = sha256(output / name)
  (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

  print(json.dumps({
      "status": "PASS",
      "output": str(output),
      "roi_bins": int(np.sum(combined)),
      "axis_mask_disagreements": axis_mask_disagreements,
      "coverage": [
          {"metabolite": r["metabolite"], "roi_total_pct": r["roi_total_pct"],
           "nonroi_pct": r["nonroi_pct"]}
          for r in rows
      ],
  }, indent=2))


if __name__ == "__main__":
  main()
