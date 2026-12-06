#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Audit basis-energy coverage and paired export changes across ROI definitions.

The basis analysis preserves the verified 2026-10-16 definition:

    100 * sum(mask_weight * abs(B)**2) / sum(abs(B)**2)

For hard masks, mask_weight is exactly 0/1 and the manual arm must reproduce the
published fixed-ROI values.  For cosine tapers, mask_weight is the exact routing
weight used by the exporter, so ROI and Non-ROI assigned coverage still close to
100%.  Export analysis is kept separate: it compares each arm row-for-row with
t000 and reports both net band-energy change and squared complex difference
energy.  No model is trained and no benchmark is rerun.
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

from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _build_roi_mask  # noqa: E402
from models.cyclegan.GAN_check.analysis.build_auto_roi import intervals_from_mask  # noqa: E402


METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
NPTS = 2048
MANUAL_RANGES = ((3.95, 3.65), (3.35, 2.85), (2.55, 1.80))
MANUAL_SPEC = "3.95:3.65, 3.35:2.85, 2.55:1.80"
RANGE_SPECS = {
    "manual": MANUAL_SPEC,
    "probe_u": "4.05:3.65, 3.35:2.85, 2.55:1.80",
    "jwide": "3.98:3.62, 3.38:2.82, 2.58:1.77",
    "jnarrow": "3.92:3.68, 3.32:2.88, 2.52:1.83",
    "jshift": "3.98:3.68, 3.38:2.88, 2.58:1.83",
    "auto_fwhm": "3.95:3.68, 3.19:2.85, 2.64:1.71",
}
TAPER_PPM = {"t000": 0.00, "t002": 0.02, "t004": 0.04}
EXPORT_ARMS = ("t000", "t002", "t004", "jwide", "jnarrow", "jshift")
MANUAL_EXPECTED = {
    "Cr": 95.867,
    "GABA": 99.666,
    "Gln": 98.507,
    "Glu": 99.410,
    "NAA": 96.485,
}


def sha256(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
  if not rows:
    raise ValueError(f"refusing to write empty CSV: {path}")
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def load_style() -> object:
  kernel = Path(__file__).resolve().with_name("figure_style.py")
  if not kernel.is_file():
    raise FileNotFoundError(kernel)
  spec = importlib.util.spec_from_file_location("figure_style", kernel)
  if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot import {kernel}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  module.apply_figure_style(frame="open", sizes=(8, 7, 6), grid=False)
  return module


def positive_axis() -> np.ndarray:
  return -np.linspace(-4.5, -1.0, NPTS, dtype=np.float64)


def hard_weight(spec: str) -> np.ndarray:
  import torch

  return _build_roi_mask(NPTS, spec, torch.device("cpu"), taper_ppm=0.0).numpy().astype(np.float64)


def taper_weight(ppm: float) -> np.ndarray:
  import torch

  return _build_roi_mask(NPTS, MANUAL_SPEC, torch.device("cpu"), taper_ppm=ppm).numpy().astype(np.float64)


def mask_ranges_positive(weight: np.ndarray, threshold: float = 0.5) -> list[list[float]]:
  ppm_negative = -positive_axis()
  intervals = intervals_from_mask(np.asarray(weight) > threshold, ppm_negative)
  return [[float(-lo), float(-hi)] for lo, hi in intervals]


def load_basis_source() -> tuple[np.ndarray, np.ndarray, np.ndarray, Path]:
  source = ROOT / "outputs/analysis/roi_basis_physics_20261016/v2/off_basis_complex.npz"
  if not source.is_file():
    raise FileNotFoundError(source)
  with np.load(source) as payload:
    mets = tuple(str(v) for v in payload["metabolites"].tolist())
    if mets != METABOLITES:
      raise AssertionError(f"metabolite order mismatch: {mets}")
    basis = np.asarray(payload["basis"], dtype=np.complex128)
    ppm = np.asarray(payload["production_positive_ppm"], dtype=np.float64)
    rescaled_ppm = np.asarray(payload["rescaled_positive_ppm"], dtype=np.float64)
  if basis.shape != (len(METABOLITES), NPTS) or ppm.shape != (NPTS,) or rescaled_ppm.shape != (NPTS,):
    raise AssertionError(
        f"unexpected basis/axis shapes: {basis.shape}, {ppm.shape}, {rescaled_ppm.shape}"
    )
  np.testing.assert_allclose(ppm, positive_axis(), rtol=0, atol=0)
  return basis, ppm, rescaled_ppm, source


def build_weights(
    basis: np.ndarray, ppm: np.ndarray, rescaled_ppm: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
  weights: dict[str, np.ndarray] = {}
  meta: dict[str, dict] = {}
  for arm, spec in RANGE_SPECS.items():
    weights[arm] = hard_weight(spec)
    meta[arm] = {"kind": "hard_range", "ranges_positive_ppm": spec}

  for arm, width in TAPER_PPM.items():
    weights[arm] = taper_weight(width)
    meta[arm] = {
        "kind": "hard_range" if width == 0 else "cosine_taper",
        "ranges_positive_ppm": MANUAL_SPEC,
        "taper_ppm": width,
    }

  per_met_amp = np.abs(basis) / np.maximum(np.abs(basis).max(axis=1, keepdims=True), 1e-30)
  levelset = np.max(per_met_amp, axis=0) > 0.05
  weights["levelset_t005"] = levelset.astype(np.float64)
  meta["levelset_t005"] = {
      "kind": "levelset_hard_mask",
      "threshold": 0.05,
      "ranges_positive_ppm_exact_grid": mask_ranges_positive(levelset),
  }

  robust_path = ROOT / "outputs/roi_design/robust_energy_masks.npz"
  if not robust_path.is_file():
    raise FileNotFoundError(robust_path)
  with np.load(robust_path) as robust:
    robust_ppm = np.asarray(robust["ppm"], dtype=np.float64)
    target_ppm = -rescaled_ppm
    if not (np.all(np.diff(robust_ppm) > 0) and np.all(np.diff(target_ppm) > 0)):
      raise AssertionError("robust and target ppm axes must be strictly increasing")
    # This historical upstream mask used the auto-ROI script's 2048-native
    # basis default, not the matched experiment's 4096-native basis. Remap
    # hard masks by nearest physical ppm and the continuous weight linearly;
    # record this protocol difference instead of treating it as comparable.
    insertion = np.searchsorted(robust_ppm, target_ppm)
    right = np.clip(insertion, 0, len(robust_ppm) - 1)
    left = np.clip(insertion - 1, 0, len(robust_ppm) - 1)
    choose_right = np.abs(robust_ppm[right] - target_ppm) < np.abs(robust_ppm[left] - target_ppm)
    nearest = np.where(choose_right, right, left)
    max_nearest_error = float(np.max(np.abs(robust_ppm[nearest] - target_ppm)))
    for label, key, kind in (
        ("robust_core", "core_mask", "robust_energy_hard_core"),
        ("robust_outer", "outer_mask", "robust_energy_hard_outer"),
        ("robust_weight", "protection_weight", "robust_energy_continuous_weight"),
    ):
      raw_weight = np.asarray(robust[key], dtype=np.float64)
      if label == "robust_weight":
        weights[label] = np.interp(target_ppm, robust_ppm, raw_weight)
        remap = "linear interpolation by physical ppm"
      else:
        weights[label] = raw_weight[nearest]
        remap = "nearest-bin mapping by physical ppm"
      meta[label] = {
          "kind": kind,
          "source": str(robust_path.relative_to(ROOT)),
          "comparability": "protocol-mismatched historical 2048-native basis; descriptive only",
          "remap": remap,
          "source_axis_first_last_ppm": [float(robust_ppm[0]), float(robust_ppm[-1])],
          "target_axis_first_last_ppm": [float(target_ppm[0]), float(target_ppm[-1])],
          "maximum_nearest_axis_error_ppm": max_nearest_error,
          "ranges_positive_ppm_at_weight_gt_0p5": mask_ranges_positive(weights[label]),
      }

  for name, weight in weights.items():
    if weight.shape != (NPTS,) or not np.all(np.isfinite(weight)):
      raise AssertionError(f"invalid weight {name}: {weight.shape}")
    if np.min(weight) < 0 or np.max(weight) > 1:
      raise AssertionError(f"weight outside [0,1] for {name}")
    meta[name]["weight_sum_bins"] = float(np.sum(weight))
    meta[name]["nonzero_bins"] = int(np.count_nonzero(weight))
    meta[name]["weight_sha256"] = hashlib.sha256(weight.tobytes()).hexdigest()
  np.testing.assert_array_equal(weights["manual"], weights["t000"])
  return weights, meta


def basis_rows(basis: np.ndarray, weights: dict[str, np.ndarray]) -> list[dict]:
  rows: list[dict] = []
  manual = weights["manual"]
  pieces = [
      ((positive_axis() <= high) & (positive_axis() >= low)).astype(np.float64)
      for high, low in MANUAL_RANGES
  ]
  for met_i, met in enumerate(METABOLITES):
    energy = np.abs(basis[met_i]) ** 2
    total = float(np.sum(energy))
    manual_pct = 100.0 * float(np.sum(manual * energy)) / total
    for arm, weight in weights.items():
      roi_pct = 100.0 * float(np.sum(weight * energy)) / total
      nonroi_pct = 100.0 * float(np.sum((1.0 - weight) * energy)) / total
      if not np.isclose(roi_pct + nonroi_pct, 100.0, rtol=0, atol=1e-10):
        raise AssertionError(f"coverage does not close: {arm}/{met}")
      piece_pct = [100.0 * float(np.sum(weight * piece * energy)) / total for piece in pieces]
      rows.append({
          "arm": arm,
          "metabolite": met,
          "roi_assigned_energy_pct": roi_pct,
          "nonroi_assigned_energy_pct": nonroi_pct,
          "delta_vs_manual_pp": roi_pct - manual_pct,
          "manual_band_3.95_3.65_weighted_pct": piece_pct[0],
          "manual_band_3.35_2.85_weighted_pct": piece_pct[1],
          "manual_band_2.55_1.80_weighted_pct": piece_pct[2],
          "full_band_energy_raw": total,
      })
  return rows


def edge_rows(basis: np.ndarray, weights: dict[str, np.ndarray]) -> list[dict]:
  ppm = positive_axis()
  manual = weights["manual"]
  edge_values = np.asarray([3.95, 3.65, 3.35, 2.85, 2.55, 1.80], dtype=np.float64)
  rows: list[dict] = []
  for arm, weight in weights.items():
    if arm == "manual":
      continue
    delta_weight = weight - manual
    changed = np.abs(delta_weight) > 1e-12
    nearest = np.argmin(np.abs(ppm[:, None] - edge_values[None, :]), axis=1)
    for met_i, met in enumerate(METABOLITES):
      energy = np.abs(basis[met_i]) ** 2
      total = float(np.sum(energy))
      for edge_i, edge in enumerate(edge_values):
        mask = changed & (nearest == edge_i)
        signed = 100.0 * float(np.sum(delta_weight[mask] * energy[mask])) / total
        added = 100.0 * float(np.sum(np.clip(delta_weight[mask], 0, None) * energy[mask])) / total
        removed = 100.0 * float(np.sum(np.clip(-delta_weight[mask], 0, None) * energy[mask])) / total
        rows.append({
            "arm": arm,
            "metabolite": met,
            "manual_edge_ppm": float(edge),
            "changed_bins": int(np.count_nonzero(mask)),
            "signed_transfer_pp": signed,
            "added_to_roi_pp": added,
            "removed_from_roi_pp": removed,
        })
  return rows


def validate_manual(rows: list[dict]) -> dict:
  observed = {
      row["metabolite"]: float(row["roi_assigned_energy_pct"])
      for row in rows if row["arm"] == "manual"
  }
  errors = {m: observed[m] - MANUAL_EXPECTED[m] for m in METABOLITES}
  rounded_match = all(round(observed[m], 3) == MANUAL_EXPECTED[m] for m in METABOLITES)
  if not rounded_match:
    raise AssertionError(f"manual reproduction failed: observed={observed}, errors={errors}")
  return {
      "status": "PASS",
      "criterion": "all manual ROI percentages reproduce the verified values after rounding to 3 decimals",
      "observed_pct": observed,
      "expected_pct": MANUAL_EXPECTED,
      "observed_minus_expected_pp": errors,
  }


def basis_figures(output: Path, basis: np.ndarray, ppm: np.ndarray, weights: dict[str, np.ndarray], rows: list[dict]) -> None:
  style = load_style()
  colors = {"real": "#2166AC", "imag": "#D6604D", "mag": "#4D4D4D"}
  spans = ("#D9EAF7", "#E8DDF2", "#F7E5C6")
  fig, axes = plt.subplots(5, 1, figsize=(7.1, 7.4), sharex=True, sharey=True)
  for i, (ax, met) in enumerate(zip(axes, METABOLITES)):
    vec = basis[i]
    scale = float(np.max(np.abs(vec)))
    for (high, low), color in zip(MANUAL_RANGES, spans):
      ax.axvspan(high, low, color=color, alpha=0.72, linewidth=0, zorder=0)
    ax.axhline(0, color="#B0B0B0", lw=0.55)
    ax.plot(ppm, np.real(vec) / scale, color=colors["real"], label="Real" if i == 0 else None)
    ax.plot(ppm, np.imag(vec) / scale, color=colors["imag"], label="Imaginary" if i == 0 else None)
    ax.plot(ppm, np.abs(vec) / scale, color=colors["mag"], lw=0.8, alpha=0.55,
            label="Magnitude" if i == 0 else None)
    ax.axvline(4.05, color="#B2182B", lw=0.8, ls="--", alpha=0.75,
               label="Probe U high edge" if i == 0 else None)
    ax.axvline(3.98, color="#EF8A62", lw=0.8, ls=":", alpha=0.9,
               label="jwide/jshift high edge" if i == 0 else None)
    ax.axvline(3.92, color="#4393C3", lw=0.8, ls=":", alpha=0.9,
               label="jnarrow high edge" if i == 0 else None)
    ax.set_ylabel(met, rotation=0, ha="right", va="center", labelpad=14)
    ax.set_ylim(-1.08, 1.08)
    ax.set_yticks((-1, 0, 1))
  axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.62), ncol=3, columnspacing=1.1)
  axes[-1].set_xlim(4.5, 1.0)
  axes[-1].set_xlabel("Chemical shift (ppm)")
  fig.supylabel("Complex OFF basis / per-metabolite display maximum", x=0.012)
  fig.suptitle("The tested ROI boundaries intersect different metabolite tails", x=0.10, y=0.995, ha="left")
  fig.subplots_adjust(left=0.13, right=0.985, top=0.88, bottom=0.08, hspace=0.10)
  for suffix in ("png", "pdf"):
    fig.savefig(output / "figures" / f"basis_spectra_roi_overview.{suffix}", dpi=300)
  plt.close(fig)

  arm_order = [
      "probe_u", "jwide", "jnarrow", "jshift", "auto_fwhm", "levelset_t005",
      "robust_core", "robust_outer", "robust_weight", "t002", "t004",
  ]
  matrix = np.asarray([
      [next(r["delta_vs_manual_pp"] for r in rows if r["arm"] == arm and r["metabolite"] == met)
       for met in METABOLITES]
      for arm in arm_order
  ])
  lim = max(0.1, float(np.max(np.abs(matrix))))
  fig, ax = plt.subplots(figsize=(7.1, 4.8))
  im = ax.imshow(matrix, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
  ax.set_xticks(range(len(METABOLITES)), METABOLITES)
  readable = {
      "probe_u": "Probe U", "jwide": "Wide", "jnarrow": "Narrow", "jshift": "Shift",
      "auto_fwhm": "Automatic FWHM", "levelset_t005": "Level-set T=0.05",
      "robust_core": "Robust core", "robust_outer": "Robust outer",
      "robust_weight": "Robust continuous", "t002": "Taper 0.02 ppm", "t004": "Taper 0.04 ppm",
  }
  ax.set_yticks(range(len(arm_order)), [readable[a] for a in arm_order])
  for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
      color = "white" if abs(matrix[i, j]) > 0.58 * lim else "black"
      ax.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", color=color, fontsize=6)
  cbar = fig.colorbar(im, ax=ax, pad=0.02)
  cbar.set_label("Change from manual ROI (percentage points)")
  ax.set_title("ROI rules redistribute basis-energy coverage by metabolite", loc="left")
  ax.set_xlabel("OFF basis")
  fig.tight_layout()
  for suffix in ("png", "pdf"):
    fig.savefig(output / "figures" / f"basis_energy_change_heatmap.{suffix}", dpi=300)
  plt.close(fig)

  fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(7.1, 5.4), gridspec_kw={"height_ratios": [1.25, 1.0]})
  cr_energy = np.abs(basis[0]) ** 2
  keep = (ppm <= 4.08) & (ppm >= 3.84)
  ax0.plot(ppm[keep], cr_energy[keep] / cr_energy.max(), color="#333333", label="Cr |B|²")
  ax0.plot(ppm[keep], weights["t000"][keep], color="#000000", ls="--", label="Hard ROI")
  ax0.plot(ppm[keep], weights["t002"][keep], color="#4393C3", label="0.02 ppm taper")
  ax0.plot(ppm[keep], weights["t004"][keep], color="#D6604D", label="0.04 ppm taper")
  ax0.set_xlim(4.08, 3.84)
  ax0.set_ylabel("Relative energy / mask weight")
  ax0.set_xlabel("Chemical shift (ppm)")
  ax0.set_title("Cosine taper changes routing only in narrow boundary collars", loc="left")
  ax0.legend(ncol=2, loc="upper left")
  taper_matrix = np.asarray([
      [next(r["delta_vs_manual_pp"] for r in rows if r["arm"] == arm and r["metabolite"] == met)
       for met in METABOLITES]
      for arm in ("t002", "t004")
  ])
  x = np.arange(len(METABOLITES))
  ax1.axhline(0, color="#888888", lw=0.6)
  ax1.plot(x, taper_matrix[0], marker="o", color="#4393C3", label="0.02 ppm")
  ax1.plot(x, taper_matrix[1], marker="s", color="#D6604D", label="0.04 ppm")
  ax1.set_xticks(x, METABOLITES)
  ax1.set_ylabel("Coverage change (percentage points)")
  ax1.set_title("Area-preserving tapers still move energy when boundary density is asymmetric", loc="left")
  ax1.legend(loc="best")
  fig.tight_layout()
  for suffix in ("png", "pdf"):
    fig.savefig(output / "figures" / f"taper_softmask_basis_energy.{suffix}", dpi=300)
  plt.close(fig)


def run_basis(output: Path) -> None:
  if output.exists():
    existing_files = [p for p in output.rglob("*") if p.is_file()]
    if existing_files:
      raise FileExistsError(f"output already contains files: {existing_files[:5]}")
  output.mkdir(parents=True, exist_ok=True)
  (output / "figures").mkdir(exist_ok=True)
  (output / "exports").mkdir(exist_ok=True)
  basis, ppm, rescaled_ppm, source = load_basis_source()
  weights, definitions = build_weights(basis, ppm, rescaled_ppm)
  rows = basis_rows(basis, weights)
  edges = edge_rows(basis, weights)
  verification = validate_manual(rows)
  verification["t000_equals_manual_mask"] = bool(np.array_equal(weights["t000"], weights["manual"]))
  verification["all_arm_roi_plus_nonroi_pct"] = "PASS (absolute closure tolerance 1e-10)"
  write_csv(output / "basis_energy_coverage.csv", rows)
  write_csv(output / "boundary_energy_changes.csv", edges)
  taper_rows = [r for r in rows if r["arm"] in TAPER_PPM]
  write_csv(output / "taper_softmask_energy.csv", taper_rows)
  (output / "roi_definitions.json").write_text(json.dumps(definitions, indent=2) + "\n")
  (output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
  np.savez_compressed(output / "mask_weights.npz", ppm=ppm, **weights)
  basis_figures(output, basis, ppm, weights, rows)

  script_snapshot = output / Path(__file__).name
  shutil.copy2(Path(__file__), script_snapshot)
  receipt = {
      "status": "BASIS_PASS_EXPORTS_PENDING",
      "scope": "ROI range/taper basis-energy audit; no model training or benchmark",
      "formula": "100 * sum(mask_weight * abs(B_k)^2) / sum_full_band(abs(B_k)^2)",
      "basis_source": str(source.resolve()),
      "basis_source_sha256": sha256(source),
      "script": str(Path(__file__).resolve()),
      "script_snapshot_sha256": sha256(script_snapshot),
      "verification": verification,
      "outputs": {},
  }
  for path in sorted(p for p in output.rglob("*") if p.is_file() and p.name != "basis_receipt.json"):
    receipt["outputs"][str(path.relative_to(output))] = sha256(path)
  (output / "basis_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
  print(json.dumps({
      "status": "PASS",
      "output": str(output),
      "n_arms": len(weights),
      "manual_pct": verification["observed_pct"],
  }, indent=2))


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, draws: int = 10000) -> tuple[float, float]:
  values = np.asarray(values, dtype=np.float64)
  means = np.empty(draws, dtype=np.float64)
  chunk = 100
  for start in range(0, draws, chunk):
    n = min(chunk, draws - start)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means[start:start + n] = values[idx].mean(axis=1)
  return tuple(float(v) for v in np.percentile(means, [2.5, 97.5]))


def load_export(path: Path) -> np.ndarray:
  payload = joblib.load(path, mmap_mode="r")
  arr = np.asarray(payload["edit_off"])
  while arr.ndim > 3:
    arr = arr[:, 0]
  if arr.ndim != 3 or arr.shape[1:] != (2, NPTS):
    raise AssertionError(f"unexpected export shape {arr.shape} for {path}")
  return arr


def export_rows(output: Path, weights: dict[str, np.ndarray]) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
  base_path = output / "exports/t000_off.joblib"
  if not base_path.is_file():
    raise FileNotFoundError(base_path)
  base = load_export(base_path)
  n = len(base)
  ref_total = np.sum(np.asarray(base, dtype=np.float64) ** 2, axis=(1, 2))
  if np.any(ref_total <= 0):
    raise AssertionError("t000 contains zero-energy row")
  ppm = positive_axis()
  manual_bands = {
      "band1_3.95_3.65": (ppm <= 3.95) & (ppm >= 3.65),
      "band2_3.35_2.85": (ppm <= 3.35) & (ppm >= 2.85),
      "band3_2.55_1.80": (ppm <= 2.55) & (ppm >= 1.80),
      "manual_roi": weights["manual"] > 0.5,
      "manual_nonroi": weights["manual"] <= 0.5,
  }
  summary_rows: list[dict] = []
  sample_rows: list[dict] = []
  spectra_summary: dict[str, np.ndarray] = {}
  rng = np.random.default_rng(20261023)
  for arm in EXPORT_ARMS:
    path = output / f"exports/{arm}_off.joblib"
    arr = load_export(path)
    if arr.shape != base.shape:
      raise AssertionError(f"shape mismatch {arm}: {arr.shape} vs {base.shape}")
    delta = np.asarray(arr, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    delta_energy = np.sum(delta ** 2, axis=(1, 2))
    delta_pct = 100.0 * delta_energy / ref_total
    arm_total = np.sum(np.asarray(arr, dtype=np.float64) ** 2, axis=(1, 2))
    net_full_pct = 100.0 * (arm_total - ref_total) / ref_total
    real_delta_pct = 100.0 * np.sum(delta[:, 0] ** 2, axis=1) / ref_total
    imag_delta_pct = 100.0 * np.sum(delta[:, 1] ** 2, axis=1) / ref_total
    band_net: dict[str, np.ndarray] = {}
    band_diff: dict[str, np.ndarray] = {}
    for label, mask in manual_bands.items():
      base_band = np.sum(np.asarray(base[:, :, mask], dtype=np.float64) ** 2, axis=(1, 2))
      arm_band = np.sum(np.asarray(arr[:, :, mask], dtype=np.float64) ** 2, axis=(1, 2))
      band_net[label] = 100.0 * (arm_band - base_band) / ref_total
      band_diff[label] = 100.0 * np.sum(delta[:, :, mask] ** 2, axis=(1, 2)) / ref_total
    lo, hi = bootstrap_mean_ci(delta_pct, rng) if arm != "t000" else (0.0, 0.0)
    summary_rows.append({
        "arm": arm,
        "n_rows": n,
        "difference_energy_pct_mean": float(np.mean(delta_pct)),
        "difference_energy_pct_median": float(np.median(delta_pct)),
        "difference_energy_pct_ci95_low": lo,
        "difference_energy_pct_ci95_high": hi,
        "net_full_energy_change_pct_mean": float(np.mean(net_full_pct)),
        "real_channel_difference_energy_pct_mean": float(np.mean(real_delta_pct)),
        "imag_channel_difference_energy_pct_mean": float(np.mean(imag_delta_pct)),
        **{f"{label}_net_energy_change_pct_mean": float(np.mean(v)) for label, v in band_net.items()},
        **{f"{label}_difference_energy_pct_mean": float(np.mean(v)) for label, v in band_diff.items()},
    })
    for i in range(n):
      sample_rows.append({
          "arm": arm,
          "sample_index": i,
          "reference_energy_raw": float(ref_total[i]),
          "difference_energy_raw": float(delta_energy[i]),
          "difference_energy_pct": float(delta_pct[i]),
          "net_full_energy_change_pct": float(net_full_pct[i]),
          "real_channel_difference_energy_pct": float(real_delta_pct[i]),
          "imag_channel_difference_energy_pct": float(imag_delta_pct[i]),
          **{f"{label}_net_energy_change_pct": float(v[i]) for label, v in band_net.items()},
          **{f"{label}_difference_energy_pct": float(v[i]) for label, v in band_diff.items()},
      })
    spectra_summary[f"{arm}_mean_delta"] = delta.mean(axis=0).astype(np.float32)
    spectra_summary[f"{arm}_median_delta"] = np.median(delta, axis=0).astype(np.float32)
    spectra_summary[f"{arm}_mean_output"] = np.asarray(arr, dtype=np.float64).mean(axis=0).astype(np.float32)
  spectra_summary["t000_mean_output"] = np.asarray(base, dtype=np.float64).mean(axis=0).astype(np.float32)
  return summary_rows, sample_rows, spectra_summary


def export_figure(output: Path, summary_rows: list[dict], spectra: dict[str, np.ndarray]) -> None:
  load_style()
  ppm = positive_axis()
  arms = ("t002", "t004", "jwide", "jnarrow", "jshift")
  colors = {
      "t002": "#4393C3", "t004": "#2166AC", "jwide": "#D6604D",
      "jnarrow": "#7B3294", "jshift": "#EF8A62",
  }
  fig, axes = plt.subplots(3, 1, figsize=(7.1, 6.4), sharex=True)
  base_scale = float(np.max(np.abs(spectra["t000_mean_output"])))
  axes[0].plot(ppm, spectra["t000_mean_output"][0] / base_scale, color="#222222", label="t000 mean output")
  for arm in arms:
    axes[1].plot(ppm, spectra[f"{arm}_mean_delta"][0] / base_scale, color=colors[arm], label=arm)
    axes[2].plot(ppm, spectra[f"{arm}_mean_delta"][1] / base_scale, color=colors[arm], label=arm)
  for ax in axes:
    for high, low in MANUAL_RANGES:
      ax.axvspan(high, low, color="#D9EAF7", alpha=0.28, linewidth=0, zorder=0)
    ax.axhline(0, color="#999999", lw=0.55)
    ax.set_xlim(4.5, 1.0)
  axes[0].set_ylabel("Real / scale")
  axes[0].set_title("All export arms share the same frozen generator and matched inputs", loc="left")
  axes[0].legend(loc="upper left")
  axes[1].set_ylabel("Real Δ / scale")
  axes[1].set_title("Mean output changes remain localized to altered mask boundaries", loc="left")
  axes[1].legend(ncol=3, loc="upper left")
  axes[2].set_ylabel("Imaginary Δ / scale")
  axes[2].set_xlabel("Chemical shift (ppm)")
  fig.tight_layout()
  for suffix in ("png", "pdf"):
    fig.savefig(output / "figures" / f"paired_export_difference_spectra.{suffix}", dpi=300)
  plt.close(fig)

  labels = ["0.02 ppm taper", "0.04 ppm taper", "Wide", "Narrow", "Shift"]
  vals = np.asarray([next(r["difference_energy_pct_mean"] for r in summary_rows if r["arm"] == a) for a in arms])
  lows = np.asarray([next(r["difference_energy_pct_ci95_low"] for r in summary_rows if r["arm"] == a) for a in arms])
  highs = np.asarray([next(r["difference_energy_pct_ci95_high"] for r in summary_rows if r["arm"] == a) for a in arms])
  x = np.arange(len(arms))
  fig, ax = plt.subplots(figsize=(7.1, 3.6))
  ax.errorbar(x, vals, yerr=np.vstack([vals - lows, highs - vals]), fmt="o", color="#2166AC",
              ecolor="#777777", capsize=3, lw=1)
  ax.set_xticks(x, labels)
  ax.set_ylabel("Squared output difference / t000 energy (%)")
  ax.set_title("Mask changes have different realized spectral doses", loc="left")
  ax.margins(x=0.08, y=0.12)
  fig.tight_layout()
  for suffix in ("png", "pdf"):
    fig.savefig(output / "figures" / f"paired_export_difference_energy.{suffix}", dpi=300)
  plt.close(fig)


def export_comparability(output: Path) -> dict:
  summaries = {}
  for arm in EXPORT_ARMS:
    path = output / f"exports/{arm}_off.summary.json"
    summaries[arm] = json.loads(path.read_text())
  fixed_fields = (
      "ckpt_dir", "mode", "sim_path", "biggaba_root", "n_samples", "target_spec_len",
      "noise_seed", "biggaba_off_sources", "biggaba_pool_size", "roi_noise_source",
      "sim_data", "roi_noise_alpha", "roi_noise_kernel", "nonroi_noise_alpha",
      "nonroi_noise_kernel", "nonroi_baseline", "no_generator",
  )
  reference = summaries["t000"]
  mismatches = []
  for arm, summary in summaries.items():
    for field in fixed_fields:
      if summary.get(field) != reference.get(field):
        mismatches.append({"arm": arm, "field": field, "reference": reference.get(field), "observed": summary.get(field)})
  if mismatches:
    raise AssertionError(f"export arms are not comparable: {mismatches}")
  expected_changes = {
      "t000": {"roi_taper_ppm": 0.0, "roi_ppm_ranges_override": ""},
      "t002": {"roi_taper_ppm": 0.02, "roi_ppm_ranges_override": ""},
      "t004": {"roi_taper_ppm": 0.04, "roi_ppm_ranges_override": ""},
      "jwide": {"roi_taper_ppm": 0.0, "roi_ppm_ranges_override": RANGE_SPECS["jwide"]},
      "jnarrow": {"roi_taper_ppm": 0.0, "roi_ppm_ranges_override": RANGE_SPECS["jnarrow"]},
      "jshift": {"roi_taper_ppm": 0.0, "roi_ppm_ranges_override": RANGE_SPECS["jshift"]},
  }
  for arm, expected in expected_changes.items():
    for field, value in expected.items():
      observed = summaries[arm].get(field)
      if field == "roi_ppm_ranges_override":
        observed = observed or ""
      if observed != value:
        raise AssertionError(f"unexpected {arm} {field}: {observed!r} != {value!r}")
  return {
      "status": "PASS",
      "fixed_fields": list(fixed_fields),
      "only_intended_mask_fields_differ": True,
      "summaries": {arm: str((output / f"exports/{arm}_off.summary.json").resolve()) for arm in EXPORT_ARMS},
  }


def run_exports(output: Path) -> None:
  if not output.is_dir():
    raise FileNotFoundError(output)
  with np.load(output / "mask_weights.npz") as payload:
    weights = {key: np.asarray(payload[key], dtype=np.float64) for key in payload.files if key != "ppm"}
  comparability = export_comparability(output)
  summary_rows, sample_rows, spectra = export_rows(output, weights)
  write_csv(output / "export_delta_energy.csv", summary_rows)
  write_csv(output / "per_sample_export_energy.csv", sample_rows)
  np.savez_compressed(output / "export_spectral_summaries.npz", ppm=positive_axis(), **spectra)
  export_figure(output, summary_rows, spectra)
  (output / "export_comparability.json").write_text(json.dumps(comparability, indent=2) + "\n")

  lines = [
      "# ROI range and taper energy audit",
      "",
      "Status: complete. This is an OFF-only diagnostic using the verified five-metabolite FID-A basis and paired exports from the frozen Probe T ep020 generator. No neural network was trained and no benchmark was rerun.",
      "",
      "## Basis-energy definition",
      "",
      "All coverage values use `100 * sum(mask_weight * abs(B)^2) / sum(abs(B)^2)` over the fixed 4.5–1.0 ppm, 2048-point band. Hard masks use 0/1 weights; taper arms use the exact cosine routing weights. Manual reproduction passed for all five metabolites.",
      "",
      "## Paired export change",
      "",
      "All six export arms share the same checkpoint, 10,000 SIM rows, donor pool, donor RNG seed, normalization and export configuration. Only taper width or ROI ranges differ. Difference energy is `100 * ||arm - t000||^2 / ||t000||^2`, calculated per matched row.",
      "",
      "| Arm | Difference energy mean [95% bootstrap CI] | Net full-band energy change |",
      "|---|---:|---:|",
  ]
  for row in summary_rows:
    lines.append(
        f"| {row['arm']} | {row['difference_energy_pct_mean']:.6f}% "
        f"[{row['difference_energy_pct_ci95_low']:.6f}, {row['difference_energy_pct_ci95_high']:.6f}] | "
        f"{row['net_full_energy_change_pct_mean']:+.6f}% |"
    )
  lines.extend([
      "",
      "These energy diagnostics quantify mask coverage and realized spectral dose. They do not establish that an energy change causes the downstream 5-met MAE difference; the historical taper MAE ordering is non-monotonic and has no independent seed replication.",
  ])
  (output / "summary.md").write_text("\n".join(lines) + "\n")

  receipt = {
      "status": "PASS",
      "scope": "OFF-only ROI basis coverage and paired export energy; no training or benchmark",
      "bootstrap": {"draws": 10000, "seed": 20261023, "unit": "matched SIM row"},
      "comparability": comparability,
      "outputs": {},
  }
  for path in sorted(p for p in output.rglob("*") if p.is_file() and p.name != "receipt.json"):
    receipt["outputs"][str(path.relative_to(output))] = sha256(path)
  (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
  print(json.dumps({"status": "PASS", "output": str(output), "summary": summary_rows}, indent=2))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("basis", "exports"))
  parser.add_argument(
      "--output", type=Path,
      default=Path("outputs/analysis/roi_range_energy_audit_20261023/v1"),
  )
  args = parser.parse_args()
  output = args.output if args.output.is_absolute() else ROOT / args.output
  if args.stage == "basis":
    run_basis(output)
  else:
    run_exports(output)


if __name__ == "__main__":
  main()
