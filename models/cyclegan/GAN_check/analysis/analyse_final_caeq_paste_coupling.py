#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Decompose Paste changes at the final full-band-normalised CAEQ input.

For every frozen matched block, construct a texture-only counterfactual T with
the exact C spectrum inside the protected ROI and the original noisy SIM A
outside it.  T and C then receive their own production full-band complex-OFF
maximum.  The final input difference is decomposed as

    C / s_C - T / s_T
      = (C - T) / s_T + C * (1 / s_C - 1 / s_T).

The first term is the direct Non-ROI Paste change.  The second is the global
normalisation coupling, which can alter retained ROI OFF and ON values.  This
diagnostic does not train a model, read the phantom benchmark, alter the fixed
ROI, or fit metabolite components.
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

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from models.cyclegan import matched_inputs as mi


NPTS = 2048
BLOCKS = ("block01", "block02", "block03")
PREP = ROOT / "outputs/analysis/matched_protocol_20261006/execution_preparation_v1"
FORMAL = ROOT / "outputs/cycle_gan_run/matched_fullband_mrsnet_20261014_v1"
DEFAULT_OUTPUT = ROOT / "outputs/analysis/final_caeq_paste_coupling_20261018/v3"
QUANTILES = (0.0, 0.025, 0.25, 0.5, 0.75, 0.975, 1.0)


def sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
  if not rows:
    raise ValueError(f"refusing to write an empty table: {path}")
  with path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def load_style():
  kernel = Path(__file__).resolve().with_name("figure_style.py")
  spec = importlib.util.spec_from_file_location("figure_style", kernel)
  if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load figure style: {kernel}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  module.apply_figure_style(frame="open", sizes=(8, 7, 6), grid=False)
  return module


def complex_rms(values: np.ndarray, acquisition: int | None = None,
                support: np.ndarray | None = None) -> np.ndarray:
  """Per-row RMS of complex magnitude over acquisition(s) and frequency."""
  if support is None:
    support = np.ones(values.shape[-1], dtype=bool)
  selected = values[..., support]
  power = np.square(selected[:, :, 0], dtype=np.float64) + np.square(
      selected[:, :, 1], dtype=np.float64
  )
  if acquisition is not None:
    power = power[:, acquisition]
  return np.sqrt(np.mean(power, axis=tuple(range(1, power.ndim)), dtype=np.float64))


def distribution_row(result: str, metric: str, values: np.ndarray,
                     block: str = "pooled", subset: str = "all") -> dict:
  values = np.asarray(values, dtype=np.float64)
  if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
    raise ValueError(f"invalid values for {metric}")
  q = np.quantile(values, QUANTILES)
  return {
      "result": result,
      "block": block,
      "subset": subset,
      "metric": metric,
      "n_row_block_pairs": len(values),
      "mean": float(np.mean(values)),
      "sample_sd": float(np.std(values, ddof=1)),
      "min": float(q[0]),
      "q2.5": float(q[1]),
      "q25": float(q[2]),
      "median": float(q[3]),
      "q75": float(q[4]),
      "q97.5": float(q[5]),
      "max": float(q[6]),
  }


def analyse(output: Path, batch_size: int) -> tuple[list[dict], list[dict], dict, dict]:
  mask = mi.protected_mask(NPTS)
  nonroi = ~mask
  noisy_path = PREP / "noisy_native.npy"
  donor_path = PREP / "donor_pool_engineering.npz"
  noisy = np.load(noisy_path, mmap_mode="r")
  with np.load(donor_path) as donor_data:
    donors = np.asarray(donor_data["scaled_off"], dtype=np.float32)
  if noisy.shape != (10000, 2, 2, NPTS) or donors.shape != (636, 2, NPTS):
    raise ValueError("frozen preparation arrays changed shape")

  metrics_by_block: dict[str, dict[str, list[np.ndarray]]] = {}
  row_tables: list[dict] = []
  thresholds: list[dict] = []
  source_rows: list[dict] = [
      {"role": "noisy_native", "path": str(noisy_path.resolve()), "sha256": sha256(noisy_path)},
      {"role": "donor_pool", "path": str(donor_path.resolve()), "sha256": sha256(donor_path)},
  ]
  spectral_sse = {
      name: np.zeros((2, NPTS), dtype=np.float64)
      for name in ("direct", "coupling", "final", "reconstructed")
  }
  total_rows = 0
  max_identity_error = 0.0
  max_float32_reconstruction_error = 0.0
  max_c_bank_error = 0.0
  max_e_bank_error = 0.0
  max_roi_direct = 0.0
  max_roi_final_minus_coupling = 0.0

  for block in BLOCKS:
    construction_path = PREP / block / "construction.npz"
    acceptance_path = FORMAL / block / "export_acceptance.json"
    c_bank_path = FORMAL / block / "banks/C_input.npy"
    e_bank_path = FORMAL / block / "banks/E_input.npy"
    for role, path in (
        (f"{block}_construction", construction_path),
        (f"{block}_formal_acceptance", acceptance_path),
    ):
      source_rows.append({"role": role, "path": str(path.resolve()), "sha256": sha256(path)})
    acceptance = json.loads(acceptance_path.read_text())
    if acceptance.get("status") != "FULL_FIVE_ARM_EXPORT_ACCEPTED":
      raise RuntimeError(f"{block} formal export is not accepted")
    if acceptance.get("final_MRSNet_scale") != "full_exported_band_complex_OFF_maximum":
      raise RuntimeError(f"{block} is not the corrected full-band export")
    if sha256(c_bank_path) != acceptance["artifact_sha256"]["C_input.npy"]:
      raise RuntimeError(f"{block} C bank hash changed")
    if sha256(e_bank_path) != acceptance["artifact_sha256"]["E_input.npy"]:
      raise RuntimeError(f"{block} E bank hash changed")
    source_rows.extend([
        {"role": f"{block}_formal_C_bank", "path": str(c_bank_path.resolve()),
         "sha256": acceptance["artifact_sha256"]["C_input.npy"]},
        {"role": f"{block}_formal_E_bank", "path": str(e_bank_path.resolve()),
         "sha256": acceptance["artifact_sha256"]["E_input.npy"]},
    ])
    official_c = np.load(c_bank_path, mmap_mode="r")
    official_e = np.load(e_bank_path, mmap_mode="r")
    with np.load(construction_path) as construction:
      mean = np.asarray(construction["mean_sim_off"], dtype=np.float32)
      assignment = np.asarray(construction["donor_assignment"], dtype=np.int64)
    if mean.shape != (2, NPTS) or assignment.shape != (10000,):
      raise ValueError(f"{block} construction arrays changed shape")

    names = (
        "s_C_over_s_T", "direct_nonroi_OFF_rms", "coupling_nonroi_OFF_rms",
        "direct_full_pair_rms", "coupling_full_pair_rms", "final_full_pair_rms",
        "final_nonroi_OFF_rms", "coupling_ROI_OFF_rms", "coupling_ROI_ON_rms",
        "final_ROI_OFF_rms", "final_ROI_ON_rms", "ROI_relative_scale_change_pct",
    )
    held = {name: [] for name in names}
    donor_indices = []

    for start in range(0, len(noisy), batch_size):
      stop = min(start + batch_size, len(noisy))
      indices = np.arange(start, stop)
      z_a = np.asarray(noisy[start:stop], dtype=np.float32)
      pairs = mi.build_matched_pairs(z_a, donors[assignment[indices]], mean)
      z_c = np.asarray(pairs["C"], dtype=np.float32)
      z_t = z_a.copy()
      z_t[..., mask] = z_c[..., mask]
      np.testing.assert_array_equal(z_t[..., nonroi], z_a[..., nonroi])
      np.testing.assert_array_equal(z_t[..., mask], z_c[..., mask])

      c_prod, s_c = mi.finalise_mrsnet_pair(z_c, mask, False)
      t_prod, s_t = mi.finalise_mrsnet_pair(z_t, mask, False)
      c_ordered = np.ascontiguousarray(c_prod[:, :, [1, 0], :])
      e_expected = c_ordered.copy()
      e_expected[..., nonroi] = 0
      max_c_bank_error = max(
          max_c_bank_error,
          float(np.max(np.abs(c_ordered - np.asarray(official_c[start:stop])))),
      )
      max_e_bank_error = max(
          max_e_bank_error,
          float(np.max(np.abs(e_expected - np.asarray(official_e[start:stop])))),
      )

      c64 = z_c.astype(np.float64)
      t64 = z_t.astype(np.float64)
      sc64 = s_c.astype(np.float64)[:, None, None, None]
      st64 = s_t.astype(np.float64)[:, None, None, None]
      direct = (c64 - t64) / st64
      coupling = c64 * (1.0 / sc64 - 1.0 / st64)
      final_math = c64 / sc64 - t64 / st64
      reconstructed = direct + coupling
      final_float32 = c_prod.astype(np.float64) - t_prod.astype(np.float64)

      max_identity_error = max(max_identity_error, float(np.max(np.abs(final_math - reconstructed))))
      max_float32_reconstruction_error = max(
          max_float32_reconstruction_error,
          float(np.max(np.abs(final_float32 - reconstructed))),
      )
      max_roi_direct = max(max_roi_direct, float(np.max(np.abs(direct[..., mask]))))
      max_roi_final_minus_coupling = max(
          max_roi_final_minus_coupling,
          float(np.max(np.abs(final_math[..., mask] - coupling[..., mask]))),
      )

      batch_metrics = {
          "s_C_over_s_T": s_c.astype(np.float64) / s_t.astype(np.float64),
          "direct_nonroi_OFF_rms": complex_rms(direct, 0, nonroi),
          "coupling_nonroi_OFF_rms": complex_rms(coupling, 0, nonroi),
          "direct_full_pair_rms": complex_rms(direct),
          "coupling_full_pair_rms": complex_rms(coupling),
          "final_full_pair_rms": complex_rms(final_math),
          "final_nonroi_OFF_rms": complex_rms(final_math, 0, nonroi),
          "coupling_ROI_OFF_rms": complex_rms(coupling, 0, mask),
          "coupling_ROI_ON_rms": complex_rms(coupling, 1, mask),
          "final_ROI_OFF_rms": complex_rms(final_math, 0, mask),
          "final_ROI_ON_rms": complex_rms(final_math, 1, mask),
          "ROI_relative_scale_change_pct": 100.0 * (
              s_t.astype(np.float64) / s_c.astype(np.float64) - 1.0
          ),
      }
      for name, values in batch_metrics.items():
        held[name].append(values)
      donor_indices.append(assignment[indices])

      for name, values in (
          ("direct", direct), ("coupling", coupling),
          ("final", final_math), ("reconstructed", reconstructed),
      ):
        power = np.square(values[:, :, 0], dtype=np.float64) + np.square(
            values[:, :, 1], dtype=np.float64
        )
        spectral_sse[name] += np.sum(power, axis=0, dtype=np.float64)
      total_rows += len(indices)

    combined = {name: np.concatenate(parts) for name, parts in held.items()}
    combined["donor_inventory_index"] = np.concatenate(donor_indices)
    metrics_by_block[block] = combined

    ratio = combined["s_C_over_s_T"]
    thresholds.append({
        "block": block,
        "n_rows": len(ratio),
        "fraction_abs_change_gt_0.1pct": float(np.mean(np.abs(ratio - 1.0) > 0.001)),
        "fraction_abs_change_gt_1pct": float(np.mean(np.abs(ratio - 1.0) > 0.01)),
        "fraction_abs_change_gt_5pct": float(np.mean(np.abs(ratio - 1.0) > 0.05)),
        "fraction_abs_change_gt_10pct": float(np.mean(np.abs(ratio - 1.0) > 0.10)),
        "fraction_s_C_gt_s_T": float(np.mean(ratio > 1.0)),
        "fraction_s_C_lt_s_T": float(np.mean(ratio < 1.0)),
    })
    for i in range(len(ratio)):
      row_tables.append({
          "block": block,
          "sim_row": i,
          "donor_inventory_index": int(combined["donor_inventory_index"][i]),
          **{name: float(combined[name][i]) for name in names},
      })

  summary_rows = []
  result_map = {
      "s_C_over_s_T": "1_denominator_ratio",
      "direct_nonroi_OFF_rms": "2_term_amplitude",
      "coupling_nonroi_OFF_rms": "2_term_amplitude",
      "direct_full_pair_rms": "2_term_amplitude",
      "coupling_full_pair_rms": "2_term_amplitude",
      "coupling_ROI_OFF_rms": "3_ROI_coupling",
      "coupling_ROI_ON_rms": "3_ROI_coupling",
      "final_ROI_OFF_rms": "3_ROI_coupling",
      "final_ROI_ON_rms": "3_ROI_coupling",
      "ROI_relative_scale_change_pct": "3_ROI_coupling",
      "final_full_pair_rms": "4_final_difference",
      "final_nonroi_OFF_rms": "4_final_difference",
  }
  for metric, result in result_map.items():
    pooled = np.concatenate([metrics_by_block[b][metric] for b in BLOCKS])
    summary_rows.append(distribution_row(result, metric, pooled))
    pooled_changed = np.concatenate([
        metrics_by_block[b][metric][metrics_by_block[b]["s_C_over_s_T"] != 1.0]
        for b in BLOCKS
    ])
    summary_rows.append(distribution_row(result, metric, pooled_changed,
                                         subset="denominator_changed"))
    for block in BLOCKS:
      summary_rows.append(distribution_row(result, metric, metrics_by_block[block][metric], block))
      changed = metrics_by_block[block]["s_C_over_s_T"] != 1.0
      summary_rows.append(distribution_row(
          result, metric, metrics_by_block[block][metric][changed], block,
          subset="denominator_changed",
      ))

  pooled_ratio = np.concatenate([metrics_by_block[b]["s_C_over_s_T"] for b in BLOCKS])
  thresholds.append({
      "block": "pooled",
      "n_rows": len(pooled_ratio),
      "fraction_abs_change_gt_0.1pct": float(np.mean(np.abs(pooled_ratio - 1.0) > 0.001)),
      "fraction_abs_change_gt_1pct": float(np.mean(np.abs(pooled_ratio - 1.0) > 0.01)),
      "fraction_abs_change_gt_5pct": float(np.mean(np.abs(pooled_ratio - 1.0) > 0.05)),
      "fraction_abs_change_gt_10pct": float(np.mean(np.abs(pooled_ratio - 1.0) > 0.10)),
      "fraction_s_C_gt_s_T": float(np.mean(pooled_ratio > 1.0)),
      "fraction_s_C_lt_s_T": float(np.mean(pooled_ratio < 1.0)),
  })
  spectral_rms = {name: np.sqrt(values / total_rows) for name, values in spectral_sse.items()}
  checks = {
      "n_blocks": len(BLOCKS),
      "rows_per_block": len(noisy),
      "n_row_block_pairs": total_rows,
      "formal_C_bank_max_abs_difference": max_c_bank_error,
      "formal_E_bank_max_abs_difference": max_e_bank_error,
      "float64_decomposition_max_abs_error": max_identity_error,
      "decomposition_vs_production_float32_max_abs_error": max_float32_reconstruction_error,
      "direct_term_ROI_max_abs": max_roi_direct,
      "final_minus_coupling_ROI_max_abs": max_roi_final_minus_coupling,
  }
  if max_c_bank_error != 0.0 or max_e_bank_error != 0.0:
    raise AssertionError("reconstructed C/E input differs from the formal corrected CAEQ bank")
  if max_identity_error > 5e-13 or max_roi_direct != 0.0 or max_roi_final_minus_coupling > 5e-13:
    raise AssertionError("decomposition identity failed")
  return summary_rows, thresholds, checks, {
      "row_tables": row_tables, "spectral_rms": spectral_rms,
      "metrics_by_block": metrics_by_block, "sources": source_rows,
  }


def make_figure(output: Path, payload: dict, checks: dict) -> None:
  style = load_style()
  ppm = np.linspace(4.5, 1.0, NPTS)
  mask = mi.protected_mask(NPTS)
  ratio = np.concatenate([payload["metrics_by_block"][b]["s_C_over_s_T"] for b in BLOCKS])
  metrics = payload["metrics_by_block"]
  values = {
      key: np.concatenate([metrics[b][key] for b in BLOCKS])
      for key in (
          "direct_nonroi_OFF_rms", "coupling_nonroi_OFF_rms", "coupling_full_pair_rms",
          "coupling_ROI_OFF_rms", "coupling_ROI_ON_rms",
      )
  }
  colors = {"direct": "#2166AC", "coupling": "#D6604D", "final": "#1B7837"}
  fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.8))

  ax = axes[0, 0]
  delta = 100.0 * (ratio - 1.0)
  changed = ratio != 1.0
  active_delta = delta[changed]
  bins = np.geomspace(max(float(active_delta.min()), 0.005), float(active_delta.max()), 55)
  ax.hist(active_delta, bins=bins, color="#4C78A8", alpha=0.85)
  ax.set_xscale("log")
  ax.set_xlabel(r"Change among affected rows, $100(s_C/s_T-1)$ (%)")
  ax.set_ylabel("Affected row-block pairs")
  ax.set_title("The denominator changes in a minority of inputs", loc="left")
  ax.text(0.98, 0.95, f"unchanged: {100*np.mean(~changed):.1f}%\n"
          f"affected median: {np.median(active_delta):.1f}%",
          transform=ax.transAxes, ha="right", va="top", fontsize=7)

  ax = axes[0, 1]
  shown = [values["direct_nonroi_OFF_rms"][changed],
           values["coupling_nonroi_OFF_rms"][changed],
           np.concatenate([metrics[b]["direct_full_pair_rms"] for b in BLOCKS])[changed],
           values["coupling_full_pair_rms"][changed]]
  labels = ["Direct\nNon-ROI OFF", "Coupling\nNon-ROI OFF",
            "Direct\nfull pair", "Coupling\nfull pair"]
  ax.boxplot(shown, tick_labels=labels, showfliers=False, widths=0.55,
             medianprops={"color": "#111111", "linewidth": 1.0},
             boxprops={"color": "#666666"}, whiskerprops={"color": "#666666"},
             capprops={"color": "#666666"})
  ax.set_yscale("log")
  ax.set_ylabel("Per-row complex RMS")
  ax.set_title("Term amplitudes when the denominator changes", loc="left")

  ax = axes[1, 0]
  shown = [values["coupling_ROI_OFF_rms"][changed], values["coupling_ROI_ON_rms"][changed]]
  ax.boxplot(shown, tick_labels=["ROI OFF", "ROI ON"], showfliers=False, widths=0.5,
             medianprops={"color": "#111111", "linewidth": 1.0},
             boxprops={"color": colors["coupling"]},
             whiskerprops={"color": colors["coupling"]},
             capprops={"color": colors["coupling"]})
  ax.set_yscale("log")
  ax.set_ylabel("Coupling-term complex RMS")
  ax.set_title("The denominator couples into retained OFF and ON", loc="left")

  ax = axes[1, 1]
  spectral = payload["spectral_rms"]
  ax.plot(ppm, spectral["direct"][0], color=colors["direct"], label="Direct")
  ax.plot(ppm, spectral["coupling"][0], color=colors["coupling"], label="Coupling")
  ax.plot(ppm, spectral["final"][0], color=colors["final"], label="Final difference", lw=0.9)
  for start, stop in ((3.95, 3.65), (3.35, 2.85), (2.55, 1.80)):
    ax.axvspan(start, stop, color="#D9D9D9", alpha=0.28, linewidth=0, zorder=0)
  ax.set_yscale("log")
  ax.set_xlim(4.5, 1.0)
  ax.set_xlabel("Chemical shift (ppm)")
  ax.set_ylabel("OFF difference RMS")
  ax.set_title("The two terms reconstruct the final CAEQ difference", loc="left")
  ax.legend(loc="upper right")
  ax.text(0.02, 0.04, f"identity max error {checks['float64_decomposition_max_abs_error']:.1e}",
          transform=ax.transAxes, ha="left", va="bottom", fontsize=7)

  for label, ax in zip("abcd", axes.flat):
    style.panel_letter(ax, label)
  fig.subplots_adjust(left=0.10, right=0.985, top=0.96, bottom=0.10, hspace=0.42, wspace=0.34)
  for suffix in ("png", "pdf"):
    fig.savefig(output / f"final_caeq_input_decomposition.{suffix}", dpi=300)
  plt.close(fig)


def value(summary: list[dict], metric: str, field: str = "median", subset: str = "all") -> float:
  row = next(r for r in summary if r["block"] == "pooled" and r["metric"] == metric
             and r["subset"] == subset)
  return float(row[field])


def write_report(output: Path, summary: list[dict], thresholds: list[dict], checks: dict) -> None:
  pooled_threshold = next(row for row in thresholds if row["block"] == "pooled")
  ratio_q25 = value(summary, "s_C_over_s_T", "q25")
  ratio_med = value(summary, "s_C_over_s_T")
  ratio_q75 = value(summary, "s_C_over_s_T", "q75")
  changed_fraction = pooled_threshold["fraction_s_C_gt_s_T"] + pooled_threshold["fraction_s_C_lt_s_T"]
  changed_ratio_med = value(summary, "s_C_over_s_T", subset="denominator_changed")
  changed_ratio_q25 = value(summary, "s_C_over_s_T", "q25", "denominator_changed")
  changed_ratio_q75 = value(summary, "s_C_over_s_T", "q75", "denominator_changed")
  lines = [
      "# Final CAEQ input decomposition for Empirical Paste",
      "",
      "T uses the exact C ROI texture and the original noisy-SIM Non-ROI for the same row. "
      "T and C are then independently divided by their production full-band complex OFF maxima. "
      "The analysis covers 10,000 paired constructions in each of three frozen blocks (30,000 "
      "row-block pairs; repeated SIM identities are descriptive observations, not independent samples).",
      "",
      "## 1. Full-band denominator",
      "",
      f"The pooled $s_C/s_T$ median was {ratio_med:.6f} (IQR {ratio_q25:.6f}–{ratio_q75:.6f}). "
      f"The denominator changed in {100*changed_fraction:.3f}% of row-block pairs; within that "
      f"subset the ratio median was {changed_ratio_med:.6f} (IQR "
      f"{changed_ratio_q25:.6f}–{changed_ratio_q75:.6f}). "
      f"An absolute denominator change above 1%, 5% and 10% occurred in "
      f"{100*pooled_threshold['fraction_abs_change_gt_1pct']:.3f}%, "
      f"{100*pooled_threshold['fraction_abs_change_gt_5pct']:.3f}% and "
      f"{100*pooled_threshold['fraction_abs_change_gt_10pct']:.3f}% of row-block pairs.",
      "",
      "## 2. Direct and normalisation-coupled amplitudes",
      "",
      f"Across all rows, the direct term had median Non-ROI OFF complex RMS "
      f"{value(summary, 'direct_nonroi_OFF_rms'):.6g}; the coupling median was zero because the "
      "denominator was unchanged in most rows. Within denominator-changed rows, the direct and "
      f"coupling medians on the same Non-ROI OFF support were "
      f"{value(summary, 'direct_nonroi_OFF_rms', subset='denominator_changed'):.6g} and "
      f"{value(summary, 'coupling_nonroi_OFF_rms', subset='denominator_changed'):.6g}. Across the "
      f"complete paired input, their changed-subset medians were "
      f"{value(summary, 'direct_full_pair_rms', subset='denominator_changed'):.6g} and "
      f"{value(summary, 'coupling_full_pair_rms', subset='denominator_changed'):.6g}. Values are "
      "dimensionless after applying the final input denominator.",
      "",
      "## 3. Coupling inside the protected ROI",
      "",
      "Across all rows the median ROI coupling was zero. Within denominator-changed rows, the "
      f"median coupling-term complex RMS inside the ROI was "
      f"{value(summary, 'coupling_ROI_OFF_rms', subset='denominator_changed'):.6g} for OFF and "
      f"{value(summary, 'coupling_ROI_ON_rms', subset='denominator_changed'):.6g} for ON. The "
      f"relative ROI scale change in that subset had median "
      f"{value(summary, 'ROI_relative_scale_change_pct', subset='denominator_changed'):.3f}% "
      f"(IQR {value(summary, 'ROI_relative_scale_change_pct', 'q25', 'denominator_changed'):.3f}% "
      f"to {value(summary, 'ROI_relative_scale_change_pct', 'q75', 'denominator_changed'):.3f}%). "
      "The direct term is exactly zero "
      "inside the ROI, so the final T-to-C ROI difference is entirely the denominator-coupling "
      "term. E retains this C-derived ROI after its Non-ROI bins are masked.",
      "",
      "## 4. Final normalised input difference and identity check",
      "",
      f"The median full-pair RMS of the final normalised C-minus-T input difference was "
      f"{value(summary, 'final_full_pair_rms'):.6g}; on Non-ROI OFF it was "
      f"{value(summary, 'final_nonroi_OFF_rms'):.6g}. Within denominator-changed rows these "
      f"medians were {value(summary, 'final_full_pair_rms', subset='denominator_changed'):.6g} "
      f"and {value(summary, 'final_nonroi_OFF_rms', subset='denominator_changed'):.6g}. The "
      "algebraic reconstruction maximum "
      f"absolute error was {checks['float64_decomposition_max_abs_error']:.3e}. Its maximum "
      f"difference from the production float32 calculation was "
      f"{checks['decomposition_vs_production_float32_max_abs_error']:.3e}. Reconstructed C and "
      "masked E matched all six formal corrected CAEQ banks elementwise (maximum difference 0).",
      "",
      "A/B still share the same complete constructed A spectrum and denominator, and C/E share "
      "the same complete constructed C spectrum and denominator. Their matched comparisons remain "
      "valid. The decomposition limits mechanism claims: E can differ from a texture-only input "
      "inside the retained ROI because C's discarded Non-ROI content first participates in the "
      "full-band denominator.",
  ]
  (output / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument("--batch-size", type=int, default=128)
  args = parser.parse_args()
  output = args.output if args.output.is_absolute() else ROOT / args.output
  if output.exists():
    raise FileExistsError(f"choose a new output directory: {output}")
  if args.batch_size < 1:
    raise ValueError("batch size must be positive")
  output.mkdir(parents=True)

  summary, thresholds, checks, payload = analyse(output, args.batch_size)
  write_csv(output / "four_result_summary.csv", summary)
  write_csv(output / "denominator_thresholds.csv", thresholds)
  write_csv(output / "per_row_metrics.csv", payload["row_tables"])
  np.savez_compressed(
      output / "spectral_rms_profiles.npz",
      ppm=np.linspace(4.5, 1.0, NPTS),
      roi_mask=mi.protected_mask(NPTS),
      **payload["spectral_rms"],
  )
  make_figure(output, payload, checks)
  write_report(output, summary, thresholds, checks)

  snapshot = output / Path(__file__).name
  shutil.copy2(Path(__file__), snapshot)
  outputs = (
      "four_result_summary.csv", "denominator_thresholds.csv", "per_row_metrics.csv",
      "spectral_rms_profiles.npz", "final_caeq_input_decomposition.png",
      "final_caeq_input_decomposition.pdf", "summary.md", Path(__file__).name,
  )
  receipt = {
      "status": "PASS",
      "scope": "three frozen blocks; T-versus-C final CAEQ input decomposition; no training or benchmark",
      "construction_T": "native C inside protected ROI; native noisy-SIM A outside protected ROI",
      "normalisation": "each built pair uses its own full-band complex OFF maximum before optional masking",
      "formula": "C/s_C - T/s_T = (C-T)/s_T + C*(1/s_C-1/s_T)",
      "amplitude_definition": "per-row RMS of complex magnitude over the named acquisition/support",
      "replication_note": "30000 row-block pairs = 10000 repeated SIM identities across 3 fixed blocks; descriptive distribution only",
      "checks": checks,
      "sources": payload["sources"],
      "outputs": {name: sha256(output / name) for name in outputs},
  }
  (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
  print(json.dumps({
      "status": "PASS", "output": str(output), "checks": checks,
      "pooled_s_C_over_s_T_median": value(summary, "s_C_over_s_T"),
      "pooled_final_full_pair_rms_median": value(summary, "final_full_pair_rms"),
  }, indent=2))


if __name__ == "__main__":
  main()
