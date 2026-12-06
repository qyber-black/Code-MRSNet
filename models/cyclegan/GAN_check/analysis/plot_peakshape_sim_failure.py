#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Plot why the production-normalised A1 peak-shape SIM passed some gates but failed jointly.

This is a training-only diagnostic.  It recreates the exact fixed n=512 cohort
from the formal source audit and compares clean SIM, the exported A1 source,
and the seed-143 BigGABA training split.  It never reads held-out, phantom, or
downstream/MRSNet results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "realism"))

from models.cyclegan.GAN_check.analysis.probe_roi_linewidth_fwhm import (  # noqa: E402
    split_biggaba,
)
from realism.two_sample_panel import ROI_WINDOWS_PPM, roi_mask  # noqa: E402


COLORS = {
    "real": "#222222",
    "clean": "#4C78A8",
    "a1": "#E45756",
}


def canonical_joblib(path: Path, key: str) -> np.ndarray:
  obj = joblib.load(path, mmap_mode="r")
  value = obj[key] if isinstance(obj, dict) else obj
  value = np.asarray(value)
  while value.ndim > 3:
    value = value[:, 0]
  if value.ndim != 3 or value.shape[1] != 2:
    raise ValueError(f"unexpected {key} shape {value.shape} from {path}")
  return value


def complex_mean_residual(candidate: np.ndarray, real: np.ndarray) -> np.ndarray:
  delta = candidate.mean(axis=0, dtype=np.float64) - real.mean(
      axis=0, dtype=np.float64
  )
  return np.sqrt(np.square(delta[0]) + np.square(delta[1]))


def window_summary(
    ppm: np.ndarray,
    clean_residual: np.ndarray,
    a1_residual: np.ndarray,
) -> list[dict]:
  rows = []
  for lo, hi in ROI_WINDOWS_PPM:
    keep = (ppm >= lo) & (ppm <= hi)
    clean_mae = float(clean_residual[keep].mean())
    a1_mae = float(a1_residual[keep].mean())
    worsening = a1_residual[keep] - clean_residual[keep]
    local_ppm = ppm[keep]
    top = np.argsort(worsening)[-5:][::-1]
    rows.append(
        {
            "window_ppm": [float(lo), float(hi)],
            "clean_mean_complex_residual": clean_mae,
            "a1_mean_complex_residual": a1_mae,
            "a1_over_clean": a1_mae / (clean_mae + 1e-12),
            "largest_worsening_ppm": [float(local_ppm[idx]) for idx in top],
            "largest_worsening_delta": [float(worsening[idx]) for idx in top],
        }
    )
  return rows


def distribution_summary(values: np.ndarray) -> dict:
  return {
      "median": float(np.median(values)),
      "q25": float(np.quantile(values, 0.25)),
      "q75": float(np.quantile(values, 0.75)),
      "mean": float(np.mean(values)),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--audit_json",
      default="outputs/roi_design/peakshape_sim_a1_export_audit.json",
  )
  parser.add_argument(
      "--output_png",
      default="outputs/roi_design/peakshape_sim_a1_failure_diagnostic.png",
  )
  parser.add_argument(
      "--output_pdf",
      default="outputs/roi_design/peakshape_sim_a1_failure_diagnostic.pdf",
  )
  parser.add_argument(
      "--output_json",
      default="outputs/roi_design/peakshape_sim_a1_failure_diagnostic.json",
  )
  args = parser.parse_args()

  audit_path = ROOT / args.audit_json
  audit = json.loads(audit_path.read_text(encoding="utf-8"))
  cfg = audit["args"]
  params = np.load(ROOT / cfg["out_npz"])
  selected = np.asarray(params["selected_indices"], dtype=np.int64)
  expected_sha1 = audit["identity_span"]["selected_sha1"]
  import hashlib

  actual_sha1 = hashlib.sha1(selected.tobytes()).hexdigest()
  if actual_sha1 != expected_sha1 or len(selected) != int(cfg["n_eval"]):
    raise ValueError("selected cohort does not match the formal audit")

  clean_all = np.load(ROOT / cfg["sim_cache"], mmap_mode="r")
  clean = np.asarray(clean_all[selected], dtype=np.float32)
  a1_all = canonical_joblib(ROOT / cfg["a1_source_joblib"], cfg["joblib_key"])
  a1 = np.asarray(a1_all[selected], dtype=np.float32)
  real_all = np.asarray(np.load(ROOT / cfg["train_real_cache"]), dtype=np.float32)
  real_train = split_biggaba(
      real_all, "train", seed=int(cfg["train_split_seed"])
  )
  real = np.asarray(real_train[: len(selected)], dtype=np.float32)
  if clean.shape != a1.shape or clean.shape != real.shape:
    raise ValueError(f"comparison shape mismatch: {clean.shape}, {a1.shape}, {real.shape}")

  length = clean.shape[-1]
  ppm = np.linspace(4.5, 1.0, length)
  keep_roi = roi_mask(length)
  magnitude = {
      "real": np.linalg.norm(real, axis=1),
      "clean": np.linalg.norm(clean, axis=1),
      "a1": np.linalg.norm(a1, axis=1),
  }
  residual = {
      "clean": complex_mean_residual(clean, real),
      "a1": complex_mean_residual(a1, real),
  }
  roi_integral = {
      label: values[:, keep_roi].sum(axis=1) * abs(ppm[1] - ppm[0])
      for label, values in magnitude.items()
  }

  fwhm = audit["fwhm_gate"]
  quant = audit["matched_peakshape_concentration_gate"]["A1_single_voigt"]
  realism = audit["training_roi_realism_gate"]
  scales = np.asarray(realism["scales"], dtype=np.float64)
  clean_row = realism["rows"]["A0_base"]
  a1_row = realism["rows"]["A1_single_voigt"]

  summary = {
      "status": "training_only_diagnostic",
      "source_audit": args.audit_json,
      "cohort": {
          "n": int(len(selected)),
          "selected_sha1": actual_sha1,
          "biggaba_split": "train",
          "biggaba_split_seed": int(cfg["train_split_seed"]),
      },
      "roi_integrated_magnitude": {
          label: distribution_summary(values)
          for label, values in roi_integral.items()
      },
      "mean_complex_residual": {
          "roi_clean": float(residual["clean"][keep_roi].mean()),
          "roi_a1": float(residual["a1"][keep_roi].mean()),
          "roi_a1_over_clean": float(
              residual["a1"][keep_roi].mean()
              / (residual["clean"][keep_roi].mean() + 1e-12)
          ),
          "by_window": window_summary(ppm, residual["clean"], residual["a1"]),
      },
      "formal_metrics": {
          "fwhm_gate": fwhm,
          "clean_fraction_mean4_r": quant["base"]["fraction_mean4_r"],
          "a1_fraction_mean4_r": quant["candidate"]["fraction_mean4_r"],
          "clean_fraction_rmse": quant["base"]["fraction_rmse"],
          "a1_fraction_rmse": quant["candidate"]["fraction_rmse"],
          "mmd_scales": realism["scales"],
          "clean_mmd2": clean_row["mmd2"],
          "a1_mmd2": a1_row["mmd2"],
          "clean_fd_pca": clean_row["fd_pca"],
          "a1_fd_pca": a1_row["fd_pca"],
          "clean_fd_pca_mean_part": clean_row["fd_pca_mean_part"],
          "a1_fd_pca_mean_part": a1_row["fd_pca_mean_part"],
      },
      "interpretation_boundary": (
          "Training-domain upstream diagnostic only; no held-out, phantom, "
          "CycleGAN, MRSNet, or downstream evidence."
      ),
  }

  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))

  # A: FWHM success.
  ax = axes[0, 0]
  labels = ["Cr", "NAA"]
  x = np.arange(len(labels))
  width = 0.25
  for offset, source, color, name in (
      (-width, "A0_base", COLORS["clean"], "Clean SIM"),
      (0.0, "A1_single_voigt", COLORS["a1"], "A1 peak-shape SIM"),
      (width, "BigGABA_train", COLORS["real"], "BigGABA train"),
  ):
    vals = [fwhm[source][met]["median_ppm"] for met in labels]
    ax.bar(x + offset, vals, width, color=color, label=name)
  ax.set_xticks(x, labels)
  ax.set_ylabel("Median FWHM (ppm)")
  ax.set_title("A. Feasible: peak widths move toward real")
  ax.legend(fontsize=8, frameon=False)

  # B: concentration-information success.
  ax = axes[0, 1]
  metric_labels = ["Mean-4 r", "GABA r", "Fraction RMSE"]
  clean_vals = [
      quant["base"]["fraction_mean4_r"],
      quant["base"]["fractions"]["GABA"]["r"],
      quant["base"]["fraction_rmse"],
  ]
  a1_vals = [
      quant["candidate"]["fraction_mean4_r"],
      quant["candidate"]["fractions"]["GABA"]["r"],
      quant["candidate"]["fraction_rmse"],
  ]
  x = np.arange(len(metric_labels))
  ax.bar(x - 0.18, clean_vals, 0.36, color=COLORS["clean"], label="Clean SIM")
  ax.bar(x + 0.18, a1_vals, 0.36, color=COLORS["a1"], label="A1")
  ax.set_xticks(x, metric_labels, rotation=12)
  ax.set_ylim(0, 1.05)
  ax.set_title("B. Feasible: concentration fractions are preserved")
  ax.legend(fontsize=8, frameon=False)
  ax.text(2, max(clean_vals[2], a1_vals[2]) + 0.04, "lower is better", ha="center", fontsize=8)

  # C: multiscale failure.
  ax = axes[0, 2]
  ax.plot(scales, clean_row["mmd2"], "o-", color=COLORS["clean"], label="Clean SIM")
  ax.plot(scales, a1_row["mmd2"], "o-", color=COLORS["a1"], label="A1")
  for scale, before, after in zip(scales, clean_row["mmd2"], a1_row["mmd2"], strict=True):
    marker = "improves" if after < before else "worsens"
    ax.annotate(marker, (scale, after), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
  ax.set_xscale("log", base=4)
  ax.set_xticks(scales, [f"×{v:g}" for v in scales])
  ax.set_ylabel("MMD² to BigGABA train (lower is better)")
  ax.set_title("C. Failure: fine scales improve, coarse scales worsen")
  ax.legend(fontsize=8, frameon=False)

  # D: mean profile across all ROI windows.
  ax = axes[1, 0]
  for label, name in (("real", "BigGABA train"), ("clean", "Clean SIM"), ("a1", "A1")):
    profile = magnitude[label].mean(axis=0)
    ax.plot(
        ppm,
        np.where(keep_roi, profile, np.nan),
        color=COLORS[label],
        lw=1.15,
        label=name,
    )
  for lo, hi in ROI_WINDOWS_PPM:
    ax.axvline(lo, color="0.8", lw=0.6)
    ax.axvline(hi, color="0.8", lw=0.6)
  ax.set_xlim(3.95, 1.80)
  ax.set_xlabel("ppm")
  ax.set_ylabel("Mean magnitude")
  ax.set_title("D. Mean ROI profile after each spectrum's own-max normalisation")
  ax.legend(fontsize=8, frameon=False)

  # E: direct mean-geometry mismatch.
  ax = axes[1, 1]
  ax.plot(ppm, np.where(keep_roi, residual["clean"], np.nan), color=COLORS["clean"], lw=1.0, label="|mean clean − mean real|")
  ax.plot(ppm, np.where(keep_roi, residual["a1"], np.nan), color=COLORS["a1"], lw=1.0, label="|mean A1 − mean real|")
  ax.fill_between(
      ppm,
      np.where(keep_roi, residual["clean"], np.nan),
      np.where(keep_roi, residual["a1"], np.nan),
      where=keep_roi & (residual["a1"] > residual["clean"]),
      color=COLORS["a1"],
      alpha=0.16,
      label="A1 worsens",
  )
  ax.set_xlim(3.95, 1.80)
  ax.set_xlabel("ppm")
  ax.set_ylabel("Complex mean residual")
  ax.set_title("E. Specific failure: the ROI mean geometry moves away")
  ax.legend(fontsize=8, frameon=False)

  # F: normalised area and FD mean contribution.
  ax = axes[1, 2]
  positions = [1, 2, 3]
  values = [roi_integral["clean"], roi_integral["a1"], roi_integral["real"]]
  box = ax.boxplot(values, positions=positions, widths=0.55, showfliers=False, patch_artist=True)
  for patch, color in zip(box["boxes"], [COLORS["clean"], COLORS["a1"], COLORS["real"]], strict=True):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
  ax.set_xticks(positions, ["Clean SIM", "A1", "BigGABA\ntrain"])
  ax.set_ylabel("Integrated ROI magnitude (a.u.·ppm)")
  ax.set_title("F. Area moves toward real, but FD mean mismatch grows")
  ax2 = ax.twinx()
  ax2.plot(
      [1, 2],
      [clean_row["fd_pca_mean_part"], a1_row["fd_pca_mean_part"]],
      "D--",
      color="#7A5195",
      label="FD mean component",
  )
  ax2.set_ylabel("FD mean component (lower is better)", color="#7A5195")
  ax2.tick_params(axis="y", colors="#7A5195")
  ax2.legend(loc="upper left", fontsize=8, frameon=False)

  fig.suptitle(
      "Production-normalised A1 peak-shape SIM: what works and why the joint source gate fails\n"
      "Fixed n=512 training-only cohort; no held-out, phantom, CycleGAN, or MRSNet evaluation",
      fontsize=14,
  )
  fig.tight_layout(rect=(0, 0, 1, 0.94))
  png_path = ROOT / args.output_png
  pdf_path = ROOT / args.output_pdf
  json_path = ROOT / args.output_json
  for path in (png_path, pdf_path, json_path):
    path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(png_path, dpi=180)
  fig.savefig(pdf_path)
  plt.close(fig)
  json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
  print(f"saved {png_path}")
  print(f"saved {pdf_path}")
  print(f"saved {json_path}")
  print(json.dumps(summary["mean_complex_residual"], indent=2))


if __name__ == "__main__":
  main()
