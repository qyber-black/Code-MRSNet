#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""DIFF and OFF structure of the clean training banks against the phantom inputs (CPU, no training).

Figures: feature distributions per set, mean DIFF-feature distance against GABA MAE per
quantifier, and the median phased real DIFF (normalised by the OFF NAA peak) per bank and
for the phantoms.

For every training bank of the clean core (S, P, G, Q, K, B, E) and, where they exist, the
paired, control, outside, residual and channel banks, and for the 144 phantom inputs at the
scaling the fits see, the spectra are taken in the frequency domain (bank channels are
[OFF/ON, imaginary/real]; ppm runs from 4.5 at bin 0 to 1.0 at bin 2047), zero-order phased
per row on the OFF NAA peak (1.95-2.07 ppm; the same phase is applied to ON), and DIFF = ON - OFF.
Per row:

  OFF:  off_out_frac   OFF energy outside the reference windows / total OFF energy
        off_hf_frac    high-pass energy (OFF minus its 33-bin moving average) / OFF energy, in the windows
        off_asym_naa   antisymmetric fraction of real OFF in +-0.06 ppm around the NAA peak
        off_asym_cr    the same around the Cr peak (2.97-3.09 ppm)
  DIFF: diff_to_off    ||DIFF|| / ||OFF|| over the band
        diff_out_frac  DIFF energy outside the windows / total DIFF energy
        cho_cancel     max |DIFF| / max |OFF| in 3.15-3.25 ppm (Cho should cancel)
        naa_diff       min real DIFF in 1.95-2.07 ppm / OFF NAA peak (signed NAA residual)
        gaba_diff      max real DIFF in 2.95-3.05 ppm / OFF NAA peak (edited GABA+ plus Cr residual)
        glx_diff       max real DIFF in 3.70-3.80 ppm / OFF NAA peak (edited Glx)
        diff_asym_cr   antisymmetric fraction of real DIFF around 3.03 ppm (subtraction dispersion)
        diff_asym_naa  the same around 2.01 ppm

GABA and Cr overlap at 3.0 ppm, so gaba_diff mixes edited GABA with Cr subtraction residue; the
set-level correlation of gaba_diff with the labelled GABA/NAA ratio (simulation labels; prepared
concentrations for phantoms) is reported separately as edited-signal consistency.

Each bank feature distribution is compared with the phantom distribution by the Wasserstein-1
distance divided by the phantom inter-quartile range, and these distances are correlated
(Spearman, across arms) with the arms' experiment-weighted GABA MAE and GABA slope (mean of
per-fit slopes, the estimator of analyse_clean_gaba_slopes). Few arms enter the correlation and
phantoms are not in vivo spectra: the correlations describe these banks and this benchmark only.

  python -m models.cyclegan.GAN_check.analysis.diagnose_clean_diff --out DIR [--rows N]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core

R = core.ROOT / "outputs/cycle_gan_run"
PPM = -np.linspace(-4.5, -1.0, 2048)
FEATURES_OFF = ("off_out_frac", "off_hf_frac", "off_asym_naa", "off_asym_cr")
FEATURES_DIFF = ("diff_to_off", "diff_out_frac", "cho_cancel", "naa_diff", "gaba_diff", "glx_diff",
                 "diff_asym_cr", "diff_asym_naa")
FEATURES = FEATURES_OFF + FEATURES_DIFF
# arm name -> (bank root relative to a block folder, letter, FCNN arm name or None)
BANKS = {
    "Simulation": (R / "clean_core_20261130_v1", "S", "Simulation"),
    "Paste_e": (R / "clean_core_20261130_v1", "P", "Paste_e"),
    "GAN_e": (R / "clean_core_20261130_v1", "G", "GAN_e"),
    "Paste_e_simDIFF": (R / "clean_core_20261130_v1", "Q", "Paste_e_simDIFF"),
    "GAN_e_simDIFF": (R / "clean_core_20261130_v1", "K", "GAN_e_simDIFF"),
    "Simulation_ROI": (R / "clean_core_20261130_v1", "B", None),
    "Paste_ROI": (R / "clean_core_20261130_v1", "E", None),
    "Paste_pair": (R / "clean_core_paired_20261201_v1", "Y", "Paste_pair"),
    "Synthetic_outer": (R / "clean_core_controls_20261130_v1", "X", "Synthetic_outer"),
    "Texture_only": (R / "clean_core_controls_20261130_v1", "T", "Texture_only"),
    "Smooth_outer": (R / "clean_core_outside_20261201_v1", "M", "Smooth_outer"),
    "Residual_outer": (R / "clean_core_residual_20261201_v1", "R", "Residual_outer"),
    "Joint_J": (R / "clean_core_channels_20261201_v1", "J", "Joint_J"),
    "Guided_H": (R / "clean_core_channels_20261201_v1", "H", "Guided_H"),
    "Preserving_L": (R / "clean_core_channels_20261201_v1", "L", "Preserving_L"),
    "Preserving_L010": (R / "clean_core_channels_20261201_v1", "U", "Preserving_L010"),
    "Preserving_L020": (R / "clean_core_channels_20261201_v1", "V", "Preserving_L020"),
}
MASKED = {"B", "E"}


def band(lo, hi):
  """Bin indices with lo <= ppm <= hi."""
  return np.flatnonzero((PPM >= lo) & (PPM <= hi))


def asym(real, centre_band, half=0.06):
  """Antisymmetric energy fraction of a real spectrum about its peak in centre_band (rows, bins)."""
  step = abs(PPM[1] - PPM[0])
  k = round(half / step)
  idx = centre_band[np.argmax(np.abs(real[:, centre_band]), axis=1)]
  offs = np.arange(1, k + 1)
  right = np.take_along_axis(real, np.clip(idx[:, None] + offs, 0, 2047), axis=1)
  left = np.take_along_axis(real, np.clip(idx[:, None] - offs, 0, 2047), axis=1)
  odd, even = (right - left) / 2, (right + left) / 2
  return np.sum(odd ** 2, axis=1) / np.maximum(np.sum(odd ** 2 + even ** 2, axis=1), 1e-30)


def features(x, roi):
  """Per-row features of MRSNet-order inputs x (rows, 2, 2, 2048)."""
  off = x[:, 0, 1].astype(np.float64) + 1j * x[:, 0, 0]
  on = x[:, 1, 1].astype(np.float64) + 1j * x[:, 1, 0]
  naa, cr, cho = band(1.95, 2.07), band(2.97, 3.09), band(3.15, 3.25)
  i = naa[np.argmax(np.abs(off[:, naa]), axis=1)]
  phase = np.exp(-1j * np.angle(off[np.arange(len(off)), i]))[:, None]
  off, on = off * phase, on * phase
  diff = on - off
  e_off, e_diff = np.abs(off) ** 2, np.abs(diff) ** 2
  kernel = np.ones(33) / 33
  smooth = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, off.real) + 1j * np.apply_along_axis(
      lambda r: np.convolve(r, kernel, mode="same"), 1, off.imag)
  hf = np.abs(off - smooth) ** 2
  peak = np.maximum(off.real[np.arange(len(off)), i], 1e-30)
  f = {
      "off_out_frac": e_off[:, ~roi].sum(1) / np.maximum(e_off.sum(1), 1e-30),
      "off_hf_frac": hf[:, roi].sum(1) / np.maximum(e_off[:, roi].sum(1), 1e-30),
      "off_asym_naa": asym(off.real, naa),
      "off_asym_cr": asym(off.real, cr),
      "diff_to_off": np.sqrt(e_diff.sum(1) / np.maximum(e_off.sum(1), 1e-30)),
      "diff_out_frac": e_diff[:, ~roi].sum(1) / np.maximum(e_diff.sum(1), 1e-30),
      "cho_cancel": np.abs(diff[:, cho]).max(1) / np.maximum(np.abs(off[:, cho]).max(1), 1e-30),
      "naa_diff": diff.real[:, naa].min(1) / peak,
      "gaba_diff": diff.real[:, band(2.95, 3.05)].max(1) / peak,
      "glx_diff": diff.real[:, band(3.70, 3.80)].max(1) / peak,
      "diff_asym_cr": asym(diff.real, band(2.98, 3.08)),
      "diff_asym_naa": asym(diff.real, band(1.96, 2.06)),
  }
  return {k: np.asarray(v, dtype=np.float64) for k, v in f.items()}


def wasserstein_scaled(a, b):
  """Wasserstein-1 distance between samples a and b divided by the IQR of b (the phantoms)."""
  from scipy.stats import wasserstein_distance
  a, b = a[np.isfinite(a)], b[np.isfinite(b)]
  iqr = np.subtract(*np.quantile(b, [0.75, 0.25]))
  return float(wasserstein_distance(a, b) / max(iqr, 1e-12))


def arm_outcomes(truth, exps, labels):
  """Experiment-weighted GABA MAE and mean per-fit GABA slope for every complete arm, per quantifier."""
  from models.cyclegan.GAN_check.analysis import analyse_clean_gaba_slopes as slopes
  out = {}
  for arm, (root, letter, fcnn_arm) in BANKS.items():
    for q in ("FCNN", "CAEQ"):
      if q == "FCNN" and fcnn_arm is None:
        continue
      folders = slopes.fcnn_folders(root, fcnn_arm) if q == "FCNN" else slopes.caeq_folders(root, letter)
      if folders is None:
        continue
      mae, slope = [], []
      for row in folders:
        for f in row:
          pred = slopes.predictions(f, truth)
          err = np.abs(pred - truth[:, 1])
          mae.append(np.mean([err[exps == e].mean() for e in labels]))
          slope.append(float(slopes.slope_of(slopes.stats(pred, truth[:, 1], exps, labels, True).sum(axis=0))))
      out[(q, arm)] = (float(np.mean(mae)), float(np.mean(slope)))
  return out


def main():
  """Command line entry point."""
  from scipy.stats import spearmanr

  from models.cyclegan import matched_inputs as mi
  from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as groups
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--rows", type=int, default=2000, help="rows sampled per block and bank")
  args = ap.parse_args()
  core.require(not args.out.exists(), f"{args.out} exists; choose a new folder")
  roi = mi.protected_mask(2048)
  rng = np.random.default_rng(20261201)
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    series, reference = native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  experiment_of = {s: g for g, members in groups.GROUPS.items() for s in members}
  exps = np.array([experiment_of[s] for s in series])
  labels = sorted(set(exps.tolist()))
  phantom = {"full": [], "roi": []}
  for bid in core.BLOCKS:
    phantom["full"].append(features(np.load(core.CORE / bid / "phantom_full.npy"), roi))
    phantom["roi"].append(features(np.load(core.CORE / bid / "phantom_roi.npy"), roi))
  phantom = {k: {f: np.concatenate([p[f] for p in v]) for f in FEATURES} for k, v in phantom.items()}
  bank_feats, consistency, used = {}, {}, {}
  for arm, (root, letter, _) in BANKS.items():
    paths = [root / bid / "caeq/banks" / f"{letter}_input.npy" for bid in core.BLOCKS]
    if not all(p.is_file() for p in paths):
      continue
    parts, ratio = [], []
    for bid, p in zip(core.BLOCKS, paths, strict=True):
      bank = np.load(p, mmap_mode="r")
      rows = np.sort(rng.choice(len(bank), size=min(args.rows, len(bank)), replace=False))
      parts.append(features(np.asarray(bank[rows]), roi))
      lab = np.load(core.CORE / bid / "caeq/banks/labels_sum.npy", mmap_mode="r")[rows]
      ratio.append(lab[:, 1] / np.maximum(lab[:, 4], 1e-12))
      used[str(p)] = core.sha(p)
    bank_feats[arm] = {f: np.concatenate([x[f] for x in parts]) for f in FEATURES}
    consistency[arm] = float(spearmanr(bank_feats[arm]["gaba_diff"], np.concatenate(ratio)).statistic)
  ph_ratio = np.tile(truth[:, 1] / np.maximum(truth[:, 4], 1e-12), len(core.BLOCKS))
  consistency["phantom"] = float(spearmanr(phantom["full"]["gaba_diff"], ph_ratio).statistic)
  dist = {arm: {f: wasserstein_scaled(v[f], phantom["roi" if BANKS[arm][1] in MASKED else "full"][f])
                for f in FEATURES} for arm, v in bank_feats.items()}
  outcome = arm_outcomes(truth, exps, labels)
  args.out.mkdir(parents=True)
  with open(args.out / "feature_distances.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["arm", *FEATURES, "mean_OFF", "mean_DIFF", "gaba_diff_label_spearman",
                "FCNN_GABA_MAE", "FCNN_GABA_slope", "CAEQ_GABA_MAE", "CAEQ_GABA_slope"])
    for arm, d in dist.items():
      w.writerow([arm, *[f"{d[x]:.4f}" for x in FEATURES], f"{np.mean([d[x] for x in FEATURES_OFF]):.4f}",
                  f"{np.mean([d[x] for x in FEATURES_DIFF]):.4f}", f"{consistency[arm]:.3f}",
                  *[f"{outcome[(q, arm)][k]:.4f}" if (q, arm) in outcome else "" for q in ("FCNN", "CAEQ") for k in (0, 1)]])
  with open(args.out / "feature_medians.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["set", *FEATURES])
    for name, v in [("phantom_full", phantom["full"]), ("phantom_roi", phantom["roi"]), *bank_feats.items()]:
      w.writerow([name, *[f"{np.nanmedian(v[x]):.4g}" for x in FEATURES]])
  corr = {}
  for q in ("FCNN", "CAEQ"):
    arms = [a for a in dist if (q, a) in outcome]
    if len(arms) < 4:
      continue
    for feat in (*FEATURES, "mean_OFF", "mean_DIFF"):
      xs = [np.mean([dist[a][x] for x in (FEATURES_OFF if feat == "mean_OFF" else FEATURES_DIFF)])
            if feat.startswith("mean_") else dist[a][feat] for a in arms]
      for k, name in ((0, "GABA_MAE"), (1, "GABA_slope")):
        rho = spearmanr(xs, [outcome[(q, a)][k] for a in arms]).statistic
        corr[f"{q}/{feat}/{name}"] = {"spearman": float(rho), "arms": len(arms)}
  core.write(args.out / "summary.json", {
      "status": "CLEAN_DIFF_DIAGNOSTIC", "rows_per_block": args.rows, "features": FEATURES,
      "arms": sorted(dist), "outcomes": {f"{q}/{a}": {"GABA_MAE": v[0], "GABA_slope": v[1]} for (q, a), v in outcome.items()},
      "gaba_diff_label_spearman": consistency, "spearman_distance_vs_outcome": corr,
      "banks_sha256": used, "code_sha256": {str(Path(__file__).resolve()): core.sha(Path(__file__).resolve())},
      "limits": "phantom benchmark only (not in vivo); Spearman over few arms; gaba_diff mixes edited GABA "
                "and Cr subtraction residue"})
  spectra = {"phantom": median_diff(np.load(core.CORE / "block01/phantom_full.npy"))}
  for arm, (root, letter, _) in BANKS.items():
    if arm in bank_feats and letter not in MASKED:
      bank = np.load(root / "block01/caeq/banks" / f"{letter}_input.npy", mmap_mode="r")
      spectra[arm] = median_diff(np.asarray(bank[:500]))
  figures(args.out, bank_feats, phantom, dist, outcome, spectra)
  print((args.out / "feature_distances.csv").read_text())
  for k, v in sorted(corr.items()):
    if k.split("/")[1] in ("mean_OFF", "mean_DIFF", "cho_cancel", "diff_out_frac", "gaba_diff", "off_out_frac"):
      print(f"{k}: rho {v['spearman']:+.2f} over {v['arms']} arms")


def median_diff(x):
  """Median over rows of the phased real DIFF normalised by the OFF NAA peak (block01 sample)."""
  off = x[:, 0, 1].astype(np.float64) + 1j * x[:, 0, 0]
  on = x[:, 1, 1].astype(np.float64) + 1j * x[:, 1, 0]
  naa = band(1.95, 2.07)
  i = naa[np.argmax(np.abs(off[:, naa]), axis=1)]
  phase = np.exp(-1j * np.angle(off[np.arange(len(off)), i]))[:, None]
  peak = np.maximum((off * phase).real[np.arange(len(off)), i], 1e-30)
  return np.median(((on - off) * phase).real / peak[:, None], axis=0)


def figures(out, bank_feats, phantom, dist, outcome, spectra):
  """Feature distributions, distance against GABA outcome, and median phased DIFF spectra."""
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  from models.cyclegan.GAN_check.analysis import figure_style as fs
  fs.apply_figure_style()
  key = ("off_out_frac", "off_hf_frac", "diff_out_frac", "cho_cancel", "naa_diff", "gaba_diff")
  sets = [("phantom", phantom["full"]), *bank_feats.items()]
  fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2))
  for ax, feat, letter in zip(axes.flat, key, "abcdef", strict=True):
    data = [s[feat][np.isfinite(s[feat])] for _, s in sets]
    ax.boxplot(data, showfliers=False, widths=0.6)
    ax.set_xticks(range(1, len(sets) + 1), [n for n, _ in sets], rotation=70, fontsize=5)
    ax.set_title(feat, fontsize=7)
    fs.set_frame(ax)
    fs.panel_letter(ax, letter)
  fig.tight_layout()
  fig.savefig(out / "fig_feature_distributions.pdf")
  plt.close(fig)
  fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
  for ax, q, letter in zip(axes, ("FCNN", "CAEQ"), "ab", strict=True):
    arms = [a for a in dist if (q, a) in outcome]
    xs = [np.mean([dist[a][x] for x in FEATURES_DIFF]) for a in arms]
    ys = [outcome[(q, a)][0] for a in arms]
    ax.scatter(xs, ys, s=12)
    for a, x, y in zip(arms, xs, ys, strict=True):
      ax.annotate(a, (x, y), fontsize=5, xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("mean DIFF-feature distance to phantoms (IQR units)")
    ax.set_ylabel(f"{q} GABA MAE")
    fs.set_frame(ax)
    fs.panel_letter(ax, letter)
  fig.tight_layout()
  fig.savefig(out / "fig_distance_vs_gaba.pdf")
  plt.close(fig)
  fig, ax = plt.subplots(figsize=(7.2, 3.0))
  for name, curve in spectra.items():
    ax.plot(PPM, curve, lw=1.4 if name == "phantom" else 0.7, color="k" if name == "phantom" else None, label=name)
  ax.set_xlim(4.2, 1.6)
  ax.set_xlabel("ppm")
  ax.set_ylabel("median real DIFF / OFF NAA peak")
  ax.legend(fontsize=5, ncol=3, frameon=False)
  fs.set_frame(ax)
  fig.tight_layout()
  fig.savefig(out / "fig_median_diff.pdf")
  plt.close(fig)


if __name__ == "__main__":
  main()
