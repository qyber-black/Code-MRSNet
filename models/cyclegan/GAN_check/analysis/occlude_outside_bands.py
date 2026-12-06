#!/usr/bin/env python3
#
# occlude_outside_bands.py - MRSNet - do full-band quantifiers use the bands outside the windows?
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Occlusion test of the trained clean core full-band models on the phantom benchmark.

For FCNN and CAEQ trained on Simulation, Paste_e and GAN_e (5 seeds x 3 blocks of
clean_core_20261130_v1), the 144 phantom inputs (each block's phantom_full.npy, exactly as
in the official evaluation) are predicted after replacing the bins outside the W10 windows
(matched_inputs.protected_mask: 1.0-1.80, 2.55-2.85, 3.35-3.65 and 3.95-4.5 ppm of the
1.0-4.5 ppm input) in all four lanes (OFF/ON, imaginary/real), one band at a time and all
together, by (a) zeros or (b) Gaussian noise with the phantom's own noise SD (per row and
lane, from first differences over 1.05-1.55 ppm, MAD-scaled; seed fixed).

Predictions are max-normalised as in the official benchmark files (the unoccluded errors
are checked against the official JSON of each fit; CPU inference, so small float
differences are expected and reported). Reported per arm and condition: GABA MAE, GABA slope
(weighted least squares, each experiment equal weight, per fit, seeds then blocks averaged;
analyse_clean_gaba_slopes) and 5-met MAE, each with the change against the unoccluded
prediction of the same fits and a 95% percentile interval over the released data-independent
experiment and block index draws. No test is run; the intervals are descriptive.

  CUDA_VISIBLE_DEVICES= python -m models.cyclegan.GAN_check.analysis.occlude_outside_bands --out DIR
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as experiments
from models.cyclegan.GAN_check.analysis.analyse_clean_gaba_slopes import slope_of, stats

ROOT = Path(__file__).resolve().parents[4]
CORE = ROOT / "outputs/cycle_gan_run/clean_core_20261130_v1"
DRAWS = ROOT / "outputs/analysis/released_index_draws"
BLOCKS = ("block01", "block02", "block03")
REPEATS = (1, 2, 3, 4, 5)
ARMS = {"FCNN": ("Simulation", "Paste_e", "GAN_e"), "CAEQ": ("S", "P", "G")}
NAMES = {"S": "Simulation", "P": "Paste_e", "G": "GAN_e"}
GRID = -np.linspace(-4.5, -1.0, num=2048)
NOISE_BAND = (1.05, 1.55)
OFFICIAL = "benchmark_all_max_concentration_errors.json"
METS = tuple(mi.METABOLITES)
assert METS.index("GABA") == 1 and METS.index("NAA") == 4, METS


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
  return json.loads(Path(path).read_text())


def bands():
  """Contiguous segments of the complement of the W10 mask, keyed by ppm range."""
  outside = ~mi.protected_mask(2048)
  segs, start = {}, None
  for i in range(2049):
    if i < 2048 and outside[i] and start is None:
      start = i
    elif (i == 2048 or not outside[i]) and start is not None:
      idx = np.arange(start, i)
      segs[f"{GRID[idx].min():.2f}-{GRID[idx].max():.2f}"] = idx
      start = None
  return segs


def noise_sd(x):
  """Per row and lane noise SD (rows, 2, 2, 1) from first differences over NOISE_BAND."""
  m = (GRID >= NOISE_BAND[0]) & (GRID <= NOISE_BAND[1])
  d = np.diff(x[..., m], axis=-1)
  mad = np.median(np.abs(d - np.median(d, axis=-1, keepdims=True)), axis=-1, keepdims=True)
  return 1.4826 * mad / np.sqrt(2.0)


def conditions(x, segs, seed):
  """Inputs for every condition, keyed by name; x is (144, 2, 2, 2048)."""
  rng = np.random.default_rng(seed)
  sd = noise_sd(x)
  allidx = np.concatenate(list(segs.values()))
  out = {"none": x}
  for name, idx in list(segs.items()) + [("all", allidx)]:
    z = x.copy()
    z[..., idx] = 0.0
    out[f"zero:{name}"] = z
    n = x.copy()
    n[..., idx] = (rng.standard_normal(n[..., idx].shape) * sd).astype(x.dtype)
    out[f"noise:{name}"] = n
  return out


def fit_folders(quantifier, arm, block):
  if quantifier == "CAEQ":
    return [CORE / block / "caeq/CAEQ" / f"Q{q}" / arm for q in REPEATS]
  cells = [CORE / "fcnn" / block / arm / f"Q{q}" for q in REPEATS]
  return [c / read(c / "evaluation_completion.json")["attempt"] for c in cells]


def load(quantifier, folder):
  if quantifier == "CAEQ":
    from mrsnet.ae_quantifier import AutoencoderQuantifier
    return AutoencoderQuantifier.load(str(folder))
  from mrsnet.fcnn import FoundationalCNN
  return FoundationalCNN.load(str(folder))


def tensor_summary(errs_cond, errs_none, groups, labels, bdraw, edraw):
  """Equal-experiment estimate and change with 95% interval; errs are (blocks, seeds, 144)."""
  def means(e):
    return np.stack([e[:, :, groups == g].mean(axis=(1, 2)) for g in labels], axis=1)  # (blocks, experiments)
  mc, mn = means(errs_cond), means(errs_none)
  diff = mc - mn
  draws = diff[bdraw[:, :, None], edraw[:, None, :]].mean(axis=(1, 2))
  lo, hi = np.quantile(draws, (0.025, 0.975))
  return float(mc.mean()), float(diff.mean()), float(lo), float(hi)


def slope_summary(pred_cond, pred_none, truth, groups, labels, bdraw, edraw):
  """GABA slope (WLS, experiments equal) and change, per fit, seeds then blocks averaged."""
  counts = np.stack([np.bincount(r, minlength=len(labels)) for r in edraw])  # (draws, experiments)
  bcounts = np.stack([np.bincount(r, minlength=3) for r in bdraw]) / bdraw.shape[1]  # (draws, blocks)

  def per_block(pred):
    point, draw = [], []
    for b in range(pred.shape[0]):
      s = np.stack([stats(pred[b, q], truth, groups, labels, True) for q in range(pred.shape[1])])  # (seeds, exp, 5)
      point.append(slope_of(s.sum(axis=1)).mean())
      draw.append(slope_of(np.einsum("de,qef->qdf", counts, s)).mean(axis=0))  # (draws,)
    return np.array(point), np.stack(draw)  # (blocks,), (blocks, draws)

  pc, dc = per_block(pred_cond)
  pn, dn = per_block(pred_none)
  ddraw = np.einsum("db,bd->d", bcounts, dc - dn)
  lo, hi = np.quantile(ddraw, (0.025, 0.975))
  return float(pc.mean()), float((pc - pn).mean()), float(lo), float(hi)


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--threads", type=int, default=16)
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=False)
  import tensorflow as tf
  tf.config.threading.set_intra_op_parallelism_threads(args.threads)
  tf.config.threading.set_inter_op_parallelism_threads(2)
  from mrsnet.cfg import Cfg
  Cfg.init(str(ROOT / "mrsnet.py"))
  Cfg.val["mixed_precision"] = Cfg.val["mixed_precision_auto_policy"] = False
  tf.keras.mixed_precision.set_global_policy("float32")

  with np.load(CORE / "block01/caeq/benchmark_native.npz") as nat:
    series, reference = nat["series"], nat["reference"]
  truth_all = reference / reference.max(axis=1, keepdims=True)
  truth = truth_all[:, 1]
  receipt = read(DRAWS / "experiment_receipt.json")
  assert sha(DRAWS / "experiment_index_draws.npz") == receipt["output_sha256"]["experiment_index_draws.npz"]
  with np.load(DRAWS / "experiment_index_draws.npz") as d:
    labels, bdraw, edraw = d["experiments"], d["blocks"], d["draws"]
  mapping = {s: g for g, members in experiments.GROUPS.items() for s in members}
  groups = np.asarray([mapping[s] for s in series])
  segs = bands()
  hashes = {"code": sha(__file__), "draws": sha(DRAWS / "experiment_index_draws.npz"), "models": {}, "inputs": {}}

  inputs = {}
  for bi, b in enumerate(BLOCKS):
    x = np.load(CORE / b / "phantom_full.npy")
    hashes["inputs"][b] = sha(CORE / b / "phantom_full.npy")
    inputs[b] = conditions(x, segs, 20261201 + bi)
  names = list(inputs[BLOCKS[0]])

  rows, checks, raw_arrays = [], {}, {}
  for quantifier, arms in ARMS.items():
    for arm in arms:
      pred = {c: np.zeros((3, 5, 144, 5)) for c in names}
      rawp = {c: np.zeros((3, 5, 144, 5)) for c in names}
      for bi, b in enumerate(BLOCKS):
        for qi, folder in enumerate(fit_folders(quantifier, arm, b)):
          hashes["models"][str(folder.relative_to(CORE))] = sha(folder / "model.keras")
          model = load(quantifier, folder)
          stacked = np.concatenate([inputs[b][c] for c in names])
          raw = np.asarray(model.predict(stacked, verbose=0), dtype=np.float64).reshape(len(names), 144, 5)
          for ci, c in enumerate(names):
            pred[c][bi, qi] = raw[ci] / raw[ci].max(axis=1, keepdims=True)
            rawp[c][bi, qi] = raw[ci]
          official = np.asarray(read(folder / OFFICIAL)["predicted"], dtype=np.float64)
          key = f"{quantifier}/{NAMES.get(arm, arm)}"
          checks[key] = max(checks.get(key, 0.0), float(np.abs(pred["none"][bi, qi] - official).max()))
          tf.keras.backend.clear_session()
      err = {c: np.abs(pred[c] - truth_all[None, None]) for c in names}
      # Held normaliser: occluded raw outputs divided by the unoccluded row maximum, so a change
      # can only come from the metabolite's own output (direct effect), not from the normaliser.
      norm0 = rawp["none"].max(axis=-1, keepdims=True)
      held = {c: rawp[c] / norm0 for c in names}
      herr = {c: np.abs(held[c] - truth_all[None, None]) for c in names}
      argmax0 = rawp["none"].argmax(axis=-1)
      raw_arrays[f"{quantifier}_{NAMES.get(arm, arm)}"] = np.stack([rawp[c] for c in names])
      for c in names:
        g = tensor_summary(err[c][..., 1], err["none"][..., 1], groups, labels, bdraw, edraw)
        f5 = tensor_summary(err[c].mean(axis=-1), err["none"].mean(axis=-1), groups, labels, bdraw, edraw)
        sl = slope_summary(pred[c][..., 1], pred["none"][..., 1], truth, groups, labels, bdraw, edraw)
        gh = tensor_summary(herr[c][..., 1], herr["none"][..., 1], groups, labels, bdraw, edraw)
        sh = slope_summary(held[c][..., 1], held["none"][..., 1], truth, groups, labels, bdraw, edraw)
        ratio = rawp[c] / rawp["none"]
        rows.append({"quantifier": quantifier, "arm": NAMES.get(arm, arm), "condition": c,
                     "GABA_MAE": g[0], "dGABA": g[1], "dGABA_lo": g[2], "dGABA_hi": g[3],
                     "GABA_slope": sl[0], "dslope": sl[1], "dslope_lo": sl[2], "dslope_hi": sl[3],
                     "MAE_5met": f5[0], "d5met": f5[1], "d5met_lo": f5[2], "d5met_hi": f5[3],
                     "GABA_MAE_heldnorm": gh[0], "dGABA_heldnorm": gh[1], "dGABA_heldnorm_lo": gh[2],
                     "dGABA_heldnorm_hi": gh[3], "GABA_slope_heldnorm": sh[0], "dslope_heldnorm": sh[1],
                     "dslope_heldnorm_lo": sh[2], "dslope_heldnorm_hi": sh[3],
                     **{f"raw_ratio_median_{m}": float(np.median(ratio[..., j])) for j, m in enumerate(METS)},
                     "share_rows_NAA_is_max_none": float(np.mean(argmax0 == 4)),
                     "share_rows_max_metabolite_changed": float(np.mean(rawp[c].argmax(axis=-1) != argmax0))})
      print(quantifier, arm, "done; max |CPU - official| normalised prediction", checks[f"{quantifier}/{NAMES.get(arm, arm)}"],
            flush=True)

  with open(args.out / "occlusion.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for r in rows:
      w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
  np.savez_compressed(args.out / "raw_predictions.npz", conditions=np.array(names), metabolites=np.array(METS),
                      **raw_arrays)
  hashes["raw_predictions.npz"] = sha(args.out / "raw_predictions.npz")
  receipt_out = {"bands_ppm": list(segs), "noise_band_ppm": NOISE_BAND, "conditions": names,
                 "raw_predictions_layout": "(conditions, blocks, seeds, 144, metabolites) un-normalised model outputs",
                 "max_abs_cpu_minus_official": checks, "sha256": hashes,
                 "device": os.environ.get("CUDA_VISIBLE_DEVICES", "unset")}
  (args.out / "receipt.json").write_text(json.dumps(receipt_out, indent=1) + "\n")


if __name__ == "__main__":
  main()
