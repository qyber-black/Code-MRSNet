#!/usr/bin/env python3
#
# diagnose_channel_gaba_loss.py - MRSNet - why physically consistent ON hurts CAEQ GABA
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Diagnose the CAEQ GABA loss of the edit-ON construction arms of the clean rerun.

For CAEQ the channel arms J (joint OFF/ON generator), H (OFF-guided DIFF generation) and L
(DIFF-preserving residual) remove CycleGAN's NAA cost but worsen GABA against OFF-only GAN_e.
This script asks why, without training:

A. GABA error decomposition per arm from the official benchmark predictions (no inference):
   experiment-weighted bias (signed error), slope and intercept (WLS, experiments equal),
   residual scatter about the fitted line, and bias by prepared-GABA level.
B. Per-experiment contrasts of each channel arm against GAN_e (CAEQ GABA |error|) and their
   Spearman correlation with the phantoms' out-of-window OFF/ON/DIFF energy share (W10).
C. In-domain check (CPU inference): each model on the held-out simulated validation rows of
   (i) its own training bank and (ii) the Simulation bank; GABA error in sum-normalised and
   max-normalised label units.
D. ON/OFF-specific occlusion (CPU inference) of the phantom inputs: the residual-water band
   (3.95-4.5 ppm) and the 2.55-2.85 ppm band zeroed in ON only, OFF only and both, with the
   normaliser held at the unoccluded row maximum (direct effect on the GABA output).

Arms: CAEQ S, G, K (GAN_e + simulated DIFF), Y (paired Paste), J, H, L; parts A and B also FCNN.
Run from the repository root with the TensorFlow interpreter; CUDA_VISIBLE_DEVICES="" forces CPU.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as experiments
from models.cyclegan.GAN_check.analysis.analyse_clean_gaba_slopes import slope_of, stats
from models.cyclegan.GAN_check.analysis.occlude_outside_bands import slope_summary, tensor_summary

ROOT = Path(__file__).resolve().parents[4]
RUNS = ROOT / "outputs/cycle_gan_run"
CORE = RUNS / "clean_core_20261130_v1"
CHAN = RUNS / "clean_core_channels_20261201_v1"
PAIR = RUNS / "clean_core_paired_20261201_v1"
DRAWS = ROOT / "outputs/analysis/released_index_draws"
BLOCKS = ("block01", "block02", "block03")
REPEATS = (1, 2, 3, 4, 5)
OFFICIAL = "benchmark_all_max_concentration_errors.json"
GRID = -np.linspace(-4.5, -1.0, num=2048)
# CAEQ letter -> (run root, display name)
CAEQ_ARMS = {"S": (CORE, "Simulation"), "G": (CORE, "GAN_e"), "K": (CORE, "GAN_e_simDIFF"),
             "Y": (PAIR, "Paste_pair"), "J": (CHAN, "Joint_J"), "H": (CHAN, "Guided_H"), "L": (CHAN, "Preserving_L")}
FCNN_ARMS = {"Simulation": CORE, "GAN_e": CORE, "GAN_e_simDIFF": CORE, "Paste_pair": PAIR,
             "Joint_J": CHAN, "Guided_H": CHAN, "Preserving_L": CHAN}


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
  return json.loads(Path(path).read_text())


def caeq_folder(root, block, q, letter):
  return root / block / "caeq/CAEQ" / f"Q{q}" / letter


def fcnn_folder(root, block, q, arm):
  cell = root / "fcnn" / block / arm / f"Q{q}"
  return cell / read(cell / "evaluation_completion.json")["attempt"]


def official(folder):
  d = read(folder / OFFICIAL)
  return np.asarray(d["predicted"], float), np.asarray(d["true"], float)


def predictions(quantifier, arm):
  """(blocks, seeds, 144, 5) max-normalised official predictions and the (144, 5) truth."""
  pred = np.zeros((3, 5, 144, 5))
  truth = None
  for bi, b in enumerate(BLOCKS):
    for qi, q in enumerate(REPEATS):
      f = caeq_folder(CAEQ_ARMS[arm][0], b, q, arm) if quantifier == "CAEQ" else fcnn_folder(FCNN_ARMS[arm], b, q, arm)
      p, t = official(f)
      pred[bi, qi] = p
      truth = t if truth is None else truth
      assert np.allclose(truth, t)
  return pred, truth


def experiment_weights(groups, labels):
  w = np.zeros(len(groups))
  for e in labels:
    m = groups == e
    w[m] = 1.0 / (m.sum() * len(labels))
  return w


def decompose(pred, truth, groups, labels):
  """GABA bias, slope, intercept, scatter and MAE, experiment-weighted, fit then seed/block averaged."""
  w = experiment_weights(groups, labels)
  x = truth[:, 1]
  out = {"MAE": [], "bias": [], "slope": [], "intercept": [], "scatter": []}
  levels = {"zero": x == 0, "low": (x > 0) & (x <= np.quantile(x[x > 0], 1 / 3)),
            "mid": (x > np.quantile(x[x > 0], 1 / 3)) & (x <= np.quantile(x[x > 0], 2 / 3)),
            "high": x > np.quantile(x[x > 0], 2 / 3)}
  lev = {k: [] for k in levels}
  for b in range(pred.shape[0]):
    for q in range(pred.shape[1]):
      y = pred[b, q, :, 1]
      e = y - x
      s = stats(y, x, groups, labels, True).sum(axis=0)
      sl = slope_of(s)
      ww, sx, sy = s[0], s[1], s[2]
      ic = (sy - sl * sx) / ww
      res = y - (ic + sl * x)
      out["MAE"].append((w * np.abs(e)).sum())
      out["bias"].append((w * e).sum())
      out["slope"].append(sl)
      out["intercept"].append(ic)
      out["scatter"].append(np.sqrt((w * res ** 2).sum() / w.sum()))
      for k, m in levels.items():
        lev[k].append((w[m] * e[m]).sum() / w[m].sum())
  res = {k: float(np.mean(v)) for k, v in out.items()}
  res.update({f"bias_{k}": float(np.mean(v)) for k, v in lev.items()})
  res["n_levels"] = {k: int(m.sum()) for k, m in levels.items()}
  return res


def per_experiment_abs(pred, truth, groups, labels):
  """Seed- and block-averaged experiment means of GABA |error| (10,)."""
  e = np.abs(pred[..., 1] - truth[None, None, :, 1]).mean(axis=(0, 1))
  return np.array([e[groups == g].mean() for g in labels])


def spearman(a, b):
  ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
  return float(np.corrcoef(ra, rb)[0, 1])


def band_masks():
  outside = ~mi.protected_mask(2048)
  water = outside & (GRID > 3.95) & (GRID <= 4.5)
  naa = outside & (GRID > 2.55) & (GRID < 2.85)
  return {"water_3.95-4.5": water, "NAA_2.55-2.85": naa}


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--threads", type=int, default=16)
  ap.add_argument("--skip-inference", action="store_true")
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=False)
  hashes = {"code": sha(__file__), "official": {}, "models": {}, "inputs": {}}

  with np.load(CORE / "block01/caeq/benchmark_native.npz") as nat:
    series = nat["series"]
  rec = read(DRAWS / "experiment_receipt.json")
  assert sha(DRAWS / "experiment_index_draws.npz") == rec["output_sha256"]["experiment_index_draws.npz"]
  with np.load(DRAWS / "experiment_index_draws.npz") as d:
    labels, bdraw, edraw = d["experiments"], d["blocks"], d["draws"]
  mapping = {s: g for g, members in experiments.GROUPS.items() for s in members}
  groups = np.asarray([mapping[s] for s in series])

  # A and B: official predictions
  dec_rows, per_exp = [], {}
  preds = {}
  for quantifier, arms in (("CAEQ", CAEQ_ARMS), ("FCNN", FCNN_ARMS)):
    for arm in arms:
      pred, truth = predictions(quantifier, arm)
      name = CAEQ_ARMS[arm][1] if quantifier == "CAEQ" else arm
      preds[(quantifier, name)] = (pred, truth)
      d = decompose(pred, truth, groups, labels)
      dec_rows.append({"quantifier": quantifier, "arm": name, **{k: v for k, v in d.items() if k != "n_levels"}})
      per_exp[(quantifier, name)] = per_experiment_abs(pred, truth, groups, labels)
  n_levels = decompose(*preds[("CAEQ", "GAN_e")], groups, labels)["n_levels"]

  cov = list(csv.DictReader(open(CORE / "window_coverage/phantom_coverage.csv")))
  out_share = {s: np.array([1.0 - float(r[f"{s}_energy_in_W10"]) for r in cov]) for s in ("OFF", "ON", "DIFF")}
  exp_share = {s: np.array([v[groups == g].mean() for g in labels]) for s, v in out_share.items()}
  hashes["inputs"]["phantom_coverage.csv"] = sha(CORE / "window_coverage/phantom_coverage.csv")
  exp_rows = []
  for quantifier in ("CAEQ", "FCNN"):
    base = per_exp[(quantifier, "GAN_e")]
    for arm in ("Joint_J", "Guided_H", "Preserving_L", "GAN_e_simDIFF", "Paste_pair"):
      diff = per_exp[(quantifier, arm)] - base
      row = {"quantifier": quantifier, "contrast": f"{arm}_minus_GAN_e",
             **{f"d_{g}": round(float(v), 4) for g, v in zip(labels, diff)},
             "experiments_worse": int((diff > 0).sum())}
      for s in ("OFF", "ON", "DIFF"):
        row[f"spearman_vs_{s}_outside_share"] = round(spearman(diff, exp_share[s]), 3)
      exp_rows.append(row)

  write_csv(args.out / "gaba_error_decomposition.csv", dec_rows)
  write_csv(args.out / "per_experiment_contrasts.csv", exp_rows)
  summary = {"gaba_levels_n": n_levels,
             "experiment_outside_share_W10": {s: dict(zip(map(str, labels), map(float, v))) for s, v in exp_share.items()}}

  if not args.skip_inference:
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    from mrsnet.ae_quantifier import AutoencoderQuantifier
    from mrsnet.cfg import Cfg
    Cfg.init(str(ROOT / "mrsnet.py"))
    Cfg.val["mixed_precision"] = Cfg.val["mixed_precision_auto_policy"] = False
    tf.keras.mixed_precision.set_global_policy("float32")
    masks = band_masks()
    lanes = {"ON": (1,), "OFF": (0,), "both": (0, 1)}
    conds = [("none", None, None)] + [(f"{band}:{lane}", band, lane) for band in masks for lane in lanes]
    val_rows, occ = [], {c[0]: {} for c in conds}
    raw_none = {}
    for arm, (root, name) in CAEQ_ARMS.items():
      vals = {"own": [], "sim": []}
      raw = {c[0]: np.zeros((3, 5, 144, 5)) for c in conds}
      for bi, b in enumerate(BLOCKS):
        bank_root = root / b / "caeq/banks"
        with np.load(root / b / "caeq/membership_labels.npz") as m:
          vidx = np.sort(m["validation"])
        labels_sum = np.load(bank_root / "labels_sum.npy")[vidx]
        own = np.load(bank_root / f"{arm}_input.npy", mmap_mode="r")[vidx]
        sim = np.load(CORE / b / "caeq/banks/S_input.npy", mmap_mode="r")[vidx]
        x = np.load(CORE / b / "phantom_full.npy")
        hashes["inputs"][f"{b}/phantom_full.npy"] = sha(CORE / b / "phantom_full.npy")
        hashes["inputs"][f"{root.name}/{b}/{arm}_input.npy"] = sha(bank_root / f"{arm}_input.npy")
        stacked = []
        for cname, band, lane in conds:
          z = x.copy()
          if band is not None:
            for li in lanes[lane]:
              z[:, li, :, masks[band]] = 0.0
          stacked.append(z)
        stacked = np.concatenate(stacked)
        for qi, q in enumerate(REPEATS):
          folder = caeq_folder(root, b, q, arm)
          hashes["models"][f"{root.name}/{b}/Q{q}/{arm}"] = sha(folder / "model.keras")
          model = AutoencoderQuantifier.load(str(folder))
          for key, inp in (("own", own), ("sim", sim)):
            p = np.asarray(model.predict(np.asarray(inp), verbose=0), float)
            vals[key].append((p, labels_sum))
          r = np.asarray(model.predict(stacked, verbose=0), float).reshape(len(conds), 144, 5)
          for ci, c in enumerate(conds):
            raw[c[0]][bi, qi] = r[ci]
          off = np.asarray(read(folder / OFFICIAL)["predicted"], float)
          assert np.abs(r[0] / r[0].max(axis=1, keepdims=True) - off).max() < 2e-3, (folder, "CPU vs official")
          tf.keras.backend.clear_session()
      for key in ("own", "sim"):
        e_sum, e_max, bias_sum, rel = [], [], [], []
        for p, lab in vals[key]:
          ps = p / p.sum(axis=1, keepdims=True)
          ls = lab / lab.sum(axis=1, keepdims=True)
          pm = p / p.max(axis=1, keepdims=True)
          lm = lab / lab.max(axis=1, keepdims=True)
          e_sum.append(np.abs(ps[:, 1] - ls[:, 1]).mean())
          bias_sum.append((ps[:, 1] - ls[:, 1]).mean())
          e_max.append(np.abs(pm[:, 1] - lm[:, 1]).mean())
          rel.append(np.median(np.abs(ps[:, 1] - ls[:, 1]) / np.maximum(ls[:, 1], 1e-6)))
        val_rows.append({"arm": name, "validation_rows": key, "GABA_MAE_sumnorm": float(np.mean(e_sum)),
                         "GABA_bias_sumnorm": float(np.mean(bias_sum)), "GABA_MAE_maxnorm": float(np.mean(e_max)),
                         "GABA_median_rel_error": float(np.mean(rel)),
                         "five_met_MAE_sumnorm": float(np.mean([np.abs(p / p.sum(1, keepdims=True)
                                                                       - lab / lab.sum(1, keepdims=True)).mean()
                                                                for p, lab in vals[key]]))})
      norm0 = raw["none"].max(axis=-1, keepdims=True)
      truth = preds[("CAEQ", name)][1]
      held = {c: raw[c] / norm0 for c in raw}
      herr = {c: np.abs(held[c] - truth[None, None]) for c in raw}
      for c in raw:
        g = tensor_summary(herr[c][..., 1], herr["none"][..., 1], groups, labels, bdraw, edraw)
        s = slope_summary(held[c][..., 1], held["none"][..., 1], truth[:, 1], groups, labels, bdraw, edraw)
        occ[c][name] = {"GABA_MAE_held": g[0], "dGABA_held": g[1], "lo": g[2], "hi": g[3], "slope_held": s[0],
                        "dslope_held": s[1], "raw_GABA_ratio_median": float(np.median(raw[c][..., 1]
                                                                                       / raw["none"][..., 1]))}
      raw_none[name] = raw["none"]
      print("CAEQ", name, "done", flush=True)
    write_csv(args.out / "in_domain_validation.csv", val_rows)
    occ_rows = [{"condition": c, "arm": a, **v} for c, arms in occ.items() for a, v in arms.items()]
    write_csv(args.out / "occlusion_on_off.csv", occ_rows)

  (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
  hashes["outputs"] = {p.name: sha(p) for p in sorted(args.out.glob("*.csv"))}
  (args.out / "receipt.json").write_text(json.dumps({"status": "COMPLETE", "sha256": hashes}, indent=1) + "\n")


def write_csv(path, rows):
  with open(path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for r in rows:
      w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
  main()
