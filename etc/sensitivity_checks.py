#!/usr/bin/env python3
#
# sensitivity_checks.py - MRSNet - descriptive checks of the sim2real paper's phantom results
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Descriptive sensitivity checks of the sim2real paper's phantom results.

Six checks, added after the main results were known and reported as descriptive
(no decision rule):

* calibration: does leave-one-experiment-out fine-tuning (etc/phantom_finetune.py)
  do more than recalibrate GABA? For every fold and start checkpoint of FCNN and CNN,
  an affine map from the maximum-normalised start GABA prediction to the normalised
  label is fitted by least squares on the nine training experiments and applied to
  the held-out experiment; its GABA MAE, slope and share of the composition-matched
  gap are compared with those of fine-tuning, experiment by experiment.
  The affine_all variant fits one such map per metabolite to all five outputs and
  renormalises each calibrated vector to maximum one before scoring.
* ratio: the error of the GABA/NAA ratio of predictions and labels, which needs no
  maximum normalisation, for the five fixed-linewidth networks (all five
  checkpoints), their composition-matched simulations (ten noise realisations) and
  LCModel-OFF and LCModel-DIFF with the Purdue and the FID-A basis.
* slopes: the pooled least-squares GABA slopes of the five fixed-linewidth
  checkpoints of each network (mean, range and SD) and of LCModel-OFF and
  LCModel-DIFF (Purdue basis), with 95% percentile intervals of the checkpoint-mean
  slope from N_BOOTSTRAP two-stage draws: whole experiments shared by all methods
  and, independently for each network, its five checkpoints.
* diff: CPU inference of the five fixed-linewidth YAE checkpoints with the phantom
  DIFF input replaced by the exported ON minus OFF spectrum (same OFF scaling), the
  only principal network with a DIFF input; the unchanged inputs must reproduce the
  seed-replication predictions to GATE_TOLERANCE.
* augmentation_paired: the fixed and augmented seed replicates share their seeds
  (etc/seed_replication.py), so the pre-specified unpaired permutation test is
  repeated paired: exact one-sided sign-flip test over the four fresh seed pairs
  of each of the five networks (2^20 sign patterns) of the mean over networks of
  the mean fixed-minus-augmented pooled phantom MAE; per network, the exact
  paired p over its four pairs. The released checkpoints are excluded because
  their seeds are not paired.
* gain_paired: the three arms of etc/gain_adjusted_training.py share their seeds,
  so its pre-specified unpaired test of the adjusted against the control GABA MAE
  is repeated paired by seed (exact one-sided sign flip over the three pairs).

Subcommands: ``plan`` (new directory; hashes the inputs), ``evaluate`` (CPU; run
with TF_NUM_INTRAOP_THREADS=4, TF_NUM_INTEROP_THREADS=2, OPENBLAS_NUM_THREADS=2,
CUDA_VISIBLE_DEVICES=-1). Writes protocol.json, then metrics.csv, predictions.npz
(the YAE predictions) and results.json.
"""

import argparse
import copy
import csv
import hashlib
import importlib
import json
import os
import sys
from math import comb
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
PG = CODE / "data/sim2real/paper-sim2real"
REGISTRY = CODE / "data/model-dist/paper-model-registry/model_registry.json"
ALTERNATIVES = CODE / "data/model-dist/paper-model-registry/alternative_checkpoints.json"
SEED_PREDICTIONS = PG / "seed-replication/predictions.npz"
SEED_RESULTS = PG / "seed-replication/results.json"
FINETUNE = PG / "phantom-finetune"
GAIN_METRICS = PG / "gain-adjusted-training/metrics.csv"
LCMODEL = PG / "lcmodel-fida-basis/phantom_predictions.csv"
MANIFEST = PG / "benchmark_manifest.json"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
MODELS = ("YAE", "CNN", "FCNN", "QNet", "QNet-basis")
FINETUNED = ("FCNN", "CNN")
SEEDS = (0, 20261127, 20261128, 20261129, 20261130)
LCMODEL_SETS = ("OFF-Purdue", "DIFF-Purdue", "OFF-FIDA", "DIFF-FIDA")
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20261130
GATE_TOLERANCE = 1e-6
GABA, NAA = METABOLITES.index("GABA"), METABOLITES.index("NAA")
MODULES = ("basis.py", "dataset.py", "spectrum.py", "normalisation.py", "cfg.py", "ae_quantifier.py")


def _sha256(path):
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def _yae_inputs():
  registry = {(e["paper_name"], e["regime"]): e for e in json.loads(REGISTRY.read_text())["instances"]}
  return CODE / registry["YAE", "fixed"]["phantom_result"].removeprefix("code/") / "inputs.npz"


def _sources():
  sources = {"etc/sensitivity_checks.py": _sha256(Path(__file__))}
  for name in ("etc/composition_matched.py", "etc/phase_corrected_inference.py"):
    sources[name] = _sha256(CODE / name)
  for name in MODULES:
    sources["mrsnet/" + name] = _sha256(CODE / "mrsnet" / name)
  paths = [REGISTRY, ALTERNATIVES, SEED_PREDICTIONS, SEED_RESULTS, GAIN_METRICS, LCMODEL, MANIFEST, _yae_inputs()]
  paths += sorted((FINETUNE / "runs").glob("*.npz"))
  for path in paths:
    sources[str(path.relative_to(CODE))] = _sha256(path)
  return sources


def plan(out):
  """Write the design and the input hashes to a new directory."""
  if out.exists():
    raise ValueError("use a new output directory")
  protocol = {
    "status": "planned",
    "analysis": "descriptive sensitivity checks added after the main results; no decision rule",
    "calibration": "affine least-squares map of the normalised start GABA prediction to the normalised label,"
    " fitted on the nine training experiments of each fine-tuning fold and start checkpoint; affine_all: one such map"
    " per metabolite for all five outputs, renormalised to maximum one",
    "ratio": "absolute error of predicted minus true GABA/NAA; matched simulations: ten noise realisations",
    "slopes": f"checkpoint-mean slopes; percentile 95% intervals from {N_BOOTSTRAP} two-stage draws of shared whole"
    f" experiments and per-network checkpoints (seed {BOOTSTRAP_SEED})",
    "diff": "YAE fixed checkpoints with the phantom DIFF input replaced by exported ON minus OFF",
    "augmentation_paired": "exact one-sided paired sign-flip test over the four fresh seed pairs per network of"
    " the mean over networks of the fixed-minus-augmented pooled phantom MAE (seed-replication fresh_only H2)",
    "gain_paired": "exact one-sided paired sign-flip test over the three seed pairs of the adjusted against the"
    " control pooled phantom GABA MAE (gain-adjusted-training metrics.csv)",
    "gate_tolerance": GATE_TOLERANCE,
    "source_sha256": _sources(),
  }
  out.mkdir(parents=True)
  (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
  print("planned")


def _protocol(out):
  protocol = json.loads((out / "protocol.json").read_text())
  for relative, digest in protocol["source_sha256"].items():
    path = Path(__file__) if relative == "etc/sensitivity_checks.py" else CODE / relative
    if _sha256(path) != digest:
      raise ValueError("source changed since the plan: " + relative)
  return protocol


def _norm(prediction):
  return prediction / prediction.max(axis=1, keepdims=True)


def _slope(x, y):
  return float(np.polyfit(x, y, 1)[0])


def _sign_greater(d):
  """Exact one-sided sign-test p for positive differences (zeros dropped)."""
  d = np.asarray(d)[np.asarray(d) != 0]
  k = int(np.sum(d > 0))
  return sum(comb(len(d), i) for i in range(k, len(d) + 1)) / 2 ** len(d)


def _sign_flip_greater(d):
  """Exact one-sided paired sign-flip p that the mean of d is positive (all 2^n sign patterns)."""
  d = np.asarray(d, float).ravel()
  half = len(d) // 2

  def sums(part):
    signs = 1 - 2 * ((np.arange(2 ** len(part))[:, None] >> np.arange(len(part))) & 1)
    return signs @ part

  null = (sums(d[:half])[:, None] + sums(d[half:])[None, :]).ravel()
  return float(np.mean(null >= d.sum() - 1e-12))


def _summary(values):
  return {"mean": float(np.mean(values)), "min": float(np.min(values)), "max": float(np.max(values))}


def _lcmodel(ids):
  sets = {}
  with LCMODEL.open(newline="") as stream:
    for row in csv.DictReader(stream):
      sets.setdefault(row["set"], {})[row["spectrum_id"]] = [float(row["pred_" + m] or "nan") for m in METABOLITES]
  out = {}
  for name in LCMODEL_SETS:
    p = np.asarray([sets[name][s] for s in ids])
    if name.startswith("DIFF"):
      p[:, 0] = 0.0  # LCModel-DIFF reports no Cr; it is normalised over its four metabolites
    if not np.isfinite(p).all():
      raise ValueError("missing LCModel predictions: " + name)
    out[name] = p
  return out


def _diff_inference(ids):
  """YAE predictions with exported and with recomputed DIFF inputs."""
  os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
  sys.path.insert(0, str(CODE))
  sys.path.insert(0, str(CODE / "etc"))
  from mrsnet.cfg import Cfg

  Cfg.init(str(CODE / "mrsnet.py"))
  import composition_matched as cm
  import phase_corrected_inference as pci
  import tensorflow as tf

  _, folders = pci._checkpoints()
  tf.keras.utils.set_random_seed(cm.INFERENCE_SEED)
  Cfg.val.update(copy.deepcopy(cm.PREPROCESSING))
  Cfg.val.update(
    path_root=str(CODE), path_basis=str(CODE / "data/basis-dist"), search_basis=[], predict_batch_size=cm.BATCH_SIZE
  )
  with np.load(_yae_inputs(), allow_pickle=False) as z:
    order = [z["id"].tolist().index(s) for s in ids]
    exported = z["input"][order]
  if exported.shape != (len(ids), 3, 2, 2048):
    raise ValueError("unexpected YAE input layout")
  recomputed = exported.copy()
  recomputed[:, 0] = exported[:, 2] - exported[:, 1]  # DIFF := ON - OFF, imaginary and real channels
  change = np.linalg.norm((exported[:, 0] - recomputed[:, 0]).reshape(len(ids), -1), axis=1)
  change /= np.linalg.norm(exported[:, 0].reshape(len(ids), -1), axis=1)
  module, classname = cm.MODELS["YAE"]
  cls = getattr(importlib.import_module("mrsnet." + module), classname)
  predictions = {}
  for seed in SEEDS:
    model = cls.load(str(folders["YAE", seed][0]))
    for name, values in (("exported", exported), ("recomputed", recomputed)):
      predictions[f"{name}_{seed}"] = cm._predict(model, values, ids)
    del model
    tf.keras.backend.clear_session()
  return predictions, change, tf.__version__


def evaluate(out):
  """Run the four checks on the released predictions (and the YAE inference)."""
  _protocol(out)
  with np.load(SEED_PREDICTIONS, allow_pickle=False) as z:
    ids = z["id"].tolist()
    truth = z["truth"]
    phantom = {(m, s): z[f"phantom_{m}_fixed_{s}"] for m in MODELS for s in SEEDS}
    matched = {(m, s): z[f"matched_{m}_fixed_{s}"][1:] for m in MODELS for s in SEEDS}  # [0] is noiseless
  manifest = {r["spectrum_id"]: r["experiment_id"] for r in json.loads(MANIFEST.read_text())["records"]}
  experiment = np.asarray([manifest[s] for s in ids])
  experiments = sorted(set(experiment))
  label = truth / truth.max(axis=1, keepdims=True)
  ratio_true = truth[:, GABA] / truth[:, NAA]
  lcmodel = _lcmodel(ids)
  seed_summary = json.loads(SEED_RESULTS.read_text())["primary"]["summary"]
  rows, result = [], {"experiments": experiments}

  def experiment_means(err):
    return np.asarray([err[experiment == e].mean() for e in experiments])

  # calibration
  result["calibration"] = {}
  across = []
  for m in FINETUNED:
    kinds = ("start", "affine", "affine_all", "finetuned")
    mae, slope, means = {k: [] for k in kinds}, {k: [] for k in kinds}, {k: [] for k in kinds}
    for s in SEEDS:
      start, tuned = np.full_like(truth, np.nan), np.full_like(truth, np.nan)
      for e in experiments:
        with np.load(FINETUNE / f"runs/{m}-{s}-{e}.npz", allow_pickle=False) as r:
          ix = [ids.index(i) for i in r["id"].tolist()]
          start[ix], tuned[ix] = r["start"], r["finetuned"]
      if np.isnan(start).any() or np.isnan(tuned).any():
        raise ValueError(f"spectra not covered by the folds: {m}/{s}")
      x = _norm(start)[:, GABA]
      affine = np.empty_like(x)
      for e in experiments:
        fit = experiment != e
        b, a = np.polyfit(x[fit], label[fit, GABA], 1)
        affine[~fit] = a + b * x[~fit]
      # all outputs: one affine map per metabolite, then renormalised to maximum one
      xs, calibrated = _norm(start), np.empty_like(truth)
      for e in experiments:
        fit = experiment != e
        for j in range(len(METABOLITES)):
          b, a = np.polyfit(xs[fit, j], label[fit, j], 1)
          calibrated[~fit, j] = a + b * xs[~fit, j]
      if not (calibrated.max(axis=1) > 0).all():
        raise ValueError(f"calibrated prediction without a positive maximum: {m}/{s}")
      calibrated = _norm(calibrated)
      for k, v in (
        ("start", x),
        ("affine", affine),
        ("affine_all", calibrated[:, GABA]),
        ("finetuned", _norm(tuned)[:, GABA]),
      ):
        err = np.abs(v - label[:, GABA])
        mae[k].append(float(err.mean()))
        slope[k].append(_slope(label[:, GABA], v))
        means[k].append(experiment_means(err))
        rows.append(
          {"check": "calibration", "method": m, "seed": s, "set": k, "quantity": "GABA_MAE", "value": err.mean()}
        )
    gap = float(np.mean(mae["start"])) - seed_summary[f"{m}/fixed/matched-noisy/GABA"]["mean"]
    entry = {}
    for k in kinds:
      entry[k] = {
        "GABA_MAE": _summary(mae[k]),
        "GABA_slope": _summary(slope[k]),
        "gap_closed": (float(np.mean(mae["start"])) - float(np.mean(mae[k]))) / gap,
      }
    reduction = {
      "start_minus_finetuned": np.mean(means["start"], axis=0) - np.mean(means["finetuned"], axis=0),
      "start_minus_affine": np.mean(means["start"], axis=0) - np.mean(means["affine"], axis=0),
      "affine_minus_finetuned": np.mean(means["affine"], axis=0) - np.mean(means["finetuned"], axis=0),
      "affine_all_minus_finetuned": np.mean(means["affine_all"], axis=0) - np.mean(means["finetuned"], axis=0),
    }
    entry["experiment_reduction"] = {k: v.tolist() for k, v in reduction.items()}
    entry["finetuned_lower_than_affine"] = int(np.sum(reduction["affine_minus_finetuned"] > 0))
    entry["sign_p_finetuned_lower_than_affine"] = _sign_greater(reduction["affine_minus_finetuned"])
    entry["finetuned_lower_than_affine_all"] = int(np.sum(reduction["affine_all_minus_finetuned"] > 0))
    entry["finetuned_lower_than_start"] = int(np.sum(reduction["start_minus_finetuned"] > 0))
    entry["affine_lower_than_start"] = int(np.sum(reduction["start_minus_affine"] > 0))
    entry["every_finetuned_below_every_start"] = bool(max(mae["finetuned"]) < min(mae["start"]))
    across.append(reduction["affine_minus_finetuned"])
    result["calibration"][m] = entry
  d = np.mean(across, axis=0)
  result["calibration"]["both"] = {
    "affine_minus_finetuned": d.tolist(),
    "finetuned_lower_than_affine": int(np.sum(d > 0)),
    "sign_p": _sign_greater(d),
  }

  # ratio
  def ratio_errors(p):
    return p[:, GABA] / p[:, NAA] - ratio_true

  result["ratio"] = {"true_range": [float(ratio_true.min()), float(ratio_true.max())], "networks": {}, "lcmodel": {}}
  for m in MODELS:
    ph = [float(np.abs(ratio_errors(phantom[m, s])).mean()) for s in SEEDS]
    signed = [float(ratio_errors(phantom[m, s]).mean()) for s in SEEDS]
    ma = [float(np.mean([np.abs(ratio_errors(r)).mean() for r in matched[m, s]])) for s in SEEDS]
    result["ratio"]["networks"][m] = {
      "phantom": _summary(ph),
      "matched": _summary(ma),
      "fold": float(np.mean(ph) / np.mean(ma)),
      "signed": float(np.mean(signed)),
      "min_predicted_NAA": float(min(phantom[m, s][:, NAA].min() for s in SEEDS)),
    }
    for s, v in zip(SEEDS, ph, strict=True):
      rows.append({"check": "ratio", "method": m, "seed": s, "set": "phantom", "quantity": "ratio_MAE", "value": v})
  for name, p in lcmodel.items():
    e = ratio_errors(p)
    result["ratio"]["lcmodel"][name] = {"phantom": float(np.abs(e).mean()), "signed": float(e.mean())}
    rows.append(
      {
        "check": "ratio",
        "method": name,
        "seed": "",
        "set": "phantom",
        "quantity": "ratio_MAE",
        "value": np.abs(e).mean(),
      }
    )

  # slopes
  rng = np.random.default_rng(BOOTSTRAP_SEED)
  groups = [np.flatnonzero(experiment == e) for e in experiments]
  draws = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(N_BOOTSTRAP)]
  picks = {m: rng.integers(0, len(SEEDS), (N_BOOTSTRAP, len(SEEDS))) for m in MODELS}
  series = {m: [_norm(phantom[m, s])[:, GABA] for s in SEEDS] for m in MODELS}
  series |= {
    "LCModel-OFF": [_norm(lcmodel["OFF-Purdue"])[:, GABA]],
    "LCModel-DIFF": [_norm(lcmodel["DIFF-Purdue"])[:, GABA]],
  }
  result["slopes"] = {}
  for name, ys in series.items():
    slopes = [_slope(label[:, GABA], y) for y in ys]
    boot = np.empty(N_BOOTSTRAP)
    for b, d in enumerate(draws):
      per = [_slope(label[d, GABA], y[d]) for y in ys]
      boot[b] = np.mean([per[i] for i in picks[name][b]]) if name in picks else per[0]
    low, high = np.percentile(boot, [2.5, 97.5])
    result["slopes"][name] = {
      "slope": float(np.mean(slopes)),
      "checkpoints": _summary(slopes) | {"sd": float(np.std(slopes, ddof=1)) if len(slopes) > 1 else 0.0},
      "ci95": [float(low), float(high)],
      "draws_at_least_one": int(np.sum(boot >= 1)),
    }

  # augmentation_paired
  h2 = json.loads(SEED_RESULTS.read_text())["fresh_only"]["H2"]
  result["augmentation_paired"] = {}
  for k, entry in h2.items():
    d = np.asarray([np.subtract(entry["per_model"][m]["fixed"], entry["per_model"][m]["augmented"]) for m in MODELS])
    if d.shape != (len(MODELS), len(SEEDS) - 1):
      raise ValueError("unexpected seed-replication fresh-only layout")
    if abs(float(d.mean()) - entry["mean_fixed_minus_augmented"]) > 1e-12:
      raise ValueError("paired differences do not reproduce the seed-replication statistic: " + k)
    result["augmentation_paired"][k] = {
      "mean_fixed_minus_augmented": float(d.mean()),
      "pairs_lower_after_augmentation": int(np.sum(d > 0)),
      "pairs": int(d.size),
      "p_one_sided_paired": _sign_flip_greater(d),
      "p_one_sided_unpaired": entry["p_one_sided"],
      "per_model": {
        m: {"pairs_lower": int(np.sum(row > 0)), "p_one_sided_paired": _sign_flip_greater(row)}
        for m, row in zip(MODELS, d, strict=True)
      },
    }

  # gain_paired
  with GAIN_METRICS.open(newline="") as stream:
    gain = {
      (r["set"], int(r["seed"])): float(r["mae"])
      for r in csv.DictReader(stream)
      if r["fold"] == "all" and r["metabolite"] == "GABA" and r["set"] in ("control", "adjusted")
    }
  gain_seeds = sorted({s for _, s in gain})
  d = np.asarray([gain["control", s] - gain["adjusted", s] for s in gain_seeds])
  result["gain_paired"] = {
    "seeds": gain_seeds,
    "control_minus_adjusted": d.tolist(),
    "pairs_lower": int(np.sum(d > 0)),
    "p_one_sided_paired": _sign_flip_greater(d),
  }

  # diff
  predictions, change, tf_version = _diff_inference(ids)
  gate = max(float(np.abs(predictions[f"exported_{s}"] - phantom["YAE", s]).max()) for s in SEEDS)
  if gate > GATE_TOLERANCE:
    raise ValueError(f"exported-DIFF predictions differ from the seed replication: {gate}")
  entry = {
    "gate_max_abs_difference": gate,
    "relative_change": {"median": float(np.median(change)), "max": float(change.max())},
  }
  per = []
  for k in ("exported", "recomputed"):
    errs = [np.abs(_norm(predictions[f"{k}_{s}"]) - label) for s in SEEDS]
    entry[k] = {
      "GABA_MAE": _summary([e[:, GABA].mean() for e in errs]),
      "Overall_MAE": _summary([e.mean() for e in errs]),
      "GABA_slope": float(np.mean([_slope(label[:, GABA], _norm(predictions[f"{k}_{s}"])[:, GABA]) for s in SEEDS])),
    }
    per.append(np.mean([experiment_means(e[:, GABA]) for e in errs], axis=0))
    for s, e in zip(SEEDS, errs, strict=True):
      rows.append(
        {"check": "diff", "method": "YAE", "seed": s, "set": k, "quantity": "GABA_MAE", "value": e[:, GABA].mean()}
      )
  entry["max_abs_experiment_change"] = float(np.abs(per[0] - per[1]).max())
  result["diff"] = entry
  result["packages"] = {"tensorflow": tf_version, "numpy": np.__version__}

  with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["check", "method", "seed", "set", "quantity", "value"])
    writer.writeheader()
    writer.writerows({**r, "value": float(r["value"])} for r in rows)
  np.savez_compressed(out / "predictions.npz", id=np.asarray(ids), relative_diff_change=change, **predictions)
  (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
  print("done")


def main():
  """Parse the arguments and run a subcommand."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = parser.add_subparsers(dest="command")
  for name in ("plan", "evaluate"):
    sub.add_parser(name).add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.command is None:
    parser.error("a command is required")
  {"plan": plan, "evaluate": evaluate}[args.command](args.out.resolve())


if __name__ == "__main__":
  main()
