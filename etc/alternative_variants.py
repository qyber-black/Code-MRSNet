#!/usr/bin/env python3
#
# alternative_variants.py - MRSNet - score retrained checkpoints on the decomposition variants
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Score the seed, augmented and gain-adjusted checkpoints on the decomposition variants.

The decomposition (etc/composition_matched_decomposition.py) and its gains
extension (etc/composition_matched_gains.py) score the released fixed-linewidth
checkpoints on composition-matched simulations with the phantoms' linewidth (B),
noise (C), both (D), the fitted series gains (E) and all three (F), against the 2
Hz baseline (A). They show how sensitive those checkpoints are to each simulator
change. This script scores the checkpoints that were trained with a change on the
same variants, which shows how much of that sensitivity the training removes:

* fixed: the released fixed-linewidth checkpoint and the four seed replicates of
  each of YAE, CNN, FCNN, QNet and QNet-basis;
* augmented: the same for the linewidth-augmented regime;
* gain-adjusted: the FCNN arms adjusted-A and adjusted-B of
  etc/gain_adjusted_training.py (three seeds each), each scored on the
  experiments of its fold, as in that script.

All checkpoints come from data/model-dist (model_registry.json and
alternative_checkpoints.json). The variants are rebuilt with the decomposition and
gains code; the released fixed checkpoints must reproduce the released variant
predictions (composition-decomposition/*.npz, composition-gains/*.npz) to
GATE_TOLERANCE. Descriptive analysis: no decision rule. The MAE on each variant is
the pooled MAE over the ten noise realisations (A, C to F) or the noiseless
spectrum and the noise realisations as in the released variants; the phantom MAE
of each checkpoint is taken from the seed replication and the gain-adjusted
training. Run on the CPU with TF_NUM_INTRAOP_THREADS=4, TF_NUM_INTEROP_THREADS=2,
OPENBLAS_NUM_THREADS=2, CUDA_VISIBLE_DEVICES=-1. Subcommands: ``plan`` and
``evaluate``; writes protocol.json, metrics.csv, results.json and predictions.npz
(``id``, ``truth`` and the raw predictions ``<network>_<regime>_<seed>_<variant>``
of every checkpoint on every variant, noiseless spectrum first and then the ten
noise realisations, NaN where a variant has no noiseless spectrum, as in the
released variant files).
"""

import argparse
import csv
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "etc"))
PG = CODE / "data/sim2real/paper-sim2real"
REGISTRY = CODE / "data/model-dist/paper-model-registry/model_registry.json"
ALTERNATIVES = CODE / "data/model-dist/paper-model-registry/alternative_checkpoints.json"
SEED_PREDICTIONS = PG / "seed-replication/predictions.npz"
GAIN_ADJUSTED = PG / "gain-adjusted-training"
GAINS_RELEASED = PG / "composition-gains"
MODELS = ("YAE", "CNN", "FCNN", "QNet", "QNet-basis")
SEEDS = (20261127, 20261128, 20261129, 20261130)
GAIN_SEEDS = (20261127, 20261128, 20261129)
VARIANTS = ("A-baseline", "B-linewidth", "C-noise", "D-linewidth-noise", "E-gains", "F-linewidth-noise-gains")
GATE_TOLERANCE = 1e-6


def _sha256(path):
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def _sources():
  sources = {"etc/alternative_variants.py": _sha256(Path(__file__))}
  for name in ("composition_matched.py", "composition_matched_decomposition.py", "composition_matched_gains.py"):
    sources["etc/" + name] = _sha256(CODE / "etc" / name)
  for path in (
    REGISTRY,
    ALTERNATIVES,
    SEED_PREDICTIONS,
    GAIN_ADJUSTED / "predictions.npz",
    GAIN_ADJUSTED / "protocol.json",
  ):
    sources[str(path.relative_to(CODE))] = _sha256(path)
  return sources


def plan(out):
  """Write the design and the input hashes to a new directory."""
  if out.exists():
    raise ValueError("use a new output directory")
  protocol = {
    "status": "planned",
    "variants": list(VARIANTS),
    "checkpoints": {
      "fixed": "released and seeds " + ", ".join(map(str, SEEDS)),
      "augmented": "released and seeds " + ", ".join(map(str, SEEDS)),
      "gain-adjusted": "FCNN adjusted-A and adjusted-B, seeds " + ", ".join(map(str, GAIN_SEEDS)) + ", own fold",
    },
    "gate": "released fixed checkpoints reproduce composition-decomposition and composition-gains predictions",
    "analysis": "descriptive: MAE per variant and checkpoint; change from A; share of the phantom gap",
    "source_sha256": _sources(),
  }
  out.mkdir(parents=True)
  (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
  print("planned")


def _checkpoints():
  registry = {(e["paper_name"], e["regime"]): e for e in json.loads(REGISTRY.read_text())["instances"]}
  alternatives = json.loads(ALTERNATIVES.read_text())["checkpoints"]
  found = []
  for m in MODELS:
    for regime in ("fixed", "augmented"):
      e = registry[m, regime]
      found.append((m, regime, 0, e["checkpoint_path"], e["checkpoint_sha256"]))
      for seed in SEEDS:
        (a,) = [
          a
          for a in alternatives
          if a["paper_name"] == m and a["regime"] == regime and a["variant"] == "training-seed" and a["seed"] == seed
        ]
        found.append((m, regime, seed, a["checkpoint_path"], a["checkpoint_sha256"]))
  for arm in ("adjusted-A", "adjusted-B"):
    for seed in GAIN_SEEDS:
      (a,) = [a for a in alternatives if a["variant"] == "gain-" + arm and a["seed"] == seed]
      found.append(("FCNN", arm, seed, a["checkpoint_path"], a["checkpoint_sha256"]))
  for *key, path, digest in found:
    if _sha256(CODE / path) != digest:
      raise ValueError(f"checkpoint changed: {key}")
  return [(m, r, s, (CODE / p).parent) for m, r, s, p, _ in found]


def evaluate(out):
  """Rebuild the variants, gate on the released predictions and score all checkpoints."""
  protocol = json.loads((out / "protocol.json").read_text())
  if protocol["source_sha256"] != _sources():
    raise ValueError("sources changed since the plan")
  import composition_matched_decomposition as dm
  import composition_matched_gains as cg
  import tensorflow as tf

  from mrsnet.cfg import Cfg

  cm = dm.CM
  dm._runtime(False)
  tf.keras.utils.set_random_seed(cm.INFERENCE_SEED)
  entries, sources = dm._registry(CODE)
  ids, truth, _ = cm._released_labels(CODE, entries)
  datasets, _, lw_matched, _, _ = dm.prepare(CODE, ids, truth, entries, sources)
  Cfg.val.update(predict_batch_size=cm.BATCH_SIZE)
  with np.load(CODE / dm.DEFAULT_OUT / "D-linewidth-noise.npz", allow_pickle=False) as z:
    sigmas = z["noise_sigma"]
  bases = {lw: dm._basis(CODE, lw, sources) for lw in sorted({dm.BASELINE_LINEWIDTH, *lw_matched})}
  gains = cg._spectrum_gains(CODE, ids, sources)
  scaled = truth * gains
  two = dm._clean(bases, [dm.BASELINE_LINEWIDTH] * len(ids), ids, scaled)
  matched = dm._clean(bases, lw_matched, ids, scaled)
  datasets["E-gains"] = [two, *[dm._control_noise(two, s) for s in cm.NOISE_SEEDS]]
  datasets["F-linewidth-noise-gains"] = [None, *[dm._fixed_noise(matched, sigmas, s) for s in cm.NOISE_SEEDS]]
  released = {}
  for variant in VARIANTS:
    folder = CODE / (dm.DEFAULT_OUT if variant[0] in "ABCD" else GAINS_RELEASED.relative_to(CODE))
    with np.load(folder / (variant + ".npz"), allow_pickle=False) as z:
      if z["id"].tolist() != list(ids):
        raise ValueError("released variant spectra differ: " + variant)
      released[variant] = {a: z["prediction_raw_" + a] for a in MODELS}
  gain_protocol = json.loads((GAIN_ADJUSTED / "protocol.json").read_text())
  manifest = {
    r["spectrum_id"]: r["experiment_id"] for r in json.loads((PG / "benchmark_manifest.json").read_text())["records"]
  }
  fold = np.asarray(["A" if manifest[s] in gain_protocol["folds"]["A"] else "B" for s in ids])
  with np.load(SEED_PREDICTIONS, allow_pickle=False) as z:
    order = [z["id"].tolist().index(s) for s in ids]
    phantom = {k: z[k][order] for k in z.files if k.startswith("phantom_")}
  with np.load(GAIN_ADJUSTED / "predictions.npz", allow_pickle=False) as z:
    order = [z["id"].tolist().index(s) for s in ids]
    for arm in ("adjusted-A", "adjusted-B"):
      for seed in GAIN_SEEDS:
        phantom[f"phantom_FCNN_{arm}_{seed}"] = z[f"{arm}_{seed}"][order]
  rows, gate, raw = [], {}, {}
  for alias, regime, seed, folder in _checkpoints():
    module, classname = cm.MODELS[alias]
    model = getattr(importlib.import_module("mrsnet." + module), classname).load(str(folder))
    mask = np.ones(len(ids), bool) if not regime.startswith("adjusted") else fold == regime[-1]
    for variant in VARIANTS:
      labels = truth if variant[0] in "ABCD" else scaled / scaled.max(axis=1, keepdims=True)
      preds = np.asarray(
        [
          np.full((len(ids), 5), np.nan)
          if ds is None
          else cm._predict(model, dm._export(ds, model.acquisitions, model.datatype, labels), ids)
          for ds in datasets[variant]
        ]
      )
      raw[f"{alias}_{regime}_{seed}_{variant}"] = preds
      if regime == "fixed" and seed == 0:
        ref = released[variant][alias]
        both = ~np.isnan(ref)
        gate[f"{alias}/{variant}"] = float(np.abs(preds[both] - ref[both]).max())
        if gate[f"{alias}/{variant}"] > GATE_TOLERANCE:
          raise ValueError(f"gate failed: {alias} {variant} {gate[f'{alias}/{variant}']}")
      noisy = preds[1:][:, mask]
      values = cm._means(noisy.reshape(-1, 5), np.tile(truth[mask], (noisy.shape[0], 1)))
      rows += [
        {"model": alias, "regime": regime, "seed": seed, "set": variant, "metabolite": k, "mae": float(v)}
        for k, v in zip((*cm.METABOLITES, "Overall"), values, strict=True)
      ]
    p = phantom[f"phantom_{alias}_{regime}_{seed}"][mask]
    values = cm._means(p, truth[mask])
    rows += [
      {"model": alias, "regime": regime, "seed": seed, "set": "phantom", "metabolite": k, "mae": float(v)}
      for k, v in zip((*cm.METABOLITES, "Overall"), values, strict=True)
    ]
    print(alias, regime, seed, "done", flush=True)
    del model
    tf.keras.backend.clear_session()
  with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  mae = {(r["model"], r["regime"], r["seed"], r["set"], r["metabolite"]): r["mae"] for r in rows}
  summary = {}
  for alias, regime, seed, _ in _checkpoints():
    for k in ("GABA", "Overall"):
      a, ph = mae[alias, regime, seed, "A-baseline", k], mae[alias, regime, seed, "phantom", k]
      summary[f"{alias}/{regime}/{seed}/{k}"] = {
        v: {
          "mae": mae[alias, regime, seed, v, k],
          "change": mae[alias, regime, seed, v, k] - a,
          "gap_share": (mae[alias, regime, seed, v, k] - a) / (ph - a),
        }
        for v in VARIANTS
      } | {"phantom": ph}
  result = {"gate_max_abs_difference": gate, "gate_tolerance": GATE_TOLERANCE, "summary": summary}
  (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
  np.savez_compressed(out / "predictions.npz", id=np.asarray(ids), truth=truth, **raw)
  print("done", len(rows), "rows")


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
