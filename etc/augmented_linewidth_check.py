#!/usr/bin/env python3
#
# augmented_linewidth_check.py - MRSNet - linewidth-augmented models on linewidth-matched simulations
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Score the linewidth-augmented checkpoints on the linewidth-matched composition simulations.

The decomposition (etc/composition_matched_decomposition.py) shows how much of the
phantom gap of the fixed 2 Hz models the matched effective linewidths reproduce
(variant B). The augmented models were trained on 1-10 Hz linewidths. If they
quantify variant B as well as variant A, linewidth no longer costs them
accuracy in simulation, and any phantom gap they keep is not a linewidth effect.

The variants are rebuilt with the decomposition's own code (prepare); before the
augmented checkpoints are scored, the released fixed checkpoints must reproduce
the released A and B predictions (composition-decomposition/*.npz) to
GATE_TOLERANCE. Scored: the released augmented checkpoints and, if present, the
augmented checkpoints of etc/seed_replication.py. Run on the CPU with the
decomposition's thread settings (TF_NUM_INTRAOP_THREADS=4,
TF_NUM_INTEROP_THREADS=2, OPENBLAS_NUM_THREADS=2, CUDA_VISIBLE_DEVICES=-1).
Writes metrics.csv and results.json to a new folder.
"""

import argparse
import csv
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "etc"))
GATE_TOLERANCE = 1e-6
VARIANTS = ("A-baseline", "B-linewidth")
SEED_REPLICATION = CODE / "local/seed-replication"
SEED_MODELS = CODE / "local/seed-replication-models"


def main():
  """Rebuild variants A and B, check the gate and score the augmented checkpoints."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  out = args.out.resolve()
  if out.exists():
    raise SystemExit("use a new output directory")
  import composition_matched_decomposition as dec
  import tensorflow as tf

  from mrsnet.cfg import Cfg

  cm = dec.CM
  dec._runtime(False)
  tf.keras.utils.set_random_seed(cm.INFERENCE_SEED)
  entries, sources = dec._registry(CODE)
  ids, truth, _ = cm._released_labels(CODE, entries)
  datasets, _, lw_matched, _, _ = dec.prepare(CODE, ids, truth, entries, sources)
  Cfg.val.update(predict_batch_size=cm.BATCH_SIZE)
  released = {}
  for name in VARIANTS:
    with np.load(CODE / dec.DEFAULT_OUT / (name + ".npz"), allow_pickle=False) as z:
      if z["id"].tolist() != list(ids):
        raise ValueError("released decomposition spectra differ")
      released[name] = {a: z["prediction_raw_" + a] for a in cm.MODELS}
  registry = json.loads((CODE / dec.REGISTRY).read_text())["instances"]
  augmented = {e["paper_name"]: e for e in registry if e["regime"] == "augmented" and e["paper_name"] in cm.MODELS}
  checkpoints = []
  for alias in cm.MODELS:
    checkpoints.append((alias, "fixed", 0, cm._child(CODE, entries[alias]["checkpoint_path"]).parent))
    checkpoints.append((alias, "augmented", 0, cm._child(CODE, augmented[alias]["checkpoint_path"]).parent))
    for record in sorted((SEED_REPLICATION / "training").glob(f"{alias}-augmented-*.json")):
      r = json.loads(record.read_text())
      checkpoints.append((alias, "augmented", r["seed"], SEED_MODELS / r["folder"]))
  rows, gate = [], {}
  for alias, regime, seed, folder in checkpoints:
    module, classname = cm.MODELS[alias]
    model = getattr(importlib.import_module("mrsnet." + module), classname).load(str(folder))
    for variant in VARIANTS:
      preds = np.asarray(
        [
          cm._predict(model, dec._export(ds, model.acquisitions, model.datatype, truth), ids)
          for ds in datasets[variant]
        ]
      )
      if regime == "fixed":
        gate[f"{alias}/{variant}"] = float(np.abs(preds - released[variant][alias]).max())
        if gate[f"{alias}/{variant}"] > GATE_TOLERANCE:
          raise ValueError(f"gate failed: {alias} {variant} {gate[f'{alias}/{variant}']}")
      values = cm._means(preds[1:], np.tile(truth, (len(datasets[variant]) - 1, 1)))
      rows += [
        {"model": alias, "regime": regime, "seed": seed, "variant": variant, "metabolite": m, "mae": float(v)}
        for m, v in zip((*cm.METABOLITES, "Overall"), values, strict=True)
      ]
    print(alias, regime, seed, "done", flush=True)
    del model
    tf.keras.backend.clear_session()
  out.mkdir(parents=True)
  with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  mae = {(r["model"], r["regime"], r["seed"], r["variant"], r["metabolite"]): r["mae"] for r in rows}
  summary = {}
  for alias, regime, seed, _ in checkpoints:
    for k in ("GABA", "Overall"):
      a, b = mae[alias, regime, seed, "A-baseline", k], mae[alias, regime, seed, "B-linewidth", k]
      summary[f"{alias}/{regime}/{seed}/{k}"] = {"A": a, "B": b, "B_minus_A": b - a}
  result = {
    "gate_max_abs_difference": gate,
    "gate_tolerance": GATE_TOLERANCE,
    "basis_linewidths_used": sorted(set(lw_matched)),
    "summary": summary,
    "packages": {"tensorflow": tf.__version__, "numpy": np.__version__},
    "threads": {k: os.environ.get(k) for k in dec.THREADS},
  }
  (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
  for key, v in summary.items():
    print(f"{key:40s} A {v['A']:.4f} B {v['B']:.4f} B-A {v['B_minus_A']:+.4f}")


if __name__ == "__main__":
  main()
