#!/usr/bin/env python3
#
# phantom_finetune.py - MRSNet - leave-one-experiment-out fine-tuning on phantom spectra
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Fine-tune simulation-trained networks on phantom spectra of other experiments.

The sim2real paper attributes the phantom error to the simulated training data
rather than to the architectures. If that holds, the same networks trained on
spectra that are representative of the phantoms should do better on phantoms they
have not seen. This script fine-tunes the fixed-linewidth FCNN and CNN on the
phantom spectra of nine of the ten experiments and scores them on the tenth.

* Networks: FCNN and CNN (real OFF and ON inputs, MSE loss); each starts from its
  released fixed-linewidth checkpoint and from the four seed replicates of
  etc/seed_replication.py (data/model-dist, alternative_checkpoints.json).
* Folds: the ten experiments of the benchmark manifest, each held out once; all
  spectra of the other nine experiments form the training set.
* Fine-tuning: all layers, Adam (learning rate LEARNING_RATE, the mrsnet beta and
  epsilon settings), batch size BATCH_SIZE, EPOCHS epochs, MSE on sum-normalised
  preparation labels (the training-target normalisation of both networks), no
  early stopping or validation split; seed FINETUNE_SEED + fold index.
* Outcome: the held-out phantom predictions, independent maximum normalisation;
  every spectrum is predicted once, by the fold that holds out its experiment.
* Decision rule, fixed before training: fine-tuning lowers the phantom GABA MAE if
  the exact one-sided Wilcoxon signed-rank test over the ten experiments of the
  experiment-mean GABA MAE reduction (starting checkpoint minus fine-tuned),
  averaged over checkpoints and both networks, gives p <= ALPHA. Descriptive: the
  per-network results, the other metabolites and the overall MAE, the GABA
  tracking slope, the share of the composition-matched gap that is closed, and
  the leave-one-experiment-out design constant (the median composition of the
  other nine experiments).

Subcommands: ``plan`` (new directory), ``train`` (one network, checkpoint and
fold; CPU or GPU), ``evaluate`` (CPU). Writes protocol.json, runs/*.npz and
runs/*.json, then metrics.csv and results.json.
"""

import argparse
import copy
import csv
import hashlib
import importlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
PG = CODE / "data/sim2real/paper-sim2real"
REGISTRY = CODE / "data/model-dist/paper-model-registry/model_registry.json"
ALTERNATIVES = CODE / "data/model-dist/paper-model-registry/alternative_checkpoints.json"
SEED_RESULTS = PG / "seed-replication/results.json"
SEED_PREDICTIONS = PG / "seed-replication/predictions.npz"
MANIFEST = PG / "benchmark_manifest.json"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
OUTCOMES = (*METABOLITES, "Overall")
MODELS = ("FCNN", "CNN")
SEEDS = (0, 20261127, 20261128, 20261129, 20261130)
LEARNING_RATE = 1e-5
BATCH_SIZE = 16
EPOCHS = 100
FINETUNE_SEED = 20261210
ALPHA = 0.05
# Start predictions must reproduce the seed-replication phantom predictions (CPU). A GPU run
# predicts under the mrsnet float16 mixed-precision policy, which moves predictions by about
# 1e-4; distinct checkpoints differ by more than 3e-2, so 1e-3 still identifies the checkpoint.
GATE = {"cpu": 1e-6, "gpu": 1e-3}
MODULES = ("cfg.py", "cnn.py", "fcnn.py", "normalisation.py", "spectrum.py", "dataset.py", "train.py")


def _sha256(path):
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def _sources():
  sources = {"etc/phantom_finetune.py": _sha256(Path(__file__))}
  sources["etc/composition_matched.py"] = _sha256(CODE / "etc/composition_matched.py")
  for name in MODULES:
    sources["mrsnet/" + name] = _sha256(CODE / "mrsnet" / name)
  for path in (REGISTRY, ALTERNATIVES, SEED_RESULTS, SEED_PREDICTIONS, MANIFEST):
    sources[str(path.relative_to(CODE))] = _sha256(path)
  return sources


def _experiments():
  records = json.loads(MANIFEST.read_text())["records"]
  return sorted({r["experiment_id"] for r in records}), {r["spectrum_id"]: r["experiment_id"] for r in records}


def plan(out):
  """Write the design and the input hashes to a new directory."""
  if out.exists():
    raise ValueError("use a new output directory")
  experiments, _ = _experiments()
  protocol = {
    "status": "planned",
    "models": list(MODELS),
    "start_checkpoints": [str(s) for s in SEEDS],
    "folds": experiments,
    "finetune": {
      "learning_rate": LEARNING_RATE,
      "batch_size": BATCH_SIZE,
      "epochs": EPOCHS,
      "loss": "mse",
      "targets": "sum-normalised preparation labels",
      "layers": "all",
      "seed": f"{FINETUNE_SEED} + fold index",
    },
    "decision": "exact one-sided Wilcoxon signed-rank test over the ten experiments of the experiment-mean GABA MAE"
    f" reduction (start minus fine-tuned) averaged over checkpoints and networks; lowered if p <= {ALPHA}",
    "source_sha256": _sources(),
  }
  out.mkdir(parents=True)
  (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
  print("planned", len(MODELS) * len(SEEDS) * len(experiments), "runs")


def _protocol(out):
  protocol = json.loads((out / "protocol.json").read_text())
  for relative, digest in protocol["source_sha256"].items():
    path = Path(__file__) if relative == "etc/phantom_finetune.py" else CODE / relative
    if _sha256(path) != digest:
      raise ValueError("source changed since the plan: " + relative)
  return protocol


def _folder(model, seed):
  if seed == 0:
    (e,) = [
      e for e in json.loads(REGISTRY.read_text())["instances"] if e["paper_name"] == model and e["regime"] == "fixed"
    ]
  else:
    (e,) = [
      a
      for a in json.loads(ALTERNATIVES.read_text())["checkpoints"]
      if a["paper_name"] == model and a["regime"] == "fixed" and a["variant"] == "training-seed" and a["seed"] == seed
    ]
  folder = (CODE / e["checkpoint_path"]).parent
  if _sha256(folder / "model.keras") != e["checkpoint_sha256"]:
    raise ValueError(f"checkpoint changed: {model}/{seed}")
  return folder


def _setup():
  os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
  sys.path.insert(0, str(CODE))
  sys.path.insert(0, str(CODE / "etc"))
  from mrsnet.cfg import Cfg

  Cfg.init(str(CODE / "mrsnet.py"))
  import composition_matched as cm

  Cfg.val.update(copy.deepcopy(cm.PREPROCESSING))
  Cfg.val.update(path_root=str(CODE), predict_batch_size=cm.BATCH_SIZE)
  return Cfg, cm


def _phantoms(cm):
  registry = {(e["paper_name"], e["regime"]): e for e in json.loads(REGISTRY.read_text())["instances"]}
  ids, truth, _ = cm._released_labels(CODE, {m: registry[m, "fixed"] for m in cm.MODELS})
  folder = CODE / registry["FCNN", "fixed"]["phantom_result"].removeprefix("code/")
  with np.load(folder / "inputs.npz", allow_pickle=False) as z:
    values = z["input"][[z["id"].tolist().index(s) for s in ids]]
  return ids, truth, values


def _tensor(model, values):
  """Return the input tensor and Keras model that the model's predict method uses."""
  import tensorflow as tf

  from mrsnet.train import reshape_spectra_data

  x = tf.convert_to_tensor(values, dtype=tf.float32)
  if hasattr(model, "fcnn_arch"):
    return model._convert_to_2channel(reshape_spectra_data(x, add_channel_dim=False)), model.fcnn_arch
  return reshape_spectra_data(x, add_channel_dim=True), model.cnn_arch


def train(out, model_name, seed, fold):
  """Fine-tune one start checkpoint with one experiment held out; save the held-out predictions."""
  protocol = _protocol(out)
  if model_name not in MODELS or seed not in SEEDS or fold not in protocol["folds"]:
    raise ValueError("run not in the protocol")
  run = out / "runs" / f"{model_name}-{seed}-{fold}"
  if run.with_suffix(".json").exists():
    raise ValueError("run exists: " + run.name)
  cfg, cm = _setup()
  import keras
  import tensorflow as tf

  _, experiment_of = _experiments()
  ids, truth, values = _phantoms(cm)
  held = np.asarray([experiment_of[s] == fold for s in ids])
  tf.keras.utils.set_random_seed(FINETUNE_SEED + protocol["folds"].index(fold))
  module, classname = cm.MODELS[model_name]
  model = getattr(importlib.import_module("mrsnet." + module), classname).load(str(_folder(model_name, seed)))
  start = cm._predict(model, values[held], [s for s, h in zip(ids, held, strict=True) if h])
  x, arch = _tensor(model, values[~held])
  y = truth[~held] / truth[~held].sum(axis=1, keepdims=True)
  arch.compile(
    loss="mse",
    optimizer=keras.optimizers.Adam(
      learning_rate=LEARNING_RATE, beta_1=cfg.val["beta1"], beta_2=cfg.val["beta2"], epsilon=cfg.val["epsilon"]
    ),
  )
  t0 = time.time()
  history = arch.fit(x, tf.convert_to_tensor(y, dtype=tf.float32), batch_size=BATCH_SIZE, epochs=EPOCHS, verbose=0)
  finetuned = cm._predict(model, values[held], [s for s, h in zip(ids, held, strict=True) if h])
  run.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    run.with_suffix(".npz"),
    id=np.asarray([s for s, h in zip(ids, held, strict=True) if h]),
    start=start,
    finetuned=finetuned,
  )
  record = {
    "model": model_name,
    "seed": seed,
    "fold": fold,
    "train_spectra": int((~held).sum()),
    "held_out_spectra": int(held.sum()),
    "final_loss": float(history.history["loss"][-1]),
    "first_loss": float(history.history["loss"][0]),
    "runtime_seconds": time.time() - t0,
    "packages": {"tensorflow": tf.__version__, "numpy": np.__version__},
    "devices": [d.name for d in tf.config.list_physical_devices("GPU")],
  }
  run.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
  print(run.name, f"loss {record['first_loss']:.5f} -> {record['final_loss']:.5f}")


def _signed_rank_greater(d):
  from scipy.stats import rankdata

  d = np.asarray(d, float)
  d = d[d != 0]
  if not len(d):
    return 1.0
  ranks = rankdata(np.abs(d))
  observed = ranks[d > 0].sum()
  null = np.array(list(itertools.product((0, 1), repeat=len(d)))) @ ranks
  return float(np.mean(null >= observed - 1e-12))


def _errors(prediction, truth):
  return np.abs(prediction / prediction.max(axis=1, keepdims=True) - truth / truth.max(axis=1, keepdims=True))


def evaluate(out):
  """Combine the held-out predictions of all runs; metrics, decision and descriptive comparisons."""
  protocol = _protocol(out)
  _, cm = _setup()
  experiments, experiment_of = _experiments()
  ids, truth, _ = _phantoms(cm)
  experiment = np.asarray([experiment_of[s] for s in ids])
  with np.load(SEED_PREDICTIONS, allow_pickle=False) as z:
    seed_ids = z["id"].tolist()
    reference = {k: z[k][[seed_ids.index(s) for s in ids]] for k in z.files if k.startswith("phantom_")}
  sets, gate = {}, {}
  for m in MODELS:
    for seed in SEEDS:
      start, tuned = np.full((len(ids), 5), np.nan), np.full((len(ids), 5), np.nan)
      for fold in protocol["folds"]:
        run = out / "runs" / f"{m}-{seed}-{fold}"
        device = "gpu" if json.loads(run.with_suffix(".json").read_text())["devices"] else "cpu"
        with np.load(run.with_suffix(".npz"), allow_pickle=False) as z:
          ix = [ids.index(s) for s in z["id"].tolist()]
          start[ix], tuned[ix] = z["start"], z["finetuned"]
        difference = float(np.abs(start[ix] - reference[f"phantom_{m}_fixed_{seed}"][ix]).max())
        if difference > GATE[device]:
          raise ValueError(f"start predictions differ from the seed replication: {run.name} {difference}")
        gate[device] = max(gate.get(device, 0.0), difference)
      if np.isnan(start).any() or np.isnan(tuned).any():
        raise ValueError(f"spectra not covered by the folds: {m}/{seed}")
      sets[m, seed, "start"], sets[m, seed, "finetuned"] = start, tuned
  # leave-one-experiment-out design constant
  normalised = truth / truth.max(axis=1, keepdims=True)
  constant = np.empty_like(normalised)
  for e in experiments:
    constant[experiment == e] = np.median(normalised[experiment != e], axis=0)
  rows, means = [], {}
  j = METABOLITES.index("GABA")
  for key, prediction in [*sets.items(), (("constant", 0, "constant"), constant)]:
    err = _errors(prediction, truth)
    for k in OUTCOMES:
      rows.append(
        {
          "model": key[0],
          "seed": key[1],
          "set": key[2],
          "metabolite": k,
          "mae": float(err.mean() if k == "Overall" else err[:, METABOLITES.index(k)].mean()),
        }
      )
    means[key] = np.asarray([err[experiment == e].mean(axis=0) for e in experiments])
  with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["model", "seed", "set", "metabolite", "mae"])
    writer.writeheader()
    writer.writerows(rows)
  mae = {(r["model"], r["seed"], r["set"], r["metabolite"]): r["mae"] for r in rows}
  matched = json.loads(SEED_RESULTS.read_text())["primary"]["summary"]

  def slope(prediction):
    y = prediction / prediction.max(axis=1, keepdims=True)
    return float(np.polyfit(normalised[:, j], y[:, j], 1)[0])

  result = {"gate_max_abs_difference": gate, "gate_tolerance": GATE, "experiments": experiments, "models": {}}
  per_network = []
  for m in MODELS:
    d = np.mean([means[m, s, "start"][:, j] - means[m, s, "finetuned"][:, j] for s in SEEDS], axis=0)
    per_network.append(d)
    entry = {}
    for k in ("GABA", "Overall"):
      for kind in ("start", "finetuned"):
        v = [mae[m, s, kind, k] for s in SEEDS]
        entry[f"{k}_{kind}"] = {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))}
    gap = entry["GABA_start"]["mean"] - matched[f"{m}/fixed/matched-noisy/GABA"]["mean"]
    entry["GABA_gap_closed"] = (entry["GABA_start"]["mean"] - entry["GABA_finetuned"]["mean"]) / gap
    entry["GABA_slope"] = {
      kind: float(np.mean([slope(sets[m, s, kind]) for s in SEEDS])) for kind in ("start", "finetuned")
    }
    entry["GABA_experiment_reduction"] = float(d.mean())
    entry["experiments_lower"] = int(np.sum(d > 0))
    entry["p_one_sided"] = _signed_rank_greater(d)
    result["models"][m] = entry
  d = np.mean(per_network, axis=0)
  result["test"] = {
    "experiment_reduction": d.tolist(),
    "mean_reduction": float(d.mean()),
    "experiments_lower": int(np.sum(d > 0)),
    "p_one_sided": _signed_rank_greater(d),
  }
  result["constant"] = {k: mae["constant", 0, "constant", k] for k in OUTCOMES}
  result["constant"]["GABA_slope"] = slope(constant)
  result["decision_finetuning_lowers_gaba"] = result["test"]["p_one_sided"] <= ALPHA
  (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
  print("decision:", result["decision_finetuning_lowers_gaba"], result["test"]["p_one_sided"])


def main():
  """Parse the arguments and run a subcommand."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = parser.add_subparsers(dest="command")
  for name in ("plan", "evaluate"):
    sub.add_parser(name).add_argument("--out", type=Path, required=True)
  p = sub.add_parser("train")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--model", choices=MODELS, required=True)
  p.add_argument("--seed", type=int, choices=SEEDS, required=True)
  p.add_argument("--fold", required=True)
  args = parser.parse_args()
  if args.command is None:
    parser.error("a command is required")
  if args.command == "train":
    train(args.out.resolve(), args.model, args.seed, args.fold)
  else:
    {"plan": plan, "evaluate": evaluate}[args.command](args.out.resolve())


if __name__ == "__main__":
  main()
