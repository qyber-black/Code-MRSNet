#!/usr/bin/env python3
#
# gain_adjusted_training.py - MRSNet - retraining with cross-fitted metabolite gains
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Retrain FCNN on simulated spectra adjusted by metabolite gains from held-out phantoms.

The metabolite gain fit (etc/metabolite_gain_fit.py) estimates, per acquisition
series, one OFF signal gain per metabolite relative to NAA between the simulated
basis and the phantom spectra. This script tests whether training on simulated
data that carries such gains lowers the phantom error, without using the
evaluated phantoms to set the gains (two-fold cross-fitting):

* The ten experiments are split into two fixed folds (FOLDS, alternating in
  experiment order, chosen before any training). The gains for fold X are the
  median, over the experiments of the other fold, of each experiment's mean
  series gain; only Cr, GABA and Glu are adjusted (the recovery check recovers
  them; Gln and NAA keep gain one).
* A metabolite gain g scales its basis signal; a spectrum simulated with
  concentrations c then corresponds to true concentrations c / g. Training on
  gain-adjusted spectra is therefore the released training set with the
  targets c / g (sum-normalised as before); the spectra are unchanged.
* Arms: control (g = 1), adjusted-A (gains from fold B, evaluated on fold A)
  and adjusted-B (gains from fold A, evaluated on fold B), each trained with
  the three seeds SEEDS. Training uses the released FCNN configuration
  (etc/run_final.json: fcnn_default, real OFF/ON, sum targets, batch 16, up to
  2000 epochs, no validation split, early stopping on the training loss).
* Each adjusted seed contributes one cross-fitted prediction set: adjusted-A
  on fold A and adjusted-B on fold B. Phantom MAEs use independent maximum
  normalisation over all 144 spectra, as in the paper.
* Decision rule, fixed before training: the adjustment lowers phantom GABA MAE
  if the exact one-sided permutation test of the three adjusted against the
  three control seed MAEs gives p <= 0.05 (all adjusted below all control,
  the smallest attainable p = 1/20). Other outcomes are descriptive.

Subcommands: ``plan`` writes the design and gains (new directory), ``train``
trains one arm and seed (GPU), ``evaluate`` runs CPU inference on the saved
phantom inputs after a gate that reproduces the released FCNN phantom
predictions of the composition-matched control.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
PG = CODE / "data/sim2real/paper-sim2real"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
NAMES = ("creatine", "gaba", "glutamine", "glutamate", "n-acetylaspartate")
ADJUSTED = ("Cr", "GABA", "Glu")
FOLDS = {
  "A": ("E1", "E3", "E6", "E8", "E11"),
  "B": ("E2", "E4", "E7", "E9", "E14"),
}
SEEDS = (20261127, 20261128, 20261129)
ARMS = ("control", "adjusted-A", "adjusted-B")
MODEL = "fcnn_default"
ACQUISITIONS = ["edit_off", "edit_on"]
DATATYPE = ["real"]
NORM = "sum"
EPOCHS = 2000
BATCH_SIZE = 16
DATASET = Path(
  "data/sim-spectra-megapress/fid-a-2d_2000_4096/siemens/123.23/2.0/"
  "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/100000-1"
)
REGISTRY = CODE / "data/model-dist/paper-model-registry/model_registry.json"
CONTROL = PG / "composition-matched/FCNN-phantom-runtime-control.npz"
GATE_TOLERANCE = 1e-6
ALPHA = 0.05


def _sha256(path):
  digest = hashlib.sha256()
  with open(path, "rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def _fcnn_entry():
  entries = [
    e
    for e in json.loads(REGISTRY.read_text())["instances"]
    if e["regime"] == "fixed" and e["paper_name"] == "FCNN"
  ]
  if len(entries) != 1:
    raise ValueError("released fixed FCNN not unique")
  return entries[0]


def _records():
  return json.loads((PG / "benchmark_manifest.json").read_text())["records"]


def fold_gains():
  """Return the gain vector for each fold, estimated on the other fold."""
  records = _records()
  experiment = {r["acquisition_series_id"]: r["experiment_id"] for r in records}
  if sorted(set(experiment.values())) != sorted(FOLDS["A"] + FOLDS["B"]):
    raise ValueError("folds do not partition the experiments")
  series = {}
  with (PG / "metabolite-gains/series_gains.csv").open(newline="") as stream:
    for r in csv.DictReader(stream):
      if r["model"] != "OFF" or r["cohort"] != "all" or r["metabolite"] not in ADJUSTED:
        continue
      if r["role"] == "absent":
        continue
      if r["role"] != "free" or not (
        r["optimiser_success"] == "True"
        and r["identifiable"] == "True"
        and r["gain_at_zero"] == "False"
        and r["jackknife_all_success"] == "True"
      ):
        raise ValueError("gain not from a clean fit: " + str(r))
      series.setdefault((experiment[r["series"]], r["metabolite"]), []).append(float(r["gain"]))
  per_experiment = {k: float(np.mean(v)) for k, v in series.items()}
  gains = {}
  for fold, other in (("A", "B"), ("B", "A")):
    vector = []
    for m in METABOLITES:
      if m in ADJUSTED:
        values = [per_experiment[e, m] for e in FOLDS[other] if (e, m) in per_experiment]
        if not values:
          raise ValueError("no gain for " + m)
        vector.append(float(np.median(values)))
      else:
        vector.append(1.0)
    gains[fold] = vector
  return gains, per_experiment


def plan(out):
  """Write the design, the fold gains and the input hashes to a new directory."""
  if out.exists():
    raise ValueError("use a new output directory")
  gains, per_experiment = fold_gains()
  dataset = CODE / DATASET
  sources = {
    "etc/gain_adjusted_training.py": _sha256(Path(__file__)),
    "data/sim2real/paper-sim2real/metabolite-gains/series_gains.csv": _sha256(
      PG / "metabolite-gains/series_gains.csv"
    ),
    "data/sim2real/paper-sim2real/benchmark_manifest.json": _sha256(PG / "benchmark_manifest.json"),
    str(REGISTRY.relative_to(CODE)): _sha256(REGISTRY),
    str(CONTROL.relative_to(CODE)): _sha256(CONTROL),
  }
  for path in sorted(dataset.iterdir()):
    if path.is_file():
      sources[str(path.relative_to(CODE))] = _sha256(path)
  for name in ("dataset.py", "fcnn.py", "train.py", "normalisation.py", "cfg.py", "spectrum.py"):
    sources["mrsnet/" + name] = _sha256(CODE / "mrsnet" / name)
  protocol = {
    "status": "planned",
    "model": MODEL,
    "acquisitions": ACQUISITIONS,
    "datatype": DATATYPE,
    "norm": NORM,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "dataset": str(DATASET),
    "metabolites": list(METABOLITES),
    "adjusted": list(ADJUSTED),
    "folds": {k: list(v) for k, v in FOLDS.items()},
    "gains": gains,
    "gains_definition": (
      "fold X: median over the other fold's experiments of the mean OFF series gain"
      " relative to NAA; Gln and NAA fixed at one"
    ),
    "experiment_gains": {f"{e}/{m}": g for (e, m), g in sorted(per_experiment.items())},
    "relabelling": "targets c / g, sum-normalised; spectra unchanged",
    "arms": list(ARMS),
    "seeds": list(SEEDS),
    "decision": (
      "exact one-sided permutation test of the three cross-fitted adjusted against the"
      f" three control phantom GABA MAEs; improvement if p <= {ALPHA}"
    ),
    "source_sha256": sources,
  }
  out.mkdir(parents=True)
  (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
  print(json.dumps(gains))


def _protocol(out):
  protocol = json.loads((out / "protocol.json").read_text())
  if protocol["source_sha256"]["etc/gain_adjusted_training.py"] != _sha256(Path(__file__)):
    raise ValueError("script changed since the plan")
  return protocol


def train(out, models, arm, seed):
  """Train one FCNN for one arm and seed and record it."""
  protocol = _protocol(out)
  if arm not in ARMS or seed not in SEEDS:
    raise ValueError("unknown arm or seed")
  record_path = out / "training" / f"{arm}-{seed}.json"
  if record_path.exists():
    raise ValueError("already trained: " + str(record_path))
  gains = np.ones(5) if arm == "control" else np.asarray(protocol["gains"][arm[-1]], float)
  sys.path.insert(0, str(CODE))
  from mrsnet.cfg import Cfg

  Cfg.init(str(CODE / "mrsnet.py"))
  import tensorflow as tf

  from mrsnet.dataset import Dataset
  from mrsnet.fcnn import FoundationalCNN
  from mrsnet.normalisation import normalise_concentrations
  from mrsnet.train import NoValidation

  tf.keras.utils.set_random_seed(seed)
  start = time.time()
  dataset = Dataset.load(str(CODE / DATASET))
  model = FoundationalCNN(MODEL, list(METABOLITES), dataset.pulse_sequence, ACQUISITIONS, DATATYPE, NORM)
  d_inp, d_out = dataset.export(
    metabolites=list(METABOLITES),
    norm=NORM,
    acquisitions=ACQUISITIONS,
    datatype=DATATYPE,
    high_ppm=model.high_ppm,
    low_ppm=model.low_ppm,
    n_fft_pts=model.fft_samples,
  )
  name = dataset.name + "_" + DATASET.name
  dataset = None
  target = normalise_concentrations(d_out / gains, "sum", role="target")[0]
  model.seed = seed
  model.shuffle_seed = seed
  trainer = NoValidation()
  trainer.seed, trainer.shuffle_seed = seed, seed
  path_model = models / arm / str(seed)
  trainer.train(
    model,
    [d_inp, target],
    EPOCHS,
    BATCH_SIZE,
    str(path_model),
    train_dataset_name=name,
    image_dpi=Cfg.val["image_dpi"],
    screen_dpi=Cfg.val["screen_dpi"],
  )
  folders = sorted(path_model.rglob("model.keras"))
  if len(folders) != 1:
    raise ValueError("expected one trained checkpoint")
  folder = folders[0].parent
  history = list(csv.reader((folder / "history.csv").open()))
  record = {
    "arm": arm,
    "seed": seed,
    "gains": gains.tolist(),
    "folder": str(folder),
    "checkpoint_sha256": _sha256(folder / "model.keras"),
    "history_rows": len(history),
    "target_mean": target.mean(axis=0).tolist(),
    "runtime_seconds": time.time() - start,
    "packages": {
      "tensorflow": tf.__version__,
      "numpy": np.__version__,
      "keras": importlib.metadata.version("keras"),
    },
    "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
  }
  record_path.parent.mkdir(exist_ok=True)
  record_path.write_text(json.dumps(record, indent=2) + "\n")
  print(json.dumps(record))


def _errors(prediction, truth):
  if not np.isfinite(prediction).all() or (prediction.max(axis=-1) <= 0).any():
    raise ValueError("prediction cannot be maximum-normalised")
  return np.abs(
    prediction / prediction.max(axis=-1, keepdims=True) - truth / truth.max(axis=-1, keepdims=True)
  )


def _permutation_p(adjusted, control):
  """Exact one-sided p for mean(adjusted) < mean(control) over all relabellings."""
  values = np.r_[adjusted, control]
  observed = np.mean(control) - np.mean(adjusted)
  n = len(adjusted)
  stats = [
    np.mean(np.delete(values, list(ix))) - np.mean(values[list(ix)])
    for ix in itertools.combinations(range(len(values)), n)
  ]
  return float(np.mean(np.asarray(stats) >= observed - 1e-15))


def evaluate(out):
  """CPU inference of all trained checkpoints on the saved phantom inputs."""
  protocol = _protocol(out)
  records = {}
  for arm in ARMS:
    for seed in SEEDS:
      path = out / "training" / f"{arm}-{seed}.json"
      if not path.exists():
        raise ValueError("missing training run: " + path.name)
      records[arm, seed] = json.loads(path.read_text())
  os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
  sys.path.insert(0, str(CODE))
  sys.path.insert(0, str(CODE / "etc"))
  from mrsnet.cfg import Cfg

  Cfg.init(str(CODE / "mrsnet.py"))
  import composition_matched as cm
  import tensorflow as tf

  from mrsnet.fcnn import FoundationalCNN

  tf.keras.utils.set_random_seed(cm.INFERENCE_SEED)
  Cfg.val.update(predict_batch_size=cm.BATCH_SIZE)
  entry = _fcnn_entry()
  phantom = CODE / entry["phantom_result"].removeprefix("code/")
  with np.load(phantom / "inputs.npz", allow_pickle=False) as z:
    ids, values = z["id"].tolist(), z["input"]
  expected = {
    r["spectrum_id"]: np.asarray([r["concentrations_mM"].get(m, 0) for m in NAMES], float) for r in _records()
  }
  if len(ids) != 144 or set(ids) != set(expected):
    raise ValueError("phantom identities differ from the manifest")
  truth = np.asarray([expected[s] / expected[s].max() for s in ids])
  experiment = np.asarray([{r["spectrum_id"]: r["experiment_id"] for r in _records()}[s] for s in ids])
  fold = np.where(np.isin(experiment, FOLDS["A"]), "A", "B")
  if not np.isin(experiment[fold == "B"], FOLDS["B"]).all():
    raise ValueError("fold assignment incomplete")
  # Gate: the released FCNN through this path reproduces the control's CPU predictions.
  if _sha256(CODE / entry["checkpoint_path"]) != entry["checkpoint_sha256"]:
    raise ValueError("released FCNN checkpoint changed")
  released = cm._predict(FoundationalCNN.load(str((CODE / entry["checkpoint_path"]).parent)), values, ids)
  with np.load(CONTROL, allow_pickle=False) as z:
    index = {s: i for i, s in enumerate(z["id"].tolist())}
    control_prediction = z["prediction_raw"][[index[s] for s in ids]]
  gate = float(np.abs(released - control_prediction).max())
  if gate > GATE_TOLERANCE:
    raise ValueError(f"gate failed: released FCNN differs from the control by {gate}")
  predictions = {"released": released}
  for (arm, seed), record in records.items():
    folder = Path(record["folder"])
    if _sha256(folder / "model.keras") != record["checkpoint_sha256"]:
      raise ValueError("trained checkpoint changed: " + str(folder))
    predictions[f"{arm}/{seed}"] = cm._predict(FoundationalCNN.load(str(folder)), values, ids)
  gains = {k: np.asarray(v, float) for k, v in protocol["gains"].items()}
  per_spectrum_gain = np.asarray([gains[f] for f in fold])
  sets = {}
  for seed in SEEDS:
    sets["control", seed] = predictions[f"control/{seed}"]
    sets["adjusted", seed] = np.where(
      (fold == "A")[:, None], predictions[f"adjusted-A/{seed}"], predictions[f"adjusted-B/{seed}"]
    )
    sets["control-corrected", seed] = predictions[f"control/{seed}"] / per_spectrum_gain
  sets["released", 0] = released
  sets["released-corrected", 0] = released / per_spectrum_gain
  rows = []
  mae = {}
  for (kind, seed), prediction in sets.items():
    err = _errors(prediction, truth)
    for scope, mask in (("all", np.ones(len(ids), bool)), ("A", fold == "A"), ("B", fold == "B")):
      for j, m in enumerate((*METABOLITES, "Overall")):
        value = float(err[mask].mean() if m == "Overall" else err[mask, j].mean())
        mae[kind, seed, scope, m] = value
        rows.append({"set": kind, "seed": seed, "fold": scope, "metabolite": m, "mae": value})
  with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["set", "seed", "fold", "metabolite", "mae"])
    writer.writeheader()
    writer.writerows(rows)
  tests = {}
  for m in (*METABOLITES, "Overall"):
    adjusted = [mae["adjusted", s, "all", m] for s in SEEDS]
    control = [mae["control", s, "all", m] for s in SEEDS]
    tests[m] = {
      "adjusted": adjusted,
      "control": control,
      "difference_of_means": float(np.mean(adjusted) - np.mean(control)),
      "p_one_sided": _permutation_p(adjusted, control),
    }
  np.savez_compressed(
    out / "predictions.npz",
    id=np.asarray(ids),
    truth=truth,
    fold=fold,
    **{k.replace("/", "_"): v for k, v in predictions.items()},
  )
  result = {
    "gate_max_abs_difference": gate,
    "gate_tolerance": GATE_TOLERANCE,
    "tests": tests,
    "decision_gaba_improved": tests["GABA"]["p_one_sided"] <= ALPHA,
    "packages": {"tensorflow": tf.__version__, "numpy": np.__version__},
  }
  (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))


def main():
  """Parse the subcommand and run it."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  # Without required=: the venv carries an old argparse backport that lacks it.
  sub = parser.add_subparsers(dest="command")
  p = sub.add_parser("plan")
  p.add_argument("--out", type=Path, required=True)
  p = sub.add_parser("train")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--models", type=Path, required=True)
  p.add_argument("--arm", choices=ARMS, required=True)
  p.add_argument("--seed", type=int, choices=SEEDS, required=True)
  p = sub.add_parser("evaluate")
  p.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.command is None:
    parser.error("a subcommand is required")
  if args.command == "plan":
    plan(args.out.resolve())
  elif args.command == "train":
    train(args.out.resolve(), args.models.resolve(), args.arm, args.seed)
  else:
    evaluate(args.out.resolve())


if __name__ == "__main__":
  main()
