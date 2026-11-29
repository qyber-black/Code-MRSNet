#!/usr/bin/env python3
#
# measured_basis_training.py - MRSNet - FCNN trained on mixtures of a measured basis
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Train FCNN on mixtures of a calibrated measured basis and compare it with FCNN trained on the FID-A basis.

The sim2real paper's networks are trained on 100000 mixtures of the simulated
2 Hz FID-A basis. This script replaces only the basis: the same 100000
concentration vectors (taken from the released FID-A training set), the same
noise model (Dataset.add_noise(1.0, "adc_normal", 0.0, 0.03, 0), seed
NOISE_SEED) and the same FCNN configuration and training path as the fixed
FCNN seeds of etc/seed_replication.py, with the measured single-metabolite
MEGA-PRESS basis su-3tskyra-gels-2022-04-15 (independent single-metabolite gel
phantoms, same Siemens Skyra 3 T) instead of the simulated one.

The measured basis has no documented amplitude calibration between metabolites
(every file is labelled conc 100). Its amplitudes are therefore calibrated to the
FID-A basis before mixing: CALIBRATION holds, per metabolite, the LCModel estimate
with the FID-A OFF basis of the measured OFF spectrum mixed 1:1 with the measured
NAA spectrum, relative to that NAA (fits of the basis spectra only, no phantom
data; paper repository, local/code-mrs-megapress-lcmodel/runs/measured-basis-20261128,
final_summary.json crossfit_pairs_with_NAA fida/off). A mixture with labels c is
simulated as basis.combine(c / CALIBRATION) and keeps the labels c, which is the
same as dividing each measured metabolite spectrum (OFF and ON) by its factor.
The measured lineshapes, editing and session effects are kept; the metabolite
amplitudes relative to NAA are those of the FID-A basis.

* Arms: ``measured`` (this script, seeds SEEDS) against ``fida``, the four fixed
  FCNN seeds of etc/seed_replication.py (same seeds; three reused gain-study
  control checkpoints and one trained there), evaluated through the same path.
* Evaluation (CPU): the 144 phantom spectra (the released fixed FCNN inputs),
  the composition-matched simulations of the FID-A basis (as
  etc/composition_matched.py) and of the measured basis (same compositions and
  noise seeds), independent maximum normalisation.
* Decision rule, fixed before training: training on the measured basis lowers the
  phantom GABA MAE if the exact one-sided permutation test of the four measured
  against the four FID-A seed MAEs gives p <= ALPHA (all measured below all FID-A;
  smallest attainable p = 1/70). Other outcomes (overall and per-metabolite MAE,
  GABA slope, per-experiment errors, matched-simulation errors) are descriptive.

Subcommands: ``plan`` (new directory; hashes the inputs), ``simulate`` (writes the
training set), ``check-data`` (verifies it on a training host), ``train`` (one
seed; GPU), ``evaluate`` (CPU).
"""

import argparse
import copy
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
OUTCOMES = (*METABOLITES, "Overall")
SOURCE = "su-3tskyra-gels-2022-04-15"
BASIS_DIR = CODE / "data/basis-dist" / SOURCE
FIDA_SET = Path(
  "data/sim-spectra-megapress/fid-a-2d_2000_4096/siemens/123.23/2.0/"
  "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/100000-1"
)
CALIBRATION = {
  "Cr": 0.4753246753246753,
  "GABA": 0.655440414507772,
  "Gln": 0.28835978835978837,
  "Glu": 0.6887417218543046,
  "NAA": 1.0,
}
DATASET = Path(
  f"local/measured-basis-calibrated-data/{SOURCE}_2000_4096/siemens/123.23/None/"
  "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/100000-1"
)
SEEDS = (20261127, 20261128, 20261129, 20261130)
NOISE_SEED = 20261201
MODEL = "fcnn_default"
ACQUISITIONS = ["edit_off", "edit_on"]
DATATYPE = ["real"]
NORM = "sum"
EPOCHS = 2000
BATCH_SIZE = 16
ALPHA = 0.05
SEED_REPLICATION = CODE / "local/seed-replication"
SEED_MODELS = CODE / "local/seed-replication-models"
MODULES = ("basis.py", "dataset.py", "spectrum.py", "normalisation.py", "cfg.py", "fcnn.py", "train.py")


def _sha256(path):
  digest = hashlib.sha256()
  with open(path, "rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def _cfg():
  sys.path.insert(0, str(CODE))
  from mrsnet.cfg import Cfg

  Cfg.init(str(CODE / "mrsnet.py"))
  Cfg.val.update(path_basis=str(CODE / "data/basis-dist"), search_basis=[])
  return Cfg


def plan(out):
  """Write the design and the input hashes to a new directory."""
  if out.exists():
    raise ValueError("use a new output directory")
  sources = {"etc/measured_basis_training.py": _sha256(Path(__file__))}
  for name in MODULES:
    sources["mrsnet/" + name] = _sha256(CODE / "mrsnet" / name)
  for path in sorted(BASIS_DIR.glob("SU3T_*.mat")):
    sources[str(path.relative_to(CODE))] = _sha256(path)
  sources[str(FIDA_SET / "info.joblib")] = _sha256(CODE / FIDA_SET / "info.joblib")
  protocol = {
    "status": "planned",
    "basis": SOURCE,
    "calibration": {"factors": CALIBRATION, "rule": "mixtures simulated as basis.combine(c / factor), labels c"},
    "training_set": {
      "concentrations": f"the 100000 vectors of {FIDA_SET}/info.joblib, in order",
      "noise": f"Dataset.add_noise(1.0, 'adc_normal', 0.0, 0.03, 0) after np.random.seed({NOISE_SEED})",
      "path": str(DATASET),
    },
    "model": {
      "name": MODEL,
      "acquisitions": ACQUISITIONS,
      "datatype": DATATYPE,
      "norm": NORM,
      "epochs": EPOCHS,
      "batch_size": BATCH_SIZE,
      "trainer": "NoValidation",
    },
    "seeds": list(SEEDS),
    "comparison": "fixed FCNN seeds of etc/seed_replication.py (same seeds), evaluated through the same path",
    "decision": "exact one-sided permutation test of the four measured against the four FID-A seed phantom GABA"
    f" MAEs; lower if p <= {ALPHA}",
    "source_sha256": sources,
  }
  out.mkdir(parents=True)
  (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
  print("planned")


def _protocol(out):
  protocol = json.loads((out / "protocol.json").read_text())
  for relative, digest in protocol["source_sha256"].items():
    path = Path(__file__) if relative == "etc/measured_basis_training.py" else CODE / relative
    if relative.endswith("info.joblib") and not path.exists():
      continue  # the FID-A training set is needed by simulate only
    if _sha256(path) != digest:
      raise ValueError("source changed since the plan: " + relative)
  return protocol


def _basis(cfg):
  from mrsnet.basis import Basis

  return Basis(list(METABOLITES), SOURCE, "siemens", 123.23, None, "megapress", 2000, 4096).setup(
    cfg.val["path_basis"], []
  )


def _combine(basis, concentrations, id):
  """Mix the measured basis with calibrated amplitudes; return the uncalibrated labels."""
  if list(basis.metabolites) != list(METABOLITES):
    raise ValueError("unexpected basis metabolite order")
  spectra, _ = basis.combine([c / CALIBRATION[m] for c, m in zip(concentrations, METABOLITES, strict=True)], id)
  return spectra, dict(zip(METABOLITES, concentrations, strict=True))


def simulate(out):
  """Write the measured-basis training set (clean and noisy spectra)."""
  protocol = _protocol(out)
  cfg = _cfg()
  import joblib

  from mrsnet.dataset import Dataset

  target = CODE / DATASET
  if target.exists():
    raise ValueError("training set exists: " + str(target))
  info = joblib.load(CODE / FIDA_SET / "info.joblib")
  basis = _basis(cfg)
  ds = Dataset(f"{SOURCE}_2000_4096/siemens/123.23/None/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03")
  ds.metabolites, ds.pulse_sequence = list(METABOLITES), "megapress"
  for count, c in enumerate(info["concentrations"]):
    spectra, conc = _combine(basis, [float(c[m]) for m in METABOLITES], str(count))
    ds.spectra.append(spectra)
    ds.concentrations.append(conc)
  saved = np.asarray([[c[m] for m in METABOLITES] for c in ds.concentrations], float)
  wanted = np.asarray([[c[m] for m in METABOLITES] for c in info["concentrations"]], float)
  if not np.allclose(saved / saved.max(axis=1, keepdims=True), wanted / wanted.max(axis=1, keepdims=True)):
    raise ValueError("combined concentrations differ from the FID-A training set")
  target.mkdir(parents=True)
  ds.save(str(target.parent), folder=str(target))
  np.random.seed(NOISE_SEED)
  ds.add_noise(1.0, "adc_normal", 0.0, 0.03, 0)
  ds.save(str(target.parent), folder=str(target), spectra_only=True)
  hashes = {str((target / f).relative_to(CODE)): _sha256(target / f) for f in sorted(os.listdir(target))}
  (out / "training_set_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
  print("wrote", len(ds.spectra), "spectra;", protocol["status"])


def check_data(out):
  """Verify the training set on this host against the hashes written by simulate."""
  _protocol(out)
  for relative, digest in json.loads((out / "training_set_sha256.json").read_text()).items():
    if _sha256(CODE / relative) != digest:
      raise ValueError("training file differs: " + relative)
  print("training set verified")


def train(out, models, seed):
  """Train one FCNN on the measured-basis training set and record it."""
  _protocol(out)
  if seed not in SEEDS:
    raise ValueError("not a seed of this design")
  record_path = out / "training" / f"measured-{seed}.json"
  if record_path.exists():
    raise ValueError("already trained: " + str(record_path))
  cfg = _cfg()
  import tensorflow as tf

  from mrsnet.dataset import Dataset
  from mrsnet.fcnn import FoundationalCNN
  from mrsnet.train import NoValidation

  tf.keras.utils.set_random_seed(seed)
  start = time.time()
  ds = Dataset.load(str(CODE / DATASET))
  model = FoundationalCNN(MODEL, list(METABOLITES), ds.pulse_sequence, ACQUISITIONS, DATATYPE, NORM)
  d_inp, d_out = ds.export(
    metabolites=list(METABOLITES),
    norm=NORM,
    acquisitions=ACQUISITIONS,
    datatype=DATATYPE,
    high_ppm=model.high_ppm,
    low_ppm=model.low_ppm,
    n_fft_pts=model.fft_samples,
    verbose=0,
  )
  name = ds.name + "_" + DATASET.name
  ds = None
  model.seed = seed
  model.shuffle_seed = seed
  trainer = NoValidation()
  trainer.seed, trainer.shuffle_seed = seed, seed
  path_model = models / "measured" / str(seed)
  trainer.train(
    model,
    [d_inp, d_out],
    EPOCHS,
    BATCH_SIZE,
    str(path_model),
    train_dataset_name=name,
    image_dpi=cfg.val["image_dpi"],
    screen_dpi=cfg.val["screen_dpi"],
  )
  folders = sorted(path_model.rglob("model.keras"))
  if len(folders) != 1:
    raise ValueError("expected one trained checkpoint")
  folder = folders[0].parent
  history = list(csv.reader((folder / "history.csv").open()))
  record = {
    "arm": "measured",
    "seed": seed,
    "folder": str(folder.relative_to(models)),
    "checkpoint_sha256": _sha256(folder / "model.keras"),
    "history_rows": len(history),
    "runtime_seconds": time.time() - start,
    "packages": {"tensorflow": tf.__version__, "numpy": np.__version__, "keras": importlib.metadata.version("keras")},
    "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
    "mixed_precision_policy": str(tf.keras.mixed_precision.global_policy().name),
    "host": os.uname().nodename,
  }
  record_path.parent.mkdir(exist_ok=True)
  record_path.write_text(json.dumps(record, indent=2) + "\n")
  print(json.dumps(record))


def _errors(prediction, truth):
  if not np.isfinite(prediction).all() or (prediction.max(axis=-1) <= 0).any():
    raise ValueError("prediction cannot be maximum-normalised")
  return np.abs(prediction / prediction.max(axis=-1, keepdims=True) - truth / truth.max(axis=-1, keepdims=True))


def _maes(prediction, truth):
  err = _errors(np.asarray(prediction).reshape(-1, 5), np.asarray(truth).reshape(-1, 5))
  return dict(zip(OUTCOMES, [*err.mean(axis=0), err.mean()], strict=True))


def _exact_p(lower, higher):
  """Exact one-sided p for mean(lower) < mean(higher)."""
  values = np.r_[lower, higher]
  observed = np.mean(higher) - np.mean(lower)
  n = len(lower)
  stats = [
    np.mean(np.delete(values, list(ix))) - np.mean(values[list(ix)])
    for ix in itertools.combinations(range(len(values)), n)
  ]
  return float(np.mean(np.asarray(stats) >= observed - 1e-15))


def _fida_checkpoints():
  """Return the four fixed FCNN seeds of etc/seed_replication.py."""
  sys.path.insert(0, str(CODE / "etc"))
  import seed_replication as sr

  protocol = json.loads((SEED_REPLICATION / "protocol.json").read_text())
  folders = {}
  for seed in SEEDS:
    if seed in sr.REUSED_SEEDS:
      info = protocol["reused"][f"FCNN/fixed/{seed}"]
      folder, digest = sr.REUSED_MODELS / info["folder"], info["checkpoint_sha256"]
    else:
      record = json.loads((SEED_REPLICATION / "training" / f"FCNN-fixed-{seed}.json").read_text())
      folder, digest = SEED_MODELS / record["folder"], record["checkpoint_sha256"]
    if _sha256(folder / "model.keras") != digest:
      raise ValueError(f"FID-A FCNN checkpoint changed: {seed}")
    folders[seed] = folder
  return folders


def evaluate(out, models):
  """CPU inference of both arms on the phantoms and on both matched simulations; decision test."""
  _protocol(out)
  os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
  cfg = _cfg()
  sys.path.insert(0, str(CODE / "etc"))
  import composition_matched as cm
  import tensorflow as tf

  from mrsnet.basis import Basis
  from mrsnet.dataset import Dataset
  from mrsnet.fcnn import FoundationalCNN

  arms = {"fida": _fida_checkpoints(), "measured": {}}
  for seed in SEEDS:
    record = json.loads((out / "training" / f"measured-{seed}.json").read_text())
    folder = models / record["folder"]
    if _sha256(folder / "model.keras") != record["checkpoint_sha256"]:
      raise ValueError(f"measured checkpoint changed: {seed}")
    arms["measured"][seed] = folder
  tf.keras.utils.set_random_seed(cm.INFERENCE_SEED)
  cfg.val.update(copy.deepcopy(cm.PREPROCESSING))
  cfg.val.update(predict_batch_size=cm.BATCH_SIZE)
  registry = json.loads((CODE / "data/model-dist/paper-model-registry/model_registry.json").read_text())
  entries = {
    e["paper_name"]: e for e in registry["instances"] if e["regime"] == "fixed" and e["paper_name"] in cm.MODELS
  }
  ids, truth, _ = cm._released_labels(CODE, entries)
  with np.load(CODE / entries["FCNN"]["phantom_result"].removeprefix("code/") / "inputs.npz", allow_pickle=False) as z:
    input_ids, values = z["id"].tolist(), z["input"]
  order = [input_ids.index(s) for s in ids]
  bases = {
    "fida": Basis(list(METABOLITES), "fid-a-2d", "siemens", 123.23, 2.0, "megapress", 2000, 4096).setup(
      cfg.val["path_basis"], []
    ),
    "measured": _basis(cfg),
  }
  sims = {}
  for name, basis in bases.items():
    clean = Dataset("composition-matched " + name)
    clean.metabolites, clean.pulse_sequence = list(METABOLITES), "megapress"
    for sid, concentrations in zip(ids, truth, strict=True):
      if name == "measured":
        spectra, conc = _combine(basis, concentrations.tolist(), sid)
      else:
        spectra, conc = basis.combine(concentrations.tolist(), sid)
      clean.spectra.append(spectra)
      clean.concentrations.append(conc)
    sets = [clean]
    for seed in cm.NOISE_SEEDS:
      ds = copy.deepcopy(clean)
      np.random.seed(seed)
      ds.add_noise(1.0, "adc_normal", 0.0, 0.03, 0)
      sets.append(ds)
    sims[name] = [
      ds.export(
        metabolites=list(METABOLITES),
        acquisitions=ACQUISITIONS,
        datatype=DATATYPE,
        norm="max",
        high_ppm=-4.5,
        low_ppm=-1,
        n_fft_pts=2048,
        verbose=0,
      )[0]
      for ds in sets
    ]
  rows, arrays = [], {}
  experiment = np.asarray([s.split("/")[0] for s in ids])
  for arm, folders in arms.items():
    for seed, folder in folders.items():
      model = FoundationalCNN.load(str(folder))
      phantom = cm._predict(model, values, input_ids)[order]
      arrays[f"phantom_{arm}_{seed}"] = phantom
      domains = {"phantom": _maes(phantom, truth)}
      for name, exported in sims.items():
        pred = np.asarray([cm._predict(model, v, ids) for v in exported])
        arrays[f"matched-{name}_{arm}_{seed}"] = pred
        domains[f"noiseless-{name}"] = _maes(pred[0], truth)
        domains[f"matched-noisy-{name}"] = _maes(pred[1:], np.tile(truth, (len(cm.NOISE_SEEDS), 1)))
      for domain, values_ in domains.items():
        rows += [
          {"arm": arm, "seed": seed, "domain": domain, "metabolite": k, "mae": float(v)} for k, v in values_.items()
        ]
      del model
      tf.keras.backend.clear_session()
  with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["arm", "seed", "domain", "metabolite", "mae"])
    writer.writeheader()
    writer.writerows(rows)
  np.savez_compressed(out / "predictions.npz", id=np.asarray(ids), truth=truth, experiment=experiment, **arrays)
  mae = {(r["arm"], r["seed"], r["domain"], r["metabolite"]): r["mae"] for r in rows}
  tests = {}
  for k in OUTCOMES:
    measured = [mae["measured", s, "phantom", k] for s in SEEDS]
    fida = [mae["fida", s, "phantom", k] for s in SEEDS]
    tests[k] = {
      "measured": measured,
      "fida": fida,
      "difference_of_means": float(np.mean(measured) - np.mean(fida)),
      "p_one_sided": _exact_p(measured, fida),
    }
  result = {
    "tests": tests,
    "decision_measured_lowers_gaba": tests["GABA"]["p_one_sided"] <= ALPHA,
    "packages": {"tensorflow": tf.__version__, "numpy": np.__version__},
  }
  (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))


def main():
  """Parse the subcommand and run it."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = parser.add_subparsers(dest="command")
  for name in ("plan", "simulate", "check-data"):
    sub.add_parser(name).add_argument("--out", type=Path, required=True)
  p = sub.add_parser("train")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--models", type=Path, required=True)
  p.add_argument("--seed", type=int, choices=SEEDS, required=True)
  p = sub.add_parser("evaluate")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--models", type=Path, required=True)
  args = parser.parse_args()
  if args.command is None:
    parser.error("a subcommand is required")
  out = args.out.resolve()
  if args.command == "plan":
    plan(out)
  elif args.command == "simulate":
    simulate(out)
  elif args.command == "check-data":
    check_data(out)
  elif args.command == "train":
    train(out, args.models.resolve(), args.seed)
  else:
    evaluate(out, args.models.resolve())


if __name__ == "__main__":
  main()
