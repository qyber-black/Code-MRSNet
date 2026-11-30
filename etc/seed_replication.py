#!/usr/bin/env python3
#
# seed_replication.py - MRSNet - training-seed replication of the principal models
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Retrain the five principal models with fresh seeds and evaluate them on the phantoms.

The sim2real paper compares single released checkpoints of YAE, CNN, FCNN,
QNet and QNet-basis, trained on the fixed 2 Hz or the 1-10 Hz linewidth
augmented 100000-spectrum training sets. Seed variability was measured only for
YAE selection candidates and for FCNN. This script replicates every principal
model in both regimes with the four fresh seeds SEEDS, using the released
configuration of each model (architecture, inputs, sum targets, batch 16, up to
2000 epochs, no validation split, early stopping on the training loss), and
evaluates every checkpoint on the 144 phantom spectra and on the
composition-matched simulations (the 2 Hz basis at the phantom compositions,
noiseless and with the ten noise seeds of etc/composition_matched.py).

* Three of the fixed FCNN seeds are the control checkpoints of
  etc/gain_adjusted_training.py (seeds 20261127-20261129, same training path,
  gain one); they are reused, verified by their recorded hashes, not retrained.
  Its fourth seed is trained here.
* The released checkpoints are evaluated through the same path. Gate: the
  released fixed models must reproduce the composition-matched CPU control
  (phantom and matched predictions, max abs difference <= GATE_TOLERANCE); the
  released augmented models must agree with their saved phantom predictions to
  AUGMENTED_TOLERANCE (those were produced on a GPU in mixed precision).
* Each analysis is computed for the primary set, the released checkpoint and
  the four fresh seeds (five per model and regime), and, as a sensitivity
  analysis, for the four fresh seeds only (the released YAE and CNN were adopted
  after their final-model results had been compared).
* Pre-specified analyses (results.json), fixed before training:
  - H1, architecture against gap (fixed regime, GABA and Overall, descriptive
    criterion): with seed means, the smallest gap between phantom and
    composition-matched noisy MAE over the five models exceeds the range of the
    phantom MAEs over the five models. Also reported per checkpoint.
  - H2, augmentation (phantom GABA MAE, primary set): stratified permutation
    test over the five models (fixed/augmented labels permuted within each
    model) of the mean over models of (fixed mean - augmented mean); one-sided,
    p = (1 + count) / (1 + N) from N = PERMUTATIONS random relabellings drawn
    with PERMUTATION_SEED; augmentation lowers the error if p <= ALPHA.
    Per-model exact p descriptive.
  - Descriptive: seed means and ranges per model, regime, domain and
    metabolite; whether each released checkpoint lies within its seed range;
    for each model the share of the one-checkpoint-per-model draws in which it
    has the lowest phantom MAE.

Subcommands: ``plan`` (new directory; hashes the inputs), ``check-data``
(verifies the training-set hashes on a training host), ``train`` (one model,
regime and seed; GPU), ``evaluate`` (CPU inference and analyses).
"""

import argparse
import copy
import csv
import hashlib
import importlib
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
REGISTRY = CODE / "data/model-dist/paper-model-registry/model_registry.json"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
OUTCOMES = (*METABOLITES, "Overall")
MODELS = ("YAE", "CNN", "FCNN", "QNet", "QNet-basis")
REGIMES = ("fixed", "augmented")
SEEDS = (20261127, 20261128, 20261129, 20261130)
REUSED_SEEDS = (20261127, 20261128, 20261129)
PERMUTATIONS = 1_000_000
PERMUTATION_SEED = 20261128
EPOCHS = 2000
BATCH_SIZE = 16
SIM = "data/sim-spectra-megapress/fid-a-2d_2000_4096/siemens/123.23/{lw}/Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/100000-1"
DATASETS = {"fixed": SIM.format(lw="2.0"), "augmented": SIM.format(lw="1.0:0.2:10.0")}
REUSED = {("FCNN", "fixed"): PG / "gain-adjusted-training/training/control-{seed}.json"}
REUSED_MODELS = CODE / "data/model-extra/gain-adjusted"
GATE_TOLERANCE = 1e-6
AUGMENTED_TOLERANCE = 5e-3  # archived augmented predictions are mixed-precision GPU outputs (float16 step ~1e-3 near 1)
ALPHA = 0.05
MODULES = (
  "basis.py",
  "basis_lls.py",
  "dataset.py",
  "spectrum.py",
  "normalisation.py",
  "cfg.py",
  "cnn.py",
  "ae_quantifier.py",
  "fcnn.py",
  "qnet.py",
  "train.py",
)


def _sha256(path):
  digest = hashlib.sha256()
  with open(path, "rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def _entries():
  """Released principal instances, keyed by (model, regime)."""
  entries = {
    (e["paper_name"], e["regime"]): e
    for e in json.loads(REGISTRY.read_text())["instances"]
    if e["paper_name"] in MODELS and e["regime"] in REGIMES
  }
  if len(entries) != len(MODELS) * len(REGIMES):
    raise ValueError("principal instances missing from the registry")
  return entries


def _config(entry):
  """Training configuration from the released checkpoint path."""
  parts = Path(entry["checkpoint_path"]).parts
  i = parts.index("Cr-GABA-Gln-Glu-NAA")
  config = {
    "architecture": parts[i - 1],
    "acquisitions": parts[i + 2].split("-"),
    "datatype": parts[i + 3].split("-"),
    "norm": parts[i + 4],
    "batch_size": int(parts[i + 5]),
    "epochs": int(parts[i + 6]),
    "trainer": parts[i + 8],
  }
  if (config["norm"], config["batch_size"], config["epochs"], config["trainer"]) != (
    "sum",
    BATCH_SIZE,
    EPOCHS,
    "NoValidation-1",
  ):
    raise ValueError("unexpected released configuration: " + str(config))
  return config


def _training_files(regime):
  return sorted(p for p in (CODE / DATASETS[regime]).iterdir() if p.is_file())


def plan(out):
  """Write the design and the input hashes to a new directory."""
  if out.exists():
    raise ValueError("use a new output directory")
  entries = _entries()
  sources = {"etc/seed_replication.py": _sha256(Path(__file__)), str(REGISTRY.relative_to(CODE)): _sha256(REGISTRY)}
  for name in MODULES:
    sources["mrsnet/" + name] = _sha256(CODE / "mrsnet" / name)
  data = {}
  for regime in REGIMES:
    for path in _training_files(regime):
      data[str(path.relative_to(CODE))] = _sha256(path)
  reused = {}
  for seed in REUSED_SEEDS:
    record = json.loads(Path(str(REUSED["FCNN", "fixed"]).format(seed=seed)).read_text())
    if record["arm"] != "control" or record["seed"] != seed or any(g != 1 for g in record["gains"]):
      raise ValueError("reused FCNN record is not a control seed")
    reused[f"FCNN/fixed/{seed}"] = {"folder": record["folder"], "checkpoint_sha256": record["checkpoint_sha256"]}
  protocol = {
    "status": "planned",
    "models": list(MODELS),
    "regimes": {r: DATASETS[r] for r in REGIMES},
    "seeds": list(SEEDS),
    "sets": {"primary": "released checkpoint and the fresh seeds", "fresh_only": "the fresh seeds"},
    "configurations": {f"{m}/{r}": _config(entries[m, r]) for m in MODELS for r in REGIMES},
    "released": {f"{m}/{r}": entries[m, r]["checkpoint_sha256"] for m in MODELS for r in REGIMES},
    "reused": reused,
    "evaluation": "independent maximum normalisation; 144 phantom spectra; composition-matched 2 Hz simulations,"
    " noiseless and ten noise seeds as etc/composition_matched.py; CPU inference",
    "gate": {"fixed_tolerance": GATE_TOLERANCE, "augmented_tolerance": AUGMENTED_TOLERANCE},
    "analyses": {
      "H1": "fixed regime, GABA and Overall: min over models of the seed-mean gap (phantom minus matched-noisy MAE)"
      " exceeds the range over models of the seed-mean phantom MAE; also per checkpoint; descriptive criterion",
      "H2": "phantom GABA MAE, primary set: stratified permutation test over the five models (within-model"
      f" relabelling, {PERMUTATIONS} random relabellings, seed {PERMUTATION_SEED}, p = (1 + count) / (1 + N)),"
      " statistic mean over models of fixed minus augmented means, one-sided;"
      f" augmentation lowers the error if p <= {ALPHA}; per-model exact p descriptive; fresh-only set as sensitivity",
      "descriptive": "seed means and ranges; released checkpoint within seed range; share of one-seed-per-model"
      " draws in which each model is lowest",
    },
    "source_sha256": sources,
    "training_data_sha256": data,
  }
  out.mkdir(parents=True)
  (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
  print("planned", len(data), "training files")


def _protocol(out):
  protocol = json.loads((out / "protocol.json").read_text())
  for relative, digest in protocol["source_sha256"].items():
    path = Path(__file__) if relative == "etc/seed_replication.py" else CODE / relative
    if _sha256(path) != digest:
      raise ValueError("source changed since the plan: " + relative)
  return protocol


def check_data(out):
  """Verify the training sets on this host against the plan."""
  protocol = _protocol(out)
  for relative, digest in protocol["training_data_sha256"].items():
    if _sha256(CODE / relative) != digest:
      raise ValueError("training file differs: " + relative)
  print("training data verified:", len(protocol["training_data_sha256"]), "files")


def _load_dataset(dataset, path):
  return dataset.Dataset.load(str(CODE / path))


def train(out, models, alias, regime, seed):
  """Train one model, regime and seed, following mrsnet.py train, and record it."""
  protocol = _protocol(out)
  if (
    alias not in MODELS
    or regime not in REGIMES
    or seed not in SEEDS
    or ((alias, regime) in REUSED and seed in REUSED_SEEDS)
  ):
    raise ValueError("not a training run of this design")
  record_path = out / "training" / f"{alias}-{regime}-{seed}.json"
  if record_path.exists():
    raise ValueError("already trained: " + str(record_path))
  config = protocol["configurations"][f"{alias}/{regime}"]
  sys.path.insert(0, str(CODE))
  from mrsnet.cfg import Cfg

  Cfg.init(str(CODE / "mrsnet.py"))
  import tensorflow as tf

  import mrsnet.dataset as dataset
  from mrsnet.train import NoValidation

  tf.keras.utils.set_random_seed(seed)
  start = time.time()
  path = DATASETS[regime]
  arch, acq, dtype, norm = config["architecture"], config["acquisitions"], config["datatype"], config["norm"]
  metabolites = list(METABOLITES)
  ds = _load_dataset(dataset, path)
  name = ds.name + "_" + Path(path).name
  common = {"metabolites": metabolites, "norm": norm, "acquisitions": acq, "datatype": dtype}
  if alias == "YAE":
    import gc

    from mrsnet.ae_quantifier import AutoencoderQuantifier

    model = AutoencoderQuantifier(arch, metabolites, ds.pulse_sequence, acq, dtype, norm)
    window = {"high_ppm": model.high_ppm, "low_ppm": model.low_ppm, "n_fft_pts": model.fft_samples}
    d_noise, d_conc = ds.export(**common, **window, export_concentrations=True, verbose=0, free_spectra=True)
    ds.spectra = None
    gc.collect()
    clean = dataset.Dataset.load(str(CODE / path), force_clean=True)
    d_clean, _ = clean.export(**common, **window, export_concentrations=False, verbose=0, free_spectra=True)
    clean = None
    gc.collect()
    data = [d_noise, d_clean, d_conc]
  else:
    if alias == "CNN":
      from mrsnet.cnn import CNN

      model = CNN(arch, metabolites, ds.pulse_sequence, acq, dtype, norm)
    elif alias == "FCNN":
      from mrsnet.fcnn import FoundationalCNN

      model = FoundationalCNN(arch, metabolites, ds.pulse_sequence, acq, dtype, norm)
    elif alias == "QNet":
      from mrsnet.qnet import QNet

      model = QNet(arch, metabolites, ds.pulse_sequence, acq, dtype, norm)
    else:
      from mrsnet.qnet import QNetBasis

      model = QNetBasis(arch, metabolites, ds.pulse_sequence, acq, dtype, norm, dataset_path=path)
    window = {"high_ppm": model.high_ppm, "low_ppm": model.low_ppm, "n_fft_pts": model.fft_samples}
    d_inp, d_out = ds.export(**common, **window, verbose=0)
    data = [d_inp, d_out]
  ds = None
  model.seed = seed
  model.shuffle_seed = seed
  trainer = NoValidation()
  trainer.seed, trainer.shuffle_seed = seed, seed
  path_model = models / alias / regime / str(seed)
  trainer.train(
    model,
    data,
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
  # The YAE trainer writes caeq_history.csv, the others history.csv.
  history_files = [f for f in ("history.csv", "caeq_history.csv") if (folder / f).exists()]
  if len(history_files) != 1:
    raise ValueError("expected one training history in " + str(folder))
  history = list(csv.reader((folder / history_files[0]).open()))
  record = {
    "model": alias,
    "regime": regime,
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


def _exact_p(fixed, augmented):
  """Exact one-sided p for mean(augmented) < mean(fixed), one model."""
  values = np.r_[fixed, augmented]
  observed = np.mean(fixed) - np.mean(augmented)
  n = len(augmented)
  stats = [
    np.mean(np.delete(values, list(ix))) - np.mean(values[list(ix)])
    for ix in itertools.combinations(range(len(values)), n)
  ]
  return float(np.mean(np.asarray(stats) >= observed - 1e-15))


def _stratified_p(pairs):
  """One-sided stratified permutation p over models (random relabellings); pairs = [(fixed, augmented)]."""
  per_model = []
  for fixed, augmented in pairs:
    values = np.r_[fixed, augmented]
    n = len(augmented)
    per_model.append(
      [
        np.mean(np.delete(values, list(ix))) - np.mean(values[list(ix)])
        for ix in itertools.combinations(range(len(values)), n)
      ]
    )
  observed = np.mean([np.mean(f) - np.mean(a) for f, a in pairs])
  rng = np.random.default_rng(PERMUTATION_SEED)
  draws = np.mean([np.asarray(s)[rng.integers(0, len(s), PERMUTATIONS)] for s in per_model], axis=0)
  return float((1 + np.sum(draws >= observed - 1e-15)) / (1 + PERMUTATIONS)), float(observed)


def evaluate(out, models):
  """CPU inference of released, reused and trained checkpoints; analyses."""
  protocol = _protocol(out)
  os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
  sys.path.insert(0, str(CODE))
  sys.path.insert(0, str(CODE / "etc"))
  from mrsnet.cfg import Cfg

  Cfg.init(str(CODE / "mrsnet.py"))
  import composition_matched as cm
  import tensorflow as tf

  from mrsnet.basis import Basis
  from mrsnet.dataset import Dataset

  entries = _entries()
  checkpoints = {}
  for m in MODELS:
    for r in REGIMES:
      for seed in SEEDS:
        if (m, r) in REUSED and seed in REUSED_SEEDS:
          info = protocol["reused"][f"{m}/{r}/{seed}"]
          folder = REUSED_MODELS / info["folder"]
          digest = info["checkpoint_sha256"]
        else:
          record = json.loads((out / "training" / f"{m}-{r}-{seed}.json").read_text())
          folder, digest = models / record["folder"], record["checkpoint_sha256"]
        if _sha256(folder / "model.keras") != digest:
          raise ValueError(f"checkpoint changed: {m}/{r}/{seed}")
        checkpoints[m, r, seed] = folder
      entry = entries[m, r]
      if _sha256(CODE / entry["checkpoint_path"]) != entry["checkpoint_sha256"]:
        raise ValueError(f"released checkpoint changed: {m}/{r}")
      checkpoints[m, r, 0] = (CODE / entry["checkpoint_path"]).parent

  tf.keras.utils.set_random_seed(cm.INFERENCE_SEED)
  Cfg.val.update(copy.deepcopy(cm.PREPROCESSING))
  Cfg.val.update(
    path_root=str(CODE), path_basis=str(CODE / "data/basis-dist"), search_basis=[], predict_batch_size=cm.BATCH_SIZE
  )
  fixed_entries = {m: entries[m, "fixed"] for m in MODELS}
  ids, truth, _ = cm._released_labels(CODE, fixed_entries)
  basis = Basis(list(METABOLITES), "fid-a-2d", "siemens", 123.23, 2.0, "megapress", 2000, 4096).setup(
    Cfg.val["path_basis"], []
  )
  clean = Dataset("Phantom composition-matched simulations")
  clean.metabolites, clean.pulse_sequence = list(METABOLITES), "megapress"
  for sid, concentrations in zip(ids, truth, strict=True):
    spectra, conc = basis.combine(concentrations.tolist(), sid)
    clean.spectra.append(spectra)
    clean.concentrations.append(conc)
  datasets = [clean]
  for seed in cm.NOISE_SEEDS:
    ds = copy.deepcopy(clean)
    np.random.seed(seed)
    ds.add_noise(1.0, "adc_normal", 0.0, 0.03, 0)
    datasets.append(ds)
  cnn_folder = CODE / entries["CNN", "fixed"]["phantom_result"].removeprefix("code/")
  rows, phantom_pred, matched_pred, gate = [], {}, {}, {}
  for m in MODELS:
    module, classname = cm.MODELS[m]
    cls = getattr(importlib.import_module("mrsnet." + module), classname)
    for r in REGIMES:
      folder = CODE / entries[m, r]["phantom_result"].removeprefix("code/")
      # Phantom inputs depend on the input configuration, which both regimes share; as in
      # composition_matched.py they come from the fixed run, else from the CNN run (real OFF/ON).
      if (
        _config(entries[m, r])["acquisitions"] != _config(entries[m, "fixed"])["acquisitions"]
        or _config(entries[m, r])["datatype"] != _config(entries[m, "fixed"])["datatype"]
      ):
        raise ValueError("regimes differ in input configuration: " + m)
      fixed_folder = CODE / entries[m, "fixed"]["phantom_result"].removeprefix("code/")
      inputs = fixed_folder / "inputs.npz" if (fixed_folder / "inputs.npz").exists() else cnn_folder / "inputs.npz"
      with np.load(inputs, allow_pickle=False) as z:
        input_ids, values = z["id"].tolist(), z["input"]
      if set(input_ids) != set(ids):
        raise ValueError("phantom identities differ")
      exports = None
      for seed in (0, *SEEDS):
        model = cls.load(str(checkpoints[m, r, seed]))
        fresh = cm._predict(model, values, input_ids)
        order = [input_ids.index(s) for s in ids]
        phantom_pred[m, r, seed] = fresh[order]
        if exports is None:
          exports = [
            ds.export(
              metabolites=list(METABOLITES),
              acquisitions=model.acquisitions,
              datatype=model.datatype,
              norm="max",
              high_ppm=-4.5,
              low_ppm=-1,
              n_fft_pts=2048,
              verbose=0,
            )[0]
            for ds in datasets
          ]
        sims = np.asarray([cm._predict(model, v, ids) for v in exports])
        matched_pred[m, r, seed] = sims
        if seed == 0:
          if r == "fixed":
            with np.load(PG / f"composition-matched/{m}-phantom-runtime-control.npz", allow_pickle=False) as z:
              ref = z["prediction_raw"][[z["id"].tolist().index(s) for s in ids]]
            with np.load(PG / f"composition-matched/{m}.npz", allow_pickle=False) as z:
              ref_sim = z["prediction_raw"]
            gate[f"{m}/{r}"] = max(
              float(np.abs(phantom_pred[m, r, 0] - ref).max()), float(np.abs(sims - ref_sim).max())
            )
            limit = GATE_TOLERANCE
          else:
            old_ids, archived, _ = cm._saved_phantom(folder)
            archived = cm.normalise_concentrations(archived[[old_ids.index(s) for s in ids]], "max", role="prediction")[
              0
            ]
            fresh_max = phantom_pred[m, r, 0] / phantom_pred[m, r, 0].max(axis=1, keepdims=True)
            gate[f"{m}/{r}"] = float(np.abs(fresh_max - archived).max())
            limit = AUGMENTED_TOLERANCE
          if gate[f"{m}/{r}"] > limit:
            raise ValueError(f"gate failed for released {m}/{r}: {gate[f'{m}/{r}']}")
        for domain, values_ in (
          ("phantom", _maes(phantom_pred[m, r, seed], truth)),
          ("noiseless", _maes(sims[0], truth)),
          ("matched-noisy", _maes(sims[1:], np.tile(truth, (len(cm.NOISE_SEEDS), 1)))),
        ):
          rows += [
            {"model": m, "regime": r, "seed": seed, "domain": domain, "metabolite": k, "mae": float(v)}
            for k, v in values_.items()
          ]
        del model
        tf.keras.backend.clear_session()
      print(m, r, "done", flush=True)
  with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["model", "regime", "seed", "domain", "metabolite", "mae"])
    writer.writeheader()
    writer.writerows(rows)
  np.savez_compressed(
    out / "predictions.npz",
    id=np.asarray(ids),
    truth=truth,
    **{f"phantom_{m}_{r}_{s}": v for (m, r, s), v in phantom_pred.items()},
    **{f"matched_{m}_{r}_{s}": v for (m, r, s), v in matched_pred.items()},
  )
  (out / "results.json").write_text(json.dumps(analyse(rows, gate), indent=2) + "\n")
  print(json.dumps(gate))


def analyse(rows, gate):
  """Compute the pre-specified analyses for the primary and the fresh-only sets."""
  mae = {(r["model"], r["regime"], int(r["seed"]), r["domain"], r["metabolite"]): float(r["mae"]) for r in rows}
  primary = _analyse(mae, (0, *SEEDS))
  fresh = _analyse(mae, SEEDS)
  return {
    "gate": gate,
    "primary": primary,
    "fresh_only": fresh,
    "decision_augmentation_lowers_gaba": primary["H2"]["GABA"]["p_one_sided"] <= ALPHA,
  }


def _analyse(mae, seeds):
  """Analyses over the checkpoints `seeds` (0 = released) of every model and regime."""
  summary = {}
  for m in MODELS:
    for r in REGIMES:
      for d in ("phantom", "noiseless", "matched-noisy"):
        for k in OUTCOMES:
          v = [mae[m, r, s, d, k] for s in seeds]
          rel = mae[m, r, 0, d, k]
          summary[f"{m}/{r}/{d}/{k}"] = {
            "seeds": v,
            "mean": float(np.mean(v)),
            "min": min(v),
            "max": max(v),
            "released": rel,
            "released_within_fresh_range": min(mae[m, r, s, d, k] for s in SEEDS)
            <= rel
            <= max(mae[m, r, s, d, k] for s in SEEDS),
          }
  h1 = {}
  for k in ("GABA", "Overall"):
    means = {m: summary[f"{m}/fixed/phantom/{k}"]["mean"] for m in MODELS}
    gaps = {m: means[m] - summary[f"{m}/fixed/matched-noisy/{k}"]["mean"] for m in MODELS}
    ckpt_phantom = [mae[m, "fixed", s, "phantom", k] for m in MODELS for s in seeds]
    ckpt_gap = [
      mae[m, "fixed", s, "phantom", k] - mae[m, "fixed", s, "matched-noisy", k] for m in MODELS for s in seeds
    ]
    h1[k] = {
      "seed_mean_phantom": means,
      "seed_mean_gap": gaps,
      "model_range": max(means.values()) - min(means.values()),
      "min_gap": min(gaps.values()),
      "criterion_met": min(gaps.values()) > max(means.values()) - min(means.values()),
      "checkpoint_range": max(ckpt_phantom) - min(ckpt_phantom),
      "checkpoint_min_gap": min(ckpt_gap),
      "checkpoint_criterion_met": min(ckpt_gap) > max(ckpt_phantom) - min(ckpt_phantom),
      "max_seed_range": max(
        max(mae[m, "fixed", s, "phantom", k] for s in seeds) - min(mae[m, "fixed", s, "phantom", k] for s in seeds)
        for m in MODELS
      ),
    }
  h2 = {}
  for k in OUTCOMES:
    pairs = [
      ([mae[m, "fixed", s, "phantom", k] for s in seeds], [mae[m, "augmented", s, "phantom", k] for s in seeds])
      for m in MODELS
    ]
    p, observed = _stratified_p(pairs)
    h2[k] = {
      "p_one_sided": p,
      "mean_fixed_minus_augmented": observed,
      "per_model": {
        m: {"fixed": f, "augmented": a, "difference": float(np.mean(f) - np.mean(a)), "p_one_sided": _exact_p(f, a)}
        for m, (f, a) in zip(MODELS, pairs, strict=True)
      },
    }
  best = {}
  for r in REGIMES:
    for k in ("GABA", "Overall"):
      wins = dict.fromkeys(MODELS, 0)
      draws = list(itertools.product(seeds, repeat=len(MODELS)))
      for draw in draws:
        values = [mae[m, r, s, "phantom", k] for m, s in zip(MODELS, draw, strict=True)]
        wins[MODELS[int(np.argmin(values))]] += 1
      best[f"{r}/{k}"] = {m: w / len(draws) for m, w in wins.items()}
  return {"summary": summary, "H1": h1, "H2": h2, "lowest_phantom_share": best}


def main():
  """Parse the subcommand and run it."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = parser.add_subparsers(dest="command")
  p = sub.add_parser("plan")
  p.add_argument("--out", type=Path, required=True)
  p = sub.add_parser("check-data")
  p.add_argument("--out", type=Path, required=True)
  p = sub.add_parser("train")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--models", type=Path, required=True)
  p.add_argument("--model", choices=MODELS, required=True)
  p.add_argument("--regime", choices=REGIMES, required=True)
  p.add_argument("--seed", type=int, choices=SEEDS, required=True)
  p = sub.add_parser("evaluate")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--models", type=Path, required=True)
  args = parser.parse_args()
  if args.command is None:
    parser.error("a subcommand is required")
  if args.command == "plan":
    plan(args.out.resolve())
  elif args.command == "check-data":
    check_data(args.out.resolve())
  elif args.command == "train":
    train(args.out.resolve(), args.models.resolve(), args.model, args.regime, args.seed)
  else:
    evaluate(args.out.resolve(), args.models.resolve())


if __name__ == "__main__":
  main()
