#!/usr/bin/env python3
#
# phase_corrected_inference.py - MRSNet - phantom predictions after zero-order phase correction
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Score the fixed-linewidth networks on phase-corrected phantom inputs.

The sim2real paper's preprocessing applies no phase correction: the phantom
spectra keep their exported phase, whereas the simulated training spectra have
the phase of the simulation. Most networks take real-part inputs, which mix
absorption and dispersion under a phase error. This script tests whether a
zero-order phase correction of the phantom inputs, without retraining, lowers the
phantom GABA error.

* Phase estimate: for every phantom spectrum and for its composition-matched
  noiseless simulation (the 2 Hz FID-A basis at the same composition, exported
  like the YAE inputs), the angle of the sum of the complex OFF spectrum over the
  NAA and Cr windows (WINDOWS, ppm). The phantom DIFF, OFF and ON spectra are
  rotated by the simulation's angle minus the phantom's angle, so each phantom
  takes the zero-order phase of its matched simulation. A zero-order rotation
  commutes with the export (the amplitude scaling uses magnitudes and the water
  clamp keeps the phase), so the rotation is applied to the exported complex
  inputs (the released YAE phantom inputs: DIFF, OFF, ON; imaginary, real). The
  other networks take the real OFF and ON channels of the same arrays.
* Checkpoints: the released fixed-linewidth checkpoint and the four seed
  replicates of etc/seed_replication.py of each of YAE, CNN, FCNN, QNet and
  QNet-basis (data/model-dist, alternative_checkpoints.json), 25 in all.
* Gate: the uncorrected predictions must equal the seed-replication phantom
  predictions to GATE_TOLERANCE.
* Decision rule, fixed before evaluation: phase correction lowers the phantom GABA
  MAE if the exact one-sided Wilcoxon signed-rank test over the ten experiments of
  the experiment-mean GABA MAE reduction (uncorrected minus corrected), averaged
  over checkpoints and networks, gives p <= ALPHA. Per-network results, the other
  metabolites and the overall MAE are descriptive.

Subcommands: ``plan`` (new directory; hashes the inputs), ``evaluate`` (CPU; run
with TF_NUM_INTRAOP_THREADS=4, TF_NUM_INTEROP_THREADS=2, OPENBLAS_NUM_THREADS=2,
CUDA_VISIBLE_DEVICES=-1). Writes protocol.json, then metrics.csv, predictions.npz
and results.json.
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
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
PG = CODE / "data/sim2real/paper-sim2real"
REGISTRY = CODE / "data/model-dist/paper-model-registry/model_registry.json"
ALTERNATIVES = CODE / "data/model-dist/paper-model-registry/alternative_checkpoints.json"
SEED_PREDICTIONS = PG / "seed-replication/predictions.npz"
MANIFEST = PG / "benchmark_manifest.json"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
OUTCOMES = (*METABOLITES, "Overall")
MODELS = ("YAE", "CNN", "FCNN", "QNet", "QNet-basis")
SEEDS = (20261127, 20261128, 20261129, 20261130)
WINDOWS = ((1.9, 2.1), (2.9, 3.1))
HIGH_PPM, LOW_PPM, POINTS = 4.5, 1.0, 2048
GATE_TOLERANCE = 1e-6
ALPHA = 0.05
MODULES = (
  "basis.py",
  "dataset.py",
  "spectrum.py",
  "normalisation.py",
  "cfg.py",
  "cnn.py",
  "ae_quantifier.py",
  "fcnn.py",
  "qnet.py",
  "basis_lls.py",
)


def _sha256(path):
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def _sources():
  sources = {"etc/phase_corrected_inference.py": _sha256(Path(__file__))}
  for name in ("etc/composition_matched.py", "etc/seed_replication.py"):
    sources[name] = _sha256(CODE / name)
  for name in MODULES:
    sources["mrsnet/" + name] = _sha256(CODE / "mrsnet" / name)
  for path in (REGISTRY, ALTERNATIVES, SEED_PREDICTIONS, MANIFEST):
    sources[str(path.relative_to(CODE))] = _sha256(path)
  return sources


def plan(out):
  """Write the design and the input hashes to a new directory."""
  if out.exists():
    raise ValueError("use a new output directory")
  protocol = {
    "status": "planned",
    "models": list(MODELS),
    "regime": "fixed",
    "checkpoints": "released and seeds " + ", ".join(map(str, SEEDS)) + " (alternative_checkpoints.json)",
    "phase": {
      "windows_ppm": [list(w) for w in WINDOWS],
      "estimate": "angle of the sum of the complex OFF spectrum over the windows",
      "rotation": "DIFF, OFF and ON rotated by the matched noiseless simulation's angle minus the phantom's angle",
      "inputs": "released YAE phantom inputs (DIFF, OFF, ON; imaginary, real); other networks use real OFF and ON",
    },
    "gate_tolerance": GATE_TOLERANCE,
    "decision": "exact one-sided Wilcoxon signed-rank test over the ten experiments of the experiment-mean GABA MAE"
    f" reduction (uncorrected minus corrected) averaged over checkpoints and networks; lowered if p <= {ALPHA}",
    "source_sha256": _sources(),
  }
  out.mkdir(parents=True)
  (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
  print("planned")


def _protocol(out):
  protocol = json.loads((out / "protocol.json").read_text())
  for relative, digest in protocol["source_sha256"].items():
    path = Path(__file__) if relative == "etc/phase_corrected_inference.py" else CODE / relative
    if _sha256(path) != digest:
      raise ValueError("source changed since the plan: " + relative)
  return protocol


def _angle(complex_off):
  ppm = HIGH_PPM - np.arange(POINTS) * (HIGH_PPM - LOW_PPM) / (POINTS - 1)
  window = np.zeros(POINTS, bool)
  for lo, hi in WINDOWS:
    window |= (ppm > lo) & (ppm < hi)
  return np.angle(complex_off[:, window].sum(axis=1))


def _maes(prediction, truth):
  err = np.abs(prediction / prediction.max(axis=1, keepdims=True) - truth / truth.max(axis=1, keepdims=True))
  return err, {**{m: float(err[:, j].mean()) for j, m in enumerate(METABOLITES)}, "Overall": float(err.mean())}


def _signed_rank_greater(d):
  """Exact one-sided Wilcoxon signed-rank p for positive differences."""
  from scipy.stats import rankdata

  d = np.asarray(d, float)
  d = d[d != 0]
  if not len(d):
    return 1.0
  ranks = rankdata(np.abs(d))
  observed = ranks[d > 0].sum()
  null = np.array(list(itertools.product((0, 1), repeat=len(d)))) @ ranks
  return float(np.mean(null >= observed - 1e-12))


def _checkpoints():
  registry = {(e["paper_name"], e["regime"]): e for e in json.loads(REGISTRY.read_text())["instances"]}
  alternatives = json.loads(ALTERNATIVES.read_text())["checkpoints"]
  folders = {}
  for m in MODELS:
    entry = registry[m, "fixed"]
    folders[m, 0] = ((CODE / entry["checkpoint_path"]).parent, entry["checkpoint_sha256"])
    for seed in SEEDS:
      (e,) = [
        a
        for a in alternatives
        if a["paper_name"] == m and a["regime"] == "fixed" and a["variant"] == "training-seed" and a["seed"] == seed
      ]
      folders[m, seed] = ((CODE / e["checkpoint_path"]).parent, e["checkpoint_sha256"])
  for key, (folder, digest) in folders.items():
    if _sha256(folder / "model.keras") != digest:
      raise ValueError(f"checkpoint changed: {key}")
  return registry, folders


def evaluate(out):
  """CPU inference of the 25 fixed checkpoints on uncorrected and phase-corrected phantom inputs."""
  _protocol(out)
  os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
  sys.path.insert(0, str(CODE))
  sys.path.insert(0, str(CODE / "etc"))
  from mrsnet.cfg import Cfg

  Cfg.init(str(CODE / "mrsnet.py"))
  import composition_matched as cm
  import tensorflow as tf

  from mrsnet.basis import Basis
  from mrsnet.dataset import Dataset

  registry, folders = _checkpoints()
  tf.keras.utils.set_random_seed(cm.INFERENCE_SEED)
  Cfg.val.update(copy.deepcopy(cm.PREPROCESSING))
  Cfg.val.update(
    path_root=str(CODE), path_basis=str(CODE / "data/basis-dist"), search_basis=[], predict_batch_size=cm.BATCH_SIZE
  )
  ids, truth, _ = cm._released_labels(CODE, {m: registry[m, "fixed"] for m in MODELS})
  yae = CODE / registry["YAE", "fixed"]["phantom_result"].removeprefix("code/") / "inputs.npz"
  with np.load(yae, allow_pickle=False) as z:
    order = [z["id"].tolist().index(s) for s in ids]
    values = z["input"][order]
  if values.shape != (len(ids), 3, 2, POINTS):
    raise ValueError("unexpected YAE input layout")
  phantom = values[:, :, 1] + 1j * values[:, :, 0]

  basis = Basis(list(METABOLITES), "fid-a-2d", "siemens", 123.23, 2.0, "megapress", 2000, 4096).setup(
    Cfg.val["path_basis"], []
  )
  clean = Dataset("Phantom composition-matched simulations")
  clean.metabolites, clean.pulse_sequence = list(METABOLITES), "megapress"
  for sid, concentrations in zip(ids, truth, strict=True):
    spectra, conc = basis.combine(concentrations.tolist(), sid)
    clean.spectra.append(spectra)
    clean.concentrations.append(conc)
  simulated = clean.export(
    metabolites=list(METABOLITES),
    acquisitions=["difference", "edit_off", "edit_on"],
    datatype=["imaginary", "real"],
    norm="max",
    high_ppm=-HIGH_PPM,
    low_ppm=-LOW_PPM,
    n_fft_pts=POINTS,
    verbose=0,
  )[0]
  simulated = np.asarray(simulated).reshape(len(ids), 3, 2, POINTS)
  phase_phantom = _angle(phantom[:, 1])
  phase_simulated = _angle(simulated[:, 1, 1] + 1j * simulated[:, 1, 0])
  rotation = phase_simulated - phase_phantom
  corrected = phantom * np.exp(1j * rotation)[:, None, None]
  arrays = {
    "uncorrected": values,
    "corrected": np.stack([corrected.imag, corrected.real], axis=2),
  }

  with np.load(SEED_PREDICTIONS, allow_pickle=False) as z:
    seed_ids = z["id"].tolist()
    reference = {k: z[k][[seed_ids.index(s) for s in ids]] for k in z.files if k.startswith("phantom_")}
  manifest = {r["spectrum_id"]: r["experiment_id"] for r in json.loads(MANIFEST.read_text())["records"]}
  experiment = np.asarray([manifest[s] for s in ids])
  experiments = sorted(set(experiment))
  rows, predictions, gate, experiment_means = [], {}, 0.0, {}
  for m in MODELS:
    module, classname = cm.MODELS[m]
    cls = getattr(importlib.import_module("mrsnet." + module), classname)
    for seed in (0, *SEEDS):
      model = cls.load(str(folders[m, seed][0]))
      for condition, full in arrays.items():
        inputs = full if m == "YAE" else full[:, 1:, 1:2]
        prediction = cm._predict(model, inputs, ids)
        predictions[f"{condition}_{m}_{seed}"] = prediction
        if condition == "uncorrected":
          gate = max(gate, float(np.abs(prediction - reference[f"phantom_{m}_fixed_{seed}"]).max()))
        err, values_ = _maes(prediction, truth)
        rows += [
          {"model": m, "seed": seed, "condition": condition, "metabolite": k, "mae": v} for k, v in values_.items()
        ]
        experiment_means[m, seed, condition] = np.asarray([err[experiment == e].mean(axis=0) for e in experiments])
      del model
      tf.keras.backend.clear_session()
    print(m, "done", flush=True)
  if gate > GATE_TOLERANCE:
    raise ValueError(f"uncorrected predictions differ from the seed replication: {gate}")
  with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["model", "seed", "condition", "metabolite", "mae"])
    writer.writeheader()
    writer.writerows(rows)
  np.savez_compressed(
    out / "predictions.npz",
    id=np.asarray(ids),
    truth=truth,
    experiment=experiment,
    phase_phantom=phase_phantom,
    phase_simulated=phase_simulated,
    **predictions,
  )
  j = METABOLITES.index("GABA")
  result = {"gate_max_abs_difference": gate, "gate_tolerance": GATE_TOLERANCE, "experiments": experiments}
  rotation_deg = np.degrees(np.angle(np.exp(1j * rotation)))
  result["rotation_deg"] = {
    "median": float(np.median(rotation_deg)),
    "q25": float(np.percentile(rotation_deg, 25)),
    "q75": float(np.percentile(rotation_deg, 75)),
    "abs_above_20": int(np.sum(np.abs(rotation_deg) > 20)),
  }
  mae = {(r["model"], r["seed"], r["condition"], r["metabolite"]): r["mae"] for r in rows}
  result["models"] = {
    m: {k: {c: float(np.mean([mae[m, s, c, k] for s in (0, *SEEDS)])) for c in arrays} for k in ("GABA", "Overall")}
    for m in MODELS
  }
  per_network = []
  for m in MODELS:
    d = np.mean(
      [experiment_means[m, s, "uncorrected"][:, j] - experiment_means[m, s, "corrected"][:, j] for s in (0, *SEEDS)],
      axis=0,
    )
    per_network.append(d)
    result["models"][m]["GABA_experiment_reduction"] = float(d.mean())
    result["models"][m]["p_one_sided"] = _signed_rank_greater(d)
  d = np.mean(per_network, axis=0)
  result["test"] = {
    "experiment_reduction": d.tolist(),
    "mean_reduction": float(d.mean()),
    "experiments_lower": int(np.sum(d > 0)),
    "p_one_sided": _signed_rank_greater(d),
  }
  result["decision_phase_correction_lowers_gaba"] = result["test"]["p_one_sided"] <= ALPHA
  result["packages"] = {"tensorflow": tf.__version__, "numpy": np.__version__}
  (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
  print("decision:", result["decision_phase_correction_lowers_gaba"], result["test"]["p_one_sided"])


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
