#!/usr/bin/env python3
#
# alternative_checkpoints.py - MRSNet - place alternative checkpoints next to the released ones
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Place the sim2real paper's alternative checkpoints in data/model-dist.

The released checkpoint of every configuration is the NoValidation-1 run of its
MRSNet run path. The alternative checkpoints trained for the paper are placed
next to it in the same layout, so that MRSNet loads them like the released ones:

- training-seed replicates (etc/seed_replication.py): the four further seeds of
  every network and regime, NoValidation-2 to NoValidation-5 in seed order
  (for FCNN fixed, seeds 20261127-20261129 are the control arm of
  etc/gain_adjusted_training.py and seed 20261130 is fresh);
- FCNN trained with cross-fitted gains (etc/gain_adjusted_training.py), arms
  adjusted-A and adjusted-B: their training targets differ from the released
  training set, so their dataset folder carries the suffix _gain-adjusted-A or
  _gain-adjusted-B; NoValidation-1 to NoValidation-3 in seed order;
- FCNN trained on the calibrated measured basis (etc/measured_basis_training.py):
  the su-3tskyra-gels-2022-04-15 dataset folder, NoValidation-1 to
  NoValidation-4 in seed order.

Files are hard-linked when source and destination share a file system, else
copied; every model.keras is checked against the SHA-256 of its training record.
An existing destination is refused unless it holds the same checkpoint. The
index is written to data/model-dist/paper-model-registry/alternative_checkpoints.json.
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
DIST = CODE / "data/model-dist"
INDEX = DIST / "paper-model-registry/alternative_checkpoints.json"
REGISTRY = DIST / "paper-model-registry/model_registry.json"
PG = CODE / "data/sim2real/paper-sim2real"
SEED_RECORDS = PG / "seed-replication/training"
GAIN_RECORDS = PG / "gain-adjusted-training/training"
MEASURED_RECORDS = PG / "measured-basis-training/training"


def _sha256(path):
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


MODEL_DIRS = {Path(e["checkpoint_path"]).parts[2] for e in json.loads(REGISTRY.read_text())["instances"]}


def _strip(folder):
  """Return the MRSNet run path below the arm/seed prefix: model/.../dataset/NoValidation-1."""
  parts = Path(folder).parts
  start = next(i for i, p in enumerate(parts) if p in MODEL_DIRS)
  run = Path(*parts[start:])
  if run.name != "NoValidation-1":
    raise ValueError("unexpected trainer folder: " + folder)
  return run


def _place(source, dataset, trainer, digest, suffix=""):
  """Link or copy one run folder to DIST/dataset+suffix/trainer; return its path."""
  target = DIST / dataset.parent / (dataset.name + suffix) / trainer
  if _sha256(source / "model.keras") != digest:
    raise ValueError("source checkpoint differs from its record: " + str(source))
  if target.exists():
    if _sha256(target / "model.keras") != digest:
      raise ValueError("destination holds a different checkpoint: " + str(target))
    return target
  for path in sorted(source.rglob("*")):
    dest = target / path.relative_to(source)
    if path.is_dir():
      dest.mkdir(parents=True, exist_ok=True)
      continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
      os.link(path, dest)
    except OSError:
      shutil.copy2(path, dest)
  if _sha256(target / "model.keras") != digest:
    raise ValueError("placed checkpoint differs from its record: " + str(target))
  return target


def place(seed_models, gain_models, measured_models):
  """Place all alternative checkpoints and write the index."""
  registry = json.loads(REGISTRY.read_text())["instances"]
  released = {(e["paper_name"], e["regime"]): e for e in registry}
  entries = []
  protocol = json.loads((SEED_RECORDS.parent / "protocol.json").read_text())
  seeds = protocol["seeds"]
  for name in protocol["models"]:
    for regime in protocol["regimes"]:
      run = Path(released[name, regime]["checkpoint_path"]).parent.relative_to("data/model-dist")
      for i, seed in enumerate(seeds, start=2):
        reused = protocol["reused"].get(f"{name}/{regime}/{seed}")
        if reused:
          source, digest = gain_models / reused["folder"], reused["checkpoint_sha256"]
          record = f"gain-adjusted-training/training/control-{seed}.json"
        else:
          r = json.loads((SEED_RECORDS / f"{name}-{regime}-{seed}.json").read_text())
          source, digest = seed_models / r["folder"], r["checkpoint_sha256"]
          record = f"seed-replication/training/{name}-{regime}-{seed}.json"
        if _strip(source.relative_to(gain_models if reused else seed_models)) != run:
          raise ValueError(f"run path differs from the released one: {name} {regime} {seed}")
        target = _place(source, run.parent, f"NoValidation-{i}", digest)
        entries.append(_entry(name, regime, "training-seed", seed, target, digest, record))
  for arm in ("adjusted-A", "adjusted-B"):
    for i, seed in enumerate((20261127, 20261128, 20261129), start=1):
      r = json.loads((GAIN_RECORDS / f"{arm}-{seed}.json").read_text())
      run = _strip(r["folder"])
      target = _place(
        gain_models / r["folder"], run.parent, f"NoValidation-{i}", r["checkpoint_sha256"], "_gain-" + arm
      )
      entries.append(
        _entry(
          "FCNN",
          "fixed",
          "gain-" + arm,
          seed,
          target,
          r["checkpoint_sha256"],
          f"gain-adjusted-training/training/{arm}-{seed}.json",
        )
      )
  for i, path in enumerate(sorted(MEASURED_RECORDS.glob("measured-*.json")), start=1):
    r = json.loads(path.read_text())
    run = _strip(r["folder"])
    target = _place(measured_models / r["folder"], run.parent, f"NoValidation-{i}", r["checkpoint_sha256"])
    entries.append(
      _entry(
        "FCNN",
        "fixed",
        "measured-basis",
        r["seed"],
        target,
        r["checkpoint_sha256"],
        f"measured-basis-training/training/{path.name}",
      )
    )
  INDEX.write_text(
    json.dumps(
      {
        "description": "Alternative checkpoints of the sim2real paper next to the released instances of "
        "model_registry.json; training records are relative to results-mrsnet-sim2real paper-sim2real/.",
        "checkpoints": entries,
      },
      indent=2,
    )
    + "\n"
  )
  print(f"placed {len(entries)} checkpoints; index {INDEX.relative_to(CODE)}")


def _entry(name, regime, variant, seed, target, digest, record):
  return {
    "paper_name": name,
    "regime": regime,
    "variant": variant,
    "seed": seed,
    "checkpoint_path": str((target / "model.keras").relative_to(CODE)),
    "checkpoint_sha256": digest,
    "training_record": record,
  }


def resolve(digest):
  """Return the model-dist run folder of an alternative checkpoint, by its SHA-256."""
  for e in json.loads(INDEX.read_text())["checkpoints"]:
    if e["checkpoint_sha256"] == digest:
      return (CODE / e["checkpoint_path"]).parent
  raise KeyError("checkpoint not in the alternative index: " + digest)


def main():
  """Parse the arguments and place the checkpoints."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--seed-models", type=Path, required=True, help="etc/seed_replication.py --models folder")
  parser.add_argument("--gain-models", type=Path, required=True, help="etc/gain_adjusted_training.py --models folder")
  parser.add_argument(
    "--measured-models", type=Path, required=True, help="etc/measured_basis_training.py --models folder"
  )
  args = parser.parse_args()
  place(args.seed_models.resolve(), args.gain_models.resolve(), args.measured_models.resolve())


if __name__ == "__main__":
  main()
