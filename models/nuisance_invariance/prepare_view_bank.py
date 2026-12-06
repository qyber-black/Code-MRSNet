# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prepare a fixed, reproducible nuisance-view bank from clean SIM spectra."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from models.nuisance_invariance.data import load_sim_arrays, save_manifest
from models.nuisance_invariance.paired_nuisance import NuisancePrior, generate_view_bank


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def parse_args() -> argparse.Namespace:
  """Parse command-line arguments."""

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--output", required=True, help="Output .npy path")
  parser.add_argument("--views", type=int, default=2)
  parser.add_argument("--seed", type=int, default=20260929)
  parser.add_argument("--max-samples", type=int)
  return parser.parse_args()


def main() -> None:
  """Generate and verify a view bank."""

  args = parse_args()
  output = Path(args.output)
  if output.suffix != ".npy":
    raise ValueError("--output must end in .npy")
  if output.exists() or output.with_suffix(".json").exists():
    raise FileExistsError(f"Refusing to overwrite an existing view bank or manifest: {output}")
  output.parent.mkdir(parents=True, exist_ok=True)
  clean, concentrations = load_sim_arrays(args.sim_path, max_samples=args.max_samples)
  prior = NuisancePrior()
  views = generate_view_bank(clean, views=args.views, seed=args.seed, prior=prior)
  np.save(output, views, allow_pickle=False)
  reloaded = np.load(output, mmap_mode="r", allow_pickle=False)
  expected_shape = (clean.shape[0], args.views, *clean.shape[1:])
  if reloaded.shape != expected_shape or reloaded.dtype != np.float32:
    raise RuntimeError(f"View-bank verification failed: {reloaded.shape}, {reloaded.dtype}")
  manifest = {
    "schema": "counterfactual-view-bank-v1",
    "sim_path": str(Path(args.sim_path).resolve()),
    "shape": list(reloaded.shape),
    "dtype": str(reloaded.dtype),
    "views": args.views,
    "seed": args.seed,
    "concentration_norm": "sum",
    "acquisitions": ["edit_off", "edit_on"],
    "datatypes": ["imaginary", "real"],
    "metabolites": ["Cr", "GABA", "Gln", "Glu", "NAA"],
    "prior": prior.to_dict(),
    "label_rows": int(concentrations.shape[0]),
    "sha256": _sha256(output),
  }
  save_manifest(output.with_suffix(".json"), manifest)
  print(f"Saved {output} shape={reloaded.shape} sha256={manifest['sha256']}")


if __name__ == "__main__":
  main()
