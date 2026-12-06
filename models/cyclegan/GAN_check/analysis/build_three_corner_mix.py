#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Build a per-index MIXED export from the three corner exports (2026-09-07 three-corner ensemble).

The metabolite specialisation map is three-cornered (experiments/2026-08-nuisance/runs.md
(run_nuisance_downstream)): CycleGAN S1 inert-D → Cr (0.093), envelope-only → GABA (0.113),
nuisance arm L → Gln (0.115); no single export wins two corners. This tool makes ONE training
set that contains all three constructions: every SIM index i is assigned to exactly one corner
(seeded permutation, equal thirds by default) and takes that corner's `edit_off` row i. The
row count stays 10000 and the row order stays the SIM dataset order, so `info.joblib`
concentrations line up and `mrsnet.py --gan_path` consumes it unchanged (edit_on falls back to
the dataset ON, the OFF-only arrangement all three corners use).

This is a per-index MIXTURE, not the per-index CONCATENATION of feedback_hybrid_joblib (K×
rows, +47 % std) — no sample is duplicated, the quantifier just sees each realism construction
on a third of the concentrations. All three corner exports are built from the same
`sim_10000-1_off_2048` rows (alignment verified 09-07: ROI real-channel corr same-index 0.98–
1.00 vs 0.4–0.96 at index+1).

Usage:
  build_three_corner_mix.py --corner cyc=<snStrongD_off.joblib> env=<cand_envonly_sK.joblib> \
      nuis=<cand_nuis_L_sK.joblib> --out <mix.joblib> [--seed 123] [--weights 1,1,1]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


def load_off(path: str) -> np.ndarray:
  d = joblib.load(path)
  x = np.asarray(d["edit_off"], dtype=np.float32)
  return x if x.ndim == 4 else x[:, None]                         # (N, 1, 2, L)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--corner", required=True, nargs="+", help="name=<joblib> entries, mixed in this order")
  ap.add_argument("--out", required=True)
  ap.add_argument("--seed", type=int, default=0, help="assignment permutation seed")
  ap.add_argument("--weights", default=None, help="comma list, one per corner (default equal)")
  args = ap.parse_args()

  names, arrs = [], []
  for ent in args.corner:
    name, path = ent.split("=", 1)
    names.append(name); arrs.append(load_off(path))
    print(f"[mix] {name}: {path} {arrs[-1].shape}")
  n = min(len(a) for a in arrs)
  if any(len(a) != n for a in arrs):
    raise SystemExit(f"row counts differ: {[len(a) for a in arrs]}")
  w = np.ones(len(arrs)) if args.weights is None else np.array([float(v) for v in args.weights.split(",")])
  if len(w) != len(arrs):
    raise SystemExit("--weights must have one entry per corner")
  counts = np.floor(w / w.sum() * n).astype(int); counts[-1] = n - counts[:-1].sum()
  assign = np.repeat(np.arange(len(arrs)), counts)
  assign = assign[np.random.default_rng(args.seed).permutation(n)]  # corner id per SIM index
  out = np.empty_like(arrs[0][:n])
  for c, a in enumerate(arrs):
    out[assign == c] = a[:n][assign == c]
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  joblib.dump({"edit_off": out}, args.out)
  meta = {"corners": dict(zip(names, [e.split("=", 1)[1] for e in args.corner])), "seed": args.seed,
          "counts": dict(zip(names, counts.tolist())), "n": int(n)}
  np.save(str(Path(args.out).with_suffix(".assign.npy")), assign.astype(np.int8))
  Path(args.out).with_suffix(".mix.json").write_text(json.dumps(meta, indent=1))
  print(f"[mix] wrote {args.out} edit_off {out.shape}; counts {meta['counts']}; seed {args.seed}")


if __name__ == "__main__":
  main()
