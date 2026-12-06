#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stage-2 phase 2: metrics in the frozen-quantifier feature space, merged into the big table.

For each export with features in outputs/realism/feat_cache/ and each layer (qhid, latent):
multiscale MMD² (reference bandwidths from the BigGABA reference features), Density & Coverage,
C2ST, 1-NN — written as feat_{layer}_* columns into the backfill caches, then the wide CSV is
rebuilt by re-running backfill_metrics (all other columns hit their caches).

Also prints the headline comparison: arm-level competitive-range Spearman of the new columns
vs the hand-crafted baseline mmd2_s0.25_bGABA (rho +0.62 / GABA +0.43).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "realism"))
sys.path.insert(0, str(ROOT))

from two_sample_panel import (  # noqa: E402
    density_coverage, c2st, reference_bandwidths, mmd2_multiscale,
)
from backfill_metrics import CACHE, nn1_acc  # noqa: E402

FEAT = ROOT / "outputs/realism/feat_cache"
SCALES = (0.25, 1.0, 4.0, 16.0, 64.0)


def block(real: np.ndarray, fake: np.ndarray, bw: np.ndarray, tag: str) -> dict:
  out = {}
  for s, v in zip(SCALES, mmd2_multiscale(real, fake, bw)):
    out[f"feat_{tag}_mmd2_s{s}"] = float(v)
  dc = density_coverage(real, fake)
  out[f"feat_{tag}_density"], out[f"feat_{tag}_coverage"] = float(dc["density"]), float(dc["coverage"])
  out[f"feat_{tag}_c2st"] = float(c2st(real, fake, n_perm=0)["c2st_acc"])
  out[f"feat_{tag}_nn1"] = nn1_acc(real, fake)
  return out


def main() -> None:
  for layer in ("qhid", "latent"):
    real = np.load(FEAT / f"REF_biggaba__{layer}.npy")
    bw = reference_bandwidths(real, SCALES)
    for f in sorted(FEAT.glob(f"*__{layer}.npy")):
      name = f.name[: -len(f"__{layer}.npy")]
      if name in ("REF_biggaba", "SIM_clean"):
        continue
      cache = CACHE / f"{name}.json"
      if not cache.exists():
        continue
      met = json.loads(cache.read_text())
      if f"feat_{layer}_mmd2_s0.25" in met:
        continue
      met.update(block(real, np.load(f), bw, layer))
      cache.write_text(json.dumps(met))
      print(f"[feat-metrics {layer}] {name}", flush=True)

  # self-reference for the feature metrics
  self_cache = CACHE / "REF_SELF.json"
  if self_cache.exists():
    met = json.loads(self_cache.read_text())
    rng = np.random.default_rng(20260813)
    for layer in ("qhid", "latent"):
      if f"feat_{layer}_mmd2_s0.25" in met:
        continue
      real = np.load(FEAT / f"REF_biggaba__{layer}.npy")
      idx = rng.permutation(len(real))
      h = len(real) // 2
      bw = reference_bandwidths(real[idx[:h]], SCALES)
      met.update(block(real[idx[:h]], real[idx[h:2 * h]], bw, layer))
    self_cache.write_text(json.dumps(met))
  print("feature metrics merged into caches", flush=True)


if __name__ == "__main__":
  main()
