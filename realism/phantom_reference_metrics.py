#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stage-2b: the full metric battery against the LEAK-FREE PHANTOM reference (ph_* columns).

Reference = the 37 Combi spectra of the hyperparameter-selection set (E5a/E5b MEGA_Combi_WS_ON,
E16 MEGA_RAW_Combi_WS_ON — selection_sequences.json; the 144-recipe test set is deliberately
NOT used, so a phantom-referenced metric can later gate selection without touching the test
domain). Small-n handling: the candidate is subsampled to len(reference) so classifier/kNN
metrics stay balanced, averaged over 5 fixed resamples. Physical axes are reference-free and
already in the table, so with_phys=False. Results merge into the backfill caches; rebuild the
wide CSV with backfill_metrics afterwards.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "realism"))
sys.path.insert(0, str(ROOT))

from two_sample_panel import load_matrix, reference_bandwidths  # noqa: E402
import backfill_metrics as B  # noqa: E402

PH = ROOT / "outputs/realism/feat_cache/phantom_sel_off.npy"
N_RESAMPLE = 5


def main() -> None:
  off = np.load(PH)                       # (37, 2, L) [real, imag]
  real = off.reshape(len(off), -1).astype(np.float32)
  bw = reference_bandwidths(real, B.SCALES)
  ppm = np.linspace(4.5, 1.0, B.SPEC_LEN)
  rng = np.random.default_rng(B.SEED)

  def ph_block(fake_full: np.ndarray) -> dict:
    acc: dict[str, list] = {}
    for _ in range(N_RESAMPLE):
      idx = rng.choice(len(fake_full), len(real), replace=False)
      blk = B.metric_block(real, fake_full[idx], bw, ppm, None,
                           prefix="ph_", with_phys=False)
      for k, v in blk.items():
        acc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}

  # self-reference: half-split of the 37, candidate = other half (single shot, tiny n)
  self_cache = B.CACHE / "REF_SELF.json"
  if self_cache.exists():
    met = json.loads(self_cache.read_text())
    if "ph_mmd2_s0.25" not in met:
      idx = np.random.default_rng(B.SEED).permutation(len(real))
      h = len(real) // 2
      bws = reference_bandwidths(real[idx[:h]], B.SCALES)
      met.update(B.metric_block(real[idx[:h]], real[idx[h:2 * h]], bws, ppm, None,
                                prefix="ph_", with_phys=False))
      self_cache.write_text(json.dumps(met))

  dirs = sorted(d for d in B.RUNS.iterdir() if d.is_dir() and list(d.glob("*.joblib")))
  for d in dirs:
    cache = B.CACHE / f"{d.name}.json"
    if not cache.exists():
      continue
    met = json.loads(cache.read_text())
    if "ph_mmd2_s0.25" in met:
      continue
    try:
      fake = load_matrix(str(sorted(d.glob("*.joblib"))[0]), key="edit_off",
                         max_n=B.MAX_N, seed=B.SEED)
      if fake.shape[1] != real.shape[1]:
        print(f"[skip {d.name}] shape {fake.shape}", flush=True)
        continue
      met.update(ph_block(fake))
      cache.write_text(json.dumps(met))
      print(f"[ph {d.name}]", flush=True)
    except Exception as e:  # noqa: BLE001
      print(f"[fail {d.name}] {e}", flush=True)
  print("ph_* merged", flush=True)


if __name__ == "__main__":
  main()
