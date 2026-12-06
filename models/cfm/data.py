# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

# models/cfm/data.py - spectral CFM route data access
#
# One normalisation convention for the whole route: the two_sample_panel cache
# npys (per-sample max-abs, float32), the same arrays the realism campaign used.
# Donor/scoring split follows the campaign convention exactly:
# rng(12345) permutation of the 636 BigGABA spectra; donors = perm[:318]
# (the scoring half perm[318:] is reserved for the realism panel and never
# enters training here).

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs" / "cache" / "two_sample_panel"
SIM_PATH = (ROOT / "data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/"
            "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")

METS = ["Cr", "GABA", "Gln", "Glu", "NAA"]


def renorm(x: np.ndarray) -> np.ndarray:
  p = np.abs(x).reshape(len(x), -1).max(axis=1)[:, None, None] + 1e-12
  return (x / p).astype(np.float32)


def load_sim() -> np.ndarray:
  """Clean SIM OFF spectra, (10000, 2, 2048), max-abs normed."""
  return np.load(CACHE / "sim_10000-1_off_2048.npy").astype(np.float32)


def load_conc() -> np.ndarray:
  """True concentrations in SIM sample order, (10000, 5), already in [0, 1]."""
  info = joblib.load(SIM_PATH / "info.joblib")
  assert list(info["metabolites"]) == METS
  return np.array([[float(c[m]) for m in METS] for c in info["concentrations"]],
                  dtype=np.float32)


def load_real_donors() -> np.ndarray:
  """BigGABA donor half, (318, 2, 2048). Scoring half stays untouched."""
  real = np.load(CACHE / "biggaba_processed_big_gaba_off_2048.npy").astype(np.float32)
  perm = np.random.default_rng(12345).permutation(len(real))
  return real[perm[:318]]


def load_paired_donors() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Paired BigGABA (on, off) construction-half arrays for the v2 residual CFM.

  Pairs are enumerated with build_biggaba(mode='paired') (megapress only) and cached.
  The construction/scoring split is INHERITED from the off-pool rng(12345) split by exact
  array matching of each pair's OFF against the off pool: a pair is construction iff its
  OFF row equals a construction-half off-pool row (press rows never match — they have no
  pairs). Returns (on, off, is_construction_mask) over all pairs.
  """
  cache_on = CACHE / "biggaba_paired_on_2048.npy"
  cache_off = CACHE / "biggaba_paired_off_2048.npy"
  if cache_on.exists() and cache_off.exists():
    on = np.load(cache_on).astype(np.float32)
    off = np.load(cache_off).astype(np.float32)
  else:
    import sys
    sys.path.insert(0, str(ROOT))
    from mrsnet.generative_data import build_biggaba
    on, off = build_biggaba(str(Path(__file__).resolve().parents[2] / "data/data-biggaba/processed_big_gaba"),
                            mode="paired", target_len=2048, post_norm="max")
    np.save(cache_on, on.astype(np.float32))
    np.save(cache_off, off.astype(np.float32))
  pool = np.load(CACHE / "biggaba_processed_big_gaba_off_2048.npy").astype(np.float32)
  perm = np.random.default_rng(12345).permutation(len(pool))
  constr_keys = {r.tobytes() for r in np.round(pool[perm[:318]], 6)}
  mask = np.array([np.round(r, 6).tobytes() in constr_keys for r in off], dtype=bool)
  return on, off, mask


def load_candidate(path: str | Path) -> np.ndarray:
  """A gan_path joblib's OFF spectra in SIM sample order, (N, 2, 2048)."""
  return joblib.load(path)["edit_off"][:, 0].astype(np.float32)


def val_split(n: int, ratio: float = 0.1, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
  idx = np.random.default_rng(seed).permutation(n)
  n_val = int(n * ratio)
  return idx[n_val:], idx[:n_val]
