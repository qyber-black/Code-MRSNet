#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stage-2 phase 1: extract frozen-quantifier features for every export + the BigGABA reference.

Feature extractor = the no-flow anchor CAEQ (KFold_5-1/fold-0), loaded through mrsnet's own
loader. Two layers per the run record's sensitivity requirement:
  qhid  — the 384-d quantifier hidden (input of layer 'q'), the task-feature space;
  latent — the encoder latent (Flatten output), the representation space.

Candidate view replicates Dataset._export_spectra_with_gan_cache exactly (dataset.py:1183):
fft_off from the gan tensor, fft_on = clean-SIM fallback, joint magnitude normalisation with
denominator max|fft_off|, channel order [imaginary, real] (the model dir says imaginary-real).
Reference view = BigGABA (off, on) pairs through the same normalisation.

Run under .venv-tfgpu. Writes outputs/realism/feat_cache/{name}__{layer}.npy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SIM_DIR = (ROOT / "data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/"
           "megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
MODEL_DIR = (ROOT / "data/model/caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0/"
             "Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/"
             "fid-a-2d_2000_4096_siemens_123.23_2.0_Cr-GABA-Gln-Glu-NAA_megapress_"
             "sobol_1.0-adc_normal-0.0-0.03_10000-1/KFold_5-1/fold-0")
RUNS = ROOT / "outputs/cycle_gan_run"
FEAT = ROOT / "outputs/realism/feat_cache"
BIGGABA_ROOT = str(Path(__file__).resolve().parents[1] / "data/data-biggaba/processed_big_gaba")
SEED = 20260813
N_SUB = 400
L = 2048


def assemble(fft_off: np.ndarray, fft_on: np.ndarray) -> np.ndarray:
  """(n, L) complex pair -> (n, 4, L) float32 [off_imag, off_real, on_imag, on_real]
  with the joint per-sample normalisation of dataset.py:1198-1206 (denom = max|off|)."""
  m_off, m_on = np.abs(fft_off), np.abs(fft_on)
  denom = m_off.max(axis=1, keepdims=True)
  denom[denom == 0] = 1.0
  fo = fft_off / denom
  fn = fft_on / denom
  out = np.stack([np.imag(fo), np.real(fo), np.imag(fn), np.real(fn)], axis=1)
  return out.astype(np.float32)


def main() -> None:
  FEAT.mkdir(parents=True, exist_ok=True)

  from mrsnet.ae_quantifier import AutoencoderQuantifier
  model = AutoencoderQuantifier.load(str(MODEL_DIR))
  caeq = model.caeq.model if hasattr(model.caeq, "model") else model.caeq
  import keras
  from keras.layers import Dense, Flatten
  # The 'q' name sits on the output activation; the task feature is the input of the final
  # Dense(5) — i.e. the post-activation 384-d quantifier hidden.
  dense5 = [ly for ly in caeq.layers if isinstance(ly, Dense) and ly.units == 5][-1]
  qhid_t = dense5.input
  flat = [ly for ly in caeq.layers if isinstance(ly, Flatten)][0]
  feat_model = keras.Model(caeq.input, [qhid_t, flat.output])
  print("feature dims:", [t.shape for t in feat_model.outputs], flush=True)
  assert feat_model.outputs[0].shape[-1] != 5, "qhid extraction picked the output layer"

  def features(x4: np.ndarray, name: str) -> None:
    x = x4.reshape(x4.shape[0], 4, L)
    qh, lat = feat_model.predict(x, batch_size=64, verbose=0)
    np.save(FEAT / f"{name}__qhid.npy", np.asarray(qh, np.float32))
    np.save(FEAT / f"{name}__latent.npy", np.asarray(lat, np.float32).reshape(len(lat), -1))
    print(f"[feat {name}] qhid {qh.shape} latent {lat.shape}", flush=True)

  # ---- reference: BigGABA (off, on) through the same normalisation.
  # Arrays are pre-built by the torch venv (generative_data imports torch, absent here).
  bg_on = np.load(FEAT / "biggaba_pair_on.npy")
  bg_off = np.load(FEAT / "biggaba_pair_off.npy")
  n = min(len(bg_on), len(bg_off))
  rng = np.random.default_rng(SEED)
  ridx = rng.choice(n, min(N_SUB, n), replace=False)
  c_off = bg_off[ridx, 0] + 1j * bg_off[ridx, 1]
  c_on = bg_on[ridx, 0] + 1j * bg_on[ridx, 1]
  features(assemble(c_off, c_on), "REF_biggaba")

  # ---- clean-SIM fallback edit_on for the fixed sample subset
  from mrsnet import dataset
  print("loading SIM dataset (one-off)...", flush=True)
  ds = dataset.Dataset.load(str(SIM_DIR), force_clean=True)
  n_sim = len(ds.spectra)
  sidx = np.sort(rng.choice(n_sim, N_SUB, replace=False))
  sim_on = np.empty((N_SUB, L), dtype=np.complex64)
  sim_off = np.empty((N_SUB, L), dtype=np.complex64)
  for j, i in enumerate(sidx):
    sim_on[j], _ = ds.spectra[i]["edit_on"].rescale_fft(high_ppm=-4.5, low_ppm=-1.0, npts=L)
    sim_off[j], _ = ds.spectra[i]["edit_off"].rescale_fft(high_ppm=-4.5, low_ppm=-1.0, npts=L)
  features(assemble(sim_off, sim_on), "SIM_clean")
  np.save(FEAT / "sample_idx.npy", sidx)

  # ---- every export: gan edit_off + SIM edit_on, aligned by dataset index
  import joblib
  dirs = sorted(d for d in RUNS.iterdir() if d.is_dir() and list(d.glob("*.joblib")))
  for d in dirs:
    name = d.name
    if (FEAT / f"{name}__qhid.npy").exists():
      continue
    try:
      obj = joblib.load(sorted(d.glob("*.joblib"))[0])
      if not (isinstance(obj, dict) and "edit_off" in obj):
        print(f"[skip {name}] no edit_off dict", flush=True)
        continue
      arr = np.asarray(obj["edit_off"])
      arr = arr[:, 0] if arr.ndim == 4 else arr          # (N, 2, L)
      if arr.shape[0] != n_sim or arr.shape[-1] != L:
        print(f"[skip {name}] shape {arr.shape} misaligned with SIM {n_sim}", flush=True)
        continue
      c_off = arr[sidx, 0] + 1j * arr[sidx, 1]
      features(assemble(c_off, sim_on), name)
    except Exception as e:  # noqa: BLE001 — one bad export must not kill the sweep
      print(f"[fail {name}] {e}", flush=True)
  print("ALL_DONE", flush=True)


if __name__ == "__main__":
  main()
