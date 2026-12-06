#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Across-epoch stability of Probe T's generator on the FLAT-loss manifold.

Q: loss is flat/oscillating across ep10-50 -- does the EXPORT actually differ, and if so are
its statistical properties stable (reproducible-in-distribution) or wandering?
noise_seed=0 so ROI is bit-identical across epochs -> all difference is the non-ROI generator.
"""
from __future__ import annotations
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))  # repository root
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import (_build_g_sim_to_exp, _highpass, _build_roi_mask)  # noqa
from mrsnet.generative_data import build_biggaba  # noqa
from mrsnet import dataset  # noqa
import json

try:
  from scipy.stats import wasserstein_distance as w1
except Exception:
  w1 = None

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
L, ALPHA, KERN = 2048, 0.5, 33
PT = f"{ROOT}/outputs/runs2/cyc_5met_4096sobol_roi_noise_inject_off_seed123_v1"
SIM = (f"{ROOT}/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/"
       "Cr-GABA-Gln-Glu-NAA/megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
BG = _REPO + "/data/data-biggaba/processed_big_gaba"
EPOCHS = [10, 20, 30, 40, 50]
N = 2000


def run_epoch_fake(cfg, gpath, sim_t, bg_t, roi_mask):
  G = _build_g_sim_to_exp(cfg).to(DEV).eval()
  G.load_state_dict(torch.load(gpath, map_location=DEV))
  rng = np.random.default_rng(0)
  out = np.empty((sim_t.shape[0], 2, L), np.float32)
  with torch.no_grad():
    for s in range(0, sim_t.shape[0], 64):
      sb = sim_t[s:s+64]
      idx = rng.choice(bg_t.shape[0], sb.shape[0], replace=True)
      rb = bg_t[idx]
      raw = G(sb)
      roi_noise = _highpass(rb, KERN)
      roi_part = (sb + ALPHA * roi_noise) * roi_mask
      fake = roi_part + raw * (1.0 - roi_mask)
      out[s:s+64] = fake.cpu().numpy()
  return out


def main():
  cfg = json.load(open(f"{PT}/checkpoint_sweep_10_20_30_40_50/exports/ep020/OFF_model_config.json"))
  ds = dataset.Dataset.load(SIM, force_clean=True)
  sim = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=L, acquisitions=["edit_off"],
                  datatype=["real", "imaginary"], normalise=True,
                  export_concentrations=False, verbose=0)[0][:, 0].astype(np.float32)[:N]
  bg = build_biggaba(BG, mode="off", target_len=L, post_norm="max")[1].astype(np.float32)
  real = bg
  sim_t = torch.from_numpy(sim).to(DEV); bg_t = torch.from_numpy(bg).to(DEV)
  roi_b = _build_roi_mask(L, cfg.get("keep_roi_ppm_ranges", ""), DEV).to(torch.float32)
  roi = roi_b.cpu().numpy().astype(bool); nonroi = ~roi

  fakes = {}
  for e in EPOCHS:
    gp = f"{PT}/checkpoint_sweep_10_20_30_40_50/exports/ep{e:03d}/OFF_EXP_G.pth"
    fakes[e] = run_epoch_fake(cfg, gp, sim_t, bg_t, roi_b)
    print(f"  ran ep{e}")

  rng = np.random.default_rng(0)
  def pooled(a, m, cap=200000):
    v = a[:, :, m].reshape(-1)
    return v[rng.choice(v.size, cap, replace=False)] if v.size > cap else v

  print("\n=== ROI bit-identical across epochs? (max|ep_e - ep20| in ROI) ===")
  for e in EPOCHS:
    print(f"  ep{e}: {np.abs(fakes[e][:, :, roi] - fakes[20][:, :, roi]).max():.2e}")

  print("\n=== per-epoch NON-ROI statistical properties (stability) ===")
  print(f"  {'ep':>4}{'d(fake,real)':>14}{'perbin_std':>12}{'HF_energy':>11}")
  realstats_d = w1(pooled(real, nonroi), pooled(real, nonroi)) if w1 else 0
  for e in EPOCHS:
    d = w1(pooled(fakes[e], nonroi), pooled(real, nonroi)) if w1 else float('nan')
    pbs = fakes[e][:, :, nonroi].std(axis=0).mean()
    hp = _highpass(torch.from_numpy(fakes[e]).to(DEV), KERN).cpu().numpy()
    hfe = np.sqrt((hp[:, :, nonroi]**2).mean())
    print(f"  {e:>4}{d:>14.5f}{pbs:>12.5f}{hfe:>11.5f}")
  print(f"  (sim non-ROI d(sim,real)=0.080; real perbin_std=0.071)")

  print("\n=== how much does NON-ROI G WANDER across epochs? (RMS diff / signal) ===")
  ref = fakes[20][:, :, nonroi].std()
  print(f"  {'pair':>12}{'RMSdiff':>10}{'/signal':>9}{'Pearson r':>11}")
  for a, b in [(10,20),(20,30),(30,40),(40,50),(10,50)]:
    d = fakes[a][:, :, nonroi] - fakes[b][:, :, nonroi]
    r = np.corrcoef(fakes[a][:, :, nonroi].reshape(-1), fakes[b][:, :, nonroi].reshape(-1))[0,1]
    print(f"  ep{a}-ep{b:<7}{np.sqrt((d**2).mean()):>10.5f}{np.sqrt((d**2).mean())/ref:>9.2f}{r:>11.3f}")


if __name__ == "__main__":
  main()
