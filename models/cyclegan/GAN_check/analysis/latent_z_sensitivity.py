#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""z-sensitivity of a latent-z G_sim_to_exp (R-next prototype, 2026-09-03).

For a trained run dir, draws K latent codes per SIM spectrum and measures, on the smooth
(lowpass k=9) non-ROI delta Δ = G(sim, z) − sim, the same quantities the latent losses target:

  d_z    = E|Δ(x, z1) − Δ(x, z2)|   spread driven by z alone (same content)      -> want ≈ d_real
  d_x    = E|Δ(x1, z) − Δ(x2, z)|   spread driven by content alone (same z)      -> want ≈ 0
  d_real = E|s(r1) − s(r2)|         real pairwise spread (set_latent_targets on the mp pool)
  R2_z   = fraction of Var[Δ] explained by z (one-way ANOVA over the K draws per x)

    .venv/bin/python models/cyclegan/GAN_check/analysis/latent_z_sensitivity.py <run_dir> [<run_dir> ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from mrsnet.generative_data import build_biggaba                       # noqa: E402
from mrsnet import dataset                                             # noqa: E402
from mrsnet.gan_torch.cyclegan_1d import CycleGANConfig, CycleGANTorch, load_training_checkpoint  # noqa: E402

SIM = ROOT / ("data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/"
              "sobol/1.0-adc_normal-0.0-0.03/10000-1")
BG = Path(__file__).resolve().parents[4] / "data/data-biggaba/processed_big_gaba"
N_SIM, K_Z, SEED = 128, 8, 0


def main() -> None:
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  ds = dataset.Dataset.load(str(SIM), force_clean=True)
  sim_arr, _ = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=2048, acquisitions=["edit_off"],
                         datatype=["real", "imaginary"], normalise=True, export_concentrations=False, verbose=0)
  sim = torch.from_numpy(sim_arr[:N_SIM, 0].astype(np.float32)).to(device)
  _, bg_off = build_biggaba(str(BG), mode="off", target_len=2048, post_norm="max", off_sources="mp")
  bg_u = np.unique(bg_off.reshape(len(bg_off), -1), axis=0).reshape(-1, *bg_off.shape[1:])
  bg_t = torch.from_numpy(bg_u.astype(np.float32)).to(device)

  for run in sys.argv[1:]:
    run = Path(run)
    cfg_d = json.loads((run / "checkpoints" / "OFF_model_config.json").read_text())
    cfg_d.setdefault("g_sim_to_exp_latent_inject", "concat")      # pre-FiLM runs (09-03 morning)
    cfg = CycleGANConfig(**{k: v for k, v in cfg_d.items() if k in CycleGANConfig.__dataclass_fields__})
    model = CycleGANTorch(cfg).to(device)
    load_training_checkpoint(str(run / "checkpoints" / "OFF_latest.pt"), model, device)
    model.eval()
    rep = model.set_latent_targets(bg_t, seed=SEED)
    d_real = rep["d_real"]
    n_nr = float((~model._roi_mask(2048, device)).sum().item())
    g = torch.Generator(device="cpu"); g.manual_seed(SEED)
    def gen(z):                                                        # z: (N, dz) -> smooth non-ROI delta
      cond = z.unsqueeze(-1).expand(-1, -1, sim.shape[-1])
      out = torch.cat([model.G_sim_to_exp(sim[i:i + 32], cond[i:i + 32]) for i in range(0, N_SIM, 32)])
      return model._smooth_nonroi(out - sim)
    with torch.no_grad():
      # per-sample z (as in training/export): z-driven spread within a sample
      D = torch.stack([gen(torch.randn(N_SIM, model.latent_dim, generator=g).to(device)) for _ in range(K_Z)])
      # ONE z shared by the whole batch: any remaining spread across samples is content-driven
      Ds = torch.stack([gen(torch.randn(1, model.latent_dim, generator=g).expand(N_SIM, -1).to(device)) for _ in range(K_Z)])
    l1 = lambda a, b: float(((a - b).abs().sum(-1) / n_nr).mean())     # noqa: E731
    d_z = np.mean([l1(D[i], D[j]) for i in range(K_Z) for j in range(i + 1, K_Z)])
    perm = torch.randperm(N_SIM, generator=g).to(device)
    d_x = np.mean([l1(Ds[k], Ds[k][perm]) for k in range(K_Z)])
    var_tot = D.var(dim=(0, 1), unbiased=False).sum()
    var_z = D.var(dim=0, unbiased=False).mean(0).sum()                 # within-x (z-driven)
    r2_z = float(var_z / var_tot)
    print(f"{run.name}\n  d_real {d_real:.5f} (n_real {rep['n_real']}, sub_k {rep['sub_k']} expl {rep['sub_explained']:.3f})"
          f"\n  d_z {d_z:.5f} ({d_z / d_real:.2f}x d_real)   d_x {d_x:.5f} ({d_x / d_real:.2f}x d_real)"
          f"   R2_z {r2_z:.3f}   |mean Δ| {float(D.mean((0, 1)).abs().sum(-1).mean() / n_nr):.5f}", flush=True)


if __name__ == "__main__":
  main()
