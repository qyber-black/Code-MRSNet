#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Gate 1 of experiments/2026-08-cfm-residual/design.md.

Builds the arm-C residual set — highpass(sim) + P⊥·CFM-sampled residual, condition =
the drawn construction-donor's envelope (what lowpass(candidate) equals after envelope
substitution) — and computes real-PC capture with the same implementation as gate 0
(realism/residual_pc_capture.py). Prints C alongside the gate-0 baseline / B / self-ref.

Gate 1 rule: C's PC3 capture >= baseline + 2/3 * (B - baseline).

Usage: python -m models.cfm.analysis.gate1_residual_pc_capture --ckpt outputs/cfm/cfm_residual_s1.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "realism"))

from realism_gap_decomposition import lowpass                      # noqa: E402
from residual_pc_capture import resid, top_pcs, capture, renorm    # noqa: E402
from models.cfm.data import load_real_donors                       # noqa: E402
from models.cfm.models import VectorField1D                        # noqa: E402
from lcm_probe import load_basis_matrix                            # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  cache = ROOT / "outputs" / "cache" / "two_sample_panel"
  ap.add_argument("--ckpt", required=True)
  ap.add_argument("--sim", default=str(cache / "sim_10000-1_off_2048.npy"))
  ap.add_argument("--real", default=str(cache / "biggaba_processed_big_gaba_off_2048.npy"))
  ap.add_argument("--n_sim", type=int, default=2000)
  ap.add_argument("--euler_steps", type=int, default=32)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()

  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  ck = torch.load(args.ckpt, map_location=dev)
  assert ck.get("mode") == "residual", "not a residual checkpoint"
  kernel, s = int(ck["kernel"]), float(ck["resid_std"])
  net = VectorField1D(cond_channels=2).to(dev)
  net.load_state_dict(ck["state"])
  net.eval()

  sim = renorm(np.load(args.sim).astype(np.float32))
  real = renorm(np.load(args.real).astype(np.float32))
  perm = np.random.default_rng(12345).permutation(len(real))
  constr, score = real[perm[:318]], real[perm[318:]]
  rng = np.random.default_rng(args.seed)
  sim = sim[rng.permutation(len(sim))[: args.n_sim]]
  L = sim.shape[-1]

  # Reference sets, identical to gate 0.
  R_score = resid(score, kernel)
  R_constr = resid(constr, kernel)
  R_sim = resid(sim, kernel)
  pcs_real, var_real = top_pcs(R_score, k=10)
  pcs_sim, _ = top_pcs(R_sim, k=10)
  pcs_constr, _ = top_pcs(R_constr, k=10)

  # Smooth-basis P-perp (same construction as gate 0c).
  B = load_basis_matrix(["Cr", "GABA", "Gln", "Glu", "NAA"], L)
  B_sm = (lowpass(B.real.T, kernel) + 1j * lowpass(B.imag.T, kernel)).T
  cols = np.concatenate([np.concatenate([B_sm.real, -B_sm.imag], axis=0),
                         np.concatenate([B_sm.imag, B_sm.real], axis=0)], axis=1)
  Q, _ = np.linalg.qr(cols)

  # Arm C: condition = the drawn donor's envelope (== lowpass of the substituted candidate).
  j = rng.integers(0, len(constr), len(sim))
  env = np.stack([lowpass(constr[j, 0], kernel), lowpass(constr[j, 1], kernel)], axis=1)
  cond = torch.tensor(env, device=dev)
  out = np.empty((len(sim), 2, L), dtype=np.float32)
  g = torch.Generator(device=dev.type).manual_seed(args.seed)
  with torch.no_grad():
    for a in range(0, len(sim), 256):
      b = min(a + 256, len(sim))
      c = cond[a:b]
      x = torch.randn((b - a, 2, L), device=dev, generator=g)
      for n in range(args.euler_steps):
        t = torch.full((b - a,), n / args.euler_steps, device=dev)
        x = x + net(x, t, c) / args.euler_steps
      out[a:b] = x.cpu().numpy()
  r_gen = (out * s).reshape(len(sim), 2 * L)
  r_gen = r_gen - (r_gen @ Q) @ Q.T                    # P-perp
  R_c = R_sim + r_gen.astype(np.float32)

  # Arm B for side-by-side (same draw logic as gate 0c).
  paste = R_constr[rng.integers(0, len(R_constr), len(R_sim))]
  paste = paste - (paste @ Q) @ Q.T
  R_b = R_sim + paste

  pcs_c, _ = top_pcs(R_c, k=10)
  pcs_b, _ = top_pcs(R_b, k=10)
  gen_rms = float(np.sqrt((r_gen ** 2).mean()))
  real_rms = float(np.sqrt((R_constr ** 2).mean()))
  print(f"[gate1] generated residual RMS {gen_rms:.5f} vs real residual RMS {real_rms:.5f}")
  print("\nreal PC | var% | baseline(env-only) | B(paste) | C(CFM) | self-ref")
  for k in range(6):
    v = pcs_real[k]
    print(f"  PC{k+1}  {var_real[k]*100:5.1f}%   {capture(v, pcs_sim):.3f}   "
          f"{capture(v, pcs_b):.3f}   {capture(v, pcs_c):.3f}   {capture(v, pcs_constr):.3f}")
  b3, c3, base3 = capture(pcs_real[2], pcs_b), capture(pcs_real[2], pcs_c), capture(pcs_real[2], pcs_sim)
  thr = base3 + (2.0 / 3.0) * (b3 - base3)
  print(f"\n[gate1] PC3: C {c3:.3f} vs threshold {thr:.3f} (baseline {base3:.3f}, B {b3:.3f}) "
        f"-> {'PASS' if c3 >= thr else 'FAIL'}")


if __name__ == "__main__":
  main()
