# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

# models/cfm/train_cfm.py - spectral OT-CFM, clean SIM -> BigGABA donor half
#
# Unconditional vector field; label protection is applied at sampling time as
# frozen-Q guidance (models/cfm/export_cfm.py), so one training serves every
# guidance strength.
#
#   python -m models.cfm.train_cfm --seed 1 --out outputs/cfm/cfm_s1.pt

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from models.cfm.data import load_real_donors, load_sim, val_split
from models.cfm.models import VectorField1D


def train_residual(args) -> None:
  """Conditional CFM over donor RESIDUALS (2026-08-cfm-residual design, arm C).

  Pairs are construction-level: each donor's own lowpass envelope is the condition,
  its own high-pass residual (kernel 129, same as the envelope machinery) is the
  target. Noise -> residual flow; at export the condition is the candidate's lowpass.
  """
  import sys
  sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "realism"))
  from realism_gap_decomposition import lowpass

  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  donors = load_real_donors()                                  # (318, 2, 2048)
  k = args.kernel
  env = np.stack([lowpass(donors[:, 0], k), lowpass(donors[:, 1], k)], axis=1)
  res = donors - env
  s = float(res.std())
  tr, va = val_split(len(donors), ratio=0.1, seed=42)
  cond_t = torch.tensor(env, device=dev)
  res_t = torch.tensor(res / s, device=dev)
  print(f"[cfm-res] donors {donors.shape} resid_std {s:.5f} train {len(tr)} val {len(va)}",
        flush=True)

  net = VectorField1D(cond_channels=2).to(dev)
  opt = torch.optim.Adam(net.parameters(), lr=args.lr)
  B = args.batch
  for step in range(args.steps):
    i = torch.tensor(rng.choice(tr, B), device=dev)
    x1, c = res_t[i], cond_t[i]
    x0 = torch.randn_like(x1)
    t = torch.rand(B, device=dev)
    xt = (1 - t.view(-1, 1, 1)) * x0 + t.view(-1, 1, 1) * x1
    loss = torch.mean((net(xt, t, c) - (x1 - x0)) ** 2)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == args.steps - 1:
      with torch.no_grad():
        iv = torch.tensor(va, device=dev)
        x1v, cv = res_t[iv], cond_t[iv]
        x0v = torch.randn_like(x1v)
        tv = torch.rand(len(va), device=dev)
        xtv = (1 - tv.view(-1, 1, 1)) * x0v + tv.view(-1, 1, 1) * x1v
        vloss = torch.mean((net(xtv, tv, cv) - (x1v - x0v)) ** 2).item()
      print(f"[cfm-res] step {step} loss {loss.item():.5f} val {vloss:.5f}", flush=True)

  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  torch.save({"state": net.state_dict(), "seed": args.seed, "steps": args.steps,
              "mode": "residual", "resid_std": s, "kernel": k,
              "cond_channels": 2}, args.out)
  print(f"[cfm-res] saved {args.out}", flush=True)


def _nonroi_weight(L: int) -> np.ndarray:
  """Cosine-tapered non-ROI weight, identical windows/taper to export_candidate.py."""
  pos = -np.linspace(-4.5, -1.0, L)
  w = np.ones(L, dtype=np.float32)
  for c, hw in ((3.8, 0.15), (3.1, 0.25), (2.175, 0.375)):
    ramp = np.clip((np.abs(pos - c) - hw) / 0.03, 0.0, 1.0)
    w = np.minimum(w, (0.5 - 0.5 * np.cos(np.pi * ramp)).astype(np.float32))
  return w


def train_residual_v2(args) -> None:
  """v2 (design.md 08-17 late addendum): paired OFF/ON, masked targets, per-pair scale
  factored out (lognormal), synchronized shift + cond gain-jitter augmentation.
  x = [off_res, on_res] (4 ch), cond = [off_env, on_env] (4 ch), both non-ROI-masked."""
  import sys
  sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "realism"))
  from realism_gap_decomposition import lowpass
  from models.cfm.data import load_paired_donors

  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  on, off, constr = load_paired_donors()
  on, off = on[constr], off[constr]
  n, _, L = off.shape
  k = args.kernel
  w = _nonroi_weight(L)[None, None, :]

  def env_res(x):
    e = np.stack([lowpass(x[:, 0], k), lowpass(x[:, 1], k)], axis=1)
    return e.astype(np.float32), ((x - e) * w).astype(np.float32)

  env_off, res_off = env_res(off)
  env_on, res_on = env_res(on)
  res = np.concatenate([res_off, res_on], axis=1)              # (n, 4, L)
  env = np.concatenate([env_off, env_on], axis=1)              # (n, 4, L)
  s = np.sqrt((res ** 2).reshape(n, -1).mean(axis=1)) + 1e-12  # per-pair RMS
  log_s = np.log(s)
  shape = (res / s[:, None, None]).astype(np.float32)
  tr, va = val_split(n, ratio=0.1, seed=42)
  s_mu, s_sigma = float(log_s[tr].mean()), float(log_s[tr].std())
  print(f"[cfm-v2] pairs {n} train {len(tr)} val {len(va)} L {L} "
        f"scale lognormal mu {s_mu:.3f} sigma {s_sigma:.3f} uncond {args.uncond}", flush=True)

  env_t = torch.tensor(env, device=dev)
  shp_t = torch.tensor(shape, device=dev)
  cond_ch = 0 if args.uncond else 4
  net = VectorField1D(in_channels=4, cond_channels=cond_ch).to(dev)
  opt = torch.optim.Adam(net.parameters(), lr=args.lr)
  B = args.batch

  def batch(idx_pool, train):
    i = torch.tensor(rng.choice(idx_pool, B), device=dev)
    x1, c = shp_t[i], env_t[i]
    if train:
      sh = int(rng.integers(-3, 4))
      if sh:
        x1 = torch.roll(x1, sh, dims=-1)
        c = torch.roll(c, sh, dims=-1)
      g = torch.tensor(rng.uniform(0.9, 1.1, (B, 1, 1)).astype(np.float32), device=dev)
      c = c * g
    return x1, (None if args.uncond else c)

  for step in range(args.steps):
    x1, c = batch(tr, True)
    x0 = torch.randn_like(x1)
    t = torch.rand(B, device=dev)
    xt = (1 - t.view(-1, 1, 1)) * x0 + t.view(-1, 1, 1) * x1
    loss = torch.mean((net(xt, t, c) - (x1 - x0)) ** 2)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == args.steps - 1:
      with torch.no_grad():
        x1v, cv = batch(va, False)
        x0v = torch.randn_like(x1v)
        tv = torch.rand(B, device=dev)
        xtv = (1 - tv.view(-1, 1, 1)) * x0v + tv.view(-1, 1, 1) * x1v
        vloss = torch.mean((net(xtv, tv, cv) - (x1v - x0v)) ** 2).item()
      print(f"[cfm-v2] step {step} loss {loss.item():.5f} val {vloss:.5f}", flush=True)

  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  torch.save({"state": net.state_dict(), "seed": args.seed, "steps": args.steps,
              "mode": "residual_v2", "kernel": k, "cond_channels": cond_ch,
              "scale_mu": s_mu, "scale_sigma": s_sigma}, args.out)
  print(f"[cfm-v2] saved {args.out}", flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--seed", type=int, required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--steps", type=int, default=6000)
  ap.add_argument("--batch", type=int, default=64)
  ap.add_argument("--lr", type=float, default=2e-4)
  ap.add_argument("--uncond", action="store_true",
                  help="residual modes: train WITHOUT conditioning (ablation A1)")
  ap.add_argument("--mode", choices=["transport", "residual", "residual_v2"], default="transport",
                  help="transport = original spectral OT-CFM (closed 08-13); "
                       "residual = conditional residual CFM (2026-08-cfm-residual)")
  ap.add_argument("--kernel", type=int, default=129)
  args = ap.parse_args()

  if args.mode == "residual":
    train_residual(args)
    return
  if args.mode == "residual_v2":
    train_residual_v2(args)
    return

  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  sim = torch.tensor(load_sim(), device=dev)           # (10000, 2, 2048)
  real = torch.tensor(load_real_donors(), device=dev)  # (318, 2, 2048)
  print(f"[cfm] sim {tuple(sim.shape)} real {tuple(real.shape)} device {dev}", flush=True)

  net = VectorField1D().to(dev)
  opt = torch.optim.Adam(net.parameters(), lr=args.lr)
  B = args.batch

  for step in range(args.steps):
    i = torch.tensor(rng.integers(0, len(sim), B), device=dev)
    j = torch.tensor(rng.integers(0, len(real), B), device=dev)
    x0, x1 = sim[i], real[j]
    # minibatch exact OT pairing, L2 cost in spectrum space
    cost = torch.cdist(x0.reshape(B, -1), x1.reshape(B, -1)).cpu().numpy()
    ri, ci = linear_sum_assignment(cost)
    x0 = x0[torch.as_tensor(ri, device=dev)]
    x1 = x1[torch.as_tensor(ci, device=dev)]
    t = torch.rand(B, device=dev)
    xt = (1 - t.view(-1, 1, 1)) * x0 + t.view(-1, 1, 1) * x1
    loss = torch.mean((net(xt, t) - (x1 - x0)) ** 2)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == args.steps - 1:
      print(f"[cfm] step {step} loss {loss.item():.5f}", flush=True)

  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  torch.save({"state": net.state_dict(), "seed": args.seed, "steps": args.steps}, args.out)
  print(f"[cfm] saved {args.out}", flush=True)


if __name__ == "__main__":
  main()
