# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

# models/cfm/export_cfm.py - sample the spectral CFM with frozen-Q label guidance
#
# Euler ODE over the trained vector field; after each step a guidance update
# pulls the state back toward the sample's true concentration reading:
#   x <- x - (lam / N) * grad_x || Q(x) - y ||^2
# lam = 0 is the pure transport (expected label death, the disqualification
# control); larger lam trades realism for label preservation. One joblib per
# (seed, lam) pair, gan_path convention (edit_off only, max-abs renorm).
#
#   python -m models.cfm.export_cfm --ckpt outputs/cfm/cfm_s1.pt \
#       --q outputs/cfm/q_robust/q_robust.pt --lam 3.0 \
#       --out outputs/cfm/cand_cfm_lam3_s1.joblib

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch

from models.cfm.data import load_conc, load_sim, renorm
from models.cfm.models import QEncoder1D, VectorField1D


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--ckpt", required=True)
  ap.add_argument("--q", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--lam", type=float, required=True)
  ap.add_argument("--ode_steps", type=int, default=100)
  ap.add_argument("--alpha", type=float, default=1.0,
                  help="scale of the final (x' - x0) delta, 1.0 = full transport")
  ap.add_argument("--chunk", type=int, default=256)
  args = ap.parse_args()

  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  net = VectorField1D().to(dev)
  net.load_state_dict(torch.load(args.ckpt, map_location=dev, weights_only=False)["state"])
  net.eval()

  qck = torch.load(args.q, map_location=dev, weights_only=False)
  q = QEncoder1D(qck["in_channels"], qck["out_features"]).to(dev)
  q.load_state_dict(qck["state"])
  q.eval()
  for p in q.parameters():
    p.requires_grad_(False)

  sim = load_sim()
  y = torch.tensor(load_conc(), device=dev)
  N = args.ode_steps
  out = np.empty_like(sim)

  for i in range(0, len(sim), args.chunk):
    x0 = torch.tensor(sim[i:i + args.chunk], device=dev)
    yb = y[i:i + args.chunk]
    x = x0.clone()
    for k in range(N):
      t = torch.full((len(x),), k / N, device=dev)
      with torch.no_grad():
        x = x + net(x, t) / N
      if args.lam > 0:
        xg = x.detach().requires_grad_(True)
        loss = torch.sum((q(xg) - yb) ** 2)
        (g,) = torch.autograd.grad(loss, xg)
        x = (xg - (args.lam / N) * g).detach()
    out[i:i + args.chunk] = (x0 + args.alpha * (x - x0)).cpu().numpy()
    if (i // args.chunk) % 10 == 0:
      print(f"[export] {i + len(x0)}/{len(sim)}", flush=True)

  with torch.no_grad():
    pred = []
    for i in range(0, len(out), 512):
      pred.append(q(torch.tensor(out[i:i + 512], device=dev)).cpu().numpy())
    pred = np.concatenate(pred)
  yc = y.cpu().numpy()
  rs = [float(np.corrcoef(pred[:, k], yc[:, k])[0, 1]) for k in range(yc.shape[1])]
  print(f"[export] Q-readback r per met {np.round(rs, 3)} mean {np.mean(rs):.3f}", flush=True)

  Xn = renorm(out)
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  joblib.dump({"edit_off": Xn[:, None, :, :]}, args.out)
  print(f"[export] wrote {args.out}", flush=True)


if __name__ == "__main__":
  main()
