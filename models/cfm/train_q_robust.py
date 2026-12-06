# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

# models/cfm/train_q_robust.py - frozen label anchor, nuisance-robust variant
#
# The clean-SIM-only teacher (outputs/cfm/qpm_teacher) fails acceptance on
# envelope-substituted spectra (Gln/Glu r ~ 0.43), so its guidance would veto
# benign realism changes. Fix: train on multiple label-preserving views of each
# SIM sample - clean + the three envelope-only exports (label-safety of the
# envelope component is established downstream) - with shared labels.
#
#   python -m models.cfm.train_q_robust --out outputs/cfm/q_robust

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.cfm.data import ROOT, load_candidate, load_conc, load_sim, val_split
from models.cfm.models import QEncoder1D


def per_met_r(p: np.ndarray, y: np.ndarray) -> list[float]:
  return [float(np.corrcoef(p[:, k], y[:, k])[0, 1]) for k in range(y.shape[1])]


def predict(model: QEncoder1D, x: np.ndarray, device: torch.device) -> np.ndarray:
  out = []
  model.eval()
  with torch.no_grad():
    for i in range(0, len(x), 512):
      xb = torch.tensor(x[i:i + 512], dtype=torch.float32, device=device)
      out.append(model(xb).cpu().numpy())
  return np.concatenate(out)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", default="outputs/cfm/q_robust")
  ap.add_argument("--epochs", type=int, default=15)
  ap.add_argument("--batch", type=int, default=64)
  ap.add_argument("--lr", type=float, default=2e-4)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()

  torch.manual_seed(args.seed)
  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  y = load_conc()
  views = [load_sim()]
  for s in (1, 2, 3):
    views.append(load_candidate(ROOT / f"outputs/realism/cand_envonly_s{s}.joblib"))
  tr_idx, va_idx = val_split(len(y))

  model = QEncoder1D(2, y.shape[1]).to(dev)
  opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
  yt = torch.tensor(y, dtype=torch.float32, device=dev)

  for ep in range(1, args.epochs + 1):
    model.train()
    perm = np.random.default_rng(args.seed * 1000 + ep).permutation(tr_idx)
    losses = []
    for i in range(0, len(perm), args.batch):
      idx = perm[i:i + args.batch]
      v = np.random.default_rng(ep * 100000 + i).integers(0, len(views), len(idx))
      xb = np.stack([views[vi][j] for vi, j in zip(v, idx)])
      xb = torch.tensor(xb, dtype=torch.float32, device=dev)
      loss = torch.mean((model(xb) - yt[idx]) ** 2)
      opt.zero_grad(); loss.backward(); opt.step()
      losses.append(float(loss.item()))
    print(f"[q_robust] epoch {ep} train_mse {np.mean(losses):.5f}", flush=True)

  report = {}
  for name, x in [("clean_val", views[0][va_idx]), ("envonly_s1_val", views[1][va_idx])]:
    rs = per_met_r(predict(model, x, dev), y[va_idx])
    report[name] = dict(zip(["Cr", "GABA", "Gln", "Glu", "NAA"], np.round(rs, 3).tolist()))
    print(f"[q_robust] {name} r: {report[name]} mean {np.mean(rs):.3f}", flush=True)

  out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
  torch.save({"state": model.state_dict(), "in_channels": 2, "out_features": y.shape[1],
              "views": "clean+envonly_s1..3", "seed": args.seed}, out / "q_robust.pt")
  (out / "acceptance.json").write_text(json.dumps(report, indent=2))
  print(f"[q_robust] saved {out}/q_robust.pt", flush=True)


if __name__ == "__main__":
  main()
