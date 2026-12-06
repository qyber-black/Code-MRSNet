# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Train the SIM-only teacher quantifier and fit the physics model."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from models.flow.config import DataConfig, QPMTrainConfig, ensure_dir, save_config
from models.flow.data import chunk_iterable, load_sim_data, split_arrays, to_torch
from models.flow.io import save_torch_checkpoint
from models.flow.losses import concentration_loss
from models.flow.models import ConcentrationEncoder1D, LinearPhysicsModel1D


def _device_from_arg(name: str) -> torch.device:
  if name == "auto":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
  return torch.device(name)


def _log(message: str) -> None:
  print(message, flush=True)


def _evaluate(
    model: ConcentrationEncoder1D,
    x_val: np.ndarray | None,
    y_val: np.ndarray | None,
    *,
    batch_size: int,
    device: torch.device,
    max_val_batches: int = 0,
) -> dict[str, float]:
  if x_val is None or y_val is None:
    return {"val_loss": float("nan"), "val_mae": float("nan")}
  model.eval()
  total = 0.0
  mae = 0.0
  n = 0
  with torch.no_grad():
    for step_idx, idx in enumerate(range(0, x_val.shape[0], batch_size)):
      if max_val_batches > 0 and step_idx >= max_val_batches:
        break
      xb = to_torch(x_val[idx:idx + batch_size], device)
      yb = to_torch(y_val[idx:idx + batch_size], device)
      pred = model(xb)
      loss = concentration_loss(pred, yb)
      total += float(loss.item()) * xb.shape[0]
      mae += float(torch.mean(torch.abs(pred - yb)).item()) * xb.shape[0]
      n += xb.shape[0]
  return {"val_loss": total / max(n, 1), "val_mae": mae / max(n, 1)}


def main() -> None:
  parser = argparse.ArgumentParser(description="Train flow-framework Q teacher + PM")
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--biggaba-root", default="")
  parser.add_argument("--benchmark-path", default="")
  parser.add_argument("--mode", choices=["on", "off"], default="off")
  parser.add_argument("--target-spec-len", type=int, default=2048)
  parser.add_argument("--sim-data", choices=["clean", "noise"], default="clean")
  parser.add_argument("--val-ratio", type=float, default=0.1)
  parser.add_argument("--val-seed", type=int, default=42)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--epochs", type=int, default=40)
  parser.add_argument("--lr", type=float, default=2e-4)
  parser.add_argument("--weight-decay", type=float, default=1e-5)
  parser.add_argument("--q-base", type=int, default=64)
  parser.add_argument("--physics-ridge", type=float, default=1e-4)
  parser.add_argument("--max-train-batches", type=int, default=0)
  parser.add_argument("--max-val-batches", type=int, default=0)
  parser.add_argument("--output-dir", default="outputs/flow_runs/qpm")
  parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  args = parser.parse_args()

  data_cfg = DataConfig(
      sim_path=args.sim_path,
      biggaba_root=args.biggaba_root,
      benchmark_path=args.benchmark_path,
      mode=args.mode,
      target_spec_len=args.target_spec_len,
      sim_data=args.sim_data,
      val_ratio=args.val_ratio,
      val_seed=args.val_seed,
  )
  train_cfg = QPMTrainConfig(
      batch_size=args.batch_size,
      epochs=args.epochs,
      lr=args.lr,
      weight_decay=args.weight_decay,
      q_base=args.q_base,
      physics_ridge=args.physics_ridge,
      max_train_batches=args.max_train_batches,
      max_val_batches=args.max_val_batches,
      output_dir=args.output_dir,
  )
  out_dir = ensure_dir(train_cfg.output_dir)
  device = _device_from_arg(args.device)
  _log(f"[qpm] output_dir={out_dir}")
  _log(f"[qpm] device={device}")
  _log(f"[qpm] loading sim data from {data_cfg.sim_path}")

  x_sim, y_sim, metabolites = load_sim_data(data_cfg, normalise=True, force_clean=(args.sim_data == "clean"))
  split = split_arrays(x_sim, y_sim, data_cfg.val_ratio, data_cfg.val_seed)
  num_metabolites = y_sim.shape[1]
  _log(
      "[qpm] split sizes: "
      f"train={split.train_x.shape[0]} val={0 if split.val_x is None else split.val_x.shape[0]} "
      f"metabolites={num_metabolites}"
  )

  model = ConcentrationEncoder1D(in_channels=2, out_features=num_metabolites, base=train_cfg.q_base).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

  history: list[dict[str, float]] = []
  best_val_mae = None
  best_state = None
  for epoch in range(1, train_cfg.epochs + 1):
    model.train()
    train_total = 0.0
    train_mae = 0.0
    n = 0
    train_batches = list(chunk_iterable(split.train_x.shape[0], train_cfg.batch_size, seed=data_cfg.val_seed + epoch))
    if train_cfg.max_train_batches > 0:
      train_batches = train_batches[:train_cfg.max_train_batches]
    _log(f"[qpm] epoch={epoch} train_batches={len(train_batches)}")
    for batch_idx in train_batches:
      xb = to_torch(split.train_x[batch_idx], device)
      yb = to_torch(split.train_y[batch_idx], device)
      optimizer.zero_grad(set_to_none=True)
      pred = model(xb)
      loss = concentration_loss(pred, yb)
      loss.backward()
      optimizer.step()
      train_total += float(loss.item()) * xb.shape[0]
      train_mae += float(torch.mean(torch.abs(pred - yb)).item()) * xb.shape[0]
      n += xb.shape[0]

    train_metrics = {"train_loss": train_total / max(n, 1), "train_mae": train_mae / max(n, 1)}
    val_metrics = _evaluate(
        model,
        split.val_x,
        split.val_y,
        batch_size=train_cfg.batch_size,
        device=device,
        max_val_batches=train_cfg.max_val_batches,
    )
    metrics = {"epoch": epoch, **train_metrics, **val_metrics}
    history.append(metrics)
    if np.isfinite(val_metrics["val_mae"]) and (best_val_mae is None or val_metrics["val_mae"] < best_val_mae):
      best_val_mae = val_metrics["val_mae"]
      best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    print(json.dumps(metrics))

  if best_state is not None:
    model.load_state_dict(best_state)

  basis_x, basis_y, _ = load_sim_data(data_cfg, normalise=False, force_clean=True)
  basis_split = split_arrays(basis_x, basis_y, data_cfg.val_ratio, data_cfg.val_seed)
  physics = LinearPhysicsModel1D.from_data(
      basis_split.train_x,
      basis_split.train_y,
      ridge=train_cfg.physics_ridge,
      normalize_output=True,
  )
  physics_payload = {
      "basis": physics.basis.detach().cpu().numpy(),
      "q_min": physics.q_min.detach().cpu().numpy().reshape(-1),
      "q_max": (physics.q_min + physics.q_scale).detach().cpu().numpy().reshape(-1),
  }

  ckpt_path = out_dir / "qpm_best.pt"
  save_torch_checkpoint(
      ckpt_path,
      {
          "teacher_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
          "teacher_cfg": {"in_channels": 2, "num_metabolites": num_metabolites, "q_base": train_cfg.q_base},
          "physics": physics_payload,
          "metabolites": metabolites,
          "history": history,
          "best_val_mae": best_val_mae,
          "data_config": asdict(data_cfg),
          "train_config": asdict(train_cfg),
      },
  )
  save_config(out_dir / "run_config.json", data_config=data_cfg, train_config=train_cfg, metabolites=metabolites)
  Path(out_dir / "history.json").write_text(json.dumps(history, indent=2))
  print(f"Saved best Q+PM bundle to {ckpt_path}")


if __name__ == "__main__":
  main()
