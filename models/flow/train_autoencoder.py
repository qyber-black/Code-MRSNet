# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Train the content autoencoder on PM content plus SIM clean spectra."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from models.flow.config import AutoencoderTrainConfig, DataConfig, ensure_dir, save_config
from models.flow.data import load_sim_data, split_arrays, to_torch
from models.flow.io import load_qpm_bundle, save_torch_checkpoint
from models.flow.losses import concentration_loss
from models.flow.models import ContentAutoencoder


def _device_from_arg(name: str) -> torch.device:
  if name == "auto":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
  return torch.device(name)


def _resolve_qpm_ckpt(path_like: str) -> Path:
  path = Path(path_like)
  if path.is_dir():
    candidate = path / "qpm_best.pt"
    if candidate.exists():
      return candidate
  return path


def _paired_batches(
    size_a: int,
    size_b: int,
    batch_size: int,
    *,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
  rng = np.random.default_rng(seed)
  idx_a = rng.permutation(size_a)
  idx_b = rng.permutation(size_b)
  half = max(1, batch_size // 2)
  batches: list[tuple[np.ndarray, np.ndarray]] = []
  pos_a = 0
  pos_b = 0
  steps = max((size_a + half - 1) // half, (size_b + half - 1) // half)
  for _ in range(max(steps, 1)):
    if pos_a + half > size_a:
      idx_a = rng.permutation(size_a)
      pos_a = 0
    if pos_b + half > size_b:
      idx_b = rng.permutation(size_b)
      pos_b = 0
    batches.append((idx_a[pos_a:pos_a + half], idx_b[pos_b:pos_b + half]))
    pos_a += half
    pos_b += half
  return batches


def _concat_batch(
    x_a: np.ndarray,
    y_a: np.ndarray,
    x_b: np.ndarray,
    y_b: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  batch_x = np.concatenate([x_a[idx_a], x_b[idx_b]], axis=0).astype(np.float32, copy=False)
  batch_y = np.concatenate([y_a[idx_a], y_b[idx_b]], axis=0).astype(np.float32, copy=False)
  return batch_x, batch_y


def _log(message: str) -> None:
  print(message, flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description="Train flow-framework content autoencoder")
  parser.add_argument("--sim-path", required=True)
  parser.add_argument("--biggaba-root", default="")
  parser.add_argument("--benchmark-path", default="")
  parser.add_argument("--mode", choices=["on", "off"], default="off")
  parser.add_argument("--target-spec-len", type=int, default=2048)
  parser.add_argument("--val-ratio", type=float, default=0.1)
  parser.add_argument("--val-seed", type=int, default=42)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--epochs", type=int, default=60)
  parser.add_argument("--lr", type=float, default=2e-4)
  parser.add_argument("--weight-decay", type=float, default=1e-5)
  parser.add_argument("--latent-channels", type=int, default=16)
  parser.add_argument("--base-channels", type=int, default=32)
  parser.add_argument("--lambda-teacher", type=float, default=0.0)
  parser.add_argument("--max-train-batches", type=int, default=0)
  parser.add_argument("--max-val-batches", type=int, default=0)
  parser.add_argument("--qpm-ckpt", required=True)
  parser.add_argument("--output-dir", default="outputs/flow_runs/content_ae")
  parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
  args = parser.parse_args()

  data_cfg = DataConfig(
      sim_path=args.sim_path,
      biggaba_root=args.biggaba_root,
      benchmark_path=args.benchmark_path,
      mode=args.mode,
      target_spec_len=args.target_spec_len,
      sim_data="clean",
      val_ratio=args.val_ratio,
      val_seed=args.val_seed,
  )
  train_cfg = AutoencoderTrainConfig(
      batch_size=args.batch_size,
      epochs=args.epochs,
      lr=args.lr,
      weight_decay=args.weight_decay,
      latent_channels=args.latent_channels,
      base_channels=args.base_channels,
      lambda_teacher=args.lambda_teacher,
      max_train_batches=args.max_train_batches,
      max_val_batches=args.max_val_batches,
      output_dir=args.output_dir,
  )

  out_dir = ensure_dir(train_cfg.output_dir)
  device = _device_from_arg(args.device)
  _log(f"[content_ae] output_dir={out_dir}")
  _log(f"[content_ae] device={device}")
  _log(f"[content_ae] loading qpm bundle from {_resolve_qpm_ckpt(args.qpm_ckpt)}")
  qpm_bundle = load_qpm_bundle(_resolve_qpm_ckpt(args.qpm_ckpt), device)
  teacher = qpm_bundle["teacher"]
  physics = qpm_bundle["physics"]
  teacher.eval()
  physics.eval()
  for module in (teacher, physics):
    for param in module.parameters():
      param.requires_grad_(False)

  _log(f"[content_ae] loading sim data from {data_cfg.sim_path}")
  sim_clean, conc, metabolites = load_sim_data(data_cfg, normalise=True, force_clean=True)
  _log(
      "[content_ae] sim loaded: "
      f"spectra={tuple(sim_clean.shape)} conc={tuple(conc.shape)} metabolites={len(metabolites)}"
  )
  conc_t = torch.from_numpy(np.asarray(conc, dtype=np.float32)).to(device)
  _log("[content_ae] generating PM content")
  with torch.no_grad():
    params = physics.quantity_to_param(conc_t)
    pm_content = physics(params).detach().cpu().numpy().astype(np.float32)
  _log(f"[content_ae] pm content shape={tuple(pm_content.shape)}")
  split_sim = split_arrays(sim_clean, conc, data_cfg.val_ratio, data_cfg.val_seed)
  split_pm = split_arrays(pm_content, conc, data_cfg.val_ratio, data_cfg.val_seed)
  _log(
      "[content_ae] split sizes: "
      f"sim_train={split_sim.train_x.shape[0]} sim_val={0 if split_sim.val_x is None else split_sim.val_x.shape[0]} "
      f"pm_train={split_pm.train_x.shape[0]} pm_val={0 if split_pm.val_x is None else split_pm.val_x.shape[0]}"
  )

  model = ContentAutoencoder(latent_channels=train_cfg.latent_channels, base=train_cfg.base_channels).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
  history: list[dict[str, float]] = []
  best_val = None
  best_state = None

  for epoch in range(1, train_cfg.epochs + 1):
    model.train()
    total = 0.0
    total_recon = 0.0
    total_teacher = 0.0
    n = 0
    train_batches = _paired_batches(
        split_sim.train_x.shape[0],
        split_pm.train_x.shape[0],
        train_cfg.batch_size,
        seed=data_cfg.val_seed + epoch,
    )
    if train_cfg.max_train_batches > 0:
      train_batches = train_batches[:train_cfg.max_train_batches]
    _log(f"[content_ae] epoch={epoch} train_batches={len(train_batches)}")
    for idx_a, idx_b in train_batches:
      xb_np, yb_np = _concat_batch(
          split_sim.train_x,
          split_sim.train_y,
          split_pm.train_x,
          split_pm.train_y,
          idx_a,
          idx_b,
      )
      xb = to_torch(xb_np, device)
      yb = to_torch(yb_np, device)
      optimizer.zero_grad(set_to_none=True)
      _, recon = model(xb)
      loss_recon = torch.nn.functional.l1_loss(recon, xb)
      if train_cfg.lambda_teacher > 0.0:
        pred_q = teacher(recon)
        loss_teacher = concentration_loss(pred_q, yb)
      else:
        loss_teacher = torch.zeros((), device=device, dtype=loss_recon.dtype)
      loss = loss_recon + (train_cfg.lambda_teacher * loss_teacher)
      loss.backward()
      optimizer.step()
      total += float(loss.item()) * xb.shape[0]
      total_recon += float(loss_recon.item()) * xb.shape[0]
      total_teacher += float(loss_teacher.item()) * xb.shape[0]
      n += xb.shape[0]

    metrics = {
        "epoch": epoch,
        "train_loss": total / max(n, 1),
        "train_recon": total_recon / max(n, 1),
        "train_teacher": total_teacher / max(n, 1),
    }
    if split_sim.val_x is not None and split_pm.val_x is not None:
      model.eval()
      val_total = 0.0
      val_recon = 0.0
      val_teacher = 0.0
      n_val = 0
      val_batches = _paired_batches(
          split_sim.val_x.shape[0],
          split_pm.val_x.shape[0],
          train_cfg.batch_size,
          seed=10_000 + data_cfg.val_seed + epoch,
      )
      if train_cfg.max_val_batches > 0:
        val_batches = val_batches[:train_cfg.max_val_batches]
      with torch.no_grad():
        for idx_a, idx_b in val_batches:
          xb_np, yb_np = _concat_batch(
              split_sim.val_x,
              split_sim.val_y,
              split_pm.val_x,
              split_pm.val_y,
              idx_a,
              idx_b,
          )
          xb = to_torch(xb_np, device)
          yb = to_torch(yb_np, device)
          _, recon = model(xb)
          loss_recon = torch.nn.functional.l1_loss(recon, xb)
          if train_cfg.lambda_teacher > 0.0:
            pred_q = teacher(recon)
            loss_teacher = concentration_loss(pred_q, yb)
          else:
            loss_teacher = torch.zeros((), device=device, dtype=loss_recon.dtype)
          loss = loss_recon + (train_cfg.lambda_teacher * loss_teacher)
          val_total += float(loss.item()) * xb.shape[0]
          val_recon += float(loss_recon.item()) * xb.shape[0]
          val_teacher += float(loss_teacher.item()) * xb.shape[0]
          n_val += xb.shape[0]
      metrics.update(
          {
              "val_loss": val_total / max(n_val, 1),
              "val_recon": val_recon / max(n_val, 1),
              "val_teacher": val_teacher / max(n_val, 1),
          }
      )
      if best_val is None or metrics["val_loss"] < best_val:
        best_val = metrics["val_loss"]
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    history.append(metrics)
    print(json.dumps(metrics))

  if best_state is not None:
    model.load_state_dict(best_state)

  ckpt_path = out_dir / "content_ae_best.pt"
  save_torch_checkpoint(
      ckpt_path,
      {
          "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
          "model_cfg": {"latent_channels": train_cfg.latent_channels, "base_channels": train_cfg.base_channels},
          "metabolites": metabolites,
          "history": history,
          "best_val": best_val,
          "data_config": asdict(data_cfg),
          "train_config": asdict(train_cfg),
      },
  )
  save_config(out_dir / "run_config.json", data_config=data_cfg, train_config=train_cfg, metabolites=metabolites)
  Path(out_dir / "history.json").write_text(json.dumps(history, indent=2))
  _log(f"[content_ae] saved best content AE bundle to {ckpt_path}")


if __name__ == "__main__":
  main()
