# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Pre-train the fully-connected autoencoder used as the CycleGAN G_sim->exp.

Purpose
-------
- Train EXACTLY the architecture CycleGAN instantiates for
  `--cyc_g_sim_to_exp_arch fcae` (mrsnet.gan_torch.cyclegan_1d.FCAEGenerator1D)
  as a single-domain reconstruction model on simulated spectra.
- Save the weights so CycleGAN can initialise G_sim_to_exp from them via
  `--cyc_fcae_pretrained_path` (instead of random init). This is step (1) of the
  FC-AE-as-generator plan: pretrain on SIM, then embed + joint-train.

Why the data path matters
-------------------------
The spectra are loaded through the SAME `load_route_data` entry point the
CycleGAN training uses (generative_data.load_route_data, normalise=True, the
4096-FID -> target_len resample). The pretrained weights therefore live in the
exact feature space G_sim_to_exp will see during joint training. A naive `[::2]`
downsample (the old regime) would put the init in the wrong space and waste it.

Usage
-----
  python pretrain_FCAE.py \
    --sim_path /abs/path/to/sim/.../10000-1 \
    --target_spec_len 2048 --bottleneck 128 \
    --epochs 20 --batch_size 128 --lr 1e-3 \
    --save_path outputs/checkpoints/fc_ae_pretrain/fc_ae_state.pth

Then in the CycleGAN launcher add:
    --cyc_g_sim_to_exp_arch fcae --cyc_fcae_bottleneck 128 \
    --cyc_fcae_pretrained_path outputs/checkpoints/fc_ae_pretrain/fc_ae_state.pth

The bottleneck (and the fixed hidden=(1024,256)) MUST match the CycleGAN side or
the strict load in CycleGANTorch will (correctly) raise.
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import sys as _sys, pathlib as _pathlib  # repo-root on path (file moved to models/cyclegan/)
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

# The exact module CycleGAN uses for --cyc_g_sim_to_exp_arch fcae.
from mrsnet.gan_torch.cyclegan_1d import FCAEGenerator1D
# Same data entry point cyclegan_train_torch.py uses (identical preprocessing).
from mrsnet.generative_data import load_route_data


def set_seed(seed: int = 42):
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)


class _ReconDataset(Dataset):
  """(input, target) = (spectrum, spectrum); spectrum is [2, L] float32."""

  def __init__(self, arr: np.ndarray):
    self.arr = np.ascontiguousarray(arr, dtype=np.float32)

  def __len__(self):
    return self.arr.shape[0]

  def __getitem__(self, idx):
    x = torch.from_numpy(self.arr[idx])
    return x, x


def load_sim_spectra(sim_path: str, target_len: int, include_on: bool) -> np.ndarray:
  """Load SIM spectra through the CycleGAN data path.

  Returns (N, 2, target_len) float32. Uses edit_off (what CycleGAN --mode off
  feeds G_sim_to_exp); optionally also stacks edit_on for more reconstruction
  data in the same domain.
  """
  data = load_route_data(
      sim_path=sim_path,
      mode='paired' if include_on else 'off',
      target_len=int(target_len),
      force_clean=True,        # reconstruct the clean SIM (no injected noise)
      benchmark_root='',       # no experiment-domain data needed for pretrain
      biggaba_root='',
      want_basis=False,
      want_benchmark=False,    # avoid loading/benchmark leakage
      want_difference=False,
      want_paired_sim_on=False,
  )
  parts = [data.sim_off]
  if include_on:
    parts.append(data.sim_on)
  arr = np.concatenate([p for p in parts if p.size], axis=0)
  if arr.ndim != 3 or arr.shape[1] != 2 or arr.shape[2] != int(target_len):
    raise ValueError(f"Unexpected SIM array shape {arr.shape}; expected (N, 2, {target_len})")
  return arr


def run_epoch(model, loader, criterion, optimizer, device):
  train = optimizer is not None
  model.train(train)
  running, n = 0.0, 0
  ctx = torch.enable_grad() if train else torch.no_grad()
  with ctx:
    for x, y in loader:
      x = x.to(device)
      y = y.to(device)
      out = model(x)
      loss = criterion(out, y)
      if train:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
      bs = x.size(0)
      running += loss.item() * bs
      n += bs
  return running / max(1, n)


def main():
  p = argparse.ArgumentParser(description="Pre-train FCAEGenerator1D on SIM spectra (reconstruction)")
  p.add_argument('--sim_path', type=str, required=True, help='SIM dataset dir (same as CycleGAN --sim_path)')
  p.add_argument('--target_spec_len', type=int, default=2048, help='FFT length (must match CycleGAN run)')
  p.add_argument('--include_on', action='store_true', help='Also use edit_on spectra (more same-domain data)')
  # Architecture (must match the CycleGAN side).
  p.add_argument('--bottleneck', type=int, default=128, help='FC-AE bottleneck (match --cyc_fcae_bottleneck)')
  # Training.
  p.add_argument('--epochs', type=int, default=20)
  p.add_argument('--batch_size', type=int, default=128)
  p.add_argument('--lr', type=float, default=1e-3)
  p.add_argument('--weight_decay', type=float, default=0.0)
  p.add_argument('--seed', type=int, default=42)
  p.add_argument('--num_workers', type=int, default=4)
  p.add_argument('--val_split', type=float, default=0.05, help='Hold-out fraction for validation (0 disables)')
  p.add_argument('--save_path', type=str, default='outputs/checkpoints/fc_ae_pretrain/fc_ae_state.pth')
  args = p.parse_args()

  set_seed(args.seed)
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  print(f"Device: {device}")

  arr = load_sim_spectra(args.sim_path, args.target_spec_len, args.include_on)
  print(f"# Loaded {arr.shape[0]} SIM spectra of shape {arr.shape[1:]} "
        f"(include_on={args.include_on})")

  dset = _ReconDataset(arr)
  n_total = len(dset)
  if 0.0 < args.val_split < 0.5 and n_total >= 10:
    n_val = int(n_total * args.val_split)
    d_train, d_val = torch.utils.data.random_split(
        dset, [n_total - n_val, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(d_train, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(d_val, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
  else:
    train_loader = DataLoader(dset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = None

  # Construct EXACTLY as CycleGANTorch does (hidden left at FCAEGenerator1D default).
  model = FCAEGenerator1D(
      in_c=2, out_c=2, length=int(args.target_spec_len), bottleneck=int(args.bottleneck),
  ).to(device)
  criterion = nn.SmoothL1Loss()
  optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

  print(f"# Pre-training FC-AE: {sum(q.numel() for q in model.parameters()):,} params, "
        f"bottleneck={args.bottleneck}, length={args.target_spec_len}")
  hist_train, hist_val = [], []
  for epoch in range(1, args.epochs + 1):
    t0 = time.time()
    tr = run_epoch(model, train_loader, criterion, optimizer, device)
    vl = run_epoch(model, val_loader, criterion, None, device) if val_loader is not None else float('nan')
    hist_train.append(tr)
    hist_val.append(vl)
    msg = f"Epoch {epoch:03d}: train={tr:.6f}"
    if val_loader is not None:
      msg += f" val={vl:.6f}"
    print(msg + f" ({time.time() - t0:.1f}s)")

  save_abs = os.path.abspath(args.save_path)
  os.makedirs(os.path.dirname(save_abs), exist_ok=True)
  bundle = {
      'state_dict': model.state_dict(),
      'config': {
          'in_c': 2, 'out_c': 2,
          'length': int(args.target_spec_len),
          'bottleneck': int(args.bottleneck),
          'hidden': [1024, 256],
      },
      'history': {'train_loss': hist_train, 'val_loss': hist_val},
      'sim_path': args.sim_path,
      'include_on': bool(args.include_on),
  }
  torch.save(bundle, save_abs)
  print(f"Saved FC-AE pretrain bundle -> {save_abs}")

  # Loss history alongside the checkpoint (best-effort).
  try:
    csv_path = os.path.join(os.path.dirname(save_abs), 'loss_history.csv')
    with open(csv_path, 'w') as f:
      f.write('epoch,train_loss,val_loss\n')
      for i, (tr, vl) in enumerate(zip(hist_train, hist_val), 1):
        f.write(f"{i},{tr},{'' if np.isnan(vl) else vl}\n")
    print(f"Saved loss history -> {csv_path}")
  except Exception as e:
    print(f"[WARN] could not write loss history: {e}")


if __name__ == '__main__':
  main()
