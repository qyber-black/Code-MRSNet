# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Flow v2 — conditional SIM->REAL flow-matching bridge (M1: minimal runnable).

Flow-pure core ONLY: flow matching + frozen-quantifier (QPM teacher) consistency.
NO multiscale lineshape protection (§3c, that is M2), NO discriminator (§3d, hybrid).
Spectrum-space conv velocity field with an absolute ppm-coordinate channel (fixes the
S20 lost-position bug) and a physics-content anchor channel.

Design blueprint: experiments/2026-05-flow-single-development/2026-05-24_flow_simreal_bridge_design.md

Usage (M1 smoke / export):
  .venv/bin/python -m flow.train_simreal_bridge \
      --output-joblib outputs/flow_run/bridge_m1_2026-05-24/export/bridge_m1_off.joblib \
      --epochs 40 --batch-size 64 --lambda-qcons 5.0 --sample-steps 16
"""
from __future__ import annotations
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../.."))  # repository root

import argparse
import math
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.flow.io import load_qpm_bundle
from mrsnet.generative_data import load_route_data

L = 2048
PPM_LO, PPM_HI = -4.5, -1.0
DEFAULT_SIM = (_REPO + "/data/sim-spectra/"
               "fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/"
               "sobol/1.0-adc_normal-0.0-0.03/10000-1")
DEFAULT_BG = _REPO + "/data/data-biggaba/processed_big_gaba"
DEFAULT_QPM = "outputs/flow_run/4096sobol_off_qpres_v1_2026-05-14/qpm/qpm_best.pt"


def timestep_embedding(t: torch.Tensor, dim: int = 16) -> torch.Tensor:
  """Sinusoidal embedding of t in [0,1]; t shape (B,) -> (B, dim)."""
  half = dim // 2
  freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
  ang = t[:, None] * freqs[None, :] * math.pi
  return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


class BridgeVelocityField(nn.Module):
  """Spectrum-space conv velocity field v_theta(x_t, t, c) with content + ppm anchors.

  Inputs concatenated as channels: [x_t(2), physics_content(2), ppm_coord(1)].
  Global condition (concentration + t embedding) enters via per-block FiLM.
  Dilated conv stack gives a wide receptive field cheaply at full 2048 resolution.
  """

  def __init__(self, conc_dim: int = 5, hidden: int = 96, t_dim: int = 16):
    super().__init__()
    dilations = [1, 2, 4, 8, 16, 8, 4, 2, 1]
    cond_dim = conc_dim + t_dim
    self.input = nn.Conv1d(2 + 2 + 1, hidden, kernel_size=5, padding=2)
    self.blocks = nn.ModuleList(
        nn.Conv1d(hidden, hidden, kernel_size=5, padding=2 * d, dilation=d) for d in dilations
    )
    self.film = nn.ModuleList(nn.Linear(cond_dim, hidden * 2) for _ in dilations)
    self.norm = nn.ModuleList(
        nn.GroupNorm(8, hidden) for _ in dilations
    )
    self.output = nn.Conv1d(hidden, 2, kernel_size=5, padding=2)
    nn.init.zeros_(self.output.weight)
    nn.init.zeros_(self.output.bias)
    self.act = nn.SiLU()
    self.t_dim = t_dim

  def forward(self, x_t, t, conc, content, posenc):
    b = x_t.shape[0]
    cond = torch.cat([conc, timestep_embedding(t, self.t_dim)], dim=1)
    h = self.act(self.input(torch.cat([x_t, content, posenc.expand(b, -1, -1)], dim=1)))
    for conv, film, norm in zip(self.blocks, self.film, self.norm):
      scale, shift = torch.chunk(film(cond), 2, dim=1)
      scale = 1.0 + 0.1 * torch.tanh(scale).unsqueeze(-1)
      shift = 0.1 * torch.tanh(shift).unsqueeze(-1)
      h = h + self.act(norm(conv(h)) * scale + shift)
    return self.output(h)


def to_t(x, device):
  return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)


def make_gauss_kernel(kernel: int, device) -> torch.Tensor:
  """Fixed Gaussian low-pass kernel (odd size, sigma=k/6) shaped (1,1,k)."""
  k = int(kernel) | 1
  pos = torch.arange(k, device=device, dtype=torch.float32) - k // 2
  sigma = k / 6.0
  w = torch.exp(-(pos ** 2) / (2 * sigma ** 2))
  return (w / w.sum()).view(1, 1, k)


def lowpass(x: torch.Tensor, kernel_w: torch.Tensor) -> torch.Tensor:
  """Depthwise (per-channel) reflect-padded Gaussian low-pass over the length axis."""
  k = kernel_w.shape[-1]
  w = kernel_w.expand(x.shape[1], 1, k)
  return F.conv1d(F.pad(x, (k // 2, k // 2), mode="reflect"), w, groups=x.shape[1])


def main():
  p = argparse.ArgumentParser(description="SIM->REAL flow-matching bridge (M1)")
  p.add_argument("--sim-path", default=DEFAULT_SIM)
  p.add_argument("--biggaba-root", default=DEFAULT_BG)
  p.add_argument("--qpm-ckpt", default=DEFAULT_QPM)
  p.add_argument("--mode", default="off", choices=["off", "on"])
  p.add_argument("--output-joblib", required=True)
  p.add_argument("--num-samples", type=int, default=0, help="0 = all SIM samples")
  p.add_argument("--epochs", type=int, default=40)
  p.add_argument("--batch-size", type=int, default=64)
  p.add_argument("--lr", type=float, default=2e-4)
  p.add_argument("--hidden", type=int, default=96)
  p.add_argument("--lambda-qcons", type=float, default=5.0)
  p.add_argument("--sample-steps", type=int, default=16, help="Euler steps for export integration")
  p.add_argument("--lineshape-protect", action="store_true",
                 help="§3c: pin low-freq lineshape to physics content, bridge only high-freq texture (Risk-1 guard)")
  p.add_argument("--lineshape-lp-kernel", type=int, default=33,
                 help="Gaussian low-pass kernel (bins) splitting lineshape (low-freq) from texture (high-freq)")
  p.add_argument("--conditional-coupling", action="store_true",
                 help="M3: pair each SIM(c) with a REAL sample of teacher-pseudo-c≈c (learn P_real(.|c)) "
                      "instead of a random real (independent coupling)")
  p.add_argument("--coupling-knn", type=int, default=16,
                 help="k for conditional coupling: sample the real target from the k nearest pseudo-c matches")
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
  args = p.parse_args()

  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  rng = np.random.default_rng(args.seed)
  device = torch.device(args.device)

  def log(m):
    print(f"[bridge] {m}", flush=True)

  # --- data + frozen QPM ---
  qpm = load_qpm_bundle(args.qpm_ckpt, device)
  teacher, physics = qpm["teacher"], qpm["physics"]
  metabolites = list(qpm["metabolites"])
  for mdl in (teacher, physics):
    for prm in mdl.parameters():
      prm.requires_grad_(False)

  route = load_route_data(
      sim_path=args.sim_path, mode=args.mode, target_len=L, force_clean=True,
      benchmark_root="", biggaba_root=args.biggaba_root,
      want_basis=False, want_benchmark=False, want_difference=False, want_paired_sim_on=False,
  )
  sim = route.sim_off if args.mode == "off" else route.sim_on
  conc = route.conc_off if args.mode == "off" else route.conc_on
  real = route.biggaba_off if args.mode == "off" else route.biggaba_on
  if args.num_samples > 0:
    sim, conc = sim[: args.num_samples], conc[: args.num_samples]
  log(f"sim={sim.shape} conc={conc.shape} real(BigGABA)={real.shape} mets={metabolites}")
  if real.shape[0] == 0:
    raise RuntimeError("No BigGABA real spectra loaded — check --biggaba-root")

  sim_t = to_t(sim, device)
  conc_t = to_t(conc, device)
  real_t = to_t(real, device)

  # ppm-coordinate channel in [-1, 1] (absolute position; fixes S20 lost-position bug)
  posenc = torch.linspace(-1.0, 1.0, L, device=device).view(1, 1, L)

  # physics content anchor for every SIM sample: content = physics(quantity_to_param(c))
  with torch.no_grad():
    content_all = torch.empty_like(sim_t)
    for s in range(0, sim_t.shape[0], 256):
      e = min(s + 256, sim_t.shape[0])
      content_all[s:e] = physics(physics.quantity_to_param(conc_t[s:e]))

  # §3c multiscale lineshape protection: pin low-freq (lineshape) to content, bridge only high-freq
  protect = bool(args.lineshape_protect)
  kernel_w = make_gauss_kernel(args.lineshape_lp_kernel, device) if protect else None
  content_lp_all = None
  if protect:
    content_lp_all = torch.empty_like(content_all)
    with torch.no_grad():
      for s in range(0, content_all.shape[0], 256):
        e = min(s + 256, content_all.shape[0])
        content_lp_all[s:e] = lowpass(content_all[s:e], kernel_w)
    log(f"§3c lineshape protection ON: lp_kernel={args.lineshape_lp_kernel}")
  else:
    log("§3c lineshape protection OFF (Flow-pure M1 baseline / ablation off-arm)")

  # M3 conditional coupling: precompute real pseudo-c so SIM(c) pairs with REAL of pseudo-c≈c
  conditional = bool(args.conditional_coupling)
  real_pseudo_c = None
  if conditional:
    with torch.no_grad():
      chunks = [teacher(real_t[s:min(s + 256, real_t.shape[0])])
                for s in range(0, real_t.shape[0], 256)]
      real_pseudo_c = torch.cat(chunks, dim=0)          # (M, 5)
    log(f"coupling = CONDITIONAL: knn={args.coupling_knn} over {real_pseudo_c.shape[0]} real pseudo-c")
  else:
    log("coupling = independent (random real per sim)")

  model = BridgeVelocityField(conc_dim=conc_t.shape[1], hidden=args.hidden).to(device)
  opt = torch.optim.Adam(model.parameters(), lr=args.lr)
  n = sim_t.shape[0]
  n_real = real_t.shape[0]
  log(f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M  steps/epoch={n//args.batch_size}")

  # --- training: flow matching (independent coupling for M1) + teacher consistency ---
  for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(n, device=device)
    run_fm = run_q = 0.0
    nb = 0
    for s in range(0, n - args.batch_size + 1, args.batch_size):
      idx = perm[s : s + args.batch_size]
      x0 = sim_t[idx]                                   # SIM source
      c = conc_t[idx]
      content = content_all[idx]
      if conditional:
        # pair SIM(c) with a REAL sample of pseudo-c ≈ c (sample from k nearest in conc space)
        d = torch.cdist(c, real_pseudo_c)             # (B, M)
        knn = torch.topk(d, k=min(args.coupling_knn, n_real), largest=False).indices
        pick = torch.randint(0, knn.shape[1], (idx.shape[0],), device=device)
        ridx = knn[torch.arange(idx.shape[0], device=device), pick]
      else:
        ridx = torch.from_numpy(rng.integers(0, n_real, size=idx.shape[0])).to(device)
      x1 = real_t[ridx]                                 # REAL target
      content_lp = content_lp_all[idx] if protect else None
      if protect:
        # §3c: target = content lineshape (low-freq) + real texture (high-freq)
        x1 = content_lp + (x1 - lowpass(x1, kernel_w))
      t = torch.rand(idx.shape[0], device=device)
      xt = (1.0 - t).view(-1, 1, 1) * x0 + t.view(-1, 1, 1) * x1
      u = x1 - x0                                       # straight-line target velocity
      v = model(xt, t, c, content, posenc)
      loss_fm = F.mse_loss(v, u)
      # one-shot x1 estimate from the same forward pass for the consistency loss
      x1_hat = xt + (1.0 - t).view(-1, 1, 1) * v
      if protect:
        # hard low-freq projection: lineshape can never drift off content
        x1_hat = content_lp + (x1_hat - lowpass(x1_hat, kernel_w))
      loss_q = F.l1_loss(teacher(x1_hat), c)
      loss = loss_fm + args.lambda_qcons * loss_q
      opt.zero_grad(set_to_none=True)
      loss.backward()
      opt.step()
      run_fm += loss_fm.item(); run_q += loss_q.item(); nb += 1
    log(f"epoch {ep+1}/{args.epochs}  fm={run_fm/nb:.5f}  qcons={run_q/nb:.5f}")

  # --- export: integrate v from each SIM sample, write gan_path joblib ---
  model.eval()
  steps = max(1, args.sample_steps)
  dt = 1.0 / steps
  fakes = np.empty((n, 2, L), dtype=np.float32)
  with torch.no_grad():
    for s in range(0, n, args.batch_size):
      e = min(s + args.batch_size, n)
      x = sim_t[s:e].clone()
      content = content_all[s:e]
      c = conc_t[s:e]
      for i in range(steps):
        t = torch.full((e - s,), i * dt, device=device)
        x = x + dt * model(x, t, c, content, posenc)
      if protect:
        x = content_lp_all[s:e] + (x - lowpass(x, kernel_w))   # §3c hard projection
      fakes[s:e] = x.cpu().numpy()

  lane = "edit_off" if args.mode == "off" else "edit_on"
  out = Path(args.output_joblib)
  out.parent.mkdir(parents=True, exist_ok=True)
  joblib.dump({lane: fakes[:, None, :, :]}, out)
  log(f"wrote {lane} joblib {fakes[:, None, :, :].shape} -> {out}")

  # --- M1 self-checks: teacher MAE on fakes + Cr-region FWHM (sanity, not a benchmark) ---
  with torch.no_grad():
    preds = np.empty_like(conc)
    for s in range(0, n, 256):
      e = min(s + 256, n)
      preds[s:e] = teacher(to_t(fakes[s:e], device)).cpu().numpy()
  mae = np.abs(preds - conc).mean(axis=0)
  log("teacher MAE per met (fake vs true c): "
      + ", ".join(f"{m}={v:.4f}" for m, v in zip(metabolites, mae)))

  ppm = np.linspace(PPM_LO, PPM_HI, L)
  cr = (ppm >= -3.20) & (ppm <= -2.88)
  lo, hi = np.where(cr)[0][[0, -1]]
  mag = np.sqrt(fakes[:, 0, :] ** 2 + fakes[:, 1, :] ** 2)
  fw = []
  for w in mag[:, lo : hi + 1]:
    if w.max() <= 0:
      continue
    base = np.percentile(w, 10)
    half = base + 0.5 * (w.max() - base)
    i = int(np.argmax(w)); l = i; r = i
    while l > 0 and w[l] >= half:
      l -= 1
    while r < len(w) - 1 and w[r] >= half:
      r += 1
    fw.append(r - l)
  log(f"fake Cr FWHM median = {np.median(fw):.1f} bins "
      f"(anchors: SIM/physics=19, phantom=20, BigGABA=58, CycleGAN ProbeT=15)")


if __name__ == "__main__":
  main()
