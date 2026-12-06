# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""physics_v3 — Simulation-Based Inference of the physics θ-prior bounds (NPE).

Amortized Neural Posterior Estimation (Papamakarios & Murray 2016) over the
engineered-prior BOUNDS, so the physics export draws θ from a posterior fitted
to the real phantom instead of a hand-guessed prior.

Framing (population / hierarchical, matches the prior-predictive check):
    θ        = a small vector of PhysicsPriorConfig bounds (5-dim, all
               identifiable from the summary below)
    simulate = build PhysicsPriorConfig(θ) -> generate K physics fakes from
               random clean-SIM contents -> compute a 15-dim population summary
               (p10/p50/p90 of Cr-FWHM, NAA-FWHM, baseline RMS, HF-noise,
               Cr-HF-energy)
    NPE      = MDN q_φ(θ | summary) trained on (θ_i, x_i) pairs drawn from a
               wide hyper-prior; condition on the PHANTOM's observed summary to
               get q(θ | phantom).

Route-clean: output is still apply_synthetic_residual over θ — no learned
residual, no cycle, no discriminator ([[feedback-route-independence]]). The
network is trained ONLY on simulator output; the phantom is used solely at
inference time (this is why it sidesteps the 5-sample overfit that killed
aux-phantom supervised training).

Honest ceiling (confirmed by the prior-predictive check): the forward is
widen-only (Cr FWHM floor ~15 bins) so SBI cannot reach phantom's sharp-Cr tail
(down to 9 bins). Expected win = aggregate (GABA/Gln/Glu) + baseline/noise tail
calibration, NOT sharp Cr. See
experiments/2026-05-flow-single-development/2026-05-25_physics_v3_prior_predictive_check.md

Run (PyTorch venv):
    .venv/bin/python flow/sbi_theta.py \
        --out-dir outputs/flow_run/physics_v3_sbi_2026-05-25 \
        --n-sim 5000 --fakes-per-sim 128 --epochs 400
"""

from __future__ import annotations
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../.."))  # repository root

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(_REPO)
if str(REPO) not in sys.path:
  sys.path.insert(0, str(REPO))

from models.flow.config import DataConfig, PhysicsPriorConfig  # noqa: E402
from models.flow.data import apply_synthetic_residual, load_sim_data  # noqa: E402

SIM_DEFAULT = (
    _REPO + "/data/sim-spectra/"
    "fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/"
    "sobol/1.0-adc_normal-0.0-0.03/10000-1"
)
BENCH_ROOT = str(REPO / "data" / "benchmark")
BIGGABA_ROOT = _REPO + "/data/data-biggaba/processed_big_gaba"

L = 2048
PPM = np.linspace(-4.5, -1.0, L, dtype=np.float32)
CR_WIN = (PPM >= -3.20) & (PPM <= -2.88)
NAA_WIN = (PPM >= -2.12) & (PPM <= -1.88)
NOISE_MASK = (PPM >= -1.45) | (PPM <= -4.30)

# ---- θ definition: 5 identifiable PhysicsPriorConfig bounds ------------------
# (name, hyper-prior low, hyper-prior high) — wide, brackets narrow prior + the
# heavier phantom tails the prior-predictive check exposed.
THETA_SPEC = [
    ("lb_sigma_min", 0.10, 2.00),
    ("lb_sigma_max", 2.00, 12.00),
    ("baseline_scale_max", 0.010, 0.150),
    ("colored_noise_scale_max", 0.005, 0.080),
    ("white_noise_scale_max", 0.005, 0.100),
]
THETA_DIM = len(THETA_SPEC)
THETA_LO = np.array([s[1] for s in THETA_SPEC], dtype=np.float32)
THETA_HI = np.array([s[2] for s in THETA_SPEC], dtype=np.float32)
THETA_NAMES = [s[0] for s in THETA_SPEC]

NARROW = {  # for reference comparison in the report
    "lb_sigma_min": 0.30, "lb_sigma_max": 3.00, "baseline_scale_max": 0.04,
    "colored_noise_scale_max": 0.03, "white_noise_scale_max": 0.02,
}


def prior_from_theta(theta: np.ndarray) -> PhysicsPriorConfig:
  lb_min, lb_max, base_max, col_max, white_max = [float(v) for v in theta]
  lb_max = max(lb_max, lb_min + 0.1)  # keep ordered
  return PhysicsPriorConfig(
      line_broadening_sigma_min=lb_min,
      line_broadening_sigma_max=lb_max,
      baseline_scale_min=0.005,
      baseline_scale_max=max(base_max, 0.006),
      colored_noise_scale_min=0.005,
      colored_noise_scale_max=max(col_max, 0.006),
      white_noise_scale_min=0.005,
      white_noise_scale_max=max(white_max, 0.006),
  )


# ---- summary statistics (identical to prior_predictive_check.py) -------------
def mag(x: np.ndarray) -> np.ndarray:
  m = np.sqrt(x[:, 0, :] ** 2 + x[:, 1, :] ** 2)
  return m / np.maximum(m.max(axis=1, keepdims=True), 1e-8)


def real_norm(x: np.ndarray) -> np.ndarray:
  m = np.sqrt(x[:, 0, :] ** 2 + x[:, 1, :] ** 2)
  return x[:, 0, :] / np.maximum(m.max(axis=1, keepdims=True), 1e-8)


def fwhm_bins(spec_mag: np.ndarray, win: np.ndarray) -> np.ndarray:
  idx = np.where(win)[0]
  seg = spec_mag[:, idx]
  pk = seg.max(axis=1, keepdims=True)
  above = (seg >= 0.5 * pk) & (pk > 1e-6)
  # widest contiguous half-max run per row, vectorized via cumulative reset
  out = np.zeros(spec_mag.shape[0], dtype=np.float32)
  run = np.zeros(spec_mag.shape[0], dtype=np.int32)
  for j in range(above.shape[1]):
    col = above[:, j]
    run = np.where(col, run + 1, 0)
    out = np.maximum(out, run)
  out[pk[:, 0] <= 1e-6] = np.nan
  return out


def baseline_rms(spec_real: np.ndarray) -> np.ndarray:
  k = np.ones(64, dtype=np.float32) / 64.0
  sm = np.stack([np.convolve(spec_real[i], k, mode="same") for i in range(spec_real.shape[0])])
  return np.sqrt((sm[:, NOISE_MASK] ** 2).mean(axis=1)).astype(np.float32)


def hf_noise_std(spec_real: np.ndarray) -> np.ndarray:
  d = np.diff(spec_real, axis=1)
  return d[:, NOISE_MASK[1:]].std(axis=1).astype(np.float32)


def cr_hf_energy(spec_real: np.ndarray, kernel: int = 33) -> np.ndarray:
  k = max(3, int(kernel) | 1)
  pad = k // 2
  kern = np.ones(k, dtype=np.float32) / float(k)
  idx = np.where(CR_WIN)[0]
  out = np.empty(spec_real.shape[0], dtype=np.float32)
  for i in range(spec_real.shape[0]):
    sm = np.convolve(np.pad(spec_real[i], (pad, pad), mode="reflect"), kern, mode="valid")
    hp = spec_real[i] - sm
    out[i] = float(np.sqrt((hp[idx] ** 2).mean()))
  return out


SUMMARY_STATS = ["cr_fwhm", "naa_fwhm", "baseline_rms", "hf_noise", "cr_hf_energy"]
SUMMARY_Q = (0.1, 0.5, 0.9)
SUMMARY_DIM = len(SUMMARY_STATS) * len(SUMMARY_Q)


def population_summary(specs: np.ndarray) -> np.ndarray:
  m = mag(specs)
  r = real_norm(specs)
  series = {
      "cr_fwhm": fwhm_bins(m, CR_WIN),
      "naa_fwhm": fwhm_bins(m, NAA_WIN),
      "baseline_rms": baseline_rms(r),
      "hf_noise": hf_noise_std(r),
      "cr_hf_energy": cr_hf_energy(r),
  }
  vec = []
  for sk in SUMMARY_STATS:
    for qq in SUMMARY_Q:
      vec.append(float(np.nanquantile(series[sk], qq)))
  return np.asarray(vec, dtype=np.float32)


def simulate(theta: np.ndarray, sim: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
  prior = prior_from_theta(theta)
  pick = rng.choice(sim.shape[0], size=k, replace=False)
  fakes = np.empty((k, 2, L), dtype=np.float32)
  for j, idx in enumerate(pick):
    synth = prior.sample_synthetic_cfg(rng)
    fakes[j], _ = apply_synthetic_residual(sim[idx], synth, rng)
  return population_summary(fakes)


# ---- Mixture Density Network NPE --------------------------------------------
class MDN(nn.Module):
  def __init__(self, x_dim: int, theta_dim: int, hidden: int = 128, n_comp: int = 8):
    super().__init__()
    self.theta_dim = theta_dim
    self.n_comp = n_comp
    self.body = nn.Sequential(
        nn.Linear(x_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
    )
    self.logits = nn.Linear(hidden, n_comp)
    self.means = nn.Linear(hidden, n_comp * theta_dim)
    self.log_sigmas = nn.Linear(hidden, n_comp * theta_dim)

  def forward(self, x: torch.Tensor):
    h = self.body(x)
    logits = self.logits(h)
    means = self.means(h).view(-1, self.n_comp, self.theta_dim)
    log_sigmas = self.log_sigmas(h).view(-1, self.n_comp, self.theta_dim)
    log_sigmas = torch.clamp(log_sigmas, -7.0, 3.0)
    return logits, means, log_sigmas

  def nll(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    logits, means, log_sigmas = self.forward(x)
    log_pi = torch.log_softmax(logits, dim=1)  # (B, K)
    t = theta.unsqueeze(1)  # (B,1,D)
    var = torch.exp(2.0 * log_sigmas)
    log_norm = -0.5 * (((t - means) ** 2) / var + 2.0 * log_sigmas + np.log(2 * np.pi))
    log_comp = log_pi + log_norm.sum(dim=2)  # (B, K)
    return -torch.logsumexp(log_comp, dim=1).mean()

  @torch.no_grad()
  def sample(self, x: torch.Tensor, n: int) -> torch.Tensor:
    logits, means, log_sigmas = self.forward(x.expand(n, -1))
    comp = torch.distributions.Categorical(logits=logits).sample()  # (n,)
    idx = torch.arange(n)
    mu = means[idx, comp]
    sigma = torch.exp(log_sigmas[idx, comp])
    return mu + sigma * torch.randn_like(mu)


@dataclass
class Standardizer:
  mean: np.ndarray
  std: np.ndarray

  def fwd(self, a: np.ndarray) -> np.ndarray:
    return (a - self.mean) / self.std

  def inv(self, a: np.ndarray) -> np.ndarray:
    return a * self.std + self.mean


def main() -> None:
  ap = argparse.ArgumentParser(description="physics_v3 SBI: NPE over θ-prior bounds")
  ap.add_argument("--out-dir", default="outputs/flow_run/physics_v3_sbi_2026-05-25")
  ap.add_argument("--sim-path", default=SIM_DEFAULT)
  ap.add_argument("--n-sim", type=int, default=5000)
  ap.add_argument("--fakes-per-sim", type=int, default=128)
  ap.add_argument("--epochs", type=int, default=400)
  ap.add_argument("--batch-size", type=int, default=256)
  ap.add_argument("--n-comp", type=int, default=8)
  ap.add_argument("--lr", type=float, default=2e-3)
  ap.add_argument("--posterior-samples", type=int, default=20000)
  ap.add_argument("--seed", type=int, default=42)
  args = ap.parse_args()

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(args.seed)
  torch.manual_seed(args.seed)

  print(f"[load] SIM clean from {args.sim_path}", flush=True)
  cfg = DataConfig(sim_path=args.sim_path, biggaba_root=BIGGABA_ROOT,
                   benchmark_path=BENCH_ROOT, mode="off", target_spec_len=L, sim_data="clean")
  sim, _, _ = load_sim_data(cfg, normalise=True, force_clean=True)
  print(f"       SIM: {sim.shape}", flush=True)

  print("[load] phantom benchmark (observed summary x_obs)", flush=True)
  from mrsnet.generative_data import load_route_data
  route = load_route_data(sim_path=args.sim_path, mode="off", target_len=L, force_clean=True,
                          benchmark_root=BENCH_ROOT, biggaba_root=BIGGABA_ROOT, want_benchmark=True)
  phantom = np.asarray(route.bench_off, dtype=np.float32)
  x_obs = population_summary(phantom)
  print(f"       phantom: {phantom.shape}  x_obs={np.round(x_obs,4).tolist()}", flush=True)

  # ---- generate (θ, x) training set ----
  print(f"[sim]  generating {args.n_sim} sims x {args.fakes_per_sim} fakes ...", flush=True)
  t0 = time.time()
  thetas = rng.uniform(THETA_LO, THETA_HI, size=(args.n_sim, THETA_DIM)).astype(np.float32)
  X = np.empty((args.n_sim, SUMMARY_DIM), dtype=np.float32)
  for i in range(args.n_sim):
    X[i] = simulate(thetas[i], sim, args.fakes_per_sim, rng)
    if (i + 1) % 500 == 0:
      print(f"       {i+1}/{args.n_sim}  ({time.time()-t0:.0f}s)", flush=True)
  print(f"[sim]  done in {time.time()-t0:.0f}s", flush=True)

  # drop any sims with NaN summary (degenerate populations)
  good = ~np.isnan(X).any(axis=1)
  thetas, X = thetas[good], X[good]
  print(f"[sim]  usable sims: {good.sum()}/{args.n_sim}", flush=True)

  # ---- standardize and train MDN ----
  x_std = Standardizer(X.mean(0), X.std(0) + 1e-6)
  th_std = Standardizer(thetas.mean(0), thetas.std(0) + 1e-6)
  Xs = torch.from_numpy(x_std.fwd(X)).float()
  Ths = torch.from_numpy(th_std.fwd(thetas)).float()

  model = MDN(SUMMARY_DIM, THETA_DIM, n_comp=args.n_comp)
  opt = torch.optim.Adam(model.parameters(), lr=args.lr)
  n = Xs.shape[0]
  n_val = max(64, n // 10)
  perm = torch.randperm(n)
  tr, va = perm[n_val:], perm[:n_val]
  print(f"[npe]  training MDN  (train={len(tr)} val={len(va)})", flush=True)
  best_val = float("inf")
  best_state = None
  for ep in range(args.epochs):
    model.train()
    for b in torch.randperm(len(tr)).split(args.batch_size):
      ids = tr[b]
      opt.zero_grad()
      loss = model.nll(Xs[ids], Ths[ids])
      loss.backward()
      opt.step()
    model.eval()
    with torch.no_grad():
      vloss = float(model.nll(Xs[va], Ths[va]))
    if vloss < best_val:
      best_val = vloss
      best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if (ep + 1) % 50 == 0:
      print(f"       ep {ep+1:4d}  val_nll={vloss:.3f}  best={best_val:.3f}", flush=True)
  model.load_state_dict(best_state)

  # ---- posterior at x_obs ----
  x_obs_s = torch.from_numpy(x_std.fwd(x_obs[None, :])).float()
  post_s = model.sample(x_obs_s, args.posterior_samples).cpu().numpy()
  post = th_std.inv(post_s)
  post = np.clip(post, THETA_LO, THETA_HI)  # respect physical hyper-prior bounds

  post_mean = post.mean(0)
  post_q = {p: np.quantile(post, p, axis=0) for p in (0.05, 0.5, 0.95)}

  print("\n" + "=" * 74)
  print("POSTERIOR over θ-prior bounds  (median [p05, p95])   vs narrow prior")
  print("=" * 74)
  report = {}
  for d, name in enumerate(THETA_NAMES):
    med, lo, hi = post_q[0.5][d], post_q[0.05][d], post_q[0.95][d]
    report[name] = {"median": float(med), "p05": float(lo), "p95": float(hi),
                    "mean": float(post_mean[d]), "narrow": NARROW[name]}
    print(f"  {name:<26} {med:>8.4f} [{lo:>7.4f}, {hi:>7.4f}]   narrow={NARROW[name]:.4f}")

  # ---- posterior-predictive check vs narrow ----
  print("\n[ppc]  posterior-predictive coverage (inferred θ vs narrow) ...", flush=True)
  inferred = prior_from_theta(post_mean)
  narrow_cfg = PhysicsPriorConfig(line_broadening_sigma_min=0.3, line_broadening_sigma_max=3.0,
                                  baseline_scale_max=0.04, colored_noise_scale_max=0.03,
                                  white_noise_scale_max=0.02)

  def gen_pop(prior_cfg: PhysicsPriorConfig, k: int) -> np.ndarray:
    pick = rng.choice(sim.shape[0], size=k, replace=False)
    out = np.empty((k, 2, L), dtype=np.float32)
    for j, idx in enumerate(pick):
      out[j], _ = apply_synthetic_residual(sim[idx], prior_cfg.sample_synthetic_cfg(rng), rng)
    return out

  def coverage(prior_cfg: PhysicsPriorConfig) -> dict:
    fakes = gen_pop(prior_cfg, 1500)
    m, r = mag(fakes), real_norm(fakes)
    pm, pr = mag(phantom), real_norm(phantom)
    series_f = {"cr_fwhm": fwhm_bins(m, CR_WIN), "naa_fwhm": fwhm_bins(m, NAA_WIN),
                "baseline_rms": baseline_rms(r), "hf_noise": hf_noise_std(r),
                "cr_hf_energy": cr_hf_energy(r)}
    series_p = {"cr_fwhm": fwhm_bins(pm, CR_WIN), "naa_fwhm": fwhm_bins(pm, NAA_WIN),
                "baseline_rms": baseline_rms(pr), "hf_noise": hf_noise_std(pr),
                "cr_hf_energy": cr_hf_energy(pr)}
    cov = {}
    for sk in SUMMARY_STATS:
      lo, hi = np.nanquantile(series_f[sk], 0.01), np.nanquantile(series_f[sk], 0.99)
      cov[sk] = float(np.mean((series_p[sk] >= lo) & (series_p[sk] <= hi)))
    return cov

  cov_inf = coverage(inferred)
  cov_nar = coverage(narrow_cfg)
  print(f"  {'stat':<14}{'narrow':>10}{'inferred':>12}")
  for sk in SUMMARY_STATS:
    flag = "  <-- better" if cov_inf[sk] > cov_nar[sk] + 0.02 else ""
    print(f"  {sk:<14}{cov_nar[sk]:>9.1%}{cov_inf[sk]:>11.1%}{flag}")

  # ---- save ----
  np.savez(out_dir / "theta_posterior.npz", posterior=post, x_obs=x_obs,
           theta_names=np.array(THETA_NAMES))
  payload = {
      "theta_names": THETA_NAMES,
      "x_obs": x_obs.tolist(),
      "posterior": report,
      "posterior_mean_prior_config": {
          "line_broadening_sigma_min": float(inferred.line_broadening_sigma_min),
          "line_broadening_sigma_max": float(inferred.line_broadening_sigma_max),
          "baseline_scale_max": float(inferred.baseline_scale_max),
          "colored_noise_scale_max": float(inferred.colored_noise_scale_max),
          "white_noise_scale_max": float(inferred.white_noise_scale_max),
      },
      "posterior_predictive_coverage": {"narrow": cov_nar, "inferred": cov_inf},
      "val_nll": best_val,
      "n_sim_used": int(good.sum()),
  }
  (out_dir / "theta_posterior.json").write_text(json.dumps(payload, indent=2))
  print(f"\n[saved] {out_dir/'theta_posterior.json'}  +  theta_posterior.npz")
  print("\nTo export with the inferred prior, feed posterior_mean_prior_config "
        "values as the --lb-sigma-* / --*-noise-scale-* / --baseline-scale-* args "
        "of flow/physics_export.py (route-clean: same operator, inferred bounds).")


if __name__ == "__main__":
  main()
