#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Export the campaign's best physics candidate to a gan_path joblib for MRSNet training.

Candidate = clean SIM + real BigGABA envelope (alpha=1, low-pass 129) + per-sample zero-order
phase drawn from U(-90, +90) degrees. Selected by the realism panel; passes the r-half of the
protocol section 3.1 LCM gate at a cost of 0.008 in mean4 r — but the fraction-scale Bland-Altman
half shows a systematic GABA+/Cr-/NAA- bias from the envelope substitution, and the downstream
5-fold is a confirmed negative (see runs.md (run_lcm_gate_exported_artifacts) and
runs.md (run_downstream_validation) in experiments/2026-08-realism-baseline/).

Both components are structurally label-safe. Envelope substitution alters only low-frequency
content, so no peak is moved or rescaled. Phase rotation is a rotation of the complex spectrum and
leaves the magnitude untouched.

Only `edit_off` is written; `mrsnet/dataset.py:1195` falls back to the clean simulation for any
acquisition absent from the joblib, which is the same OFF-only arrangement the recorded
`KFold_5-9` and per-sample-paste runs used.

    python realism/export_candidate.py --out outputs/realism/cand_env_phase90.joblib
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from realism_gap_decomposition import lowpass  # noqa: E402


def renorm(x):
  p = np.abs(x).reshape(len(x), -1).max(axis=1)[:, None, None] + 1e-12
  return (x / p).astype(np.float32)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  cache = ROOT / "outputs" / "cache" / "two_sample_panel"
  ap.add_argument("--sim", default=str(cache / "sim_10000-1_off_2048.npy"))
  ap.add_argument("--real", default=str(cache / "biggaba_processed_big_gaba_off_2048.npy"))
  ap.add_argument("--out", required=True)
  ap.add_argument("--kernel", type=int, default=129)
  ap.add_argument("--phase_deg", type=float, default=90.0)
  ap.add_argument("--alpha", type=float, default=1.0)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--no_phase", action="store_true",
                  help="envelope substitution only. The phase rotation below is applied to edit_off "
                       "alone, but off/on share a receiver phase in a real MEGA-PRESS acquisition, "
                       "so rotating one of them makes the pair physically impossible and corrupts "
                       "the edit difference. This flag isolates that confound.")
  ap.add_argument("--both_acquisitions", action="store_true",
                  help="transform edit_on as well, sharing the SAME per-sample phase. In a real "
                       "MEGA-PRESS acquisition off and on come from one receiver, so they share a "
                       "phase; rotating only edit_off makes the pair physically impossible and "
                       "corrupts the edit difference, where the GABA information lives.")
  ap.add_argument("--sim_on", default=None,
                  help="cached edit_on matrix, required by --both_acquisitions")
  ap.add_argument("--donor_half", action="store_true",
                  help="draw donors from the held-out half only (matches how the candidate was scored)")
  ap.add_argument("--ortho_basis", choices=["raw", "smooth"], default=None,
                  help="project the envelope delta orthogonal to the metabolite basis span "
                       "before adding it, to stop the LCM fit booking envelope content as "
                       "metabolite signal (runs.md (run_lcm_gate_exported_artifacts): GABA fraction "
                       "bias +0.093). 'raw' projects against the sharp basis columns — measured "
                       "to fix the bias but cost r (subtracting in-span parts injects "
                       "peak-shaped artifacts with donor-random amplitude). 'smooth' projects "
                       "against LOW-PASSED basis columns (same kernel as the envelope), so the "
                       "removed part is smooth-only and no peak is touched.")
  ap.add_argument("--ortho_mets", default="Cr,GABA,Gln,Glu,NAA",
                  help="comma-separated subset of basis columns to project against")
  ap.add_argument("--mask_bands", default=None,
                  help="comma list of ppm windows 'center:halfwidth' where the envelope delta "
                       "is suppressed (cosine taper 0.03 ppm), e.g. '2.008:0.08,3.93:0.08'. "
                       "Motivated by the standing candidate's Cr/NAA downstream damage: keep "
                       "the real envelope everywhere EXCEPT under the sharp singlets, so their "
                       "local baseline stays the simulation's. Spatial carve-out, not subspace "
                       "projection — the projection route is refuted (runs.md (run_ortho_envelope)).")
  ap.add_argument("--residual_source", choices=["none", "real", "cfm", "cfm2", "cfm2d"],
                  default="none",
                  help="2026-08-cfm-residual design: add a fine-scale residual on top of the "
                       "envelope substitution, projected orthogonal to the SMOOTH metabolite "
                       "basis span (additive + P-perp + RMS-bounded = construction-level label "
                       "safety). 'real' pastes a random construction-donor residual (arm B); "
                       "'cfm' samples the conditional residual CFM (arm C).")
  ap.add_argument("--residual_ckpt", default=None,
                  help="checkpoint from models/cfm/train_cfm.py --mode residual (arm C)")
  ap.add_argument("--on_no_envelope", action="store_true",
                  help="cfm2 only (arm G): keep edit_on = clean SIM + texture — skip the ON "
                       "envelope substitution (the V2 Glu suspect); OFF unchanged.")
  ap.add_argument("--residual_beta", type=float, default=1.0,
                  help="scale multiplier on the injected residual (cfm2d dose-correction arm; "
                       "1.0 = model-native lognormal scale)")
  ap.add_argument("--residual_roi_lock", action="store_true",
                  help="arm D (design.md addendum): multiply the injected residual by the "
                       "cosine-tapered NON-ROI weight (windows 3.95:3.65, 3.35:2.85, "
                       "2.55:1.80), so the ROI interior stays exactly envelope-only. "
                       "Gate 0b: this keeps ~7%% of PC3 — attribution arm, not a realism arm.")
  ap.add_argument("--broaden_outside", default=None, metavar="LOPPM,HIPPM,SIGLO,SIGHI",
                  help="per-sample broadening applied ONLY outside [LOPPM,HIPPM] ppm (cosine "
                       "taper), sigma ~ U(SIGLO,SIGHI) bins, e.g. '2.0,3.3,6,18'. The one arm "
                       "with a positive LCM signal never tested downstream "
                       "(runs.md (run_lcm_rerun_of_ridge_arms)).")
  args = ap.parse_args()

  sim = np.load(args.sim).astype(np.float32)
  real = np.load(args.real).astype(np.float32)

  def band_weight(specs: str, length: int, taper: float = 0.03) -> np.ndarray:
    """1.0 = keep, ramping to 0.0 inside each 'center:halfwidth' ppm window."""
    pos = -np.linspace(-4.5, -1.0, length)          # positive-ppm export axis
    w = np.ones(length, dtype=np.float32)
    for spec in specs.split(","):
      c, hw = (float(v) for v in spec.split(":"))
      ramp = np.clip((np.abs(pos - c) - hw) / taper, 0.0, 1.0)
      w = np.minimum(w, (0.5 - 0.5 * np.cos(np.pi * ramp)).astype(np.float32))
    return w

  if args.broaden_outside:
    from build_candidate import broaden_persample
    lo_p, hi_p, slo, shi = (float(v) for v in args.broaden_outside.split(","))
    keep = 1.0 - band_weight(f"{(lo_p + hi_p) / 2}:{(hi_p - lo_p) / 2}", sim.shape[-1])
    b = broaden_persample(sim, slo, shi, np.random.default_rng(args.seed + 1000))
    sim = sim * keep[None, None, :] + b * (1.0 - keep[None, None, :])
    print(f"[export] per-sample U({slo:g},{shi:g}) broadening outside {lo_p}-{hi_p} ppm")
  if args.donor_half:
    real = real[np.random.default_rng(12345).permutation(len(real))[:318]]
  n, _, L = sim.shape
  print(f"[export] sim {sim.shape}  donors {len(real)}")

  base = renorm(sim)
  rng = np.random.default_rng(args.seed)
  donors = real[rng.integers(0, len(real), n)]

  Q = None
  if args.ortho_basis:
    from lcm_probe import load_basis_matrix
    mets_all = ["Cr", "GABA", "Gln", "Glu", "NAA"]
    # B0 correction inside Basis.setup needs the full metabolite set; subset by column after
    B = load_basis_matrix(mets_all, L)
    B = B[:, [mets_all.index(m) for m in args.ortho_mets.split(",")]]
    if args.ortho_basis == "smooth":
      B = (lowpass(B.T.real, args.kernel) + 1j * lowpass(B.T.imag, args.kernel)).T
    Q, _ = np.linalg.qr(B)                       # (L, 5) orthonormal complex columns
    print(f"[export] envelope delta projected orthogonal to the "
          f"{args.ortho_basis} metabolite basis span")

  mask_w = band_weight(args.mask_bands, L) if args.mask_bands else None
  if mask_w is not None:
    print(f"[export] envelope delta suppressed in {args.mask_bands} "
          f"({int((mask_w < 0.5).sum())} of {L} bins)")

  def env_delta(b):
    d_re = lowpass(donors[:, 0], args.kernel) - lowpass(b[:, 0], args.kernel)
    d_im = lowpass(donors[:, 1], args.kernel) - lowpass(b[:, 1], args.kernel)
    if Q is not None:
      d = d_re + 1j * d_im
      d = d - (d @ np.conj(Q)) @ Q.T
      d_re, d_im = d.real.astype(np.float32), d.imag.astype(np.float32)
    if mask_w is not None:
      d_re, d_im = d_re * mask_w[None, :], d_im * mask_w[None, :]
    return d_re, d_im

  if args.residual_source == "cfm2d":
    # Arm F (design.md 08-20): v2 model, D-STYLE export — OFF only, edit_on falls back to
    # clean SIM. Envelope + locked texture on edit_off from a construction donor PAIR
    # (the pair's envelopes are the v2 conditioning distribution).
    import torch
    from models.cfm.models import VectorField1D
    from models.cfm.data import load_paired_donors
    from models.cfm.train_cfm import _nonroi_weight
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.residual_ckpt, map_location=dev)
    assert ck.get("mode") == "residual_v2", "cfm2d needs a residual_v2 checkpoint"
    kk = int(ck["kernel"])
    net = VectorField1D(in_channels=4, cond_channels=int(ck["cond_channels"])).to(dev)
    net.load_state_dict(ck["state"]); net.eval()
    p_on, p_off, constr = load_paired_donors()
    p_on, p_off = renorm(p_on[constr]), renorm(p_off[constr])
    j = rng.integers(0, len(p_off), n)
    w2 = _nonroi_weight(L)

    def env(x):
      return np.stack([lowpass(x[:, 0], kk), lowpass(x[:, 1], kk)], axis=1).astype(np.float32)

    e_doff, e_don = env(p_off[j]), env(p_on[j])
    out_off = base + args.alpha * (e_doff - env(base))
    cond_np = np.concatenate([e_doff, e_don], axis=1)
    z = rng.standard_normal(n).astype(np.float32)
    s = np.exp(ck["scale_mu"] + ck["scale_sigma"] * z)[:, None, None]
    tex = np.empty((n, 2, L), dtype=np.float32)
    g = torch.Generator(device=dev.type).manual_seed(args.seed)
    N_ST = 32
    with torch.no_grad():
      for a0 in range(0, n, 256):
        b0 = min(a0 + 256, n)
        c_t = None if ck["cond_channels"] == 0 else torch.tensor(cond_np[a0:b0], device=dev)
        x = torch.randn((b0 - a0, 4, L), device=dev, generator=g)
        for st in range(N_ST):
          t0 = torch.full((b0 - a0,), st / N_ST, device=dev)
          k1 = net(x, t0, c_t)
          x_e = x + k1 / N_ST
          t1 = torch.full((b0 - a0,), (st + 1) / N_ST, device=dev)
          x = x + (k1 + net(x_e, t1, c_t)) / (2 * N_ST)
        tex[a0:b0] = x[:, :2].cpu().numpy()      # OFF half only
    tex = tex * s * args.residual_beta * w2[None, None, :]
    from lcm_probe import load_basis_matrix
    mets_all = ["Cr", "GABA", "Gln", "Glu", "NAA"]
    Bm = load_basis_matrix(mets_all, L)
    B_sm = (lowpass(Bm.real.T, kk) + 1j * lowpass(Bm.imag.T, kk)).T
    cols = np.concatenate([np.concatenate([B_sm.real, -B_sm.imag], axis=0),
                           np.concatenate([B_sm.imag, B_sm.real], axis=0)], axis=1)
    Qr2, _ = np.linalg.qr(cols)
    flat = tex.reshape(n, 2 * L)
    flat = flat - (flat @ Qr2) @ Qr2.T
    out_off = renorm(out_off + flat.reshape(n, 2, L).astype(np.float32))
    print(f"[export] cfm2d: v2 model, D-style OFF-only export; "
          f"texture RMS {float(np.sqrt((flat ** 2).mean())):.5f}")
    payload = {"edit_off": out_off[:, None, :, :].astype(np.float32)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, args.out)
    print(f"[export] wrote {args.out}  edit_off {payload['edit_off'].shape}")
    return

  if args.residual_source == "cfm2":
    # v2 (design.md 08-17 late addendum): paired OFF/ON export. Envelope substitution AND
    # jointly-generated non-ROI texture on BOTH acquisitions, one donor pair per sample.
    import torch
    from models.cfm.models import VectorField1D
    from models.cfm.data import load_paired_donors
    from models.cfm.train_cfm import _nonroi_weight
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.residual_ckpt, map_location=dev)
    assert ck.get("mode") == "residual_v2", "cfm2 needs a residual_v2 checkpoint"
    kk = int(ck["kernel"])
    net = VectorField1D(in_channels=4, cond_channels=int(ck["cond_channels"])).to(dev)
    net.load_state_dict(ck["state"]); net.eval()
    p_on, p_off, constr = load_paired_donors()
    p_on, p_off = renorm(p_on[constr]), renorm(p_off[constr])
    cache_on = args.sim_on or str(cache / "sim_10000-1_on_2048.npy")
    sim_on_arr = renorm(np.load(cache_on).astype(np.float32))
    j = rng.integers(0, len(p_off), n)
    w2 = _nonroi_weight(L)[None, :]

    def env(x):
      return np.stack([lowpass(x[:, 0], kk), lowpass(x[:, 1], kk)], axis=1).astype(np.float32)

    e_doff, e_don = env(p_off[j]), env(p_on[j])
    out_off = base + args.alpha * (e_doff - env(base))
    if args.on_no_envelope:
      out_on = sim_on_arr.copy()
      print("[export] arm G: ON envelope substitution SKIPPED (clean SIM_on + texture)")
    else:
      out_on = sim_on_arr + args.alpha * (e_don - env(sim_on_arr))
    cond_np = np.concatenate([e_doff, e_don], axis=1)
    # joint Heun sampling; per-sample scale ~ lognormal(mu, sigma) from the checkpoint
    z = rng.standard_normal(n).astype(np.float32)
    s = np.exp(ck["scale_mu"] + ck["scale_sigma"] * z)[:, None, None]
    tex = np.empty((n, 4, L), dtype=np.float32)
    g = torch.Generator(device=dev.type).manual_seed(args.seed)
    N_ST = 32
    with torch.no_grad():
      for a0 in range(0, n, 256):
        b0 = min(a0 + 256, n)
        c_t = None if ck["cond_channels"] == 0 else torch.tensor(cond_np[a0:b0], device=dev)
        x = torch.randn((b0 - a0, 4, L), device=dev, generator=g)
        for st in range(N_ST):
          t0 = torch.full((b0 - a0,), st / N_ST, device=dev)
          k1 = net(x, t0, c_t)
          x_e = x + k1 / N_ST
          t1 = torch.full((b0 - a0,), (st + 1) / N_ST, device=dev)
          x = x + (k1 + net(x_e, t1, c_t)) / (2 * N_ST)
        tex[a0:b0] = x.cpu().numpy()
    tex = tex * s * args.residual_beta * w2[None, :, :].transpose(1, 0, 2)  # mask each channel
    # P-perp per acquisition (smooth basis of the matching acquisition)
    from lcm_probe import load_basis_matrix
    mets_all = ["Cr", "GABA", "Gln", "Glu", "NAA"]
    for chs, acq in (((0, 1), "edit_off"), ((2, 3), "edit_on")):
      Bm = load_basis_matrix(mets_all, L, acquisition=acq)
      B_sm = (lowpass(Bm.real.T, kk) + 1j * lowpass(Bm.imag.T, kk)).T
      cols = np.concatenate([np.concatenate([B_sm.real, -B_sm.imag], axis=0),
                             np.concatenate([B_sm.imag, B_sm.real], axis=0)], axis=1)
      Qr2, _ = np.linalg.qr(cols)
      flat = tex[:, chs, :].reshape(n, 2 * L)
      flat = flat - (flat @ Qr2) @ Qr2.T
      tex[:, chs, :] = flat.reshape(n, 2, L)
    out_off = renorm(out_off + tex[:, :2])
    out_on = renorm(out_on + tex[:, 2:])
    print(f"[export] cfm2: paired env+texture on BOTH acquisitions; "
          f"texture RMS off {float(np.sqrt((tex[:, :2]**2).mean())):.5f} "
          f"on {float(np.sqrt((tex[:, 2:]**2).mean())):.5f}")
    payload = {"edit_off": out_off[:, None, :, :].astype(np.float32),
               "edit_on": out_on[:, None, :, :].astype(np.float32)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, args.out)
    print(f"[export] wrote {args.out}  edit_off {payload['edit_off'].shape} "
          f"edit_on {payload['edit_on'].shape}")
    return

  out = base.copy()
  d_re, d_im = env_delta(base)
  out[:, 0] = base[:, 0] + args.alpha * d_re
  out[:, 1] = base[:, 1] + args.alpha * d_im

  if args.residual_source != "none":
    # Injection happens BEFORE the renorm and in donor-normalised units, and the CFM
    # condition is the per-sample envelope donor's own lowpass — the exact training
    # distribution. The first export conditioned on lowpass(renorm(out)) instead and
    # failed gate 1 (PC3 0.175 vs 0.496): the renorm rescales the envelope ~1.9x out
    # of the training condition distribution and the sampler collapses.
    # P-perp against the SMOOTH basis span (same construction as the gate scripts).
    from lcm_probe import load_basis_matrix
    mets_all = ["Cr", "GABA", "Gln", "Glu", "NAA"]
    Bm = load_basis_matrix(mets_all, L)
    B_sm = (lowpass(Bm.real.T, args.kernel) + 1j * lowpass(Bm.imag.T, args.kernel)).T
    cols = np.concatenate([np.concatenate([B_sm.real, -B_sm.imag], axis=0),
                           np.concatenate([B_sm.imag, B_sm.real], axis=0)], axis=1)
    Qr, _ = np.linalg.qr(cols)
    if args.residual_source == "real":
      r_lo = np.stack([lowpass(real[:, 0], args.kernel), lowpass(real[:, 1], args.kernel)], axis=1)
      r_res = (real - r_lo).reshape(len(real), 2 * L)
      inject = r_res[rng.integers(0, len(real), n)]
    else:
      import torch
      from models.cfm.models import VectorField1D
      dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
      ck = torch.load(args.residual_ckpt, map_location=dev)
      assert ck.get("mode") == "residual", "not a residual checkpoint"
      s_std = float(ck["resid_std"])
      net = VectorField1D(cond_channels=2).to(dev)
      net.load_state_dict(ck["state"]); net.eval()
      cond_np = np.stack([lowpass(donors[:, 0], args.kernel),
                          lowpass(donors[:, 1], args.kernel)], axis=1)
      inject = np.empty((n, 2 * L), dtype=np.float32)
      g = torch.Generator(device=dev.type).manual_seed(args.seed)
      with torch.no_grad():
        for a0 in range(0, n, 256):
          b0 = min(a0 + 256, n)
          c_t = torch.tensor(cond_np[a0:b0], device=dev)
          x = torch.randn((b0 - a0, 2, L), device=dev, generator=g)
          for st in range(32):
            t_t = torch.full((b0 - a0,), st / 32, device=dev)
            x = x + net(x, t_t, c_t) / 32
          inject[a0:b0] = (x.cpu().numpy() * s_std).reshape(b0 - a0, 2 * L)
    inject = inject - (inject @ Qr) @ Qr.T
    if args.residual_roi_lock:
      w = band_weight("3.8:0.15,3.1:0.25,2.175:0.375", L)   # 1 outside ROI, 0 inside
      inject = (inject.reshape(n, 2, L) * w[None, None, :]).reshape(n, 2 * L)
      print(f"[export] residual ROI-LOCKED: kept RMS fraction "
            f"{float(np.sqrt((inject ** 2).mean())) :.5f}")
    out = out + inject.reshape(n, 2, L).astype(np.float32)
    print(f"[export] residual injected ({args.residual_source}) pre-renorm, P-perp smooth "
          f"basis, RMS {float(np.sqrt((inject ** 2).mean())):.5f}")
  out = renorm(out)

  if args.no_phase:
    rot = out
    print("[export] phase rotation SKIPPED (--no_phase)")
  else:
    p = np.deg2rad(rng.uniform(-args.phase_deg, args.phase_deg, n))[:, None]
    rot = np.empty_like(out)
    rot[:, 0] = out[:, 0] * np.cos(p) - out[:, 1] * np.sin(p)
    rot[:, 1] = out[:, 0] * np.sin(p) + out[:, 1] * np.cos(p)
    rot = renorm(rot)

  payload = {"edit_off": rot[:, None, :, :].astype(np.float32)}   # (N, 1, 2, L)

  if args.both_acquisitions:
    cache_on = args.sim_on or str(cache / "sim_10000-1_on_2048.npy")
    on = renorm(np.load(cache_on).astype(np.float32))
    on2 = on.copy()
    d_re, d_im = env_delta(on)
    on2[:, 0] = on[:, 0] + args.alpha * d_re
    on2[:, 1] = on[:, 1] + args.alpha * d_im
    on2 = renorm(on2)
    if not args.no_phase:
      r = np.empty_like(on2)
      r[:, 0] = on2[:, 0] * np.cos(p) - on2[:, 1] * np.sin(p)   # same p as edit_off
      r[:, 1] = on2[:, 0] * np.sin(p) + on2[:, 1] * np.cos(p)
      on2 = renorm(r)
    payload["edit_on"] = on2[:, None, :, :].astype(np.float32)
    print("[export] edit_on transformed with the SAME per-sample phase")
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  joblib.dump(payload, args.out)
  print(f"[export] wrote {args.out}  edit_off {payload['edit_off'].shape}")


if __name__ == "__main__":
  main()
