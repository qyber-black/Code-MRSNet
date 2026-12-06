# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Which directions carry the linear C2ST in the non-ROI view? (2026-09-04 diagnostic)
Part 1: channel / scale / band / scalar-cue splits + held-out Δμ; Part 2: real-PCA-whitened
C2ST by PC rank (the decisive instrument: the residual cue = mean offsets along low-variance
real PCs, see runs.md (run_standard_panel) addendum "C2ST cue").
Part 3 (2026-09-07): physical-origin tests on the residual mean offset (the PC>20 + outside-span
part of mean(fake) − mean(real), the ±0.005 "sawtooth" of the week-11 Figure 3c):
  T1 checkerboard  — energy fraction at bin-period 2 / 4 (G has two nearest ×2 upsamples on the
                     2048 grid) and in the period ≤ 4 band, per contiguous non-ROI segment;
  T2 ROI-edge      — share of residual energy within ±w bins of the six ROI boundaries vs the
                     uniform share (hard-mask splice ringing would concentrate there);
  T3 lineshape     — least-squares fit of the residual on {mean, d/dx, d²/dx², other-channel mean}
                     of the real mean spectrum (amplitude / shift / linewidth / phase mismatch)
                     and correlation with high-pass(real mean) (missing small peaks).
  Every statistic is also computed for the sampling-noise baseline real half A − real half B.
Inputs = any two_sample_panel.load_matrix spec (.npy / .joblib / sim: / biggaba_mp:), reduced
to the non-ROI view (both channels, channel-major). Sets are subsampled to --max_n with --seed,
and the fake lists are truncated to the real count so every comparison is n v n.
Usage:
  CUDA_VISIBLE_DEVICES="" .venv/bin/python realism/c2st_cue_decomp.py \
      --real biggaba_mp:<root> --fake z16=<dir/joblib> paste=<joblib> [--max_n 410 --seed 0] [--part 12]
"""
import argparse, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from two_sample_panel import c2st, load_matrix, apply_view, roi_mask   # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--real", required=True)
ap.add_argument("--fake", required=True, nargs="+", help="name=<spec> entries")
ap.add_argument("--joblib_key", default="edit_off")
ap.add_argument("--mode", default="off", choices=["off", "on"])
ap.add_argument("--spec_len", type=int, default=2048)
ap.add_argument("--max_n", type=int, default=410)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--part", default="12", help="which parts to run: any subset of 1, 2, 3 (e.g. 12, 3)")
ap.add_argument("--json_out", default=None, help="Part 3 only: write the statistics table to this JSON")
args = ap.parse_args()

L = args.spec_len; ppm = np.linspace(4.5, 1.0, L)
nz = np.where(~roi_mask(L))[0]; ppm_nz = ppm[nz]; NZ = len(nz)   # 1140 non-ROI bins, original order
load = dict(key=args.joblib_key, max_n=args.max_n, seed=args.seed, mode=args.mode, spec_len=L)

def get(spec):
  return apply_view(load_matrix(spec, **load), "nonroi", L).astype(np.float64)

real_flat = get(args.real); N = len(real_flat)
fakes = []
for ent in args.fake:
  name, spec = ent.split("=", 1)
  f = get(spec)[:N]
  if len(f) != N:
    sys.exit(f"{name}: {len(f)} rows < real {N}; lower --max_n")
  fakes.append((name, f))
print(f"real={args.real} n={N} d={real_flat.shape[1]} (non-ROI view, {NZ} bins x 2 ch); seed={args.seed}")

def acc(r, f, label=None):
  a = c2st(r.reshape(len(r), -1), f.reshape(len(f), -1), n_perm=0, seed=0)["c2st_acc"]
  if label: print(f"  {label:<44s} {a:.3f}")
  return a

def lp(x, s): return gaussian_filter1d(x, s, axis=-1, mode="nearest")

rng = np.random.default_rng(args.seed); idx = rng.permutation(N); h = N // 2; A, B = idx[:h], idx[h:]

if "1" in args.part:
  real = real_flat.reshape(N, 2, NZ)
  for name, fake_flat in fakes:
    fake = fake_flat.reshape(N, 2, NZ)
    print(f"\n=== {name} vs real (non-ROI, {N} v {N}) ===")
    acc(real, fake, "raw")
    acc(real[:, :1], fake[:, :1], "real channel only")
    acc(real[:, 1:], fake[:, 1:], "imag channel only")
    # held-out Δμ: estimate on real half A, correct fake, test fake vs real half B
    dmu = real[A].mean(0) - fake.mean(0)
    acc(real[B], fake[idx[:h]] + dmu, f"held-out Δμ corrected ({h} v {N-h})")
    acc(real[B], real[A], f"  real-vs-real bar ({h} v {N-h})")
    for s in (4, 16):
      acc(lp(real, s), lp(fake, s), f"low-pass σ={s}")
      acc(real - lp(real, s), fake - lp(fake, s), f"high-pass σ={s}")
    for lab, fn in [("per-sample mean (2 ch)", lambda x: x.mean(-1)),
                    ("per-sample std (2 ch)", lambda x: x.std(-1)),
                    ("hf RMS σ=4 (2 ch)", lambda x: (x - lp(x, 4)).std(-1))]:
      acc(fn(real)[:, :, None], fn(fake)[:, :, None], lab)
    bands = [(4.5, 4.0), (4.0, 3.95), (3.65, 3.48), (3.48, 3.35), (2.85, 2.55), (1.8, 1.0)]
    print("  band occlusion (drop band -> acc):")
    for hi, lo in bands:
      keep = ~((ppm_nz <= hi) & (ppm_nz >= lo))
      acc(real[:, :, keep], fake[:, :, keep], f"    drop {hi}-{lo} ppm ({(~keep).sum()} bins)")
    print("  band-only (keep only band -> acc):")
    for hi, lo in bands:
      keep = (ppm_nz <= hi) & (ppm_nz >= lo)
      acc(real[:, :, keep], fake[:, :, keep], f"    only {hi}-{lo} ppm ({keep.sum()} bins)")

if "2" in args.part or "3" in args.part:
  real = real_flat
  mu = real[A].mean(0); U, s, Vt = np.linalg.svd(real[A] - mu, full_matrices=False)   # PCA on real half A
  sd = s / np.sqrt(len(A) - 1)                                                       # per-PC SD (h-1 PCs)
  P = len(sd)
  def proj(x): return (x - mu) @ Vt.T / sd                                            # whitened scores
  def resid(x): z = (x - mu); return z - (z @ Vt.T) @ Vt                              # outside real-A span

if "2" in args.part:
  # ---------------- Part 2: real-PCA-whitened C2ST by PC rank ----------------
  ks = [k for k in (5, 10, 20, 50, 100) if k < P] + [P]
  print(f"\nPart 2: whitened C2ST on real-half-A PCA ({P} PCs); fake half vs real half B ({h} v {N-h})")
  print(f"{'set':<16s} " + "  ".join(f"k≤{k}" for k in ks) + "  " + "  ".join(f"k>{k0}" for k0 in (20, 50, 100) if k0 < P) + "  outside-span")
  for name, fake_flat in fakes:
    fake = fake_flat[idx[:h]]
    pr, pf = proj(real[B]), proj(fake)
    row = [f"{acc(pr[:, :k], pf[:, :k]):.2f}" for k in ks]
    row += [f"{acc(pr[:, k0:], pf[:, k0:]):.2f}" for k0 in (20, 50, 100) if k0 < P]
    rr, rf = resid(real[B]), resid(fake)
    row.append(f"{acc(rr, rf):.2f}")
    print(f"{name:<16s} " + "  ".join(row))
    d = pf.mean(0) - pr.mean(0); vr = pf.var(0) / pr.var(0)
    for lo, hi in ((0, 20), (20, 50), (50, 100), (100, P)):
      if lo >= P: continue
      extra = f"   resid energy fake/real {np.mean(np.sum(rf**2, 1)) / np.mean(np.sum(rr**2, 1)):.2f}" if lo == 100 else ""
      print(f"    PC{lo+1}-{hi}: |mean shift|/SD median {np.median(np.abs(d[lo:hi])):.2f}  var ratio median {np.median(vr[lo:hi]):.2f}{extra}")
  B1, B2 = B[:len(B) // 2], B[len(B) // 2:]
  print(f"bar (real B1 vs B2, {len(B1)} v {len(B2)}):",
        " ".join(f"k≤{k}:{acc(proj(real[B1])[:, :k], proj(real[B2])[:, :k]):.2f}" for k in (20, 50, P)),
        f"outside:{acc(resid(real[B1]), resid(real[B2])):.2f}")

if "3" in args.part:
  # ---------------- Part 3: physical-origin tests on the residual mean offset ----------------
  import json
  K0 = 20                                                     # "large" real PCs excluded from the residual
  segs = np.split(np.arange(NZ), np.where(np.diff(nz) > 1)[0] + 1)   # contiguous non-ROI runs (index into nz)
  edge_pos = [seg[0] for seg in segs[1:]] + [seg[-1] for seg in segs[:-1]]   # non-ROI bins touching a ROI boundary
  print(f"\nPart 3: physical-origin tests; residual = mean offset minus its real-PC1–{K0} part "
        f"(PC>{K0} + outside span); {len(segs)} non-ROI segments, {len(edge_pos)} ROI edges")

  def residual_of(dvec):
    c = dvec @ Vt.T; return dvec - c[:K0] @ Vt[:K0]        # drop the K0 large real directions

  def by_ch(v): return v.reshape(2, NZ)

  def seg_apply(fn, v2):                                      # apply fn per contiguous segment, per channel
    out = np.zeros_like(v2)
    for seg in segs:
      out[:, seg] = fn(v2[:, seg])
    return out

  real_mean2 = by_ch(real.mean(0))
  d1 = seg_apply(lambda x: np.gradient(x, axis=-1), real_mean2)
  d2 = seg_apply(lambda x: np.gradient(np.gradient(x, axis=-1), axis=-1), real_mean2)
  hp = {sg: real_mean2 - lp(real_mean2, sg) for sg in (2, 4, 8)}
  n_bin = nz.astype(np.float64)                                # original bin index on the 2048 grid
  chk2 = np.cos(np.pi * n_bin)                                 # period-2 pattern (−1)^n
  chk4 = np.stack([np.cos(np.pi * n_bin / 2), np.sin(np.pi * n_bin / 2)])   # period-4 pair

  def energy_frac(v2, patterns):                               # fraction of ||v||² on the pattern subspace, per channel summed
    q, _ = np.linalg.qr(np.atleast_2d(patterns).T)          # (NZ, m) orthonormal
    return float(np.sum((v2 @ q) ** 2) / np.sum(v2 ** 2))

  def hf_frac(v2, per_max=4):                                  # energy at bin-period <= per_max (|f| >= 1/per_max), per segment
    num = den = 0.0
    for seg in segs:
      x = v2[:, seg] - v2[:, seg].mean(-1, keepdims=True)
      F = np.fft.rfft(x, axis=-1); f = np.fft.rfftfreq(len(seg))
      pw = np.abs(F) ** 2
      num += pw[:, f >= 1.0 / per_max].sum(); den += pw.sum()
    return float(num / den)

  def edge_share(v2, w):                                       # energy within ±w bins of a ROI edge vs uniform share
    near = np.zeros(NZ, bool)
    for e in edge_pos:
      near[max(0, e - w):e + w + 1] = True
    return float(np.sum(v2[:, near] ** 2) / np.sum(v2 ** 2)), float(near.mean())

  def fit_r2(y, X):                                            # R² of least-squares fit y ≈ X·b (with intercept)
    Xd = np.column_stack([X, np.ones(len(y))]); b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    res = y - Xd @ b
    return float(1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)), b[:-1]

  def corr(a, b): return float(np.dot(a - a.mean(), b - b.mean()) / np.sqrt(np.sum((a - a.mean()) ** 2) * np.sum((b - b.mean()) ** 2)))

  def tests(v):
    v2 = by_ch(v); out = {"rms": float(np.sqrt(np.mean(v ** 2)))}
    # T1 checkerboard
    out["T1_period2_frac"] = energy_frac(v2, chk2)
    out["T1_period4_frac"] = energy_frac(v2, chk4)
    out["T1_period<=4_band_frac"] = hf_frac(v2, 4)
    out["T1_period<=8_band_frac"] = hf_frac(v2, 8)
    # T2 ROI-edge concentration
    for w in (4, 8, 16, 32):
      sh, un = edge_share(v2, w); out[f"T2_edge±{w}_share"] = sh; out[f"T2_edge±{w}_uniform"] = un; out[f"T2_edge±{w}_ratio"] = sh / un
    # T3 lineshape regression + high-pass correlation, per channel
    for c, cn in enumerate(("re", "im")):
      y = v2[c]; other = real_mean2[1 - c]
      r2_full, b = fit_r2(y, np.column_stack([real_mean2[c], d1[c], d2[c], other]))
      out[f"T3_{cn}_R2_amp+shift+lw+phase"] = r2_full
      out[f"T3_{cn}_R2_amp"] = fit_r2(y, real_mean2[c][:, None])[0]
      out[f"T3_{cn}_R2_shift"] = fit_r2(y, d1[c][:, None])[0]
      out[f"T3_{cn}_R2_linewidth"] = fit_r2(y, d2[c][:, None])[0]
      out[f"T3_{cn}_R2_phase"] = fit_r2(y, other[:, None])[0]
      for sg in (2, 4, 8):
        out[f"T3_{cn}_corr_hp{sg}"] = corr(y, hp[sg][c])
    return out

  rows = {}
  for name, fake_flat in fakes:
    d = fake_flat[idx[:h]].mean(0) - real[B].mean(0)
    rows[f"{name} full offset"] = tests(d)
    rows[f"{name} residual"] = tests(residual_of(d))
  noise = real[A].mean(0) - real[B].mean(0)
  rows["bar: real A−B full"] = tests(noise)
  rows["bar: real A−B residual"] = tests(residual_of(noise))
  B1, B2 = B[:len(B) // 2], B[len(B) // 2:]
  rows["bar: real B1−B2 residual"] = tests(residual_of(real[B1].mean(0) - real[B2].mean(0)))
  keys = list(next(iter(rows.values())).keys())
  show = ["rms", "T1_period2_frac", "T1_period4_frac", "T1_period<=4_band_frac", "T1_period<=8_band_frac",
          "T2_edge±8_ratio", "T2_edge±16_ratio", "T2_edge±32_ratio",
          "T3_re_R2_amp+shift+lw+phase", "T3_im_R2_amp+shift+lw+phase", "T3_re_corr_hp4", "T3_im_corr_hp4"]
  print(f"{'set':<30s} " + " ".join(f"{k.replace('T1_', '').replace('T2_', '').replace('T3_', ''):>14s}" for k in show))
  for rn, r in rows.items():
    print(f"{rn:<30s} " + " ".join(f"{r[k]:>14.4f}" for k in show))
  print("\nT3 per-term R² (re | im): amp, shift, linewidth, phase; corr with high-pass σ=2/4/8")
  for rn, r in rows.items():
    print(f"  {rn:<30s} re " + " ".join(f"{r[f'T3_re_R2_{t}']:.3f}" for t in ("amp", "shift", "linewidth", "phase"))
          + " | im " + " ".join(f"{r[f'T3_im_R2_{t}']:.3f}" for t in ("amp", "shift", "linewidth", "phase"))
          + " | hp " + " ".join(f"{r[f'T3_re_corr_hp{sg}']:+.2f}/{r[f'T3_im_corr_hp{sg}']:+.2f}" for sg in (2, 4, 8)))
  if args.json_out:
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"args": vars(args), "K0": K0, "n_segments": len(segs), "rows": rows}, open(args.json_out, "w"), indent=1)
    print("wrote", args.json_out)
