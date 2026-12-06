#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Two-sample / discriminator panel for judging generated spectra WITHOUT the downstream task.

Implements the realism half of experiments/GENERATED_SPECTRA_VALIDATION_PROTOCOL.md section 2,
which until now existed only as prose (the repo had sliced-Wasserstein only, at
models/flow/metrics.py:93).

    Density & Coverage      Naeem et al., ICML 2020        -- primary; Coverage detects collapse
    Precision & Recall      Kynkaanniemi et al., NeurIPS'19 -- corroborating
    C2ST                    Lopez-Paz & Oquab, ICLR 2017   -- the "can a discriminator tell?" number
    MMD + permutation       Gretton et al., JMLR 2012      -- distribution-free p-value

Every metric is reported next to a REAL-vs-REAL self-reference computed by splitting the real
set in half. That self-reference, not 0.5 and not 1.0, is the attainable bar: on 2048-point
spectra a classifier separates any two finite samples more easily as dimension grows (TMLR 2024
survey arXiv:2403.12636 Fig 5b), so a C2ST above 0.5 does not by itself convict a generator.

The panel scores realism only. It cannot see label corruption: an unconditional two-sample
distance is minimised by collapsing the generated concentration distribution onto the reference's
narrower band, which destroys the labels while every number here improves (protocol section 0).
Pair it with the concentration-preservation probe of section 3 before quoting any of these.

Feature space is the caller's choice -- pass whole spectra, a high-pass residual, or an ROI-masked
slice as (N, D) float arrays. Inputs are .npy, or .joblib holding {key: (N, 1, 2, L)} exports.

    python tools/two_sample_panel.py --real phantom.npy --fake fake.npy --label probe_t_ep020
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from gpu_ops import sqdist  # GPU pairwise distances: 6x over scipy cdist, see gpu_ops.py
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------------------------------- loading

def _load_native(spec: str, mode: str, spec_len: int) -> np.ndarray:
  """Load one of the project's own sources through the SAME preprocessing the exports use.

      sim:<dataset_dir>    clean simulation, Dataset.export(normalise=True, -4.5..-1.0 ppm)
      biggaba:<root>       real in-vivo, build_biggaba(post_norm='max'), OFF = MP+PRESS mixture
      biggaba_mp:<root>    same, OFF pool = MegaPRESS only (project default since 08-27), deduplicated

  Both paths mirror models/cyclegan/GAN_check/analysis/probe_nonroi_distribution_match.py so a
  realism number here is comparable with the distances already recorded there.
  """
  kind, _, loc = spec.partition(":")
  root = Path(__file__).resolve().parents[1]
  import sys

  sys.path.insert(0, str(root))
  acq = "edit_on" if mode == "on" else "edit_off"

  # Deserialising the 10000-spectrum SIM joblib and re-exporting it costs ~40 min, which is
  # unaffordable when the panel is re-run per candidate. Cache the exported matrix instead.
  tag = f"{kind}_{Path(loc.rstrip('/')).name}_{mode}_{spec_len}"
  cache = root / "outputs" / "cache" / "two_sample_panel" / f"{tag}.npy"
  if cache.exists():
    return np.load(cache).astype(np.float32)
  if kind == "sim":
    from mrsnet import dataset

    ds = dataset.Dataset.load(loc, force_clean=True)
    arr, _ = ds.export(high_ppm=-4.5, low_ppm=-1.0, n_fft_pts=spec_len, acquisitions=[acq],
                       datatype=["real", "imaginary"], normalise=True,
                       export_concentrations=False, verbose=0)
    out = arr[:, 0].astype(np.float32)
  elif kind in ("biggaba", "biggaba_mp"):
    from mrsnet.generative_data import build_biggaba

    src = "mp" if kind == "biggaba_mp" else "mp+press"
    bg_on, bg_off = build_biggaba(loc, mode=mode, target_len=spec_len, post_norm="max", off_sources=src)
    out = (bg_on if mode == "on" else bg_off).astype(np.float32)
    if kind == "biggaba_mp":                      # the MP pool carries exact duplicates
      out = np.unique(out.reshape(len(out), -1), axis=0).reshape(-1, *out.shape[1:])
  else:
    raise ValueError(f"unknown native source {spec!r}")

  cache.parent.mkdir(parents=True, exist_ok=True)
  np.save(cache, out)
  return out


def load_matrix(path: str, key: str = "edit_off", max_n: int = 0, seed: int = 0,
                mode: str = "off", spec_len: int = 2048) -> np.ndarray:
  """Load (N, D) float32 from .npy, a gan_path .joblib (N,1,2,L), or sim:/biggaba: native source."""
  if path.startswith(("sim:", "biggaba:", "biggaba_mp:")):
    arr = _load_native(path, mode, spec_len)
  else:
    p = Path(path)
    if p.suffix == ".joblib":
      import joblib

      obj = joblib.load(p)
      arr = obj[key] if isinstance(obj, dict) else obj
    else:
      arr = np.load(p, allow_pickle=False)
  arr = np.asarray(arr, dtype=np.float32)
  arr = arr.reshape(arr.shape[0], -1)
  if max_n and arr.shape[0] > max_n:
    rng = np.random.default_rng(seed)
    arr = arr[rng.choice(arr.shape[0], max_n, replace=False)]
  return arr


ROI_WINDOWS_PPM = ((3.65, 3.95), (2.85, 3.35), (1.80, 2.55))   # the SIM-content windows every construction keeps


def roi_mask(spec_len: int = 2048) -> np.ndarray:
  """Boolean (spec_len,) mask of the three ROI windows on the ppm = linspace(4.5, 1.0) axis."""
  ppm = np.linspace(4.5, 1.0, spec_len)
  m = np.zeros(spec_len, dtype=bool)
  for lo, hi in ROI_WINDOWS_PPM:
    m |= (ppm >= lo) & (ppm <= hi)
  return m


def apply_view(arr: np.ndarray, view: str, spec_len: int = 2048) -> np.ndarray:
  """Restrict a flattened (N, 2*spec_len) matrix to a view: whole | nonroi | roi (both channels,
  channel-major). The 09-03 decomposition: whole-spectrum gap = ROI gap = SIM content; judge
  generators on the non-ROI view."""
  if view == "whole":
    return arr
  m = roi_mask(spec_len)
  keep = ~m if view == "nonroi" else m
  x = arr.reshape(arr.shape[0], 2, spec_len)[:, :, keep]
  return np.ascontiguousarray(x.reshape(arr.shape[0], -1))


# --------------------------------------------------------------------------- manifold metrics

def _knn_radius(x: np.ndarray, k: int) -> np.ndarray:
  """Distance from each row to its k-th nearest OTHER row."""
  d = np.sqrt(sqdist(x))
  np.fill_diagonal(d, np.inf)
  return np.sort(d, axis=1)[:, k - 1]


def density_coverage(real: np.ndarray, fake: np.ndarray, k: int = 5) -> dict:
  """Naeem et al. 2020. Density = fidelity, Coverage in [0,1] = diversity.

  Coverage near zero is the mode-collapse signature: the generator's output sits inside a
  handful of real neighbourhoods and leaves the rest of the real manifold unvisited.
  """
  r_rad = _knn_radius(real, k)
  d_rf = np.sqrt(sqdist(real, fake))
  inside = d_rf < r_rad[:, None]
  density = inside.sum() / (k * fake.shape[0])
  coverage = inside.any(axis=1).mean()
  return {"density": float(density), "coverage": float(coverage)}


def precision_recall(real: np.ndarray, fake: np.ndarray, k: int = 5) -> dict:
  """Kynkaanniemi et al. 2019. Truncation/collapse shows up as high precision, ~zero recall."""
  r_rad = _knn_radius(real, k)
  f_rad = _knn_radius(fake, k)
  d_rf = np.sqrt(sqdist(real, fake))
  precision = (d_rf < r_rad[:, None]).any(axis=0).mean()
  recall = (d_rf < f_rad[None, :]).any(axis=1).mean()
  return {"precision": float(precision), "recall": float(recall)}


def frechet_pca(real: np.ndarray, fake: np.ndarray, n_comp: int = 50) -> dict:
  """FID-style Frechet distance between Gaussian fits, in a PCA embedding fitted on `real`.

  MRS has no Inception network; a PCA of the reference set is the transparent stand-in
  (Heusel et al. 2017 formula, Dowson-Landau 1982). Reported as FD_pca<n>; compare with the
  REAL-vs-REAL row, which is the sampling-noise floor of the same estimator.
  """
  from scipy import linalg

  mu = real.mean(0)
  _, _, vt = np.linalg.svd(real - mu, full_matrices=False)
  basis = vt[:n_comp].T
  zr, zf = (real - mu) @ basis, (fake - mu) @ basis
  m1, m2 = zr.mean(0), zf.mean(0)
  c1, c2 = np.cov(zr, rowvar=False), np.cov(zf, rowvar=False)
  covmean, _ = linalg.sqrtm(c1 @ c2, disp=False)
  covmean = covmean.real
  fd = float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2.0 * covmean))
  return {"fd_pca": fd, "fd_pca_mean_part": float(((m1 - m2) ** 2).sum())}


def nn1_accuracy(real: np.ndarray, fake: np.ndarray) -> dict:
  """Leave-one-out 1-NN two-sample accuracy (Lopez-Paz & Oquab 2017, sec. 3). 0.5 = indistinguishable."""
  x = np.vstack([real, fake])
  y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
  d = sqdist(x)
  np.fill_diagonal(d, np.inf)
  pred = y[np.argmin(d, axis=1)]
  return {"nn1_acc": float((pred == y).mean())}


# --------------------------------------------------------------------------- discriminator test

def c2st(real: np.ndarray, fake: np.ndarray, clf: str = "logreg", n_splits: int = 5,
         n_perm: int = 200, seed: int = 0) -> dict:
  """Classifier two-sample test: cross-validated held-out accuracy of real-vs-fake.

  0.5 means the discriminator cannot tell them apart. The permutation p-value is calibrated
  against shuffled labels rather than the asymptotic normal, which is the finite-sample-valid
  choice at these dimensions.

  `c2st_logit_gap` = held-out mean logit on real minus on fake (arXiv:2403.12636's
  "average difference in logits" C2ST variant). Accuracy saturates at 1.0 once every
  candidate is separable — measured on this corpus 2026-08: 37/40 c2st columns had
  min==max==1.0 — while the logit gap stays continuous and unbounded past that ceiling.
  """
  x = np.vstack([real, fake])
  y = np.concatenate([np.ones(len(real)), np.zeros(len(fake))])
  x = StandardScaler().fit_transform(x)

  def _fit(labels: np.ndarray, rs: int, collect_gap: bool = False):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rs)
    scores, gaps = [], []
    for tr, te in skf.split(x, labels):
      model = (MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=rs)
               if clf == "mlp" else
               LogisticRegression(max_iter=2000, random_state=rs))
      model.fit(x[tr], labels[tr])
      scores.append(model.score(x[te], labels[te]))
      if collect_gap:
        if hasattr(model, "decision_function"):
          lg = model.decision_function(x[te])
        else:
          p1 = np.clip(model.predict_proba(x[te])[:, 1], 1e-9, 1 - 1e-9)
          lg = np.log(p1 / (1 - p1))
        gaps.append(lg[labels[te] == 1].mean() - lg[labels[te] == 0].mean())
    return float(np.mean(scores)), (float(np.mean(gaps)) if collect_gap else float("nan"))

  observed, logit_gap = _fit(y, seed, collect_gap=True)
  rng = np.random.default_rng(seed)
  null = np.array([_fit(rng.permutation(y), seed + 1 + i)[0] for i in range(n_perm)]) if n_perm else None
  p = float((null >= observed).mean()) if null is not None else float("nan")
  return {"c2st_acc": observed, "c2st_p": p, "c2st_logit_gap": logit_gap,
          "c2st_null_mean": float(null.mean()) if null is not None else float("nan")}


# --------------------------------------------------------------------------- kernel test

def reference_bandwidths(real: np.ndarray, scales=(0.25, 1.0, 4.0, 16.0, 64.0)) -> np.ndarray:
  """Kernel bandwidths fixed by the REFERENCE set alone, spanning several scales.

  Two failures of the textbook single-bandwidth median heuristic, both measured on this data
  (2026-08-05 line-width sweep):

  1. The median is taken over the POOLED sample, so changing the candidate changes the kernel.
     MMD^2 values for different candidates are then not on a common scale and must not be ranked
     against each other.
  2. One bandwidth saturates. With SIM and BigGABA far apart, every real-fake kernel entry sat at
     0.244 and did not move while line width was swept over 4.4x; all apparent MMD^2 movement came
     from the within-set terms. The statistic was blind to a large, real improvement.

  Anchoring on the reference set fixes (1); a spread of scales fixes (2), since whichever scale
  brackets the current separation carries signal while the others saturate.
  """
  d2 = sqdist(real)
  # Strictly upper triangle, NOT d2 > 0: torch.cdist leaves ~1e-12 on the diagonal instead of
  # exact zeros, and letting n of those into the median shifts the bandwidth enough to move
  # MMD^2 by ~0.002 -- i.e. it silently breaks comparability with earlier recorded numbers.
  med = np.median(d2[np.triu_indices(len(d2), 1)])
  return np.asarray([med * s for s in scales], dtype=np.float64)


def mmd2_multiscale(real: np.ndarray, fake: np.ndarray, bandwidths: np.ndarray) -> np.ndarray:
  """Unbiased MMD^2 at each FIXED bandwidth -- comparable across candidates."""
  x = np.vstack([real, fake])
  d2 = sqdist(x)
  n, m = len(real), len(fake)
  out = []
  for bw in bandwidths:
    k = np.exp(-d2 / bw)
    kxx, kyy, kxy = k[:n, :n], k[n:, n:], k[:n, n:]
    sxx = (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
    syy = (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
    out.append(sxx + syy - 2.0 * kxy.mean())
  return np.asarray(out)


def mmd2_bin_deletion(real: np.ndarray, fake: np.ndarray, bandwidths: np.ndarray,
                      chunk: int = 16) -> np.ndarray:
  """Exact leave-one-feature-out MMD^2 map at each FIXED bandwidth -> (n_bw, n_features).

  contribution[b, j] = MMD^2(all features) - MMD^2(feature j removed). Positive = the feature
  carries separation at that scale; near zero = the kernel is blind to it. This is the kernel
  analog of the C2ST |w|-over-ppm map, with a different inductive bias (no training, exact).

  Removing feature j from a Gaussian kernel is multiplicative -- K_without_j =
  exp(-(d2 - dj)/bw) with dj the feature's own squared-difference matrix -- so the whole map
  costs one elementwise pass per feature, not a kernel recompute. The exponent stays <= 0, so
  no overflow. Bandwidths must come from `reference_bandwidths` on the SAME feature subset.
  """
  x = np.vstack([real, fake]).astype(np.float64)
  d2 = sqdist(x)
  n, m = len(real), len(fake)
  nf = x.shape[1]
  full = mmd2_multiscale(real, fake, bandwidths)
  out = np.empty((len(bandwidths), nf))
  for bi, bw in enumerate(bandwidths):
    for j0 in range(0, nf, chunk):
      xs = x[:, j0:j0 + chunk]
      dj = (xs[:, None, :] - xs[None, :, :]) ** 2                    # (N, N, c)
      kd = np.exp((dj - d2[:, :, None]) / bw)
      kxx, kyy, kxy = kd[:n, :n], kd[n:, n:], kd[:n, n:]
      sxx = (kxx.sum((0, 1)) - np.einsum('iic->c', kxx)) / (n * (n - 1))
      syy = (kyy.sum((0, 1)) - np.einsum('iic->c', kyy)) / (m * (m - 1))
      out[bi, j0:j0 + chunk] = full[bi] - (sxx + syy - 2.0 * kxy.mean((0, 1)))
  return out


def spread_ratio(real: np.ndarray, fake: np.ndarray, bandwidths: np.ndarray) -> np.ndarray:
  """K_fake,fake / K_real,real per bandwidth -- a collapse guard for MMD^2.

  MMD^2 is NOT monotone in realism: a candidate whose samples bunch together drives its own
  within-set kernel term toward 1 and can post a LOWER MMD^2 than a well-spread candidate that is
  actually closer to the reference. Measured here on 2026-08-05: un-normalised broadened SIM
  reached K_fake,fake 0.9904 at the coarse scale and scored MMD^2 0.7447, beating every honest
  candidate, purely by collapsing.

  Ratio near 1.0 = the candidate is as dispersed as the reference. Well above 1.0 = collapsed, and
  its MMD^2 must not be believed. Report this next to any coarse-scale MMD^2.
  """
  x = np.vstack([real, fake])
  d2 = sqdist(x)
  n, m = len(real), len(fake)
  out = []
  for bw in bandwidths:
    k = np.exp(-d2 / bw)
    kxx, kyy = k[:n, :n], k[n:, n:]
    sxx = (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
    syy = (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
    out.append(syy / (sxx + 1e-12))
  return np.asarray(out)


def mmd_permutation(real: np.ndarray, fake: np.ndarray, n_perm: int = 1000,
                    seed: int = 0) -> dict:
  """Unbiased MMD^2 with an RBF kernel (median heuristic) and a permutation p-value.

  Kept for the acceptance test, where a single candidate is judged against the reference on its
  own. For RANKING candidates use `mmd2_multiscale` with `reference_bandwidths` -- see the
  docstring there for why this one must not be used that way.
  """
  x = np.vstack([real, fake])
  d2 = sqdist(x)
  med = np.median(d2[np.triu_indices(len(d2), 1)])
  kmat = np.exp(-d2 / med)
  n = len(real)

  def _mmd2(idx: np.ndarray) -> float:
    a, b = idx[:n], idx[n:]
    kxx = kmat[np.ix_(a, a)]
    kyy = kmat[np.ix_(b, b)]
    kxy = kmat[np.ix_(a, b)]
    na, nb = len(a), len(b)
    sxx = (kxx.sum() - np.trace(kxx)) / (na * (na - 1))
    syy = (kyy.sum() - np.trace(kyy)) / (nb * (nb - 1))
    return float(sxx + syy - 2.0 * kxy.mean())

  base = np.arange(len(x))
  observed = _mmd2(base)
  rng = np.random.default_rng(seed)
  null = np.array([_mmd2(rng.permutation(base)) for _ in range(n_perm)])
  return {"mmd2": observed, "mmd_p": float((null >= observed).mean())}


# --------------------------------------------------------------------------- panel

def panel(real: np.ndarray, fake: np.ndarray, k: int = 5, clf: str = "logreg",
          n_perm_c2st: int = 200, n_perm_mmd: int = 1000, seed: int = 0) -> dict:
  out = {"n_real": int(len(real)), "n_fake": int(len(fake))}
  out.update(density_coverage(real, fake, k))
  out.update(precision_recall(real, fake, k))
  out.update(frechet_pca(real, fake))
  out.update(nn1_accuracy(real, fake))
  out.update(c2st(real, fake, clf, n_perm=n_perm_c2st, seed=seed))
  out.update(mmd_permutation(real, fake, n_perm=n_perm_mmd, seed=seed))
  return out


def self_reference(real: np.ndarray, seed: int = 0, **kw) -> dict:
  """Split the real set in half and run the panel on real-vs-real.

  This is the attainable bar for every column: no generator can be expected to beat the
  reference set's own sampling noise, and on high-dimensional spectra that bar sits well away
  from the textbook ideal.
  """
  rng = np.random.default_rng(seed)
  idx = rng.permutation(len(real))
  half = len(real) // 2
  return panel(real[idx[:half]], real[idx[half: 2 * half]], seed=seed, **kw)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--real", required=True,
                  help=".npy / .joblib, or biggaba:<root> / biggaba_mp:<root> / sim:<dataset_dir>")
  ap.add_argument("--fake", required=True, nargs="+", help="one or more candidate sets, same forms")
  ap.add_argument("--label", nargs="*", default=None, help="display name per --fake entry")
  ap.add_argument("--joblib_key", default="edit_off")
  ap.add_argument("--mode", default="off", choices=["off", "on"])
  ap.add_argument("--spec_len", type=int, default=2048)
  ap.add_argument("--max_n", type=int, default=600,
                  help="subsample cap per set; pairwise distances are O(n^2)")
  ap.add_argument("--k", type=int, default=5, help="k for the k-NN manifold radii")
  ap.add_argument("--clf", default="logreg", choices=["logreg", "mlp"])
  ap.add_argument("--n_perm_c2st", type=int, default=200)
  ap.add_argument("--n_perm_mmd", type=int, default=1000)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--json_out", default=None)
  ap.add_argument("--view", default="whole", choices=["whole", "nonroi", "roi"],
                  help="score on the whole spectrum or only the non-ROI / ROI bins (both channels)")
  args = ap.parse_args()

  load = dict(key=args.joblib_key, max_n=args.max_n, seed=args.seed,
              mode=args.mode, spec_len=args.spec_len)
  def log(msg: str) -> None:
    print(f"[panel] {msg}", flush=True)

  log(f"loading reference {args.real}")
  real = apply_view(load_matrix(args.real, **load), args.view, args.spec_len)
  log(f"reference ready {real.shape} (view={args.view})")
  labels = args.label or [Path(f).stem for f in args.fake]
  kw = dict(k=args.k, clf=args.clf, n_perm_c2st=args.n_perm_c2st,
            n_perm_mmd=args.n_perm_mmd)

  log("scoring REAL-vs-REAL bar")
  rows = {"REAL-vs-REAL (bar)": self_reference(real, seed=args.seed, **kw)}
  for path, name in zip(args.fake, labels):
    log(f"loading {name} from {path}")
    cand = apply_view(load_matrix(path, **load), args.view, args.spec_len)
    log(f"scoring {name} {cand.shape}")
    rows[name] = panel(real, cand, seed=args.seed, **kw)

  hdr = (f"{'set':<28}{'density':>9}{'coverage':>10}{'prec':>8}{'recall':>8}{'FD_pca50':>10}"
         f"{'1NN':>7}{'C2ST':>8}{'p':>7}{'MMD2':>10}{'p':>7}")
  print(f"\nreference: {args.real}  (n={len(real)}, d={real.shape[1]})")
  print(hdr)
  print("-" * len(hdr))
  for name, r in rows.items():
    print(f"{name:<28}{r['density']:>9.3f}{r['coverage']:>10.3f}{r['precision']:>8.3f}"
          f"{r['recall']:>8.3f}{r['fd_pca']:>10.4f}{r['nn1_acc']:>7.3f}"
          f"{r['c2st_acc']:>8.3f}{r['c2st_p']:>7.3f}"
          f"{r['mmd2']:>10.4f}{r['mmd_p']:>7.3f}")
  print("\nRead against the REAL-vs-REAL row, not against 0.5 / 1.0.")
  print("Realism alone is not admissible: pair with the concentration probe "
        "(GENERATED_SPECTRA_VALIDATION_PROTOCOL.md section 3).")

  if args.json_out:
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(rows, indent=2))
    print(f"wrote {args.json_out}")


if __name__ == "__main__":
  main()
