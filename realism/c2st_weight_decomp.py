#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""What the C2ST classifier actually uses: w·Δμ contribution decomposition + spectral overlays.

Follow-up to c2st_logit_probe.py (which mapped |w| over ppm). Here the separation itself is
decomposed: in standardized feature space the between-class logit displacement is
sum_j w_j·(μ_real,j − μ_fake,j); grouping the per-feature contributions by ppm band × channel
says WHICH structure carries the separation (mean shift per band, real vs imag channel), and
mean-spectrum overlays in the top bands show WHAT the difference looks like (peak width /
height / baseline / dispersion). Exploratory diagnostic; historical arms only.

    python realism/c2st_weight_decomp.py
    python realism/c2st_weight_decomp.py --witness

--witness: exact per-bin MMD^2 deletion maps (two_sample_panel.mmd2_bin_deletion) on the
nrx feature set, against BOTH references (MP-only BigGABA, 37-spectrum phantom selection
set) — the kernel analog of the |w| map, zero training, different inductive bias. Reading
rule: a band counts as a trusted exposure band only if flagged by both the logreg |w| and
the deletion map AND under both references.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "realism"))

from two_sample_panel import load_matrix  # noqa: E402
from realism_gap_decomposition import BANDS, band_mask  # noqa: E402

BIGGABA = f"biggaba:{Path(__file__).resolve().parents[1]}/data/data-biggaba/processed_big_gaba"
SIM = ("sim:data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/"
       "megapress/sobol/1.0-adc_normal-0.0-0.03/10000-1")
RUNS = ROOT / "outputs/cycle_gan_run"
OUT = ROOT / "outputs/realism"
MAX_N = 400
SEED = 20260813
L = 2048

ARMS = [
    ("clean_SIM", SIM),
    ("per_sample_paste", "cyc_5met_4096sobol_per_sample_baseline_off"),
    ("s2b_revoff_bestGABA", "cyc_5met_4096sobol_s2b_revoff_off_seed123"),
]


def load_arm(spec: str) -> np.ndarray:
  if spec.startswith("sim:"):
    return load_matrix(spec, max_n=MAX_N, seed=SEED)
  job = sorted((RUNS / spec).glob("*.joblib"))[0]
  return load_matrix(str(job), key="edit_off", max_n=MAX_N, seed=SEED)


def main() -> None:
  from sklearn.linear_model import LogisticRegression
  from sklearn.preprocessing import StandardScaler
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  real = load_matrix(BIGGABA, max_n=MAX_N, seed=SEED)
  ppm = np.linspace(4.5, 1.0, L)

  # Which flat half is which channel? Decide empirically: the absorption (real) channel of a
  # phased spectrum has a large positive mean at the NAA singlet; report, don't assume.
  naa = (ppm >= 1.95) & (ppm <= 2.05)
  ch0, ch1 = real[:, :L], real[:, L:]
  ch_label = ("ch0", "ch1")
  print(f"channel check @NAA: ch0 mean {ch0[:, naa].mean():+.4f}  ch1 mean {ch1[:, naa].mean():+.4f}"
        f"  (larger positive = absorption-like)")

  fig, axes = plt.subplots(len(ARMS), 2, figsize=(12, 2.6 * len(ARMS)), constrained_layout=True)
  for row, (label, spec) in enumerate(ARMS):
    fake = load_arm(spec)
    sc = StandardScaler().fit(np.vstack([real, fake]))
    x = sc.transform(np.vstack([real, fake]))
    y = np.concatenate([np.ones(len(real)), np.zeros(len(fake))])
    w = LogisticRegression(max_iter=2000, random_state=SEED).fit(x, y).coef_[0]
    dmu = x[y == 1].mean(0) - x[y == 0].mean(0)
    contrib = w * dmu                       # per-feature share of the between-class displacement
    total = contrib.sum()

    print(f"\n=== {label}  (total displacement {total:.1f}) — % share by band x channel")
    shares = []
    for name, lo, hi in BANDS:
      m = band_mask(lo, hi, L)
      s0 = contrib[:L][m].sum() / total * 100
      s1 = contrib[L:][m].sum() / total * 100
      shares.append((name, lo, hi, s0 + s1))
      print(f"  {name:20s} {ch_label[0]} {s0:5.1f}%  {ch_label[1]} {s1:5.1f}%  both {s0+s1:5.1f}%")
    inb = sum(s for *_, s in shares)
    print(f"  {'outside all bands':20s} {'':13s} both {100-inb:5.1f}%")

    # overlays: full spectrum + the top-contributing band, mean per channel
    top = max(shares, key=lambda t: t[3])
    for col, (lo, hi, ttl) in enumerate([(1.0, 4.5, "full"), (top[1], top[2], top[0])]):
      ax = axes[row, col]
      m = (ppm >= lo) & (ppm <= hi)
      for arr, nm, c in ((real, "BigGABA", "#2e5f8a"), (fake, label, "#c2571a")):
        ax.plot(ppm[m], arr[:, :L].mean(0)[m], lw=1.0, color=c, label=f"{nm} {ch_label[0]}")
        ax.plot(ppm[m], arr[:, L:].mean(0)[m], lw=1.0, color=c, ls="--", alpha=0.6)
      ax.invert_xaxis()
      ax.grid(alpha=0.2, lw=0.5)
      ax.set_title(f"{label} — {ttl}" + (f" ({top[3]:.0f}% of separation)" if col else ""),
                   fontsize=9)
      if row == 0 and col == 0:
        ax.legend(fontsize=7, loc="upper right")
  axes[-1, 0].set_xlabel("ppm")
  axes[-1, 1].set_xlabel("ppm")
  fig.suptitle("mean spectra, solid = ch0, dashed = ch1; separation share from w·Δμ", fontsize=10)
  fig.savefig(OUT / "c2st_weight_decomp.png", dpi=150)
  print(f"\nwrote {OUT/'c2st_weight_decomp.png'}")


def witness_main() -> None:
  import json

  from scipy.stats import spearmanr
  from sklearn.linear_model import LogisticRegression
  from sklearn.preprocessing import StandardScaler
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  from two_sample_panel import reference_bandwidths, mmd2_bin_deletion
  from nonroi_mask_metrics import nrx_keep, _load_csv_set, PH

  scales = (0.25, 4.0)                       # fine texture / envelope — the two informative ends
  keep = nrx_keep(L)
  sel = np.concatenate([keep, keep])
  pos = np.where(keep)[0]
  nb = len(pos)
  ppm = np.linspace(4.5, 1.0, L)
  rng = np.random.default_rng(SEED)

  mp = _load_csv_set("megapress_csv/**/MP_EDIT_OFF.csv")
  refs = [("nrxmp", mp[rng.choice(len(mp), min(MAX_N, len(mp)), replace=False)][:, sel]),
          ("phantom", np.load(PH).reshape(37, -1).astype(np.float32)[:, sel])]
  print(f"nrx bins {nb} per channel; refs: " + ", ".join(f"{n} n={len(r)}" for n, r in refs))

  band_bins = []                             # (name, per-channel bin selector on the kept axis)
  for name, lo, hi in BANDS:
    bm = band_mask(lo, hi, L)[pos]
    if bm.sum() >= 10:
      band_bins.append((name, bm))

  summary = {}
  fig, axes = plt.subplots(len(ARMS), len(refs), figsize=(13, 2.8 * len(ARMS)),
                           constrained_layout=True, sharex=True)
  for row, (label, spec) in enumerate(ARMS):
    fake = load_arm(spec)[:, sel]
    for col, (rname, r) in enumerate(refs):
      bw = reference_bandwidths(r, scales)
      contrib = mmd2_bin_deletion(r, fake, bw)          # (2, 2*nb)
      entry = {}
      for si, s in enumerate(scales):
        c = contrib[si]
        total = c.sum()
        shares = sorted(((name, float((c[:nb][bm].sum() + c[nb:][bm].sum())
                                      / total * 100)) for name, bm in band_bins),
                        key=lambda t: -abs(t[1]))
        entry[f"s{s}"] = {"mmd2_deleted_total": float(total),
                          "band_share_pct": dict(shares)}
        print(f"\n=== {label} vs {rname} s{s} — deletion share by band (top 6)")
        for name, sh in shares[:6]:
          print(f"  {name:22s} {sh:6.1f}%")
      # cross-validation against the logreg |w| on the SAME features and reference
      sc = StandardScaler().fit(np.vstack([r, fake]))
      x = sc.transform(np.vstack([r, fake]))
      y = np.concatenate([np.ones(len(r)), np.zeros(len(fake))])
      w = np.abs(LogisticRegression(max_iter=2000, class_weight="balanced",
                                    random_state=SEED).fit(x, y).coef_[0])
      for si, s in enumerate(scales):
        rho = float(spearmanr(w, np.abs(contrib[si])).statistic)
        entry[f"s{s}"]["spearman_absw_vs_absdel"] = rho
        print(f"  spearman |w| vs |deletion| s{s}: {rho:+.3f}")
      summary[f"{label}|{rname}"] = entry

      ax = axes[row, col]
      for si, (s, cc) in enumerate(zip(scales, ("#2e5f8a", "#c2571a"))):
        c = contrib[si] / max(abs(contrib[si]).max(), 1e-30)
        full0 = np.full(L, np.nan)      # NaN outside the mask so gaps stay gaps
        full1 = np.full(L, np.nan)
        full0[pos], full1[pos] = c[:nb], c[nb:]
        ax.plot(ppm, full0, lw=0.8, color=cc, label=f"s{s} ch0")
        ax.plot(ppm, full1, lw=0.8, color=cc, ls="--", alpha=0.6, label=f"s{s} ch1")
      ax.axhline(0, color="k", lw=0.4)
      ax.grid(alpha=0.2, lw=0.5)
      ax.set_title(f"{label} vs {rname}", fontsize=9)
      if row == 0 and col == 0:
        ax.legend(fontsize=7, loc="upper right")
  for ax in axes[-1]:
    ax.set_xlabel("ppm")
  axes[0, 0].invert_xaxis()                  # once — sharex propagates; per-panel calls cancel
  fig.suptitle("per-bin MMD² deletion maps, normalised per panel; solid = ch0, dashed = ch1 "
               "(gaps = ROI / MM / mI, excluded by construction)", fontsize=10)
  fig.savefig(OUT / "witness_deletion_map.png", dpi=150)
  (OUT / "witness_deletion_summary.json").write_text(json.dumps(summary, indent=1))
  print(f"\nwrote {OUT/'witness_deletion_map.png'} and witness_deletion_summary.json")


if __name__ == "__main__":
  witness_main() if "--witness" in sys.argv else main()
