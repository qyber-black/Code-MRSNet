#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare discriminator dynamics: weak-D (Probe T) vs symmetric-D ablation.

Answers "would D loss rise-then-plateau if D were as strong as G?" by plotting
D_exp / D_sim accuracy + loss + G adversarial loss over epochs for both runs,
and printing whether D_exp climbed toward chance (acc->0.5) or stayed dominant.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

WEAK = "outputs/runs2/cyc_5met_4096sobol_roi_noise_inject_off_seed123_v1/OFF_history.json"
SYM = "outputs/runs2/cyc_5met_4096sobol_roi_noise_inject_off_seed123_SYMMETRIC_D/OFF_history.json"
OUT = "models/cyclegan/GAN_check/figures/d_strength_compare.png"


def load(p):
  return json.load(open(p)) if Path(p).exists() else None


def summ(h, label):
  if h is None:
    print(f"[{label}] history not found"); return
  n = len(h["G_sim_to_exp"])
  def mn(k, a, b):
    v = [x for x in h[k][a:b] if x is not None]
    return float(np.mean(v)) if v else float("nan")
  print(f"\n[{label}]  ({n} epochs)")
  print(f"  {'window':<10}{'D_exp_acc':>10}{'Dxp_real':>10}{'Dxp_fake':>10}{'D_exp':>9}"
        f"{'D_sim_acc':>10}{'G_s2e':>9}")
  for tag, a, b in (("first5", 0, 5), ("last5", max(0, n - 5), n), ("all", 0, n)):
    print(f"  {tag:<10}{mn('D_exp_acc',a,b):>10.3f}{mn('D_exp_real_score',a,b):>10.3f}"
          f"{mn('D_exp_fake_score',a,b):>10.3f}{mn('D_exp',a,b):>9.3f}"
          f"{mn('D_sim_acc',a,b):>10.3f}{mn('G_sim_to_exp',a,b):>9.3f}")


def main():
  weak, sym = load(WEAK), load(SYM)
  print("=" * 72)
  print("DISCRIMINATOR DYNAMICS: weak-D (Probe T) vs symmetric-D")
  print("=" * 72)
  summ(weak, "WEAK-D Probe T (d_base32,g_steps2,lrDsim1e-5)")
  summ(sym, "SYMMETRIC-D (d_base64,g_steps1,lrD=lrG=2e-4)")

  if sym is not None:
    ds = sym["D_exp_acc"]; n = len(ds)
    early = float(np.mean([x for x in ds[:5] if x is not None]))
    late = float(np.mean([x for x in ds[max(0, n - 5):] if x is not None]))
    print("\n" + "-" * 72)
    print("VERDICT (symmetric-D D_exp accuracy):")
    print(f"  first-5-epoch acc = {early:.3f}   last-5-epoch acc = {late:.3f}")
    if early > 0.65 and late <= 0.60:
      print("  -> D WON EARLY then decayed toward chance = the textbook rise-to-equilibrium.")
    elif late > 0.65:
      print("  -> D STAYS DOMINANT (acc high) = G cannot fool it; vanishing-gradient regime,"
            " NOT rise-to-chance. Confirms the prediction.")
    elif early <= 0.6 and late <= 0.6:
      print("  -> D AT CHANCE THROUGHOUT (like weak-D) = even symmetric D cannot separate"
            " the masked non-ROI; distributions already close.")
    else:
      print("  -> mixed/unstable; inspect the curve.")

  if weak is None or sym is None:
    print("\n[plot] skipped (need both histories)"); return
  import matplotlib; matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  fig, ax = plt.subplots(2, 2, figsize=(14, 9))
  for h, lab, c in ((weak, "weak-D (Probe T)", "tab:blue"), (sym, "symmetric-D", "tab:red")):
    ep = range(len(h["D_exp_acc"]))
    ax[0, 0].plot(ep, h["D_exp_acc"], label=lab, color=c)
    ax[0, 1].plot(ep, h["D_exp"], label=lab, color=c)
    ax[1, 0].plot(ep, h["D_sim_acc"], label=lab, color=c)
    ax[1, 1].plot(ep, h["G_sim_to_exp"], label=lab, color=c)
  ax[0, 0].axhline(0.5, ls="--", c="gray", lw=0.8); ax[0, 0].set_title("D_exp accuracy (0.5=chance)")
  ax[0, 1].set_title("D_exp loss")
  ax[1, 0].axhline(0.5, ls="--", c="gray", lw=0.8); ax[1, 0].set_title("D_sim accuracy")
  ax[1, 1].set_title("G_sim_to_exp (adversarial) loss")
  for a in ax.flat:
    a.set_xlabel("epoch"); a.legend()
  fig.tight_layout(); fig.savefig(OUT, dpi=110)
  print(f"\n[plot] wrote {OUT}")


if __name__ == "__main__":
  main()
