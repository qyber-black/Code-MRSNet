#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Aggregate the Osprey-vs-official A/B benchmark across the 5 folds of caeq_fc KFold_5-1.

Reads, per fold and per condition, the benchmark_all concentration-error JSON:
  official : benchmark_all_max_concentration_errors.json
  osprey   : osprey_benchmark_all_max_concentration_errors.json
Each metabolite block has abserror.mean (MAE), error.mean (signed bias), and
linreg.r_value / slope. R2 = r_value**2.

Both conditions cover the SAME 144 recipes and SAME ground truth; the only
variable is the preprocessing (Osprey V2 vs official scanner/in-house).
"""
import json
import os
import sys

import numpy as np

_BASE = ("data/model/caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0/"
         "Cr-GABA-Gln-Glu-NAA/megapress/edit_off-edit_on/imaginary-real/sum/16/200/"
         "fid-a-2d_2000_4096_siemens_123.23_2.0_Cr-GABA-Gln-Glu-NAA_megapress_"
         "sobol_1.0-adc_normal-0.0-0.03_10000-1/")
# Model dir may be passed as argv[1] (e.g. KFold_5-9); default to baseline KFold_5-1.
MDIR = sys.argv[1] if len(sys.argv) > 1 else _BASE + "KFold_5-1"
_TAG = os.path.basename(MDIR.rstrip("/"))
METS = ["Cr", "GABA", "Gln", "Glu", "NAA"]
FOLDS = [0, 1, 2, 3, 4]
CONDS = {
    "official": "benchmark_all_max_concentration_errors.json",
    "osprey":   "osprey_benchmark_all_max_concentration_errors.json",
}


def load_cond(fname):
  """Return dict met -> (mae_per_fold[], r2_per_fold[], slope_per_fold[]) and 4met-mean per fold."""
  per = {m: {"mae": [], "r2": [], "slope": []} for m in METS}
  four = []
  used = []
  for f in FOLDS:
    p = os.path.join(MDIR, f"fold-{f}", fname)
    if not os.path.isfile(p):
      continue
    used.append(f)
    with open(p) as fh:
      d = json.load(fh)
    maes = []
    for m in METS:
      mae = d[m]["abserror"]["mean"]
      r = d[m]["linreg"]["r_value"]
      sl = d[m]["linreg"]["slope"]
      per[m]["mae"].append(mae)
      per[m]["r2"].append(r ** 2)
      per[m]["slope"].append(sl)
      if m != "NAA":
        maes.append(mae)
    four.append(float(np.mean(maes)))
  return per, four, used


def agg(vals):
  a = np.array(vals, float)
  return float(a.mean()), float(a.std())


def main():
  res = {}
  folds_used = {}
  four = {}
  for cond, fname in CONDS.items():
    res[cond], four[cond], folds_used[cond] = load_cond(fname)

  print(f"# Osprey V2 vs official processing — model {_TAG}, norm=max")
  print("# Same 144 recipes + same ground truth; only preprocessing differs.")
  for cond in CONDS:
    print(f"#   {cond}: folds used = {folds_used[cond]}")
  print()

  # 4-met-max overall
  om, os_ = agg(four["official"]), agg(four["osprey"])
  print("## 4-metabolite-max MAE (Cr,GABA,Gln,Glu; NAA excluded)")
  print(f"  official : {om[0]:.5f} +/- {om[1]:.5f}")
  print(f"  osprey   : {os_[0]:.5f} +/- {os_[1]:.5f}")
  d = os_[0] - om[0]
  better = "OSPREY better" if d < 0 else "OFFICIAL better"
  print(f"  delta (osprey-official) = {d:+.5f}  ({better}, {abs(d)/max(om[1],1e-9):.2f} sigma_official)")
  print()

  # Per-metabolite table
  hdr = f"{'Met':<5} | {'MAE off':>9} {'MAE osp':>9} {'dMAE':>8} | {'R2 off':>7} {'R2 osp':>7} {'dR2':>7} | {'slope off':>9} {'slope osp':>9}"
  print("## Per-metabolite (mean across folds)")
  print(hdr)
  print("-" * len(hdr))
  rows = {}
  for m in METS:
    mo, _ = agg(res["official"][m]["mae"])
    ms, _ = agg(res["osprey"][m]["mae"])
    ro, _ = agg(res["official"][m]["r2"])
    rs, _ = agg(res["osprey"][m]["r2"])
    slo, _ = agg(res["official"][m]["slope"])
    sls, _ = agg(res["osprey"][m]["slope"])
    rows[m] = dict(mae_off=mo, mae_osp=ms, r2_off=ro, r2_osp=rs, slope_off=slo, slope_osp=sls)
    print(f"{m:<5} | {mo:9.5f} {ms:9.5f} {ms-mo:+8.5f} | {ro:7.3f} {rs:7.3f} {rs-ro:+7.3f} | {slo:9.3f} {sls:9.3f}")
  print()
  print(f"  4met-max: official {om[0]:.5f} | osprey {os_[0]:.5f} | delta {d:+.5f}")

  out = {
      "metric": "norm=max, 5-fold mean over KFold_5-1",
      "four_met_max": {"official": om, "osprey": os_, "delta_osprey_minus_official": d},
      "per_metabolite": rows,
      "folds_used": folds_used,
      "errors_json": {
          c: [os.path.join(MDIR, f"fold-{f}", CONDS[c]) for f in folds_used[c]]
          for c in CONDS
      },
  }
  out_path = f"models/cyclegan/GAN_check/osprey_ab_summary_{_TAG}.json"
  with open(out_path, "w") as fh:
    json.dump(out, fh, indent=2)
  print(f"\n# wrote {out_path}")


if __name__ == "__main__":
  main()
