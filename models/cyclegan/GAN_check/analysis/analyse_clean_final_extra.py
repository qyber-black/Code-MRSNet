#!/usr/bin/env python3
#
# analyse_clean_final_extra.py - MRSNet - 100K versus 10K and versus the sim2real 100K networks
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Comparisons of the clean final 100K configurations that run_clean_final.analyse does not make.

Stages:
  check-sim2real  map the sim2real paper's deployed 100K instances (phantom_errors.csv) onto the 144
                  benchmark acquisitions and check that their evaluation truths equal our max-normalised
                  reference for every spectrum; stops on any mismatch.
  analyse         (a) each 100K arm against its 10K counterpart (seed-averaged within block), Holm per
                  quantifier; (b) each selected 100K configuration against sim2real instances: the
                  quantifier's 2.0 Hz and 1.0:0.2:10.0 Hz 100K instances and the best other sim2real
                  instance on GABA, Holm per selected configuration. GABA MAE and GABA slope first; the
                  experiment-weighted paired bootstrap uses the released index draws; exact Wilcoxon on the
                  ten experiment means.

Our arms are averaged over five seeds within each of three blocks. A sim2real instance is a single
trained model, so its error is the same in every block. Inputs differ: sim2real CAEQ takes
DIFF/OFF/ON (imaginary and real), sim2real FCNN takes real OFF/ON; ours take complex OFF/ON.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import analyse_clean_gaba_slopes as slopes
from models.cyclegan.GAN_check.analysis import compare_clean_references as refs
from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_final as final

S2R = core.ROOT.parent / "inputs/sim2real/networks"
CAEQ_S2R = "caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
FCNN_S2R = "fcnn_default"
LINEWIDTHS = {"2Hz": "_123.23_2.0_", "1to10Hz": "_123.23_1.0:0.2:10.0_"}
INPUTS = {"sim2real_CAEQ": "difference, edit_off, edit_on; imaginary and real",
          "sim2real_FCNN": "edit_off, edit_on; real only",
          "ours": "edit_off, edit_on; imaginary and real (complex)"}


def require(ok, msg):
  """Stop with a message."""
  if not ok:
    raise SystemExit(f"STOP: {msg}")


def benchmark():
  """Our ids, series, max-normalised truth, experiment labels."""
  from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as groups
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = [str(i) for i in native["ids"]], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  experiment_of = {s: g for g, members in groups.GROUPS.items() for s in members}
  exps = np.array([experiment_of[s] for s in series])
  return ids, series, truth, exps


def load_sim2real(ids, truth):
  """Per run: predictions (144, 5) in our id and metabolite order, plus the check record."""
  require(tuple(mi.METABOLITES) == ("Cr", "GABA", "Gln", "Glu", "NAA"), "metabolite order changed")
  rows = list(csv.DictReader((S2R / "phantom_errors.csv").open(newline="")))
  index = {i: k for k, i in enumerate(ids)}
  met = {m: j for j, m in enumerate(mi.METABOLITES)}
  runs, check = {}, {}
  for run in sorted({r["run"] for r in rows}):
    sel = [r for r in rows if r["run"] == run]
    spectra = {r["spectrum"].rstrip("/") for r in sel}
    require(spectra == set(ids), f"{run}: spectrum ids differ from the 144 acquisitions "
            f"(missing {sorted(set(ids) - spectra)[:3]}, extra {sorted(spectra - set(ids))[:3]})")
    require(len(sel) == len(ids) * 5, f"{run}: expected 720 rows, got {len(sel)}")
    pred = np.full((len(ids), 5), np.nan)
    tru = np.full((len(ids), 5), np.nan)
    err = np.full((len(ids), 5), np.nan)
    for r in sel:
      k, j = index[r["spectrum"].rstrip("/")], met[r["metabolite"]]
      require(np.isnan(pred[k, j]), f"{run}: duplicate row {r['spectrum']} {r['metabolite']}")
      pred[k, j], tru[k, j], err[k, j] = (float(r["evaluation_prediction"]), float(r["evaluation_truth"]),
                                          float(r["absolute_error"]))
    gap = float(np.max(np.abs(tru - truth)))
    require(gap < 1e-9, f"{run}: evaluation truth differs from our max-normalised reference by {gap}")
    egap = float(np.max(np.abs(np.abs(pred - truth) - err)))
    require(egap < 1e-9, f"{run}: absolute_error differs from |prediction - truth| by {egap}")
    runs[run] = pred
    check[run] = {"spectra": len(spectra), "max_truth_difference": gap, "max_error_recompute_difference": egap,
                  "prediction_row_max_range": [float(pred.max(axis=1).min()), float(pred.max(axis=1).max())]}
  return runs, check


def short(run):
  """Readable instance name: network and training linewidth."""
  net = run.split("/")[2]
  lw = next((k for k, v in LINEWIDTHS.items() if v in run), "other")
  return f"s2r_{net.split('_')[0] if net.startswith('caeq') else net}_{lw}"


def check_sim2real():
  """Stage check-sim2real."""
  ids, _series, truth, _exps = benchmark()
  _runs, check = load_sim2real(ids, truth)
  out = final.FINAL / "sim2real_check.json"
  final.write(out, {"status": "SIM2REAL_MAPPING_AND_TRUTH_PASS", "runs": {short(k): {"run": k, **v} for k, v in
                                                                            check.items()},
                    "input_sha256": {str(S2R / n): core.sha(S2R / n) for n in ("phantom_errors.csv",
                                                                               "source_catalog.json")}})
  print(json.dumps({short(k): v["max_truth_difference"] for k, v in check.items()}, indent=2), flush=True)


def error_tensor(pred, truth):
  """(144, 6) absolute errors: 5-met mean and the five metabolites."""
  e = np.abs(pred - truth)
  return np.column_stack((e.mean(axis=1), e))


def folders_of(pattern):
  """(3, 5) official folders of a glob pattern."""
  out = []
  for b in core.BLOCKS:
    row = []
    for q in core.REPEATS:
      hits = sorted(Path("/").glob(pattern.format(block=b, repeat=q).lstrip("/")))
      require(len(hits) == 1, f"{pattern} {b} Q{q}: {len(hits)} official files")
      row.append(hits[0].parent)
    out.append(row)
  return out


def gaba_stats(folders, truth, exps, labels):
  """(3, experiments, 5) weighted slope statistics of the seed-averaged GABA predictions per block."""
  out = []
  for row in folders:
    pred = np.mean([slopes.predictions(f, truth) for f in row], axis=0)
    out.append(slopes.stats(pred, truth[:, 1], exps, labels, True))
  return np.stack(out)


def slope_draws(st, data):
  """Bootstrap slopes (draws,) from (3, experiments, 5) statistics over the released block and experiment draws."""
  blocks, draws = data["blocks"], data["draws"]  # (D, 3) block indices, (D, E) experiment indices
  pick = st[blocks[:, :, None], draws[:, None, :]]  # (D, 3, E, 5), as boot.bootstrap indexes its means
  return slopes.slope_of(pick.sum(axis=(1, 2)))


def analyse():
  """Stage analyse."""
  from scipy.stats import wilcoxon
  ids, series, truth, exps = benchmark()
  runs, check = load_sim2real(ids, truth)
  launch = final.read(final.FINAL / "launch.json")
  need = launch["arms"]
  sel = final.read(final.FINAL / "selection.json")["selected"]
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  require(core.sha(draws_path) == core.read(core.INPUTS / "experiment_receipt.json")["output_sha256"][draws_path.name],
          "index draws changed")
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  labels = [str(e) for e in data["experiments"]]  # the draws index experiments in this order
  require(sorted(labels) == sorted(set(exps)), "experiments differ from the draws")
  reg = slopes.registry()
  errs, stats, files = {}, {}, {}
  for q, arms in need.items():
    for arm in arms:
      pattern = final.arm_glob(final.FINAL, q, arm)
      errs[f"{q}_{arm}_100K"], f = refs.glob_arm(pattern, ids, truth)
      files |= f
      stats[f"{q}_{arm}_100K"] = gaba_stats(folders_of(pattern), truth, exps, labels)
      ten = reg.get(f"{q}_{arm}")
      require(ten is not None, f"no complete 10K counterpart for {q}_{arm}")
      errs[f"{q}_{arm}_10K"] = np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in ten])
      stats[f"{q}_{arm}_10K"] = gaba_stats(ten, truth, exps, labels)
  s2r_names = {short(k): k for k in runs}
  s2r_err = {n: error_tensor(runs[k], truth) for n, k in s2r_names.items()}
  for n, k in s2r_names.items():
    st = slopes.stats(runs[k][:, 1], truth[:, 1], exps, labels, True)
    stats[n] = np.stack([st] * len(core.BLOCKS))
    errs[n] = np.broadcast_to(s2r_err[n], (len(core.BLOCKS), len(core.REPEATS), *s2r_err[n].shape))
  exp_gaba = {n: float(np.mean([s2r_err[n][exps == e, 2].mean() for e in labels])) for n in s2r_err}
  own = {"FCNN": [f"s2r_{FCNN_S2R}_2Hz", f"s2r_{FCNN_S2R}_1to10Hz"], "CAEQ": ["s2r_caeq_2Hz", "s2r_caeq_1to10Hz"]}
  for q in own:
    for n in own[q]:
      require(n in s2r_err, f"sim2real instance {n} not found; have {sorted(s2r_err)}")
  listed = {n for v in own.values() for n in v}
  best_other = min((n for n in s2r_err if n not in listed), key=lambda n: exp_gaba[n])
  families = {}
  for q, arms in need.items():
    families[f"{q}_100K_vs_10K"] = [(f"{q}_{a}_100K", f"{q}_{a}_10K") for a in arms]
    for name in sel[q]["selected"]:
      arm = name.split("_", 1)[1]
      families[f"{q}_{arm}_100K_vs_sim2real"] = [(f"{q}_{arm}_100K", n) for n in (*own[q], best_other)]
  for fam, pairs in families.items():
    require(len(pairs) <= 3, f"{fam}: family larger than three")
  tensors = {f"{a}_minus_{b}": boot.experiment_means(errs[a] - errs[b], series, data["experiments"])
             for pairs in families.values() for a, b in pairs}
  out = final.FINAL / "analysis_extra"
  require(not out.exists(), f"{out} exists")
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): core.sha(draws_path)},
                        "CLEAN_FINAL_100K_EXTRA",
                        {"holm_families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in families.items()},
                         "sim2real_best_other_on_GABA": best_other, "sim2real_experiment_GABA_MAE": exp_gaba,
                         "sim2real_instances": s2r_names, "sim2real_check": check, "inputs": INPUTS,
                         "note": "our arms: five seeds averaged within each of three blocks; a sim2real instance is a "
                                 "single model, identical in every block",
                         "analysis_code_sha256": {str(Path(__file__).resolve()): core.sha(Path(__file__).resolve())}
                         | final.code_hashes(),
                         "official_error_files_sha256": files,
                         "verify_10k_receipt": core.read(final.FINAL / "verify_10k_receipt.json"),
                         "verify_10k_receipt_sha256": core.sha(final.FINAL / "verify_10k_receipt.json"),
                         "sim2real_input_sha256": {str(S2R / n): core.sha(S2R / n)
                                                   for n in ("phantom_errors.csv", "source_catalog.json")}})
  tests = {}
  for family, pairs in families.items():
    names = [f"{a}_minus_{b}" for a, b in pairs]
    for j, endpoint in enumerate(boot.METRICS):
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      for name, raw_p, adj in zip(names, p, refs.holm(np.array(p)), strict=True):
        tests[f"{name}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  slope_rows = []
  point = {n: float(slopes.slope_of(st.sum(axis=(0, 1)))) for n, st in stats.items()}
  for family, pairs in families.items():
    for a, b in pairs:
      diff = slope_draws(stats[a], data) - slope_draws(stats[b], data)
      lo, hi = np.quantile(diff, (0.025, 0.975))
      slope_rows.append({"family": family, "contrast": f"{a}_minus_{b}", "slope_a": point[a], "slope_b": point[b],
                         "slope_difference": point[a] - point[b], "CI95_lower": float(lo), "CI95_upper": float(hi)})
  with (out / "gaba_slopes.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(slope_rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(slope_rows)
  final.write(out / "wilcoxon_holm.json", {"families": {k: [f"{a}_minus_{b}" for a, b in v]
                                                         for k, v in families.items()}, "tests": tests,
                                           "slopes": point})
  final.write(out / "analysis_complete.json", {"status": "COMPLETE", "sha256": {p.name: core.sha(p) for p in
                                                                               sorted(out.iterdir()) if p.is_file()}})
  for endpoint in ("GABA", "5met"):
    for r in rows:
      if r[1] == endpoint:
        print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}",
              flush=True)


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("stage", choices=("check-sim2real", "analyse"))
  args = ap.parse_args()
  check_sim2real() if args.stage == "check-sim2real" else analyse()
  sys.exit(0)
