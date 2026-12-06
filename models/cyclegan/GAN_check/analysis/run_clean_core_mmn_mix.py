#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Mixed arms: each training row is either its original core row or its full nuisance (N) row.

Aim: one quantifier that keeps the phantom gains of the original augmentation and also sees in vivo-like
spectra. The N rows (run_clean_core_mmn: MM, broader non-Lorentzian lines, OFF/ON mismatch, lipids and
residual water, each N row on its recomputed divisor) are mixed 50/50 with the original rows.

Construction, per block: a fixed seeded per-row coin (core.derived_seed(split_seed, "mmn-mix"), 50/50,
the same draw for both bases) picks for row r either the core row (Simulation S or GAN_e G bank of
clean_core_20261130_v1, core matched divisor) or the corresponding N row (Simulation_N D or GAN_e_N F
bank of clean_core_mmn_20261203_v1, its recomputed divisor). Labels are unchanged; the CAEQ target is the
clean target of the source arms (the same core full_target.npy in both). Arms Simulation_MIX (CAEQ
letter I) and GAN_e_MIX (letter O), FCNN and CAEQ, 3 blocks x 5 seeds, core splits, seeds and initial
weights. Freeze check: every row equals its source row exactly.

Analysis: core bootstrap and exact Wilcoxon/Holm, per quantifier two families: {GAN_e_MIX - GAN_e,
GAN_e_MIX - GAN_e_N, GAN_e_MIX - Simulation_MIX} and {Simulation_MIX - Simulation, Simulation_MIX -
Simulation_N}; GABA MAE and slope lead; GABA slopes; descriptive in vivo predictions of the TE 68 ms
validation donors next to the core and N models.

  freeze | fcnn --block B --arm A --repeat Q | caeq --block B --arm L --repeat Q | analyse | slopes | invivo
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_core_mmn as mmn
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
MIX = ROOT / "outputs/cycle_gan_run/clean_core_mmn_mix_20261203_v1"
ARMS = {"Simulation_MIX": {"core": "S", "n": "D", "letter": "I"}, "GAN_e_MIX": {"core": "G", "n": "F", "letter": "O"}}
LETTER = {arm: v["letter"] for arm, v in ARMS.items()}
FAMILIES = {"MIX_GAN": (("GAN_e_MIX", "GAN_e"), ("GAN_e_MIX", "GAN_e_N"), ("GAN_e_MIX", "Simulation_MIX")),
            "MIX_Sim": (("Simulation_MIX", "Simulation"), ("Simulation_MIX", "Simulation_N"))}
SHARE_N = 0.5

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  return mmn.code_hashes() | {str(Path(__file__).resolve()): sha(Path(__file__).resolve())}


def freeze(root: Path) -> None:
  """Mixed banks, CAEQ folders and FCNN cells; CPU only."""
  require(root == MIX.resolve() and not (root / "launch.json").exists(), "mixed run already frozen")
  require(read(mmn.MMN / "launch.json")["status"] == "CLEAN_CORE_MMN_FROZEN", "MM/nuisance run not frozen")
  core_launch = read(core.CORE / "launch.json")
  fcnn_cells, report = {}, {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    core_caeq = core.CORE / bid / "caeq"
    n_caeq = mmn.MMN / bid / "caeq"
    acc_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
    acc_n = read(n_caeq / "suite_export_acceptance.json")["artifact_sha256"]
    seed = core.derived_seed(record["split_seed"], "mmn-mix")
    caeq = MIX / bid / "caeq"
    (caeq / "banks").mkdir(parents=True)
    use_n = None
    rep = {"seed": int(seed)}
    for arm, spec in ARMS.items():
      src_core, src_n = core_caeq / "banks" / f"{spec['core']}_input.npy", n_caeq / "banks" / f"{spec['n']}_input.npy"
      require(sha(src_core) == acc_core[src_core.name], f"{bid}: core {src_core.name} changed")
      require(sha(src_n) == acc_n[src_n.name], f"{bid}: N {src_n.name} changed")
      a, b = np.load(src_core, mmap_mode="r"), np.load(src_n, mmap_mode="r")
      require(a.shape == b.shape, f"{bid}/{arm}: source shapes differ")
      if use_n is None:
        use_n = np.random.default_rng(seed).random(len(a)) < SHARE_N
      out = np.lib.format.open_memmap(caeq / "banks" / f"{spec['letter']}_input.npy", mode="w+", dtype=np.float32,
                                      shape=a.shape)
      for s in range(0, len(a), 1000):
        sl = slice(s, min(s + 1000, len(a)))
        out[sl] = np.where(use_n[sl, None, None, None], b[sl], a[sl])
      out.flush()
      del out
      new = np.load(caeq / "banks" / f"{spec['letter']}_input.npy", mmap_mode="r")
      for s in range(0, len(a), 1000):
        sl = slice(s, min(s + 1000, len(a)))
        un = use_n[sl]
        require(np.array_equal(new[sl][un], b[sl][un]) and np.array_equal(new[sl][~un], a[sl][~un]),
                f"{bid}/{arm}: rows differ from their source rows")
      rep[arm] = {"rows": int(len(a)), "rows_from_N": int(use_n.sum()), "rows_from_core": int((~use_n).sum()),
                  "source_core_sha256": acc_core[src_core.name], "source_N_sha256": acc_n[src_n.name],
                  "rows_equal_source": True}
    np.save(MIX / bid / "use_n.npy", use_n)
    for name in ("full_target.npy", "labels_sum.npy"):
      require(sha(core_caeq / "banks" / name) == acc_core[name], f"{bid}: core {name} changed")
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
    for name in ("membership_labels.npz", "benchmark_native.npz"):
      shutil.copyfile(core_caeq / name, caeq / name)
    artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
    write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_MMN_MIX_ACCEPTED", "artifact_sha256": artifacts,
                                                  "report": rep})
    inputs = {str(caeq / "banks" / k): h for k, h in artifacts.items()}
    inputs |= {str(caeq / k): sha(caeq / k) for k in ("membership_labels.npz", "benchmark_native.npz")}
    phantom = core.CORE / bid / "phantom_full.npy"
    inputs[str(phantom)] = sha(phantom)
    write(caeq / "launch.json", {"status": "CLEAN_CORE_MMN_MIX_CAEQ_FROZEN", "block": record,
                                 "arms": {v["letter"]: arm for arm, v in ARMS.items()},
                                 "source_sha256": code_hashes(), "input_sha256": inputs})
    seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
    for arm, spec in ARMS.items():
      paths = {"spectrum": caeq / "banks" / f"{spec['letter']}_input.npy", "labels": caeq / "banks" / "labels_sum.npy",
               "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz", "phantom": phantom}
      fcnn_cells[f"{bid}/{arm}"] = {"paths": {k: str(v) for k, v in paths.items()},
                                    "sha256": {k: sha(v) for k, v in paths.items()}, "seeds": seeds}
    (MIX / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
    report[bid] = rep
    print(f"[mix-freeze] {bid}: {rep}", flush=True)
  write(MIX / "fcnn/launch.json", {"status": "CLEAN_CORE_MMN_MIX_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                   "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(), "cells": fcnn_cells})
  write(MIX / "launch.json", {"status": "CLEAN_CORE_MMN_MIX_FROZEN", "design": __doc__, "share_n": SHARE_N,
                              "mmn_launch_sha256": sha(mmn.MMN / "launch.json"),
                              "core_launch_sha256": sha(core.CORE / "launch.json"),
                              "families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in FAMILIES.items()},
                              "report": report, "source_sha256": code_hashes()})


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit; initial weights must match the core block's file."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  own = MIX / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  cell = MIX / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(MIX / "fcnn", bid, arm, repeat, attempt)


def caeq_cell(bid: str, letter: str, repeat: int) -> None:
  """One CAEQ fit and evaluation (run_clean_core.caeq_cell on this run's folder)."""
  own = MIX / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  phantom = MIX / bid / "phantom_full.npy"
  if not phantom.exists():
    phantom.hardlink_to(core.CORE / bid / "phantom_full.npy")
  core.caeq_cell(MIX, bid, letter, repeat)


def arm_glob(q: str, arm: str) -> str:
  """Official-file glob (block, repeat) of an arm: this run's, or the MM/nuisance run's and the core's."""
  if arm not in ARMS:
    return mmn.arm_glob(q, arm)
  if q == "FCNN":
    return str(MIX / "fcnn/{block}" / arm / "Q{repeat}/attempt*" / core.OFFICIAL)
  return str(MIX / "{block}/caeq/CAEQ/Q{repeat}" / LETTER[arm] / core.OFFICIAL)


def fit_folders(q: str, arm: str) -> list:
  """3 x 5 official-output folders of an arm (FCNN: the attempt its evaluation_completion.json names)."""
  if arm not in ARMS:
    return mmn.fit_folders(q, arm)
  out = []
  for b in core.BLOCKS:
    row = []
    for r in core.REPEATS:
      if q == "FCNN":
        cell = MIX / "fcnn" / b / arm / f"Q{r}"
        folder = cell / read(cell / "evaluation_completion.json")["attempt"]
      else:
        folder = MIX / b / "caeq/CAEQ" / f"Q{r}" / LETTER[arm]
      require((folder / core.OFFICIAL).is_file(), f"{folder}: no official file")
      row.append(folder)
    out.append(row)
  return out


def analyse() -> None:
  """Bootstrap and Wilcoxon/Holm of the mixed arms against the core and N arms."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  error_files, by = {}, {}
  arms = ("Simulation", "GAN_e", "Simulation_N", "GAN_e_N", *ARMS)
  for q in ("FCNN", "CAEQ"):
    for arm in arms:
      folders = fit_folders(q, arm)
      error_files.update({str(f / core.OFFICIAL): sha(f / core.OFFICIAL) for row in folders for f in row})
      by[f"{q}_{arm}"] = np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])
  for b in core.BLOCKS:
    for r in core.REPEATS:
      for kind, here, there in (("FCNN", MIX / "fcnn" / b, core.CORE / "fcnn" / b),
                                ("CAEQ", MIX / b / "caeq", core.CORE / b / "caeq")):
        mine, theirs = here / f"Q{r}_initial_weights.json", there / f"Q{r}_initial_weights.json"
        require(read(mine)["sha256"] == read(theirs)["sha256"], f"{kind} {b} Q{r}: initial weights differ from core")
  families = {f"{q}_{name}": [(f"{q}_{a}", f"{q}_{c}") for a, c in pairs] for q in ("FCNN", "CAEQ")
              for name, pairs in FAMILIES.items()}
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in families.values() for a, c in pairs}
  out = MIX / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_MMN_MIX_ANALYSIS",
                        {"arms_mean_5met": {k: float(v.mean(axis=(0, 1, 2))[0]) for k, v in by.items()},
                         "holm_families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in families.items()},
                         "analysis_code_sha256": code_hashes(), "official_error_files_sha256": error_files})
  tests = {}
  for family, pairs in families.items():
    for j, endpoint in enumerate(boot.METRICS):
      names = [f"{a}_minus_{c}" for a, c in pairs]
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      holm, running = np.empty(len(p)), 0.0
      for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        holm[i] = running
      for n, raw_p, adj in zip(names, p, holm, strict=True):
        tests[f"{n}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  write(out / "wilcoxon_holm.json", {"method": "exact two-sided Wilcoxon on the ten experiment means; Holm within "
                                               "family and endpoint", "tests": tests})
  write(out / "analysis_complete.json", {"status": "CLEAN_CORE_MMN_MIX_ANALYSIS_COMPLETE"})
  for r in rows:
    print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")


def slopes() -> None:
  """GABA slopes of the mixed and N arms with the families of the analysis (analyse_clean_gaba_slopes)."""
  args = [sys.executable, "-m", A + "analyse_clean_gaba_slopes", "--out", str(MIX / "gaba_slopes"),
          "--s2r", str(mmn.S2R_LCMODEL)]
  for q in ("FCNN", "CAEQ"):
    for arm in ("Simulation_N", "GAN_e_N", *ARMS):
      args += ["--arm", f"{q}_{arm}:{q}_mix:{arm_glob(q, arm)}"]
    for name, pairs in FAMILIES.items():
      for a, c in pairs:
        args += ["--contrast", f"{q}_{name}:{q}_{a}:{q}_{c}"]
  subprocess.run(args, check=True)


def invivo() -> None:
  """Descriptive GABA/Cr of each block's TE 68 ms validation donors: core, N and mixed models, with LCModel."""
  from models.cyclegan import matched_inputs as mi
  mask = mi.protected_mask(mmn.F)
  subjects = {}
  with (mmn.LCMODEL_INPUTS / "biggaba_subject_results.csv").open(newline="") as f:
    for r in csv.DictReader(f):
      subjects[(r["site"], r["subject"])] = r
  rows = []
  arms = ("Simulation", "GAN_e", "Simulation_N", "GAN_e_N", *ARMS)
  for bi, bid in enumerate(core.BLOCKS):
    gan = core.CORE / bid / "gan"
    record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
    with np.load(gan / "paired_donors.npz") as z:
      raw_off, raw_on, dvi = z["raw_off"], z["raw_on"], np.asarray(z["validation_indices"])
    with (gan / "paired_donor_manifest.csv").open(newline="") as f:
      manifest = list(csv.DictReader(f))
    take = [i for i in dvi if Path(manifest[i]["OFF_path"]).parent.name.endswith("_GABA_68")]
    require(all(manifest[i]["role"] == "DONOR_VALIDATION" for i in take), f"{bid}: non-validation donor")
    pairs = np.stack([raw_off[take], raw_on[take]], axis=1).astype(np.float32)
    with np.load(core.CORE / bid / "draws_and_scales.npz") as d:
      ratio = d["pair0_ratio"]
    factor = np.random.default_rng(core.derived_seed(record["challenge_seed"], "invivo")).choice(ratio, size=len(take))
    divisor = np.hypot(pairs[:, 0, 0, mask], pairs[:, 0, 1, mask]).max(axis=1).astype(np.float64) * factor
    full = mi._mrsnet_order((pairs.astype(np.float64) / divisor[:, None, None, None]).astype(np.float32))
    preds = {}
    for q in ("FCNN", "CAEQ"):
      for arm in arms:
        seeds = []
        for folder in fit_folders(q, arm)[bi]:
          if q == "FCNN":
            from mrsnet.fcnn import FoundationalCNN
            seeds.append(FoundationalCNN.load(str(folder)).predict(full))
          else:
            from mrsnet.ae_quantifier import AutoencoderQuantifier
            seeds.append(AutoencoderQuantifier.load(str(folder)).predict(full, verbose=0))
        preds[f"{q}_{arm}"] = np.mean(seeds, axis=0)
    for k, i in enumerate(take):
      name = Path(manifest[i]["OFF_path"]).parent.name
      site, subject = name.split("_")[0] + "_MP", name.split("_")[2]
      lc = subjects.get((site, subject), {})
      row = {"block": bid, "acquisition": name, "vendor": name[0], "LCModel_gaba_cr": lc.get("gaba_cr", ""),
             "LCModel_QC": lc.get("qc_pass", "")}
      for model, p in preds.items():
        cr, gaba, _gln, glu, _naa = p[k]
        row[f"{model}_GABA_over_Cr"] = float(gaba / cr) if cr > 0 else float("nan")
        row[f"{model}_Glu_over_Cr"] = float(glu / cr) if cr > 0 else float("nan")
      rows.append(row)
  out = MIX / "invivo"
  out.mkdir(parents=True, exist_ok=True)
  with (out / "invivo_predictions.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
  summary = {}
  for model in [k[: -len("_GABA_over_Cr")] for k in rows[0] if k.endswith("_GABA_over_Cr")]:
    for v in "GPS":
      sel = [r for r in rows if r["vendor"] == v]
      ok = [r for r in sel if r["LCModel_QC"] == "1" and r["LCModel_gaba_cr"] not in ("", "nan")]
      net = np.array([r[f"{model}_GABA_over_Cr"] for r in sel], dtype=float)
      pn = np.array([r[f"{model}_GABA_over_Cr"] for r in ok], dtype=float)
      pl = np.array([float(r["LCModel_gaba_cr"]) for r in ok])
      summary[f"{model}/{v}"] = {"acquisitions": len(sel), "network_GABA_over_Cr_median": float(np.nanmedian(net)),
                                 "network_GABA_over_Cr_CV": float(np.nanstd(net) / np.nanmean(net)),
                                 "LCModel_QC_pairs": len(ok), "LCModel_GABA_over_Cr_median": float(np.median(pl)) if len(pl) else None,
                                 "pearson_with_LCModel_GABA_Cr": float(np.corrcoef(pn, pl)[0, 1]) if len(ok) > 2 else None}
  write(out / "summary.json", {"status": "CLEAN_CORE_MMN_MIX_INVIVO_DESCRIPTIVE", "no_ground_truth": True,
                               "donors": "TE 68 ms DONOR_VALIDATION of each block only", "per_model_vendor": summary,
                               "source_sha256": code_hashes()})


def steps():
  """Scheduler steps: mixed fits, then analysis, slopes and in vivo."""
  base = "outputs/cycle_gan_run/clean_core_mmn_mix_20261203_v1"
  me = A + "run_clean_core_mmn_mix"
  s = [whole("mix-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_mmn_mix freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for arm, spec in ARMS.items():
        s.append(whole(f"mix-fcnn:{b}/{arm}/Q{q}", ("mix-freeze",), py(me, "fcnn", "--block", b, "--arm", arm, "--repeat", q),
                       ((f"{base}/fcnn/{b}/{arm}/Q{q}/evaluation_completion.json", None),)))
        s.append(whole(f"mix-caeq:{b}/{spec['letter']}/Q{q}", ("mix-freeze",),
                       py(me, "caeq", "--block", b, "--arm", spec["letter"], "--repeat", q),
                       ((f"{base}/{b}/caeq/CAEQ/Q{q}/{spec['letter']}/evaluation_completion.json", None),)))
  cells = tuple(st.name for st in s if st.name != "mix-freeze")
  s.append(whole("mix-analyse", cells, py(me, "analyse"), ((f"{base}/analysis/analysis_complete.json", None),), gpu=False))
  s.append(whole("mix-slopes", cells, py(me, "slopes"), ((f"{base}/gaba_slopes/receipt.json", None),), gpu=False))
  s.append(whole("mix-invivo", cells, py(me, "invivo"), ((f"{base}/invivo/summary.json", None),)))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "fcnn", "caeq", "analyse", "slopes", "invivo"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm")
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze(MIX.resolve())
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.arm, args.repeat)
  elif args.stage == "analyse":
    analyse()
  elif args.stage == "slopes":
    slopes()
  else:
    invivo()
