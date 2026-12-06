#!/usr/bin/env python3
#
# run_clean_core_waterband.py - MRSNet - training without, or with augmented, residual-water band
#
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Water-band training candidates on the clean core inputs: FCNN and CAEQ, Simulation and Paste_e.

Motivation (occlusion test, occlude_outside_bands.py): the phantom inputs carry
residual-water and NAA 4.4 ppm signal in the 3.95-4.5 ppm band of the 1.0-4.5 ppm input
(up to half of the OFF energy in some experiments), which the simulations lack; removing that
band at test time lowered FCNN GABA MAE with the normaliser held fixed (Simulation -0.036,
Paste_e -0.009, GAN_e -0.011), i.e. a direct effect on the GABA output, while CAEQ was
nearly unaffected.

The band is the contiguous run of bins outside the W10 windows above 3.95 ppm
(matched_inputs.protected_mask; input grid -linspace(-4.5, -1.0, 2048) ppm).

NW (no water band): input banks, CAEQ target and phantom inputs are the core ones at the
matched divisor with the band set to zero (divide, then mask), as the width sweep does for
its windows. Contrasts: NW minus the core full-band arm and, for CAEQ, minus the core W10 arm
(Simulation_ROI / Paste_ROI); the core has no FCNN W10 arm.

WA (water-band nuisance augmentation): input banks are the core banks plus a random nuisance
confined to the band; CAEQ target (core clean full-band target) and phantom inputs (core
full-band) are unchanged. Per row, drawn with default_rng(20261201 + block index), the same
draws for the Simulation and Paste_e banks of a block:
  water line: complex Lorentzian at 4.68 + U(-0.05, 0.05) ppm, FWHM U(5, 40) Hz, phase U(0, 2 pi);
  NAA 4.4 line: complex Lorentzian at 4.38 + U(-0.02, 0.02) ppm, FWHM U(3, 10) Hz, phase U(0, 2 pi),
    band energy U(0, 0.5) times that of the water line;
  sum restricted to the band and scaled so the nuisance adds a share s of the row's OFF energy,
    s log-uniform between the smallest and largest 3.95-4.5 ppm OFF energy share of the 144
    phantom inputs (s / (1 - s) times the row's OFF energy; the only phantom statistic used,
    no labels);
  ON nuisance = r exp(i psi) times the OFF nuisance, r log-uniform in [0.7, 2.0] (the phantoms'
    ON band share exceeds OFF), psi U(-0.3, 0.3).
The divisor is unaffected (the band is outside W10). Contrasts: WA minus the core
Simulation, Paste_e and GAN_e arms, per quantifier and WA arm.

Matched to the core: labels, splits, seeds, block records and initial weights (copied before
each fit, re-checked in the analysis), CAEQ trainer and FCNN trainer; every fit first checks
tensorflow/keras/numpy against the core's tensorflow_environment.json. Analysis: core
bootstrap (released index draws), exact Wilcoxon, Holm within pre-specified families of at
most three (recorded in the launch); GABA MAE and GABA slope (weighted least squares, each
experiment equal; paired slope differences over the same draws) reported first.

  freeze | fcnn --block B --arm A --repeat Q | caeq --variant V --block B --arm L --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import csv
import shutil

import numpy as np

from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
OUT = ROOT / "outputs/cycle_gan_run/clean_core_waterband_20261201_v1"
GRID = -np.linspace(-4.5, -1.0, num=2048)
OMEGA = 123.23
VARIANTS = ("NW", "WA")
ARMS = {"Simulation": "S", "Paste_e": "P"}
SEED = 20261201
read, write, sha, require = core.read, core.write, core.sha, core.require


def families() -> dict:
  """Pre-specified Holm families (at most three contrasts each), per quantifier and arm."""
  fam = {}
  for arm in ARMS:
    fam[f"CAEQ_{arm}_NW"] = [(f"CAEQ_{arm}_NW", f"CAEQ_{arm}_FULL"), (f"CAEQ_{arm}_NW", f"CAEQ_{arm}_W10")]
    fam[f"FCNN_{arm}_NW"] = [(f"FCNN_{arm}_NW", f"FCNN_{arm}_FULL")]
    for q in ("CAEQ", "FCNN"):
      fam[f"{q}_{arm}_WA"] = [(f"{q}_{arm}_WA", f"{q}_{b}_FULL") for b in ("Simulation", "Paste_e", "GAN_e")]
  return fam


def code_hashes() -> dict:
  """Code bound by every launch of this runner."""
  extra = [ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_core_waterband.py", "occlude_outside_bands.py", "run_roi_second_quantifier.py",
      "run_caeq_matched_regional_controls.py", "analyse_clean_gaba_slopes.py")]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def band() -> np.ndarray:
  """Boolean mask of the contiguous outside-W10 run above 3.95 ppm (index 0 is 4.5 ppm)."""
  b = ~mi.protected_mask(2048) & (GRID > 3.9)
  idx = np.flatnonzero(b)
  require(idx[0] == 0 and np.all(np.diff(idx) == 1) and GRID[idx[-1]] >= 3.95, "water band not contiguous at 4.5 ppm")
  return b


def lorentzian(centre_ppm, fwhm_hz, phase):
  """Complex Lorentzian line on the input grid (frequency domain), unit peak height."""
  half = fwhm_hz / 2.0
  return np.exp(1j * phase) * half / (half + 1j * (GRID - centre_ppm) * OMEGA)


def phantom_band_share(phantom: np.ndarray, b: np.ndarray, lane: int) -> np.ndarray:
  """Band energy share of each phantom row's lane (MRSNet order [row, OFF/ON, imag/real, f])."""
  e = phantom[:, lane, 0] ** 2 + phantom[:, lane, 1] ** 2
  return e[:, b].sum(axis=1) / e.sum(axis=1)


def nuisance(rng, off_energy: np.ndarray, b: np.ndarray, share_lo: float, share_hi: float):
  """Band-confined OFF/ON nuisance (rows, 2, 2, 2048) in MRSNet order, and its draws."""
  n = len(off_energy)
  out = np.zeros((n, 2, 2, 2048), dtype=np.float64)
  draws = {k: np.empty(n) for k in ("water_ppm", "water_fwhm", "naa_ppm", "naa_fwhm", "naa_rel", "share", "r", "psi")}
  for i in range(n):
    wp, wf = 4.68 + rng.uniform(-0.05, 0.05), rng.uniform(5, 40)
    w = lorentzian(wp, wf, rng.uniform(0, 2 * np.pi))
    ap, af = 4.38 + rng.uniform(-0.02, 0.02), rng.uniform(3, 10)
    a = lorentzian(ap, af, rng.uniform(0, 2 * np.pi))
    rel = rng.uniform(0, 0.5)
    w, a = np.where(b, w, 0), np.where(b, a, 0)
    shape = w + a * np.sqrt(rel * np.sum(np.abs(w) ** 2) / np.sum(np.abs(a) ** 2))
    shape /= np.sqrt(np.sum(np.abs(shape) ** 2))
    s = float(np.exp(rng.uniform(np.log(share_lo), np.log(share_hi))))
    off = shape * np.sqrt(s / (1 - s) * off_energy[i])
    r, psi = float(np.exp(rng.uniform(np.log(0.7), np.log(2.0)))), rng.uniform(-0.3, 0.3)
    on = r * np.exp(1j * psi) * off
    out[i, 0, 0], out[i, 0, 1] = off.imag, off.real
    out[i, 1, 0], out[i, 1, 1] = on.imag, on.real
    for k, v in zip(draws, (wp, wf, ap, af, rel, s, r, psi), strict=True):
      draws[k][i] = v
  return out, draws


def freeze() -> None:
  """NW and WA banks, targets and phantom inputs per block; CPU only."""
  require(not (OUT / "launch.json").exists(), "water-band runner already frozen")
  core_launch = read(core.CORE / "launch.json")
  b = band()
  ph0 = np.load(core.CORE / "block01/phantom_full.npy")
  share = phantom_band_share(ph0, b, 0)
  share_lo, share_hi = max(float(share.min()), 1e-4), float(share.max())
  require(share_hi < 0.9, "implausible phantom band share")
  fcnn_cells, report = {}, {}
  for bi, bid in enumerate(core.BLOCKS):
    record = core_launch["blocks"][bid]["block"]
    core_caeq = core.CORE / bid / "caeq"
    accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
    for name in ("S_input.npy", "P_input.npy", "full_target.npy"):
      require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
    sim = np.load(core_caeq / "banks/S_input.npy", mmap_mode="r")
    off_energy = (np.asarray(sim[:, 0, 0], np.float64) ** 2 + np.asarray(sim[:, 0, 1], np.float64) ** 2).sum(axis=1)
    noise, draws = nuisance(np.random.default_rng(SEED + bi), off_energy, b, share_lo, share_hi)
    phantom = np.load(core.CORE / bid / "phantom_full.npy")
    for v in VARIANTS:
      root = OUT / v
      caeq = root / bid / "caeq"
      (caeq / "banks").mkdir(parents=True)
      for letter in ARMS.values():
        src = np.load(core_caeq / "banks" / f"{letter}_input.npy", mmap_mode="r")
        dst = np.lib.format.open_memmap(caeq / "banks" / f"{letter}_input.npy", mode="w+", dtype="float32",
                                        shape=src.shape)
        for start in range(0, len(src), 500):
          chunk = np.asarray(src[start:start + 500])
          if v == "NW":
            dst[start:start + 500] = np.where(b, np.float32(0), chunk)
          else:
            dst[start:start + 500] = (chunk.astype(np.float64) + noise[start:start + 500]).astype(np.float32)
        dst.flush()
        del dst
        new = np.load(caeq / "banks" / f"{letter}_input.npy", mmap_mode="r")
        for start in range(0, len(new), 1000):
          a, c = np.asarray(new[start:start + 1000]), np.asarray(src[start:start + 1000])
          require(np.array_equal(a[..., ~b], c[..., ~b]), f"{v}/{bid}/{letter}: outside the band differs from core")
          if v == "NW":
            require(not np.any(a[..., b]), f"{v}/{bid}/{letter}: band not zero")
          else:
            require(np.allclose(a[..., b], (c[..., b].astype(np.float64) + noise[start:start + 1000][..., b]),
                                rtol=0, atol=1e-6 * float(np.abs(a).max())), f"{v}/{bid}/{letter}: band != core + nuisance")
      if v == "NW":
        t = np.load(core_caeq / "banks/full_target.npy")
        np.save(caeq / "banks/full_target.npy", np.where(b, np.float32(0), t))
        np.save(root / bid / "phantom_full.npy", np.where(b, np.float32(0), phantom))
      else:
        (caeq / "banks/full_target.npy").hardlink_to(core_caeq / "banks/full_target.npy")
        (root / bid / "phantom_full.npy").hardlink_to(core.CORE / bid / "phantom_full.npy")
        np.savez(root / bid / "nuisance_draws.npz", **draws)
      (caeq / "banks/labels_sum.npy").hardlink_to(core_caeq / "banks/labels_sum.npy")
      for name in ("membership_labels.npz", "benchmark_native.npz", "tensorflow_environment.json"):
        shutil.copyfile(core_caeq / name, caeq / name)
      artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
      inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
      inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
      inputs[str(root / bid / "phantom_full.npy")] = sha(root / bid / "phantom_full.npy")
      write(caeq / "launch.json", {"status": "CLEAN_CORE_WATERBAND_CAEQ_FROZEN", "variant": v, "block": record,
                                   "band_bins": int(b.sum()), "source_sha256": code_hashes(), "input_sha256": inputs})
      write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_WATERBAND_ACCEPTED", "variant": v,
                                                    "artifact_sha256": artifacts})
      seeds = {"initialisation": record["quantifier_initialisation_seeds"], "shuffle": record["quantifier_shuffle_seeds"]}
      for arm, letter in ARMS.items():
        paths = {"spectrum": caeq / "banks" / f"{letter}_input.npy", "labels": caeq / "banks/labels_sum.npy",
                 "membership": caeq / "membership_labels.npz", "native": caeq / "benchmark_native.npz",
                 "phantom": root / bid / "phantom_full.npy"}
        fcnn_cells[f"{bid}/{arm}_{v}"] = {"paths": {k: str(p) for k, p in paths.items()},
                                          "sha256": {k: sha(p) for k, p in paths.items()}, "seeds": seeds}
      (OUT / "fcnn" / bid).mkdir(parents=True, exist_ok=True)
      report[f"{v}/{bid}"] = {"band_bins": int(b.sum())}
    report[f"WA/{bid}/realised_share_p5_p50_p95"] = [float(x) for x in np.percentile(draws["share"], [5, 50, 95])]
    print(f"[waterband-freeze] {bid}: banks written and checked", flush=True)
  shutil.copyfile(core.CORE / "fcnn/tensorflow_environment.json", OUT / "fcnn/tensorflow_environment.json")
  write(OUT / "fcnn/launch.json", {"status": "CLEAN_CORE_WATERBAND_FCNN", "acquisitions": ["edit_off", "edit_on"],
                                  "datatypes": ["imaginary", "real"], "source_sha256": code_hashes(),
                                  "cells": fcnn_cells})
  write(OUT / "launch.json", {"status": "CLEAN_CORE_WATERBAND_FROZEN", "variants": VARIANTS,
                              "band_ppm": [float(GRID[b].min()), float(GRID[b].max())], "band_bins": int(b.sum()),
                              "phantom_OFF_band_share_range": [share_lo, share_hi], "seed": SEED,
                              "holm_families": {k: [f"{x}_minus_{y}" for x, y in p] for k, p in families().items()},
                              "report": report, "core_launch_sha256": sha(core.CORE / "launch.json"),
                              "source_sha256": code_hashes()})


def check_tf() -> None:
  """Stop unless tensorflow, keras and numpy equal the core FCNN environment."""
  import keras
  import tensorflow as tf
  ref = read(core.CORE / "fcnn/tensorflow_environment.json")
  got = {"tensorflow": tf.__version__, "keras": keras.__version__, "numpy": np.__version__}
  require(all(ref[k] == got[k] for k in got), f"TF environment differs from the core: {got} vs core")


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  """One FCNN fit from the core block's initial weights."""
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  check_tf()
  own = OUT / "fcnn" / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  cell = OUT / "fcnn" / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(OUT / "fcnn", bid, arm, repeat, attempt)


def caeq_cell(v: str, bid: str, letter: str, repeat: int) -> None:
  """One CAEQ fit and evaluation (run_clean_core.caeq_cell on the variant root)."""
  check_tf()
  own = OUT / v / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  core.caeq_cell(OUT / v, bid, letter, repeat)


def analyse() -> None:
  """Contrasts with intervals, exact Wilcoxon/Holm per family, GABA slopes; done marker last."""
  from scipy.stats import wilcoxon

  from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as experiments
  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  from models.cyclegan.GAN_check.analysis.occlude_outside_bands import slope_summary
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  require(sha(draws_path) == read(core.INPUTS / "experiment_receipt.json")["output_sha256"][draws_path.name], "draws")
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  error_files, preds = {}, {}

  def collect(name, folders):
    error_files.update({str(f / core.OFFICIAL): sha(f / core.OFFICIAL) for row in folders for f in row})
    preds[name] = np.stack([np.stack([np.asarray(read(f / core.OFFICIAL)["predicted"], float) for f in row])
                            for row in folders])
    return np.stack([np.stack([core.errors(f, ids, truth) for f in row]) for row in folders])

  def fcnn(name, root, arm):
    cells = [[root / "fcnn" / bl / arm / f"Q{q}" for q in core.REPEATS] for bl in core.BLOCKS]
    return collect(name, [[c / read(c / "evaluation_completion.json")["attempt"] for c in row] for row in cells])

  def caeq(name, root, letter):
    return collect(name, [[root / bl / "caeq/CAEQ" / f"Q{q}" / letter for q in core.REPEATS] for bl in core.BLOCKS])

  for v in VARIANTS:
    for bl in core.BLOCKS:
      for q in core.REPEATS:
        for sub, ref in ((OUT / v / bl / "caeq", core.CORE / bl / "caeq"), (OUT / "fcnn" / bl, core.CORE / "fcnn" / bl)):
          name = f"Q{q}_initial_weights.json"
          require(read(sub / name) == read(ref / name), f"{sub}/{name}: initial weights differ from the core")
  by = {}
  for arm, letter in ARMS.items():
    by[f"CAEQ_{arm}_FULL"] = caeq(f"CAEQ_{arm}_FULL", core.CORE, letter)
    by[f"CAEQ_{arm}_W10"] = caeq(f"CAEQ_{arm}_W10", core.CORE, {"S": "B", "P": "E"}[letter])
    by[f"FCNN_{arm}_FULL"] = fcnn(f"FCNN_{arm}_FULL", core.CORE, arm)
    for v in VARIANTS:
      by[f"CAEQ_{arm}_{v}"] = caeq(f"CAEQ_{arm}_{v}", OUT / v, letter)
      by[f"FCNN_{arm}_{v}"] = fcnn(f"FCNN_{arm}_{v}", OUT, f"{arm}_{v}")
  by["CAEQ_GAN_e_FULL"] = caeq("CAEQ_GAN_e_FULL", core.CORE, "G")
  by["FCNN_GAN_e_FULL"] = fcnn("FCNN_GAN_e_FULL", core.CORE, "GAN_e")
  fam = families()
  tensors = {f"{a}_minus_{c}": boot.experiment_means(by[a] - by[c], series, data["experiments"])
             for pairs in fam.values() for a, c in pairs}
  out = OUT / "analysis"
  rows = boot.bootstrap(tensors, series, data, out, {str(draws_path): sha(draws_path)}, "CLEAN_CORE_WATERBAND_ANALYSIS",
                        {"arms_mean_GABA": {k: float(v.mean(axis=(0, 1, 2))[2]) for k, v in by.items()},
                         "holm_families": {k: [f"{a}_minus_{c}" for a, c in p] for k, p in fam.items()},
                         "analysis_code_sha256": code_hashes(), "official_error_files_sha256": error_files})
  tests = {}
  for family, pairs in fam.items():
    for j, endpoint in enumerate(boot.METRICS):
      names = [f"{a}_minus_{c}" for a, c in pairs]
      p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
      holm, running = np.empty(len(p)), 0.0
      for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        holm[i] = running
      for n, raw_p, adj in zip(names, p, holm, strict=True):
        tests[f"{n}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj), "family": family}
  write(out / "wilcoxon_holm.json", {"families": {k: [f"{a}_minus_{c}" for a, c in v] for k, v in fam.items()},
                                     "tests": tests})
  mapping = {s: g for g, members in experiments.GROUPS.items() for s in members}
  groups = np.asarray([mapping[s] for s in series])
  slope_rows = []
  for family, pairs in fam.items():
    for a, c in pairs:
      sa, d, lo, hi = slope_summary(preds[a][..., 1], preds[c][..., 1], truth[:, 1], groups, data["experiments"],
                                    data["blocks"], data["draws"])
      slope_rows.append({"family": family, "contrast": f"{a}_minus_{c}", "slope_a": sa, "slope_difference": d,
                         "CI95_lower": lo, "CI95_upper": hi})
  with open(out / "gaba_slopes.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(slope_rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(slope_rows)
  for r in rows:
    if r[1] in ("GABA", "5met"):
      print(f"{r[0]} {r[1]}: {r[3]:+.5f} [{r[4]:+.5f}, {r[5]:+.5f}] Holm p {tests[r[0] + '/' + r[1]]['holm_p']:.3f}")
  write(out / "analysis_complete.json", {"status": "COMPLETE", "outputs_sha256": {
      p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "analysis_complete.json"}})


def steps():
  """Scheduler steps: water-band cells and the analysis."""
  base = "outputs/cycle_gan_run/clean_core_waterband_20261201_v1"
  me = A + "run_clean_core_waterband"
  s = [whole("water-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_waterband freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for v in VARIANTS:
        for arm, letter in ARMS.items():
          s.append(whole(f"water-caeq:{v}/{b}/{letter}/Q{q}", ("water-freeze",),
                         py(me, "caeq", "--variant", v, "--block", b, "--arm", letter, "--repeat", q),
                         ((f"{base}/{v}/{b}/caeq/CAEQ/Q{q}/{letter}/evaluation_completion.json", None),)))
          s.append(whole(f"water-fcnn:{b}/{arm}_{v}/Q{q}", ("water-freeze",),
                         py(me, "fcnn", "--block", b, "--arm", f"{arm}_{v}", "--repeat", q),
                         ((f"{base}/fcnn/{b}/{arm}_{v}/Q{q}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name != "water-freeze"]
  s.append(whole("water-analyse", tuple(cells), py(me, "analyse"),
                 ((f"{base}/analysis/analysis_complete.json", None),), gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "fcnn", "caeq", "analyse"))
  parser.add_argument("--variant", choices=VARIANTS)
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm")
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze()
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.variant, args.block, args.arm, args.repeat)
  else:
    analyse()
