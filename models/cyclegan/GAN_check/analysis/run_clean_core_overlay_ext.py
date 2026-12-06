#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Extension of the full-band overlay run (run_clean_core_overlay.py) after its first pilot failed.

The first pilot (weights 0.01-10, block01, 10 epochs) met the frozen rule at no weight
(pilot_selection.json, PILOT_FAILED; simulation rows only, no phantom data). Decided after those results:

Step 2 (this module, EXT_RULE): pilot weights 100 and 1000 (block01, 10 epochs, core seed, otherwise as the
first pilot); the smallest weight with, for ALL five metabolites, |median relative change| < 0.01 AND the
share of rows with |change| > 0.05 below 0.10 is taken. If one passes: the three 50-epoch generators at
that weight, the banks with the per-block gate under the same tightened criteria (median and share, all
five metabolites), the generator-arm fits (GAN_B, GAN_BMIX, run by run_clean_core_overlay's steps once a
block's gate.json says GATE_PASSED) and the full analysis, slopes, in vivo and simulation test of all arms
(written to analysis_ext, gaba_slopes_ext, invivo_ext). The first pilot's results stay in its record.

The overlay runner is hash-bound by the running Simulation_B fits, so nothing in it changes; this module
reuses its functions and writes only new files.

  freeze | pilot --weight W | select | gan --block B | banks --block B | analyse | slopes | invivo | simtest
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_core_overlay as ov
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
OVL, BASE = ov.OVL, ov.BASE
EXT_GRID = (100.0, 1000.0)
SHARE_MAX = 0.10
EXT_RULE = ("block01, 10 epochs, core seed, weights [100, 1000]; per weight the GAN_B rows of the block's 2000 "
            "label-preservation analysis rows minus their Simulation_B rows (simulation rows, no phantom data), "
            "projected on each row's own broadened metabolite components plus a cubic baseline (JOINT, full band); "
            f"the smallest weight with, for ALL five metabolites, |median relative change| < {ov.TARGET} AND share of "
            f"rows with |change| > 0.05 below {SHARE_MAX}; if none, stop (step 3, the low-pass generator, follows)")
EXT_GATE = (f"per-block gate on the 50-epoch GAN_B banks with the same criteria: all five metabolites, |median| < "
            f"{ov.TARGET} and share of rows with |change| > 0.05 below {SHARE_MAX}; a failing block runs no "
            "generator-arm fits; the generator arms are analysed only if all three blocks pass")
RULE_CHANGE_2 = ("3 Dec 2026, after the first pilot results (PILOT_FAILED at weights 0.01-10; simulation rows only, no "
                 "phantom data), decided by the user: extend the pilot to weights 100 and 1000 and tighten the rule to "
                 "median AND share for all five metabolites (EXT_RULE), with the same criteria for the per-block bank "
                 "gate (EXT_GATE); the first pilot's results are kept in pilot_selection.json")

read, write, sha, require = core.read, core.write, core.sha, core.require


def passes(dist: dict) -> bool:
  return all(abs(dist[m]["median"]) < ov.TARGET and dist[m]["share_abs_gt_0.05"] < SHARE_MAX for m in ov.METS)


def freeze() -> None:
  """Record the extension in launch.json and write the two pilot launches, before any of their results."""
  launch = read(OVL / "launch.json")
  require("rule_change_2" not in launch, "extension already recorded")
  require(read(OVL / "pilot_selection.json")["status"] == "PILOT_FAILED", "first pilot did not fail")
  for w in EXT_GRID:
    ov.gan_launch(ov.pilot_dir(w), ov.PILOT_BLOCK, ov.PILOT_EPOCHS, w)
  launch["rule_change_2"] = RULE_CHANGE_2
  launch["ext_rule"] = EXT_RULE
  launch["ext_gate"] = EXT_GATE
  launch["ext_grid"] = list(EXT_GRID)
  launch["ext_source_sha256"] = {str(Path(__file__).resolve()): sha(Path(__file__).resolve())}
  ov.awrite(OVL / "launch.json", launch)
  write(OVL / "ext_launch.json", {"status": "CLEAN_OVERLAY_EXT_FROZEN", "rule": EXT_RULE, "gate": EXT_GATE,
                                  "rule_change": RULE_CHANGE_2, "grid": list(EXT_GRID),
                                  "first_pilot_sha256": sha(OVL / "pilot_selection.json"),
                                  "source_sha256": ov.code_hashes() | {str(Path(__file__).resolve()): sha(Path(__file__).resolve())}})


def select() -> None:
  from models.cyclegan.GAN_check.analysis import run_clean_core_ganvariants as gv
  require(read(OVL / "ext_launch.json")["rule"] == EXT_RULE, "extension rule differs from the frozen one")
  results = {}
  for w in EXT_GRID:
    dist, act = ov.gan_measure(ov.PILOT_BLOCK, gv.load_generator(ov.pilot_dir(w)))
    results[f"w{w:g}"] = {"weight": w, "JOINT_full": dist, "activity": act, "meets_target": passes(dist)}
    print(f"[overlay-ext-pilot] w={w}: " + " ".join(
        f"{m} {dist[m]['median']:+.4f}/{dist[m]['share_abs_gt_0.05']:.2f}" for m in ov.METS), flush=True)
  meeting = [w for w in EXT_GRID if results[f"w{w:g}"]["meets_target"]]
  first = read(OVL / "pilot_selection.json")
  if not meeting:
    write(OVL / "pilot_selection_ext.json", {"status": "PILOT_FAILED", "rule": EXT_RULE, "results": results,
                                             "first_pilot": first})
    return
  weight = min(meeting)
  for bid in core.BLOCKS:
    ov.gan_launch(OVL / "G" / bid / "gan", bid, 50, weight)
  write(OVL / "pilot_selection_ext.json", {"status": "PILOT_SELECTED", "rule": EXT_RULE, "gate": EXT_GATE,
                                           "chosen_weight": weight, "results": results, "first_pilot": first})


def selected() -> bool:
  path = OVL / "pilot_selection_ext.json"
  return path.is_file() and read(path).get("status") == "PILOT_SELECTED"


def banks(bid: str) -> None:
  """GAN_B and GAN_BMIX banks with the tightened gate (the overlay runner's construction)."""
  from models.cyclegan.GAN_check.analysis import run_clean_core_ganvariants as gv
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  gan = OVL / "G" / bid / "gan"
  paired.binding(gan)
  generator = gv.load_generator(gan)
  blk = ov.load_block(bid)
  k = blk["k"]
  V = np.load(OVL / "S" / bid / "caeq/banks/V_input.npy", mmap_mode="r")
  G = np.load(core.CORE / bid / "caeq/banks/G_input.npy", mmap_mode="r")
  out = OVL / "G" / bid / "caeq" / "banks"
  out.mkdir(parents=True, exist_ok=True)
  X = np.lib.format.open_memmap(out / "X_input.tmp.npy", mode="w+", dtype=np.float32, shape=V.shape)
  Z = np.lib.format.open_memmap(out / "Z_input.tmp.npy", mode="w+", dtype=np.float32, shape=V.shape)
  diff_err = 0.0
  for a in range(0, len(V), 1024):
    rows = np.arange(a, min(a + 1024, len(V)))
    x = (ov.gan_rows(bid, generator, rows).astype(np.float64) * k[rows, None, None, None]).astype(np.float32)
    X[rows] = x
    Z[rows] = np.where(blk["use_b"][rows, None, None, None], x, np.asarray(G[rows]))
    v = np.asarray(V[rows]).astype(np.float64)
    diff_err = max(diff_err, float(np.abs((x[:, 1] - x[:, 0]) - (v[:, 1] - v[:, 0])).max() / np.abs(v).max()))
  X.flush()
  Z.flush()
  del X, Z
  require(diff_err < 1e-4, f"{bid}: GAN_B ON - OFF differs from Simulation_B ({diff_err})")
  (out / "X_input.tmp.npy").rename(out / "X_input.npy")
  (out / "Z_input.tmp.npy").rename(out / "Z_input.npy")
  dist, act = ov.gan_measure(bid, generator)
  ok = passes(dist)
  gate = {"status": "GATE_PASSED" if ok else "GATE_FAILED", "rule": EXT_GATE, "GAN_B_bank": dist, "activity": act,
          "core_GAN_e_recorded_medians": ov.RECORDED_GAN_E, "ON_minus_OFF_equals_SimB_relerr": diff_err}
  if ok:
    record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
    ov.caeq_folder(OVL / "G", bid, ov.GAN_ARMS, record, "CLEAN_OVERLAY_GAN",
                   {"ON_minus_OFF_equals_SimB_relerr": diff_err, "label_measure_JOINT_full": dist, "activity": act,
                    "bank_gate": gate["status"], "gate_rule": EXT_GATE})
  write(OVL / "G" / bid / "gate.json", gate)
  print(f"[overlay-ext-banks] {bid}: {gate['status']}", flush=True)


def ext_arms() -> list:
  ok = selected() and all(ov.gate_passed(b) for b in core.BLOCKS)
  return [*ov.SIM_ARMS, *(ov.GAN_ARMS if ok else ())]


def analyse() -> None:
  """The overlay analysis with all arms, written to analysis_ext (the Simulation-only analysis is kept)."""
  ov.available_arms = ext_arms
  tmp = OVL / "analysis"
  keep = OVL / "analysis_simonly"
  if tmp.exists() and not keep.exists():
    tmp.rename(keep)
  ov.analyse()
  (OVL / "analysis").rename(OVL / "analysis_ext")
  if keep.exists():
    keep.rename(tmp)


def slopes() -> None:
  arms = ext_arms()
  args = [sys.executable, "-m", A + "analyse_clean_gaba_slopes", "--out", str(OVL / "gaba_slopes_ext"),
          "--s2r", str(ov.mmn.S2R_LCMODEL)]
  for q in ("FCNN", "CAEQ"):
    for arm in arms:
      args += ["--arm", f"{q}_{arm}:{q}_overlay:{ov.arm_glob(q, arm)}"]
    for name, pairs in ov.FAMILIES.items():
      for a, c in pairs:
        if a in (*arms, *ov.CORE_LETTER) and c in (*arms, *ov.CORE_LETTER):
          args += ["--contrast", f"{q}_overlay_{name}:{q}_{a}:{q}_{c}"]
  subprocess.run(args, check=True)


def invivo() -> None:
  ov.available_arms = ext_arms
  tmp, keep = OVL / "invivo", OVL / "invivo_simonly"
  if tmp.exists() and not keep.exists():
    tmp.rename(keep)
  ov.invivo()
  (OVL / "invivo").rename(OVL / "invivo_ext")
  if keep.exists():
    keep.rename(tmp)


def simtest() -> None:
  script = ROOT.parent / "scratch" / "invivo_sim_test_overlay_ext.py"
  out = ROOT.parent / "scratch" / "invivo_sim_test_overlay_ext"
  env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT), OMP_NUM_THREADS="8")
  subprocess.run([sys.executable, str(script), str(out)], check=True, env=env, cwd=str(ROOT))
  write(OVL / "simtest_ext_done.json", {"status": "DONE", "output": str(out)})


def steps():
  """Extension steps; pilot, selection, generator and bank steps use the CUDA torch interpreter."""
  me = A + "run_clean_core_overlay_ext"
  torch_python = os.environ.get("MRSNET_TORCH_PYTHON") or sys.executable

  def tpy(*args):
    return [torch_python, "-m", me, *map(str, args)]

  s = [whole("overlay-ext-freeze", (), None, ((f"{BASE}/ext_launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_overlay_ext freeze")]
  pilots = []
  for w in EXT_GRID:
    tag = f"w{w:g}".replace(".", "p")
    s.append(whole(f"overlay-ext-pilot:{tag}", ("overlay-ext-freeze",), tpy("pilot", "--weight", w),
                   ((f"{BASE}/pilot/{tag}/gan/gan_off_completion.json", None),)))
    pilots.append(f"overlay-ext-pilot:{tag}")
  s.append(whole("overlay-ext-select", tuple(pilots), tpy("select"), ((f"{BASE}/pilot_selection_ext.json", None),)))
  sel = selected()
  for b in core.BLOCKS:
    s.append(whole(f"overlay-ext-gan:{b}", ("overlay-ext-select",), tpy("gan", "--block", b) if sel else None,
                   ((f"{BASE}/G/{b}/gan/gan_off_completion.json", None),), note="OFF G50 full band, ext weight"))
    s.append(whole(f"overlay-ext-banks:{b}", (f"overlay-ext-gan:{b}",), tpy("banks", "--block", b) if sel else None,
                   ((f"{BASE}/G/{b}/gate.json", None),)))
  if sel and all(ov.gate_passed(b) for b in core.BLOCKS):
    cells = tuple(f"overlay-{q}:{b}/{arm}/Q{r}" for b in core.BLOCKS for r in core.REPEATS for arm in ov.ARMS
                  for q in ("fcnn", "caeq"))
    s.append(whole("overlay-ext-analyse", cells, py(me, "analyse"), ((f"{BASE}/analysis_ext/analysis_complete.json", None),),
                   gpu=False))
    s.append(whole("overlay-ext-slopes", cells, py(me, "slopes"), ((f"{BASE}/gaba_slopes_ext/receipt.json", None),),
                   gpu=False))
    s.append(whole("overlay-ext-invivo", ("overlay-ext-analyse",), py(me, "invivo"), ((f"{BASE}/invivo_ext/summary.json", None),)))
    s.append(whole("overlay-ext-simtest", ("overlay-ext-invivo",), py(me, "simtest"), ((f"{BASE}/simtest_ext_done.json", None),),
                   gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "pilot", "select", "gan", "banks", "analyse", "slopes", "invivo", "simtest"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--weight", type=float)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze()
  elif args.stage == "pilot":
    ov.train(ov.pilot_dir(args.weight))
  elif args.stage == "select":
    select()
  elif args.stage == "gan":
    ov.train(OVL / "G" / args.block / "gan")
  elif args.stage == "banks":
    banks(args.block)
  elif args.stage == "analyse":
    analyse()
  elif args.stage == "slopes":
    slopes()
  elif args.stage == "invivo":
    invivo()
  else:
    simtest()
