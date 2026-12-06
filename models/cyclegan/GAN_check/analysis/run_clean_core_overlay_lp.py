#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Step 3 of the full-band overlay experiment: a generator that can only add smooth, broad content.

Decided by the user after the overlay pilots failed at every penalty weight (run_clean_core_overlay.py,
weights 0.01-10; run_clean_core_overlay_ext.py, weights 100 and 1000; simulation rows only). The OFF
generator is wrapped as x + L(G(x) - x), L a fixed Gaussian smoothing of the change along frequency with
FWHM CUTOFF_FWHM_HZ = 25 Hz (gan_lowpass_wrapper.py): no feature narrower than 25 Hz can be added, above
the widest training metabolite line (about 17 Hz) and covering macromolecule-like and baseline shapes. The
full-band projection penalty (gan_fullband_projection.py) stays as a second guard.

Everything else as the overlay run: its Simulation_B rows and generator input (clean_core_overlay_20261203_v1),
recipe changes (no window lock, full-band discriminator view), core generator seeds, 50 epochs, the label
measure against each row's broadened components, the bank construction (ON = OFF + Simulation_B DIFF, the
row's k). Pilot (LP_RULE, recorded before any result): block01, 10 epochs, penalty weights LP_GRID
(0 = wrapper alone); the smallest weight with, for ALL five metabolites, |median| < 0.01 AND share of rows
with |change| > 0.05 below 0.10. If none passes, stop. Otherwise: three generators, banks with the same
per-block gate, arms GAN_L (letter X) and GAN_LMIX (letter Z, the overlay run's 50/50 row draw with the
core GAN_e rows), FCNN and CAEQ, 3 blocks x 5 seeds, core seeds/initial weights; analysis next to the
overlay run's Simulation_B arms, Holm families of three per quantifier: {GAN_L - Simulation_B, GAN_L -
GAN_e, Simulation_B - Simulation} and {GAN_LMIX - Simulation_BMIX, GAN_LMIX - GAN_L, GAN_LMIX - GAN_e};
slopes, in vivo, the CPU in vivo simulation test.

  freeze | pilot --weight W | select | gan --block B | banks --block B |
  fcnn --block B --arm A --repeat Q | caeq --block B --arm A --repeat Q | analyse | slopes | invivo | simtest
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_core_overlay as ov
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
LP = ROOT / "outputs/cycle_gan_run/clean_core_overlay_lp_20261203_v1"
BASE = "outputs/cycle_gan_run/clean_core_overlay_lp_20261203_v1"
LP_GRID = (0.0, 1.0, 10.0, 100.0)
SHARE_MAX = 0.10
GAN_ARMS = {"GAN_L": "X", "GAN_LMIX": "Z"}
SIM_ARMS = ov.SIM_ARMS
CORE_LETTER = ov.CORE_LETTER
FAMILIES = {"L": (("GAN_L", "Simulation_B"), ("GAN_L", "GAN_e"), ("Simulation_B", "Simulation")),
            "LMIX": (("GAN_LMIX", "Simulation_BMIX"), ("GAN_LMIX", "GAN_L"), ("GAN_LMIX", "GAN_e"))}
LP_RULE = ("block01, 10 epochs, core seed, low-pass wrapper (Gaussian smoothing of the change, FWHM 25 Hz), "
           "full-band projection penalty weights [0, 1, 10, 100]; per weight the GAN_L rows of the block's 2000 "
           "label-preservation analysis rows minus their Simulation_B rows (simulation rows, no phantom data), "
           "projected on each row's own broadened metabolite components plus a cubic baseline (JOINT, full band); "
           "the smallest weight with, for ALL five metabolites, |median relative change| < 0.01 AND share of rows "
           f"with |change| > 0.05 below {SHARE_MAX}; if none, stop")
LP_GATE = (f"per-block gate on the 50-epoch GAN_L banks with the same criteria; a failing block runs no GAN_L/GAN_LMIX "
           "fits; the generator arms are analysed only if all three blocks pass")
DECISION = ("3 Dec 2026, decided by the user after the overlay pilots failed at every penalty weight (0.01-1000): "
            "restrict the generator by construction to smooth, broad additions (low-pass wrapper), keep the "
            "projection penalty as a second guard, same tightened rule")

read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  d = ROOT / "models/cyclegan/GAN_check/analysis"
  return ov.code_hashes() | {str(p): sha(p) for p in (Path(__file__).resolve(), d / "gan_lowpass_wrapper.py",
                                                      d / "run_clean_core_overlay_ext.py")}


def passes(dist: dict) -> bool:
  return all(abs(dist[m]["median"]) < ov.TARGET and dist[m]["share_abs_gt_0.05"] < SHARE_MAX for m in ov.METS)


def pilot_dir(weight: float) -> Path:
  return LP / "pilot" / f"w{weight:g}".replace(".", "p") / "gan"


def gan_launch(out: Path, bid: str, epochs: int, weight: float) -> None:
  """The overlay generator launch with this run's wrapper recorded and its own code bound."""
  from models.cyclegan.GAN_check.analysis import gan_lowpass_wrapper as lw
  src = core.CORE / bid / "gan"
  cfg = read(src / "launch.json")
  require(not (out / "gan_off_completion.json").exists(), f"{out}: generator already trained")
  out.mkdir(parents=True, exist_ok=True)
  shutil.copyfile(src / "membership_labels.npz", out / "membership_labels.npz")
  opts = dict(cfg["GAN_options"]["OFF"])
  opts.update({"n_epochs": int(epochs), "train_result": str(out / "GAN_OFF"), **ov.PARAMS["recipe_changes"]})
  paths = dict(cfg["paths"])
  old = paths["noisy_pair"]
  paths["noisy_pair"] = str(ov.OVL / bid / "gan_input_native.npy")
  inputs = {k: v for k, v in cfg["input_sha256"].items() if k != old}
  inputs[paths["noisy_pair"]] = sha(Path(paths["noisy_pair"]))
  inputs[str(out / "membership_labels.npz")] = sha(out / "membership_labels.npz")
  projector = ov.OVL / "projectors" / f"{bid}.npy"
  inputs[str(projector)] = sha(projector)
  write(out / "launch.json", {"status": "CLEAN_OVERLAY_LP_GENERATOR_FROZEN", "block": cfg["block"], "paths": paths,
                              "GAN_options": {"OFF": opts}, "core_generator_launch_sha256": sha(src / "launch.json"),
                              "variant_loss": {"kind": "fullband_proj", "weight": float(weight), "projector": str(projector)},
                              "lowpass_wrapper": {"cutoff_fwhm_hz": lw.CUTOFF_FWHM_HZ},
                              "source_sha256": code_hashes(), "input_sha256": inputs})


def freeze() -> None:
  from models.cyclegan.GAN_check.analysis import gan_lowpass_wrapper as lw
  require(not (LP / "launch.json").exists(), "low-pass run already frozen")
  ext = ov.OVL / "pilot_selection_ext.json"
  require(ext.is_file() and read(ext)["status"] == "PILOT_FAILED", "the extended overlay pilot did not fail")
  test = lw.self_test()
  require(abs(test["delta_output_fwhm_hz"] - lw.CUTOFF_FWHM_HZ) < 1.0 and test["smooth_change_rel_error_interior"] < 1e-3,
          f"low-pass self-test failed {test}")
  for w in LP_GRID:
    gan_launch(pilot_dir(w), ov.PILOT_BLOCK, ov.PILOT_EPOCHS, w)
  write(LP / "launch.json", {"status": "CLEAN_OVERLAY_LP_FROZEN", "design": __doc__, "decision": DECISION,
                             "rule": LP_RULE, "gate": LP_GATE, "grid": list(LP_GRID),
                             "families": {k: [f"{a}_minus_{b}" for a, b in v] for k, v in FAMILIES.items()},
                             "lowpass_self_test": test, "overlay_launch_sha256": sha(ov.OVL / "launch.json"),
                             "first_pilots_sha256": {p.name: sha(p) for p in (ov.OVL / "pilot_selection.json", ext)},
                             "source_sha256": code_hashes()})


def train(out: Path) -> None:
  from models.cyclegan.GAN_check.analysis import gan_lowpass_wrapper as lw
  from models.cyclegan.GAN_check.analysis import run_clean_core_ganvariants as gv
  gv._term = ov._term
  with lw.installed(read(out / "launch.json")["lowpass_wrapper"]["cutoff_fwhm_hz"]):
    gv.train(out)


def load(out: Path):
  from models.cyclegan.GAN_check.analysis import gan_lowpass_wrapper as lw
  from models.cyclegan.GAN_check.analysis import run_clean_core_ganvariants as gv
  return lw.low_pass_generator(gv.load_generator(out), read(out / "launch.json")["lowpass_wrapper"]["cutoff_fwhm_hz"])


def select() -> None:
  require(read(LP / "launch.json")["rule"] == LP_RULE, "rule differs from the frozen one")
  results = {}
  for w in LP_GRID:
    dist, act = ov.gan_measure(ov.PILOT_BLOCK, load(pilot_dir(w)))
    results[f"w{w:g}"] = {"weight": w, "JOINT_full": dist, "activity": act, "meets_target": passes(dist)}
    print(f"[overlay-lp-pilot] w={w}: " + " ".join(
        f"{m} {dist[m]['median']:+.4f}/{dist[m]['share_abs_gt_0.05']:.2f}" for m in ov.METS), flush=True)
  meeting = [w for w in LP_GRID if results[f"w{w:g}"]["meets_target"]]
  if not meeting:
    write(LP / "pilot_selection.json", {"status": "PILOT_FAILED", "rule": LP_RULE, "results": results})
    return
  weight = min(meeting)
  for bid in core.BLOCKS:
    gan_launch(LP / "G" / bid / "gan", bid, 50, weight)
  write(LP / "pilot_selection.json", {"status": "PILOT_SELECTED", "rule": LP_RULE, "gate": LP_GATE,
                                      "chosen_weight": weight, "results": results})


def selected() -> bool:
  p = LP / "pilot_selection.json"
  return p.is_file() and read(p).get("status") == "PILOT_SELECTED"


def gate_passed(bid: str) -> bool:
  p = LP / "G" / bid / "gate.json"
  return p.is_file() and read(p).get("status") == "GATE_PASSED"


def banks(bid: str) -> None:
  from models.cyclegan.GAN_check.analysis import run_matched_paired_on_suite as paired
  gan = LP / "G" / bid / "gan"
  paired.binding(gan)
  generator = load(gan)
  blk = ov.load_block(bid)
  k = blk["k"]
  V = np.load(ov.OVL / "S" / bid / "caeq/banks/V_input.npy", mmap_mode="r")
  G = np.load(core.CORE / bid / "caeq/banks/G_input.npy", mmap_mode="r")
  out = LP / "G" / bid / "caeq" / "banks"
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
  require(diff_err < 1e-4, f"{bid}: GAN_L ON - OFF differs from Simulation_B ({diff_err})")
  (out / "X_input.tmp.npy").rename(out / "X_input.npy")
  (out / "Z_input.tmp.npy").rename(out / "Z_input.npy")
  dist, act = ov.gan_measure(bid, generator)
  ok = passes(dist)
  gate = {"status": "GATE_PASSED" if ok else "GATE_FAILED", "rule": LP_GATE, "GAN_L_bank": dist, "activity": act,
          "core_GAN_e_recorded_medians": ov.RECORDED_GAN_E, "ON_minus_OFF_equals_SimB_relerr": diff_err}
  if ok:
    record = read(core.CORE / "launch.json")["blocks"][bid]["block"]
    saved = ov.code_hashes
    ov.code_hashes = code_hashes
    try:
      ov.caeq_folder(LP / "G", bid, GAN_ARMS, record, "CLEAN_OVERLAY_LP",
                     {"ON_minus_OFF_equals_SimB_relerr": diff_err, "label_measure_JOINT_full": dist, "activity": act,
                      "bank_gate": gate["status"], "gate_rule": LP_GATE})
    finally:
      ov.code_hashes = saved
  write(LP / "G" / bid / "gate.json", gate)
  print(f"[overlay-lp-banks] {bid}: {gate['status']}", flush=True)


SIM_ROOT = ov.OVL / "S"  # the overlay run's Simulation_B arms (fixed path, independent of later patching)


def root_of(arm: str) -> Path:
  return LP / "G" if arm in GAN_ARMS else SIM_ROOT


def letter(arm: str) -> str:
  return GAN_ARMS[arm] if arm in GAN_ARMS else ov.ARMS[arm]


def fcnn_cell(bid: str, arm: str, repeat: int) -> None:
  from models.cyclegan.GAN_check.analysis import run_roi_second_quantifier as fcnn
  root = root_of(arm) / "fcnn"
  own = root / bid / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / "fcnn" / bid / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  cell = root / bid / arm / f"Q{repeat}"
  cell.mkdir(parents=True, exist_ok=True)
  attempt = cell / f"attempt{len(list(cell.glob('attempt*'))) + 1:02d}"
  attempt.mkdir()
  fcnn.run_cell(root, bid, arm, repeat, attempt)


def caeq_cell(bid: str, arm: str, repeat: int) -> None:
  root = root_of(arm)
  own = root / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  require(ref.is_file(), f"{ref}: core initial weights missing")
  if not own.is_file():
    shutil.copyfile(ref, own)
  core.caeq_cell(root, bid, letter(arm), repeat)


def lp_arms() -> list:
  ok = selected() and all(gate_passed(b) for b in core.BLOCKS)
  return [*SIM_ARMS, *(GAN_ARMS if ok else ())]


def _patch():
  """Point the overlay analysis functions at this run's arms, roots and families."""
  ov.available_arms = lp_arms
  ov.root_of = root_of
  ov.ARMS = {**ov.SIM_ARMS, **GAN_ARMS}
  ov.FAMILIES = FAMILIES


def analyse() -> None:
  _patch()
  saved = ov.OVL
  ov.OVL = LP
  ov.analyse()
  ov.OVL = saved


def slopes() -> None:
  _patch()
  arms = lp_arms()
  args = [sys.executable, "-m", A + "analyse_clean_gaba_slopes", "--out", str(LP / "gaba_slopes"), "--s2r", str(ov.mmn.S2R_LCMODEL)]
  for q in ("FCNN", "CAEQ"):
    for arm in arms:
      args += ["--arm", f"{q}_{arm}:{q}_overlay_lp:{ov.arm_glob(q, arm)}"]
    for name, pairs in FAMILIES.items():
      for a, c in pairs:
        if a in (*arms, *CORE_LETTER) and c in (*arms, *CORE_LETTER):
          args += ["--contrast", f"{q}_overlay_lp_{name}:{q}_{a}:{q}_{c}"]
  subprocess.run(args, check=True)


def invivo() -> None:
  _patch()
  saved = ov.OVL
  ov.OVL = LP
  ov.invivo()
  ov.OVL = saved


def simtest() -> None:
  script = ROOT.parent / "scratch" / "invivo_sim_test_overlay_lp.py"
  out = ROOT.parent / "scratch" / "invivo_sim_test_overlay_lp"
  env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT), OMP_NUM_THREADS="8")
  subprocess.run([sys.executable, str(script), str(out)], check=True, env=env, cwd=str(ROOT))
  write(LP / "simtest_done.json", {"status": "DONE", "output": str(out)})


def steps():
  me = A + "run_clean_core_overlay_lp"
  torch_python = os.environ.get("MRSNET_TORCH_PYTHON") or sys.executable

  def tpy(*args):
    return [torch_python, "-m", me, *map(str, args)]

  s = [whole("lp-freeze", (), None, ((f"{BASE}/launch.json", None),), gpu=False, note="run once by hand")]
  pilots = []
  for w in LP_GRID:
    tag = f"w{w:g}".replace(".", "p")
    s.append(whole(f"lp-pilot:{tag}", ("lp-freeze",), tpy("pilot", "--weight", w),
                   ((f"{BASE}/pilot/{tag}/gan/gan_off_completion.json", None),)))
    pilots.append(f"lp-pilot:{tag}")
  s.append(whole("lp-select", tuple(pilots), tpy("select"), ((f"{BASE}/pilot_selection.json", None),)))
  sel = selected()
  cells = []
  for b in core.BLOCKS:
    s.append(whole(f"lp-gan:{b}", ("lp-select",), tpy("gan", "--block", b) if sel else None,
                   ((f"{BASE}/G/{b}/gan/gan_off_completion.json", None),), note="OFF G50 low-pass"))
    s.append(whole(f"lp-banks:{b}", (f"lp-gan:{b}",), tpy("banks", "--block", b) if sel else None,
                   ((f"{BASE}/G/{b}/gate.json", None),)))
    ok = gate_passed(b)
    for r in core.REPEATS:
      for arm, lt in GAN_ARMS.items():
        for q in ("fcnn", "caeq"):
          name = f"lp-{q}:{b}/{arm}/Q{r}"
          done = (f"{BASE}/G/fcnn/{b}/{arm}/Q{r}/evaluation_completion.json" if q == "fcnn"
                  else f"{BASE}/G/{b}/caeq/CAEQ/Q{r}/{lt}/evaluation_completion.json")
          s.append(whole(name, (f"lp-banks:{b}",), py(me, q, "--block", b, "--arm", arm, "--repeat", r) if ok else None,
                         ((done, None),)))
          cells.append(name)
  if sel and all(gate_passed(b) for b in core.BLOCKS):
    s.append(whole("lp-analyse", tuple(cells), py(me, "analyse"), ((f"{BASE}/analysis/analysis_complete.json", None),), gpu=False))
    s.append(whole("lp-slopes", tuple(cells), py(me, "slopes"), ((f"{BASE}/gaba_slopes/receipt.json", None),), gpu=False))
    s.append(whole("lp-invivo", ("lp-analyse",), py(me, "invivo"), ((f"{BASE}/invivo/summary.json", None),)))
    s.append(whole("lp-simtest", ("lp-invivo",), py(me, "simtest"), ((f"{BASE}/simtest_done.json", None),), gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "pilot", "select", "gan", "banks", "fcnn", "caeq", "analyse",
                                        "slopes", "invivo", "simtest"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--arm", choices=(*SIM_ARMS, *GAN_ARMS))
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  parser.add_argument("--weight", type=float)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze()
  elif args.stage == "pilot":
    train(pilot_dir(args.weight))
  elif args.stage == "select":
    select()
  elif args.stage == "gan":
    train(LP / "G" / args.block / "gan")
  elif args.stage == "banks":
    banks(args.block)
  elif args.stage == "fcnn":
    fcnn_cell(args.block, args.arm, args.repeat)
  elif args.stage == "caeq":
    caeq_cell(args.block, args.arm, args.repeat)
  elif args.stage == "analyse":
    analyse()
  elif args.stage == "slopes":
    slopes()
  elif args.stage == "invivo":
    invivo()
  else:
    simtest()
