#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""ON-texture dose for CAEQ on the clean core: how much OFF augmentation texture enters ON.

The channel arms that build a physically consistent ON lowered CAEQ GABA accuracy against
OFF-only GAN_e, and their CAEQ models misread clean simulated ON more. This run varies only
how much of the CycleGAN OFF texture is carried into ON, with OFF fixed:

  OFF_alpha = OFF of the core GAN_e bank (bit for bit),
  ON_alpha  = ON of the core Simulation bank + alpha * (OFF of GAN_e - OFF of Simulation),

in the matched-divisor bank units of the core. alpha = 0 is the core GAN_e arm (its ON is the
simulated ON) and alpha = 1 is the core GAN_e_simDIFF arm (ON = augmented OFF + simulated
DIFF); both are reused, and freeze checks that the formula reproduces them (alpha 0 bit for
bit, alpha 1 within float32 rounding, since the core built it before dividing by the row
divisor). New CAEQ arms: alpha 0.25 (letter C), 0.5 (D) and 0.75 (F), 5 seeds x 3 blocks,
with the core's labels, splits, block records, full target, phantom inputs and initial
weights (copied before each fit and re-checked in the analysis; TensorFlow, Keras and NumPy
versions checked against the core before each fit).

Analysis, fixed before any result:
  per alpha in {0, 0.25, 0.5, 0.75, 1}: GABA MAE, bias (overall and in the top third of
  prepared GABA), slope and scatter (diagnose_channel_gaba_loss.decompose, experiment
  weighted); in-domain misreading of the clean Simulation validation rows (sum-normalised
  GABA MAE and bias), and the same on each arm's own validation rows;
  Holm family per endpoint: alpha 0.25, 0.5, 0.75 minus alpha 0 (exact Wilcoxon on the ten
  experiment means, paired bootstrap intervals with the released index draws);
  monotone trend: Page's L test, one-sided for GABA |error| increasing with alpha, on the
  experiment-mean GABA |error| (10 experiments x 5 doses, seeds and blocks averaged).

  freeze | caeq --block B --letter L --repeat Q | analyse
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

A = "models.cyclegan.GAN_check.analysis."
ONDOSE = ROOT / "outputs/cycle_gan_run/clean_core_ondose_20261201_v1"
DOSES = {"C": 0.25, "D": 0.5, "F": 0.75}
ENDPOINTS = {0.0: (core.CORE, "G"), 1.0: (core.CORE, "K")}
FAMILY = [(letter, "G") for letter in DOSES]
read, write, sha, require = core.read, core.write, core.sha, core.require


def code_hashes() -> dict:
  """Code bound by every launch of this run."""
  extra = [ROOT / "models/cyclegan/GAN_check/analysis" / f for f in (
      "run_clean_core_ondose.py", "diagnose_channel_gaba_loss.py", "analyse_clean_gaba_slopes.py",
      "run_caeq_matched_regional_controls.py")]
  return core.code_hashes() | {str(p): sha(p) for p in extra}


def build_block(bid: str, banks: dict) -> dict:
  """ON-dose banks of one block from the core S, G and K banks; endpoints checked."""
  core_caeq = core.CORE / bid / "caeq"
  accepted_core = read(core_caeq / "suite_export_acceptance.json")["artifact_sha256"]
  for name in ("S_input.npy", "G_input.npy", "K_input.npy"):
    require(sha(core_caeq / "banks" / name) == accepted_core[name], f"{bid}: core {name} changed")
  s = np.load(core_caeq / "banks/S_input.npy", mmap_mode="r")
  g = np.load(core_caeq / "banks/G_input.npy", mmap_mode="r")
  k = np.load(core_caeq / "banks/K_input.npy", mmap_mode="r")
  require(s.shape == g.shape == k.shape == (10000, 2, 2, 2048), f"{bid}: bank shapes")
  gap1, scale = 0.0, 0.0
  for start in range(0, len(s), 256):
    sl = slice(start, min(start + 256, len(s)))
    s_, g_, k_ = (np.asarray(a[sl]) for a in (s, g, k))
    np.testing.assert_array_equal(g_[:, 1], s_[:, 1])  # GAN_e ON is the simulated ON
    np.testing.assert_array_equal(k_[:, 0], g_[:, 0])  # GAN_e_simDIFF OFF is GAN_e OFF
    texture = g_[:, 0].astype(np.float64) - s_[:, 0].astype(np.float64)
    on0 = (s_[:, 1].astype(np.float64) + 0.0 * texture).astype(np.float32)
    np.testing.assert_array_equal(on0, g_[:, 1])  # alpha 0 reproduces GAN_e ON bit for bit
    on1 = (s_[:, 1].astype(np.float64) + texture).astype(np.float32)
    gap1 = max(gap1, float(np.abs(on1.astype(np.float64) - k_[:, 1]).max()))
    scale = max(scale, float(np.abs(k_[:, 1]).max()))
    for letter, alpha in DOSES.items():
      row = np.empty_like(g_)
      row[:, 0] = g_[:, 0]
      row[:, 1] = (s_[:, 1].astype(np.float64) + alpha * texture).astype(np.float32)
      require(np.isfinite(row).all(), f"{bid}: nonfinite ON-dose input")
      banks[letter][sl] = row
  require(gap1 <= 1e-5 * scale, f"{bid}: alpha 1 differs from core GAN_e_simDIFF ON by {gap1} (scale {scale})")
  for bank in banks.values():
    bank.flush()
  return {"OFF_equals_core_GAN_e_OFF": True, "alpha0_equals_core_GAN_e_ON_bitwise": True,
          "alpha1_max_abs_gap_to_core_GAN_e_simDIFF_ON": gap1, "bank_max_abs": scale}


def freeze() -> None:
  """ON-dose banks and CAEQ folder; CPU only, nothing trained."""
  require(not ONDOSE.exists(), f"{ONDOSE} exists; move it aside before freezing again")
  core_launch = read(core.CORE / "launch.json")
  report = {}
  for bid in core.BLOCKS:
    record = core_launch["blocks"][bid]["block"]
    core_caeq = core.CORE / bid / "caeq"
    caeq = ONDOSE / bid / "caeq"
    (caeq / "banks").mkdir(parents=True)
    banks = {letter: np.lib.format.open_memmap(caeq / "banks" / f"{letter}_input.npy", mode="w+", dtype="float32",
                                               shape=(10000, 2, 2, 2048)) for letter in DOSES}
    report[bid] = build_block(bid, banks)
    del banks
    for name in ("full_target.npy", "labels_sum.npy"):
      (caeq / "banks" / name).hardlink_to(core_caeq / "banks" / name)
    for name in ("membership_labels.npz", "benchmark_native.npz", "tensorflow_environment.json"):
      shutil.copyfile(core_caeq / name, caeq / name)
    (ONDOSE / bid / "phantom_full.npy").hardlink_to(core.CORE / bid / "phantom_full.npy")
    artifacts = {p.name: sha(p) for p in sorted((caeq / "banks").iterdir())}
    inputs = {str(caeq / "banks" / n): h for n, h in artifacts.items()}
    inputs |= {str(caeq / n): sha(caeq / n) for n in ("membership_labels.npz", "benchmark_native.npz")}
    inputs[str(ONDOSE / bid / "phantom_full.npy")] = sha(ONDOSE / bid / "phantom_full.npy")
    write(caeq / "launch.json", {"status": "CLEAN_CORE_ONDOSE_CAEQ_FROZEN", "block": record,
                                 "arms": {letter: f"GAN_e_ON_alpha{alpha}" for letter, alpha in DOSES.items()},
                                 "source_sha256": code_hashes(), "input_sha256": inputs})
    # done marker of the block last
    write(caeq / "suite_export_acceptance.json", {"status": "CLEAN_CORE_ONDOSE_ACCEPTED", "artifact_sha256": artifacts,
                                                  "construction": report[bid]})
    print(f"[ondose-freeze] {bid}: {report[bid]}", flush=True)
  write(ONDOSE / "launch.json", {
      "status": "CLEAN_CORE_ONDOSE_FROZEN", "doses": dict(DOSES),
      "endpoints": {"0.0": "core GAN_e (G)", "1.0": "core GAN_e_simDIFF (K)"}, "report": report,
      "holm_family_per_endpoint": [f"{a}_minus_{b}" for a, b in FAMILY],
      "trend_test": "Page L test, one-sided increasing GABA |error| with alpha over alpha 0, 0.25, 0.5, 0.75, 1;"
                    " experiment means of seed- and block-averaged GABA |error| (10 x 5)",
      "decomposition": "diagnose_channel_gaba_loss.decompose (experiment weighted): MAE, bias, bias_high, slope, scatter",
      "in_domain": "sum-normalised GABA MAE and bias on the clean Simulation validation rows and on own rows",
      "core_launch_sha256": sha(core.CORE / "launch.json"), "source_sha256": code_hashes()})


def check_environment(bid: str) -> None:
  """TensorFlow, Keras and NumPy must equal the core run's, or the contrast includes the version change."""
  import tensorflow as tf
  env = read(core.CORE / bid / "caeq/tensorflow_environment.json")
  here = {"tensorflow": tf.__version__, "keras": tf.keras.__version__, "numpy": np.__version__}
  for key, value in here.items():
    require(env[key] == value, f"{key} {value} differs from the core run's {env[key]}")


def caeq_cell(bid: str, letter: str, repeat: int) -> None:
  """One CAEQ fit and evaluation from the core block's initial weights."""
  require(letter in DOSES, f"unknown dose letter {letter}")
  check_environment(bid)
  own = ONDOSE / bid / "caeq" / f"Q{repeat}_initial_weights.json"
  ref = core.CORE / bid / "caeq" / own.name
  if ref.is_file() and not own.is_file():
    shutil.copyfile(ref, own)
  core.caeq_cell(ONDOSE, bid, letter, repeat)


def _folders():
  """Map alpha to its 3 x 5 official CAEQ folders."""
  from models.cyclegan.GAN_check.analysis import analyse_clean_gaba_slopes as slopes
  out = {a: slopes.caeq_folders(root, letter) for a, (root, letter) in ENDPOINTS.items()}
  out |= {DOSES[letter]: slopes.caeq_folders(ONDOSE, letter) for letter in DOSES}
  require(all(v is not None for v in out.values()), "core or ON-dose fits incomplete")
  return dict(sorted(out.items()))


def _in_domain(folders, hashes):
  """Sum-normalised GABA MAE and bias on the clean Simulation and own validation rows, CPU inference."""
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  import tensorflow as tf

  from mrsnet.ae_quantifier import AutoencoderQuantifier
  letter_of = {a: (root, letter) for a, (root, letter) in ENDPOINTS.items()} | {
      DOSES[letter]: (ONDOSE, letter) for letter in DOSES}
  rows = []
  for alpha, grid in folders.items():
    root, letter = letter_of[alpha]
    vals = {"sim": [], "own": []}
    for bi, b in enumerate(core.BLOCKS):
      with np.load(core.CORE / b / "caeq/membership_labels.npz") as m:
        vidx = np.sort(m["validation"])
      labels = np.load(core.CORE / b / "caeq/banks/labels_sum.npy")[vidx]
      sim = np.asarray(np.load(core.CORE / b / "caeq/banks/S_input.npy", mmap_mode="r")[vidx])
      own_path = root / b / "caeq/banks" / f"{letter}_input.npy"
      own = np.asarray(np.load(own_path, mmap_mode="r")[vidx])
      hashes[str(own_path)] = sha(own_path)
      for folder in grid[bi]:
        hashes[str(folder / "model.keras")] = sha(folder / "model.keras")
        model = AutoencoderQuantifier.load(str(folder))
        for key, inp in (("sim", sim), ("own", own)):
          p = np.asarray(model.predict(inp, verbose=0), float)
          ps = p / p.sum(axis=1, keepdims=True)
          ls = labels / labels.sum(axis=1, keepdims=True)
          vals[key].append((float(np.abs(ps[:, 1] - ls[:, 1]).mean()), float((ps[:, 1] - ls[:, 1]).mean())))
        tf.keras.backend.clear_session()
    rows.append({"alpha": alpha, "letter": letter,
                 "sim_GABA_MAE_sumnorm": float(np.mean([v[0] for v in vals["sim"]])),
                 "sim_GABA_bias_sumnorm": float(np.mean([v[1] for v in vals["sim"]])),
                 "own_GABA_MAE_sumnorm": float(np.mean([v[0] for v in vals["own"]])),
                 "own_GABA_bias_sumnorm": float(np.mean([v[1] for v in vals["own"]]))})
    print(f"in-domain alpha {alpha}: {rows[-1]}", flush=True)
  return rows


def analyse() -> None:
  """Decomposition, in-domain misreading, Holm contrasts against alpha 0 and the Page trend test."""
  os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only: the analysis must not take a GPU from running fits
  from scipy.stats import page_trend_test, wilcoxon

  from models.cyclegan.GAN_check.analysis import bootstrap_phantom_experiments as groups_mod
  from models.cyclegan.GAN_check.analysis import diagnose_channel_gaba_loss as diag
  from models.cyclegan.GAN_check.analysis import run_caeq_matched_regional_controls as boot
  folders = _folders()
  with np.load(core.CORE / "block01/caeq/benchmark_native.npz") as native:
    ids, series, reference = native["ids"], native["series"], native["reference"]
  truth_max = reference / reference.max(axis=1, keepdims=True)
  draws_path = core.INPUTS / "experiment_index_draws.npz"
  with np.load(draws_path) as d:
    data = {k: d[k] for k in ("experiments", "blocks", "draws")}
  experiment_of = {s: g for g, members in groups_mod.GROUPS.items() for s in members}
  groups = np.array([experiment_of[s] for s in series])
  labels = [str(e) for e in data["experiments"]]
  error_files, hashes = {}, {str(draws_path): sha(draws_path)}
  # initial weights equal the core's
  for b in core.BLOCKS:
    for q in core.REPEATS:
      name = f"Q{q}_initial_weights.json"
      require(read(ONDOSE / b / "caeq" / name)["sha256"] == read(core.CORE / b / "caeq" / name)["sha256"],
              f"{b}/{name}: differs from core")
  # decomposition and per-experiment GABA |error| per alpha
  decomposition, per_exp, preds = [], {}, {}
  for alpha, grid in folders.items():
    pred = np.zeros((3, 5, 144, 5))
    truth = None
    for bi, row in enumerate(grid):
      for qi, folder in enumerate(row):
        p, t = diag.official(folder)
        error_files[str(folder / core.OFFICIAL)] = sha(folder / core.OFFICIAL)
        pred[bi, qi] = p
        truth = t if truth is None else truth
        require(np.allclose(truth, t), f"{folder}: truth differs")
    preds[alpha] = pred
    decomposition.append({"alpha": alpha, **{k: v for k, v in diag.decompose(pred, truth, groups, labels).items()
                                             if k != "n_levels"}})
    per_exp[alpha] = diag.per_experiment_abs(pred, truth, groups, labels)
  # Page L test: rows experiments, columns doses in increasing alpha, predicted increasing error
  alphas = sorted(per_exp)
  matrix = np.stack([per_exp[a] for a in alphas], axis=1)
  page = page_trend_test(matrix, method="auto")
  # paired bootstrap and Holm against alpha 0
  by = {a: np.stack([np.stack([core.errors(f, ids, truth_max) for f in row]) for row in folders[a]]) for a in alphas}
  name_of = {0.0: "G"} | {a: letter for letter, a in DOSES.items()} | {1.0: "K"}
  tensors = {f"{name_of[a]}_minus_G": boot.experiment_means(by[a] - by[0.0], series, data["experiments"])
             for a in alphas if a not in (0.0,)}
  in_domain = _in_domain(folders, hashes)
  out = ONDOSE / "analysis"
  boot.bootstrap(tensors, series, data, out, hashes, "CLEAN_CORE_ONDOSE_ANALYSIS",
                 {"decomposition": decomposition, "in_domain": in_domain,
                  "page_trend": {"alphas": alphas, "L": float(page.statistic), "p_one_sided": float(page.pvalue),
                                 "experiment_mean_GABA_abs_error": matrix.tolist(), "experiments": labels},
                  "holm_family": [f"{a}_minus_{b}" for a, b in FAMILY],
                  "alpha1_K_minus_G_reported_outside_family": True,
                  "analysis_code_sha256": code_hashes(), "official_error_files_sha256": error_files})
  tests = {}
  for j, endpoint in enumerate(boot.METRICS):
    names = [f"{a}_minus_{b}" for a, b in FAMILY]
    p = [float(wilcoxon(tensors[n].mean(axis=0)[:, j], method="exact").pvalue) for n in names]
    holm, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
      running = max(running, min(1.0, (len(p) - rank) * p[i]))
      holm[i] = running
    for n, raw_p, adj in zip(names, p, holm, strict=True):
      tests[f"{n}/{endpoint}"] = {"wilcoxon_exact_p": raw_p, "holm_p": float(adj)}
    k = float(wilcoxon(tensors["K_minus_G"].mean(axis=0)[:, j], method="exact").pvalue)
    tests[f"K_minus_G/{endpoint}"] = {"wilcoxon_exact_p": k, "holm_p": None, "note": "endpoint, outside the family"}
  write(out / "wilcoxon_holm.json", {"family": [f"{a}_minus_{b}" for a, b in FAMILY], "tests": tests})
  with open(out / "decomposition.json", "w") as f:
    json.dump({"decomposition": decomposition, "in_domain": in_domain,
               "page": {"L": float(page.statistic), "p": float(page.pvalue)}}, f, indent=1)
  # done marker last
  write(out / "analysis_complete.json", {"status": "COMPLETE", "outputs_sha256": {
      p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "analysis_complete.json"}})
  for r in decomposition:
    print(f"alpha {r['alpha']}: GABA MAE {r['MAE']:.4f} bias {r['bias']:+.4f} high {r['bias_high']:+.4f} "
          f"slope {r['slope']:.3f} scatter {r['scatter']:.4f}")
  print(f"Page L {page.statistic:.1f}, one-sided p {page.pvalue:.4g}")


def steps():
  """Scheduler steps: the ON-dose CAEQ cells and the analysis."""
  base = "outputs/cycle_gan_run/clean_core_ondose_20261201_v1"
  me = A + "run_clean_core_ondose"
  s = [whole("ondose-freeze", (), None, ((f"{base}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_ondose freeze")]
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for letter in DOSES:
        s.append(whole(f"ondose-caeq:{b}/{letter}/Q{q}", ("ondose-freeze",),
                       py(me, "caeq", "--block", b, "--letter", letter, "--repeat", q),
                       ((f"{base}/{b}/caeq/CAEQ/Q{q}/{letter}/evaluation_completion.json", None),)))
  cells = [st.name for st in s if st.name != "ondose-freeze"]
  s.append(whole("ondose-analyse", tuple(cells), py(me, "analyse"),
                 ((f"{base}/analysis/analysis_complete.json", None),), gpu=False))
  return s


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("stage", choices=("freeze", "caeq", "analyse"))
  parser.add_argument("--block", choices=core.BLOCKS)
  parser.add_argument("--letter", choices=tuple(DOSES))
  parser.add_argument("--repeat", type=int, choices=core.REPEATS)
  args = parser.parse_args()
  if args.stage == "freeze":
    freeze()
  elif args.stage == "caeq":
    caeq_cell(args.block, args.letter, args.repeat)
  else:
    analyse()
