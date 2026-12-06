#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Steps of the clean MIDL rerun (our Big GABA MEGA-PRESS donors, public simulations).

run_clean_rerun_pipeline.py reloads this module on every scheduling round, so
steps can be added while the rerun runs. A step is done when its receipt exists
(with an accepted status); runners resume their own completed cells.

Relative to the released chain: the preparation is one producer
(prepare_clean_matched_protocol); the 636-donor analyses that need PRESS donors
or producers nobody has (matched-fullband-analyses, the S7 T5 bootstrap and
caeq-paste-coupling) are not run, and the bootstraps that used them run without
their historical rows. The five-arm and full-band blocks still run, on the
MEGA-PRESS pool, because paired-on reuses their simulation-only control.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MARKER = ".donor_rerun_root"
A = "models.cyclegan.GAN_check.analysis."
G = "models.off_guided_on.analysis."
BLOCKS = ("block01", "block02", "block03")
REPEATS = (1, 2, 3, 4, 5)
SETTINGS = "experiments/2026-10-matched-protocol/settings_draft.json"
PREP = "outputs/analysis/matched_protocol_20261006"
CG = "outputs/cycle_gan_run"
OG = "outputs/off_guided_on"


@dataclass
class Step:
  """One schedulable step: command, dependencies and the receipt that marks it done."""

  name: str
  needs: tuple = ()
  gpu: bool = False
  command: object = None  # list, callable returning a list, or None when the runner is missing
  done: tuple = ()  # (path, accepted statuses or None for existence)
  requires: tuple = ()
  note: str = ""
  extra: dict = field(default_factory=dict)


def py(module, *args):
  """Command running a module with this interpreter."""
  return [sys.executable, "-m", module, *map(str, args)]


def accepted(path, statuses=None):
  """Whether a receipt exists (with an accepted status)."""
  path = ROOT / path
  if not path.is_file():
    return False
  if statuses is None:
    return True
  try:
    return json.loads(path.read_text()).get("status") in statuses
  except (ValueError, OSError):
    return False


def fcnn_cell(module, root, block, arm, repeat, positional):
  """FCNN cell with the attempt folder the runner's own queue would create."""
  def command():
    job = ROOT / root / block / arm / f"Q{repeat}"
    job.mkdir(parents=True, exist_ok=True)
    count = len(list(job.glob("attempt*")))
    if count >= 2:
      raise RuntimeError(f"retry limit: {job}")
    attempt = job / f"attempt{count + 1:02d}"
    attempt.mkdir()
    stage = ["cell"] if positional else ["--stage", "cell"]
    return py(module, *stage, "--root", ROOT / root, "--block", block, "--arm", arm,
              "--repeat", repeat, "--attempt", attempt)
  return command


def fcnn_run(name, module, root, arms, needs, positional, freeze_args=(), final=None, blocks=BLOCKS):
  """Freeze, one GPU step per cell, then the runner's queue (verify and analyse)."""
  stage = (lambda s: [s]) if positional else (lambda s: ["--stage", s])
  steps = [Step(f"{name}:freeze", needs, False, py(module, *stage("freeze"), "--root", ROOT / root, *freeze_args),
                ((f"{root}/launch.json", None),))]
  cells = []
  for block in blocks:
    for repeat in REPEATS:
      for arm in arms:
        cell = f"{name}:{block}/{arm}/Q{repeat}"
        steps.append(Step(cell, (f"{name}:freeze",), True,
                          fcnn_cell(module, root, block, arm, repeat, positional),
                          ((f"{root}/{block}/{arm}/Q{repeat}/evaluation_completion.json", None),)))
        cells.append(cell)
  steps.append(Step(f"{name}:queue", tuple(cells), True, py(module, *stage("queue"), "--root", ROOT / root),
                    final or ((f"{root}/queue_status.json", ("COMPLETE", "FITS_VERIFIED")),)))
  return steps


def caeq_cells(name, module, root, arms, needs, freeze_args=()):
  """Freeze, CAEQ worker cells (run_roi_single_window_width layout), then queue/analyse."""
  worker = A + "run_roi_single_window_width"
  steps = [Step(f"{name}:freeze", needs, False, py(module, "freeze", "--root", ROOT / root, *freeze_args),
                ((f"{root}/launch.json", None),))]
  cells = []
  for block in BLOCKS:
    for arm in arms:
      for repeat in REPEATS:
        cell = f"{name}:{block}/{arm}/Q{repeat}"
        steps.append(Step(cell, (f"{name}:freeze",), True,
                          py(worker, "worker", ROOT / root / block / arm, "--repeat", repeat),
                          ((f"{root}/{block}/{arm}/CAEQ/Q{repeat}/A/evaluation_completion.json", None),)))
        cells.append(cell)
  steps.append(Step(f"{name}:queue", tuple(cells), False, py(module, "queue", "--root", ROOT / root),
                    ((f"{root}/queue_status.json", ("COMPLETE",)),)))
  return steps


def staged(name, needs, module, stages, done, note="", gpu_stages=("queue", "export")):
  """Sequential stages of one runner; each stage is resumable and the last carries the receipt."""
  result, previous = [], tuple(needs)
  for i, (stage, args) in enumerate(stages):
    last = i == len(stages) - 1
    marker = done if last else ()
    st = Step(f"{name}:{stage}", previous, stage in gpu_stages, py(module, *args), tuple(marker), (), note if last else "")
    if not last:
      st.extra["sentinel"] = True
    result.append(st)
    previous = (st.name,)
  return result


def whole(name, needs, command, done, gpu=True, requires=(), note=""):
  """Return a step that runs one command."""
  return Step(name, tuple(needs), gpu, command, tuple(done), tuple(requires), note)


def steps():
  """Every step of the clean rerun, in declaration order."""
  s = []
  closure = f"{PREP}/primary_source_preparation_v2/preparation_closure_receipt.json"
  s.append(whole("clean-preparation", (), None, ((closure, None),), gpu=False,
                 note="run prepare_clean_matched_protocol once by hand with the released settings, GAN config, "
                      "benchmark ids and the donor quality metrics"))
  for block in BLOCKS:
    five = f"{CG}/matched_five_arm_20261006/{block}"
    full = f"{CG}/matched_fullband_mrsnet_20261014_v1/{block}"
    paired = f"{CG}/matched_paired_on_20261103_v1/{block}"
    s.append(whole(f"five-arm:{block}", ("clean-preparation",),
                   [*py(A + "run_matched_five_arm", "--stage", "freeze", "--output", ROOT / five,
                        "--settings", ROOT / SETTINGS, "--block", block)],
                   ((f"{five}/launch.json", None),)))
    s.append(whole(f"five-arm-env:{block}", (f"five-arm:{block}",),
                   [str(ROOT / "run-tfgpu.sh"), "-m", A + "run_matched_five_arm", "--stage", "environment",
                    "--output", ROOT / five], ((f"{five}/tensorflow_environment.json", None),)))
    s.append(whole(f"five-arm-run:{block}", (f"five-arm-env:{block}",),
                   py(A + "run_matched_five_arm", "--stage", "run", "--output", ROOT / five),
                   ((f"{five}/status.json", ("BLOCK_COMPLETE",)),), note="fresh OFF G50 (D) + 10 CAEQ"))
    s.append(whole(f"fullband-mrsnet:{block}", (f"five-arm-run:{block}",),
                   py(A + "run_matched_five_arm", "--stage", "freeze-reuse", "--output", ROOT / full,
                      "--primary-block", ROOT / five), ((f"{full}/launch.json", None),), gpu=False))
    s.append(whole(f"fullband-mrsnet-run:{block}", (f"fullband-mrsnet:{block}",),
                   py(A + "run_matched_five_arm", "--stage", "run-reuse", "--output", ROOT / full),
                   ((f"{full}/benchmark_completion.json", None),), note="10 CAEQ, reuses G50"))
    s.append(whole(f"paired-on:{block}", (f"fullband-mrsnet-run:{block}",),
                   py(A + "run_matched_paired_on_suite", "--stage", "freeze", "--output", ROOT / paired,
                      "--primary-block", ROOT / full), ((f"{paired}/launch.json", None),)))
    s.append(whole(f"paired-on-run:{block}", (f"paired-on:{block}",),
                   py(A + "run_matched_paired_on_suite", "--stage", "run", "--output", ROOT / paired),
                   ((f"{paired}/benchmark_completion.json", None),),
                   note="OFF and ON G50 (the OFF epoch-50 generator is the CycleGAN of all matched arms) + 6 CAEQ"))
  paired_all = tuple(f"paired-on-run:{b}" for b in BLOCKS)
  # Table 13 chain (OFF-guided ON and DIFF controls); second-quantifier FO/O and
  # fcnn-followup F/D are built from its RSH and H banks, so Table 1 depends on it.
  joint = f"{CG}/matched_joint_paired_on_20261106_v1"
  s.append(whole("joint-paired:freeze", paired_all, py(A + "run_matched_joint_paired_suite", "--stage", "freeze-all"),
                 ((f"{joint}/block03/launch.json", None),)))
  s.append(whole("joint-paired:queue", ("joint-paired:freeze",),
                 py(A + "run_matched_joint_paired_suite", "--stage", "queue"),
                 ((f"{joint}/block03/benchmark_completion.json", None),), note="3 joint G50 + CAEQ"))
  offdiff = f"{CG}/matched_joint_offdiff_pilot_20261109_v1"
  s.append(whole("joint-offdiff:freeze", ("joint-paired:queue",),
                 py(A + "run_matched_joint_offdiff_pilot", "--stage", "freeze"), ((f"{offdiff}/block01/launch.json", None),)))
  s.append(whole("joint-offdiff:queue", ("joint-offdiff:freeze",),
                 py(A + "run_matched_joint_offdiff_pilot", "--stage", "queue"),
                 ((f"{offdiff}/block01/benchmark_completion.json", None),)))
  pilot = f"{OG}/matched_off_guided_on_pilot_20261110_v1"
  s.append(whole("guided-pilot:freeze", ("joint-offdiff:queue",),
                 py(G + "run_matched_off_guided_on_pilot", "--stage", "freeze"), ((f"{pilot}/block01/launch.json", None),)))
  s.append(whole("guided-pilot:queue", ("guided-pilot:freeze",), py(G + "run_matched_off_guided_on_pilot", "--stage", "queue"),
                 ((f"{pilot}/block01/benchmark_completion.json", None),), note="1 G50 + CAEQ"))
  # Released protocol: Q2 on block01 only if pilot H beats P on Q1 (freeze-q2 refuses otherwise).
  tfw = [str(ROOT / "run-tfgpu.sh"), "-m", G + "run_matched_off_guided_on_tfgpu_worker"]
  s.append(whole("guided-pilot-q2:freeze", ("guided-pilot:queue",),
                 [*tfw, "--stage", "freeze-q2", "--output", ROOT / pilot / "block01"],
                 ((f"{pilot}/block01/q2_extension.json", None),), gpu=False,
                 note="data-dependent gate: H < P on block01 Q1"))
  s.append(whole("guided-pilot-q2:caeq", ("guided-pilot-q2:freeze",),
                 [*tfw, "--stage", "caeq", "--repeat", "2", "--output", ROOT / pilot / "block01"],
                 ((f"{pilot}/block01/CAEQ/Q2/H/completion.json", None),)))
  s.append(whole("guided-pilot-q2:evaluate", ("guided-pilot-q2:caeq",),
                 [*tfw, "--stage", "evaluate", "--repeat", "2", "--output", ROOT / pilot / "block01"],
                 ((f"{pilot}/block01/benchmark_completion.json", ("MATCHED_OFF_GUIDED_ON_Q1_Q2_BENCHMARK_COMPLETE",)),)))
  s.append(whole("guided-pilot-audit", ("guided-pilot-q2:evaluate",), py(G + "audit_matched_off_guided_on_pilot"),
                 ((f"{pilot}/independent_audit.json", ("MATCHED_OFF_GUIDED_ON_PILOT_INDEPENDENT_AUDIT_PASS",)),),
                 gpu=False))
  guided = f"{OG}/matched_off_guided_on_three_block_20261110_v1"
  s.append(whole("guided-H:freeze", ("guided-pilot-audit",),
                 py(G + "run_matched_off_guided_on_three_block", "--stage", "freeze"),
                 ((f"{guided}/block03/launch.json", None),)))
  s.append(whole("guided-H:queue", ("guided-H:freeze",), py(G + "run_matched_off_guided_on_three_block", "--stage", "queue"),
                 ((f"{guided}/three_block_summary.json", None),), note="blocks 2-3: 2 G50 + CAEQ"))
  s.append(whole("guided-H", ("guided-H:queue",), py(G + "audit_matched_off_guided_on_three_block"),
                 ((f"{guided}/independent_audit.json", ("MATCHED_OFF_GUIDED_ON_THREE_BLOCK_INDEPENDENT_AUDIT_PASS",)),),
                 gpu=False))
  diff_l = f"{OG}/matched_diff_preserving_on_pilot_20261110_v1"
  s.append(whole("diff-L-pilot:freeze", paired_all, py(G + "run_matched_diff_preserving_on_pilot", "--stage", "freeze"),
                 ((f"{diff_l}/block01/launch.json", None),)))
  s.append(whole("diff-L-pilot:run", ("diff-L-pilot:freeze",),
                 py(G + "run_matched_diff_preserving_on_pilot", "--stage", "run"),
                 ((f"{diff_l}/block01/benchmark_completion.json", None),)))
  s.append(whole("diff-L-pilot-audit", ("diff-L-pilot:run",),
                 py(G + "audit_matched_diff_preserving_on_pilot", "--output", ROOT / diff_l / "block01"),
                 ((f"{diff_l}/independent_audit.json", None),), gpu=False))
  dose = f"{OG}/matched_diff_residual_dose_20261110_v2"
  s.append(whole("dose-pilot:freeze", ("diff-L-pilot-audit",), py(G + "run_matched_diff_residual_dose", "--stage", "freeze"),
                 ((f"{dose}/block01/launch.json", None),)))
  s.append(whole("dose-pilot:run", ("dose-pilot:freeze",), py(G + "run_matched_diff_residual_dose", "--stage", "run"),
                 ((f"{dose}/block01/benchmark_completion.json", None),)))
  s.append(whole("dose-pilot-audit", ("dose-pilot:run",), py(G + "audit_matched_diff_residual_dose"),
                 ((f"{dose}/independent_audit.json", None),), gpu=False))
  # Blocks 02-03: the block01 runners on a source view of each block (run_matched_diff_three_block_workers).
  wrap = G + "run_matched_diff_three_block_workers"
  l3 = f"{OG}/matched_diff_preserving_on_three_block_20261111_v1/workers"
  d3 = f"{OG}/matched_diff_residual_dose_three_block_20261111_v1/workers"
  finals = []
  for block in ("block02", "block03"):
    chain = (("freeze-l", f"{l3}/{block}/block01/launch.json", True),  # the L freeze requires a CUDA device
             ("run-l", f"{l3}/{block}/block01/benchmark_completion.json", True),
             ("audit-l", f"{l3}/{block}/independent_audit.json", False),
             ("freeze-dose", f"{d3}/{block}/block01/launch.json", False),
             ("run-dose", f"{d3}/{block}/block01/benchmark_completion.json", True),
             ("audit-dose", f"{d3}/{block}/independent_audit.json", False))
    previous = ("dose-pilot-audit",)
    for stage, marker, gpu in chain:
      name = f"diff3:{block}:{stage}"
      s.append(whole(name, previous, py(wrap, "--stage", stage, "--block", block), ((marker, None),), gpu=gpu))
      previous = (name,)
    finals.append(previous[0])
  s.append(whole("diff-L-and-dose", (*finals, "guided-H"), py(G + "audit_matched_diff_residual_three_block"),
                 ((f"{OG}/matched_diff_residual_dose_three_block_20261111_v1/independent_three_block_audit.json", None),),
                 gpu=False))
  s += staged("rsh-seed-spread", ("diff-L-and-dose",), G + "run_rsh_quantifier_seed_spread",
              (("freeze", ("--stage", "freeze")), ("queue", ("--stage", "queue"))),
              ((f"{OG}/rsh_quantifier_seed_spread_20261114_v1/queue_status.json", ("COMPLETE",)),), "96 CAEQ")
  s.append(whole("rsh-audit", ("rsh-seed-spread:queue",), py(G + "audit_rsh_quantifier_seed_spread"),
                 ((f"{OG}/rsh_quantifier_seed_spread_20261114_v1/independent_audit.json", None),), gpu=False))
  fact = f"{CG}/roi_scale_paired_texture_factorial_20261115_v1"
  s += staged("factorial", paired_all, A + "run_roi_scale_paired_texture_factorial",
              (("freeze", ("--stage", "freeze")), ("export", ("--stage", "export")), ("queue", ("--stage", "queue"))),
              ((f"{fact}/queue_status.json", ("COMPLETE",)),), "42 CAEQ")
  s.append(whole("factorial-audit", ("factorial:queue",), py(A + "audit_roi_scale_paired_texture_factorial"),
                 ((f"{fact}/independent_audit.json", None),), gpu=False))
  s.append(whole("donor-free", ("factorial-audit",), py(A + "build_donor_free_roi_controls", "--stage", "all"),
                 ((f"{CG}/donor_free_roi_controls_20261116_v1/independent_audit.json", None),), gpu=False,
                 note="empirical factors come from the Paste bank: donor dependent"))
  seed = f"{CG}/roi_control_quantifier_seed_spread_20261116_v1"
  s += staged("seed-spread", ("donor-free",), A + "run_roi_control_quantifier_seed_spread",
              (("freeze", ("--stage", "freeze")), ("queue", ("--stage", "queue"))),
              ((f"{seed}/queue_status.json", ("COMPLETE",)),), "126 CAEQ")
  s.append(whole("seed-spread-audit", ("seed-spread:queue",), py(A + "audit_roi_control_quantifier_seed_spread"),
                 ((f"{seed}/independent_audit.json", None),), gpu=False))
  width = f"{CG}/roi_window_width_curve_20261117_v1"
  s += staged("width", ("seed-spread-audit",), A + "run_roi_window_width_curve",
              (("freeze", ("--stage", "freeze")), ("queue", ("--stage", "queue"))),
              ((f"{width}/queue_status.json", ("COMPLETE_PENDING_INDEPENDENT_AUDIT", "COMPLETE")),), "60 CAEQ")
  s.append(whole("width-audit", ("width:queue",), py(A + "audit_roi_window_width_curve", "--root", ROOT / width),
                 ((f"{width}/independent_audit.json", None),), gpu=False))
  single = ROOT / CG / "roi_single_window_width_20261119_v1"
  s += staged("single-window", ("width-audit",), A + "run_roi_single_window_width",
              (("freeze", ("freeze", single)), ("queue", ("queue", single))),
              ((f"{CG}/roi_single_window_width_20261119_v1/queue_status.json", ("COMPLETE",)),), "45 CAEQ")
  s.append(whole("factor-one-replay", ("width-audit",),
                 py(A + "run_phantom_factor_one_replay", "--output", ROOT / CG / "phantom_factor_one_replay_20261119_v2"),
                 ((f"{CG}/phantom_factor_one_replay_20261119_v2/independent_audit.json", None),),
                 note="90 evaluations, no fits"))
  second = f"{CG}/roi_second_quantifier_20261118_v1"
  s += fcnn_run("second-quantifier", A + "run_roi_second_quantifier", second, ("S", "DFScale", "FO", "O"),
                ("rsh-audit", "seed-spread-audit", "width-audit"), False)
  s.append(whole("second-quantifier-audit", ("second-quantifier:queue",),
                 py(A + "run_roi_second_quantifier", "--stage", "audit", "--root", ROOT / second),
                 ((f"{second}/independent_audit.json", None),), gpu=False))
  fullband = f"{CG}/fcnn_fullband_controls_20261118_v1"
  s += fcnn_run("fcnn-fullband", A + "run_fcnn_fullband_controls", fullband, ("FullPaste", "FullEmpirical"),
                ("second-quantifier-audit",), False)
  follow = f"{CG}/fcnn_midl_followup_20261124_v1"
  s += fcnn_run("fcnn-followup", A + "run_fcnn_followup", follow, ("Paste_e", "GAN_e", "F", "D"),
                ("fcnn-fullband:queue", "guided-H", "donor-free"), False,
                final=((f"{follow}/queue_status.json", ("FITS_VERIFIED",)),))
  s.append(whole("fcnn-followup-replay", ("fcnn-followup:queue",),
                 py(A + "run_fcnn_followup", "--stage", "replay", "--root", ROOT / follow),
                 ((f"{follow}/replay_status.json", ("COMPLETE",)),), note="45 fixed-checkpoint evaluations"))
  s.append(whole("fcnn-followup-bootstrap", ("fcnn-followup-replay", "factor-one-replay"),
                 py(A + "bootstrap_fcnn_followup", "--stage", "final", "--root", ROOT / follow,
                    "--index-draws", ROOT / "outputs/analysis/released_index_draws/bootstrap_draws.npz"),
                 ((f"{follow}/analysis/final/receipt.json", ("COMPLETE",)),), gpu=False))
  matched = ROOT / CG / "caeq_midl_matched_scaling_20261125_v1"
  s += staged("caeq-matched", ("fcnn-followup-bootstrap", "width-audit"), A + "run_caeq_matched_scaling",
              (("freeze", ("freeze", "--root", matched)), ("queue", ("queue", "--root", matched))),
              ((f"{CG}/caeq_midl_matched_scaling_20261125_v1/queue_status.json", ("COMPLETE",)),), "30 CAEQ")
  boot = "outputs/analysis/midl_phantom_experiment_bootstrap_20261127/v1"
  s.append(whole("experiment-bootstrap", ("caeq-matched:queue",), py(A + "bootstrap_phantom_experiments", "--output", ROOT / boot, "--without-historical"),
                 ((f"{boot}/receipt.json", ("COMPLETE",)),), gpu=False))
  s.append(whole("scaling-factorial", ("fcnn-followup-replay",),
                 py(A + "replay_fcnn_scaling_factorial", "--output", ROOT / "outputs/analysis/midl_fcnn_scaling_factorial_20261127/v3"),
                 (("outputs/analysis/midl_fcnn_scaling_factorial_20261127/v3/receipt.json", None),),
                 note="45 fixed-checkpoint evaluations"))
  regional = f"{CG}/fcnn_matched_regional_controls_20261127_v2"
  s += fcnn_run("fcnn-regional", A + "run_fcnn_matched_regional_controls", regional,
                ("Texture_only", "Outer_only", "Synthetic_outer"), ("experiment-bootstrap",), True)
  s.append(whole("cyclegan-vs-gaussian", ("fcnn-regional:queue",),
                 py(A + "compare_fcnn_cyclegan_gaussian", "--output", ROOT / "outputs/analysis/fcnn_cyclegan_vs_gaussian_20261128/v1"),
                 (("outputs/analysis/fcnn_cyclegan_vs_gaussian_20261128/v1/receipt.json", None),), gpu=False))
  s.append(whole("roi-scale-audit", ("donor-free",), py(A + "audit_roi_scale_sources", "--stage", "all"),
                 (("outputs/analysis/roi_scale_audit_20261116_v1/completion.json", None),), gpu=False))
  # New runs a and d.
  s += caeq_cells("caeq-regional", A + "run_caeq_matched_regional_controls",
                  f"{CG}/caeq_matched_regional_controls_20261130_v1", ("Synthetic_outer", "Texture_only"),
                  ("fcnn-regional:queue", "caeq-matched:queue"), freeze_args=("--texture-only",))
  s += caeq_cells("caeq-roi", A + "run_caeq_roi_augmentation", f"{CG}/caeq_roi_augmentation_20261130_v1",
                  ("Paste_ROI",), ("caeq-matched:queue", "fcnn-fullband:queue", "experiment-bootstrap"))
  # Runs b and c (not written): FCNN SIM_e as in fcnn-fullband FullEmpirical (Table 1 design: same architecture,
  # loss, epoch cap, five matched seeds, empirical full-band divisor, official phantom evaluation), trained on
  # b) a 10000-row subsample of the 1.0::0.5::10 Hz 100k set, c) the 2.0 Hz 100000-1 set; needs the
  # width-curve FULL bank construction for those rows and a block 80/20 split of them (split seed rule).
  s.append(whole("fcnn-linewidth", ("fcnn-regional:queue",), None, (), note="MISSING: runner b not written"))
  s.append(whole("fcnn-100k", ("fcnn-regional:queue",), None, (), note="MISSING: runner c not written"))
  return s
