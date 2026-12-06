# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Render the manuscript figures from existing phantom benchmark outputs.

Run from the repository root with .venv/bin/python. No training or inference.
All marks are training-run means over five fitted fold models. Export pairs
do not imply matched quantifier initializations or independent phantom sets.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


METS = ("Cr", "GABA", "Gln", "Glu", "NAA")
ENDPOINTS = ("four_met",) + METS
GROUPS = {
    "SIM": ("Simulation (1 run)", [1], "#777777"),
    "paste": ("Empirical paste (3)", [135, 136, 137], "#0072B2"),
    "weak_D": ("GAN: weak D (3)", [9, 55, 56], "#B35A00"),
    "reverse_off": ("GAN: reverse off (4)", [166, 167, 168, 169], "#B35A00"),
    "modified_D": ("GAN: modified D (3)", [148, 149, 150], "#B35A00"),
}
PAIRS = [(167, 177, "Screening"), (166, 183, "Follow-up 1"),
         (168, 184, "Follow-up 2"), (169, 185, "Follow-up 3")]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--provenance", type=Path, default=Path(
      "outputs/manuscript/component_rewrite_20260913/numeric_provenance.json"))
  parser.add_argument("--outdir", type=Path, default=Path(
      "outputs/manuscript/prose_revision_20260913/figures"))
  parser.add_argument("--style-kernel", type=Path,
                      default=Path(__file__).resolve().with_name("figure_style.py"))
  parser.add_argument("--returned-provenance", type=Path,
                      help="Independently audited returned results; adds historical comparator groups and Fig. S1.")
  parser.add_argument("--five-met-audit", type=Path,
                      help="Verified official five-target audit; enables derived five-met figures without changing legacy defaults.")
  args = parser.parse_args()
  aggregate = "five_met" if args.five_met_audit else "four_met"
  aggregate_title = "5-met" if args.five_met_audit else "4-met"
  ENDPOINTS = (aggregate,) + METS
  five_audit = json.loads(args.five_met_audit.read_text()) if args.five_met_audit else None
  if five_audit:
    assert five_audit["status"] == "PASS_OFFICIAL_FIVE_TARGET_RECOMPUTATION"
    for filename, digest in five_audit["source_sha256"].items():
      assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == digest, filename
  args.outdir.mkdir(parents=True, exist_ok=True)
  spec = importlib.util.spec_from_file_location("figure_style", args.style_kernel)
  style = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(style)
  style.apply_figure_style(font="DejaVu Sans", sizes=(8, 7, 6))
  matplotlib.rcParams.update({"svg.fonttype": "none", "savefig.bbox": None})
  provenance = json.loads(args.provenance.read_text())
  root = Path(provenance["source_root"])
  raw_rows, run_means, file_hashes = [], {}, {}
  reference_truth = None
  all_runs = sorted({r for _, runs, _ in GROUPS.values() for r in runs} |
                    {r for a, b, _ in PAIRS for r in (a, b)})
  for run in all_runs:
    fold_values = []
    for fold in range(5):
      path = root / f"KFold_5-{run}/fold-{fold}/benchmark_all_max_concentration_errors.json"
      payload = path.read_bytes()
      data = json.loads(payload)
      file_hashes[str(path)] = hashlib.sha256(payload).hexdigest()
      truth = np.asarray(data["true"])
      assert truth.shape == (144, 5), (path, truth.shape)
      if reference_truth is None:
        reference_truth = truth
      # Same concentration arrays do not establish independent sample identity.
      np.testing.assert_array_equal(truth, reference_truth)
      values = {m: float(data[m]["abserror"]["mean"]) for m in METS}
      values[aggregate] = float(np.mean([values[m] for m in (METS if five_audit else METS[:4])]))
      fold_values.append(values)
      raw_rows.append({"run": run, "fold": fold, "file": str(path), **values})
    run_means[run] = {m: float(np.mean([v[m] for v in fold_values])) for m in ENDPOINTS}
  for group, (_, runs, _) in GROUPS.items():
    for run in runs:
      for m in ENDPOINTS:
        np.testing.assert_allclose(run_means[run][m],
            (float(np.mean([provenance["summary"][group]["per_run"][str(run)][v] for v in METS])) if m == "five_met" else provenance["summary"][group]["per_run"][str(run)][m]), rtol=0, atol=1e-12)
  deltas = [{"source_run": a, "replacement_run": b, "stage": stage,
             **{m: run_means[b][m] - run_means[a][m] for m in ENDPOINTS}}
            for a, b, stage in PAIRS]
  assert all(d["Glu"] < 0 for d in deltas)
  assert sum(d["Cr"] > 0 for d in deltas) == 3
  assert sum(d["GABA"] > 0 for d in deltas) == 3
  if not five_audit:
    assert sum(d[aggregate] > 0 for d in deltas) == 2

  groups = dict(GROUPS)
  returned = None
  if args.returned_provenance:
    returned = json.loads(args.returned_provenance.read_text())
    groups = {k: ("A " + label, runs, color) for k, (label, runs, color) in groups.items()}
    groups.update({"phase_baseline": ("B Simulation (1)", [1000], "#777777"),
                   "envelope": ("B Envelope (3)", [1005, 1006, 1007], "#009E73"),
                   "nuisance_baseline": ("C Simulation (3)", [1029, 1030, 1031], "#777777"),
                   "physics": ("C Physics (3)", [1035, 1036, 1037], "#009E73")})
    for run, values in returned["run_means"].items():
      assert int(run) not in run_means
      run_means[int(run)] = dict(values)
      if five_audit:
        run_means[int(run)][aggregate] = five_audit["run_means"][str(run)][aggregate]
    for row in returned["rows"]:
      new_row = {**row, "file": str(Path(returned["package_root"]) / row["file"])}
      if five_audit:
        new_row[aggregate] = float(np.mean([row[m] for m in METS]))
      raw_rows.append(new_row)

  with (args.outdir / "source_data.csv").open("w", newline="") as stream:
    fields = ["figure", "section", "level", "method", "run", "paired_run",
              "fold", "endpoint", "value", "source_file"]
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for group, (_, runs, _) in groups.items():
      for row in raw_rows:
        if row["run"] in runs:
          for m in ENDPOINTS:
            writer.writerow(dict(figure=2, section="Results 3.1", level="fold",
                method=group, run=row["run"], fold=row["fold"], endpoint=m,
                value=row[m], source_file=row["file"]))
      for run in runs:
        for m in ENDPOINTS:
          writer.writerow(dict(figure=2, section="Results 3.1", level="run_mean",
              method=group, run=run, endpoint=m, value=run_means[run][m]))
    pair_runs = {r for a, b, _ in PAIRS for r in (a, b)}
    for row in raw_rows:
      if row["run"] in pair_runs:
        for m in ENDPOINTS:
          writer.writerow(dict(figure=3, section="Results 3.2", level="fold",
              method="local_replacement", run=row["run"], fold=row["fold"],
              endpoint=m, value=row[m], source_file=row["file"]))
    for delta in deltas:
      for m in ENDPOINTS:
        writer.writerow(dict(figure=3, section="Results 3.2", level="run_mean_delta",
            method=delta["stage"], run=delta["replacement_run"],
            paired_run=delta["source_run"], endpoint=m, value=delta[m]))

  qa = {}

  def export(fig, axes, name):
    if five_audit:
      if name not in {"figure2_training_comparisons", "figure3_component_controls",
                      "figure4_nonroi_sampler_comparison", "figure5_local_roi_sensitivity",
                      "figure6_diagnostics", "figureS1_phase_conditions", "figureS2_robustness",
                      "figureS3_three_corner", "figure5_cfm_funnel"}:
        plt.close(fig)
        return
      # Recompute limits from every data artist, including per-metabolite regressions.
      for ax in axes:
        if name == "figure5_local_roi_sensitivity" and ax is axes[0]:
          continue
        if ax.images or name in {"figure2_training_comparisons", "figureS1_phase_conditions"}:
          continue
        if name == "figureS3_three_corner" and ax is axes[2]:
          vals = list(predicted.values()) + list(obs.values())
          lo, hi = min(vals) - .012, max(vals) + .016
          ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
          ax.plot([lo,hi],[lo,hi],color="#aaaaaa",lw=.7,ls="--")
          continue
        ax.relim()
        for coll in ax.collections:
          ax.update_datalim(coll.get_datalim(ax.transData))
        # Categorical coordinates stay fixed; only metric axes are autoscaled.
        if name in {"figure2_training_comparisons", "figureS1_phase_conditions", "figure3_component_controls", "figure5_cfm_funnel", "figure4_nonroi_sampler_comparison", "figure5_local_roi_sensitivity"}:
          horizontal = (name in {"figure2_training_comparisons", "figureS1_phase_conditions", "figure3_component_controls"}
                        or name == "figure5_cfm_funnel" and ax in [axes[0],axes[2]]
                        or name == "figure4_nonroi_sampler_comparison" and ax is axes[0]
                        or name == "figure5_local_roi_sensitivity" and ax in axes[2:])
        else:
          horizontal = False
        if horizontal:
          ax.autoscale(enable=True, axis="x", tight=False); ax.margins(x=.12)
          lo, hi = ax.get_xlim()
          ax.set_xticks([v for v in MaxNLocator(3).tick_values(lo,hi) if lo <= v <= hi]); ax.set_xlim(lo,hi)
        elif name not in {"figure6_diagnostics"} or ax in [axes[1],axes[3]]:
          ax.autoscale(enable=True, axis="y", tight=False); ax.margins(y=.15)
          lo, hi = ax.get_ylim()
          ax.set_yticks([v for v in MaxNLocator(3).tick_values(lo,hi) if lo <= v <= hi]); ax.set_ylim(lo,hi)
      matplotlib.rcParams["pdf.fonttype"] = 42
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    outside = []
    for text in fig.findobj(match=Text):
      if not text.get_visible() or not text.get_text().strip():
        continue
      box = text.get_window_extent(renderer)
      # Ignore disabled tick labels and degenerate invisible artist boxes.
      if box.width < 1 or box.height < 1:
        continue
      if not (box.x0 >= 0 and box.y0 >= 0 and
              box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height):
        outside.append(text.get_text())
      texts.append((text.get_text(), box))
    collisions = []
    for i, (a, box_a) in enumerate(texts):
      for b, box_b in texts[i + 1:]:
        # Positive interior overlap; adjacent text is allowed.
        overlap = matplotlib.transforms.Bbox.intersection(box_a, box_b)
        if overlap is not None and overlap.width > 1 and overlap.height > 1:
          collisions.append([a, b])
    qa[name] = {"outside_text": outside, "text_collisions": collisions,
                "size_mm": (fig.get_size_inches() * 25.4).tolist(),
                "panel_count": len(axes)}
    assert not outside and not collisions, qa[name]
    for ext in ("pdf", "svg", "png"):
      fig.savefig(args.outdir / f"{name}.{ext}", dpi=300)
    for text in fig.texts:
      text.set_visible(False)
    for i, ax in enumerate(axes):
      box = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
      for other in axes:
        other.set_visible(other is ax)
      fig.savefig(args.outdir / f"{name}_panel_{chr(97+i)}.png",
                  bbox_inches=box.expanded(1.04, 1.10), dpi=300)
      for other in axes:
        other.set_visible(True)
    plt.close(fig)

  fig, axes = plt.subplots(2, 3, figsize=(178 / 25.4, (154 if returned else 114) / 25.4))
  fig.subplots_adjust(left=.21, right=.98, bottom=.15, top=.85, wspace=.24, hspace=.48)
  fig.text(.21, .957, "Historical training comparisons", fontsize=9, weight="bold")
  fig.text(.21, .912, "Each point: one training run, averaged over five fitted fold models", fontsize=7)
  labels = [v[0] for v in groups.values()]
  for panel, (ax, met) in enumerate(zip(axes.flat, (aggregate, "GABA", "Cr", "Gln", "Glu", "NAA"))):
    for y, (group, (_, runs, color)) in enumerate(groups.items()):
      offsets = np.linspace(-.28, .28, len(runs)) if len(runs) > 1 else [0]
      ax.scatter([run_means[r][met] for r in runs], y + np.asarray(offsets),
                 s=12, marker="s" if len(runs) == 1 else "o",
                 facecolors="none" if len(runs) == 1 else color,
                 edgecolors=color, linewidths=.7, zorder=3)
    ax.set(yticks=range(len(groups)), ylim=(len(groups)-.5, -.55), xlim=(0, .25), xticks=(0, .1, .2))
    if returned:
      for boundary in [4.5, 6.5]:
        ax.axhline(boundary, color="#aaaaaa", lw=.5, linestyle="--", zorder=0)
    ax.set_yticklabels(labels if panel % 3 == 0 else [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e4e4e4", lw=.5, zorder=0)
    ax.set_title(f"{chr(97+panel)}   {aggregate_title + ' mean' if met == aggregate else met}", pad=8)
  fig.text(.595, .07, "Mean absolute error in relative concentration (lower is better)", ha="center", fontsize=8)
  footnote = ("A: paste / GAN; B: envelope; C: physics. Historical families; baselines shown separately."
              if returned else "Historical batches differ; the simulation baseline has one training run.")
  fig.text(.595, .025, footnote, ha="center", fontsize=7, color="#555555")
  export(fig, list(axes.flat), "figure2_training_comparisons")

  fig = plt.figure(figsize=(178 / 25.4, 149 / 25.4))
  grid = fig.add_gridspec(3, 3, height_ratios=(.57, 1, 1), left=.18, right=.97,
                         bottom=.13, top=.86, wspace=.27, hspace=.73)
  mask = fig.add_subplot(grid[0, :])
  fig.text(.18, .96, "Local replacement outside protected regions", fontsize=9, weight="bold")
  fig.text(.18, .921, "One screening export and three follow-up exports; same phantom benchmark", fontsize=7)
  for lo, hi in [(3.65, 3.95), (2.85, 3.35), (1.80, 2.55)]:
    mask.axvspan(lo, hi, ymin=.1, ymax=.6, color="#bfbfbf", lw=0)
  mask.axvspan(3.35, 3.65, ymin=.1, ymax=.6, color="#0072B2", lw=0)
  mask.set(xlim=(4.5, 1), ylim=(0, 1), yticks=[], xticks=[4.5, 3.95, 3.65, 3.35, 2.85, 2.55, 1.8, 1])
  mask.set_xticklabels(["4.50", "3.95", "3.65", "3.35", "2.85", "2.55", "1.80", "1.00"])
  mask.set_title("a   Protected regions (grey) and replaced segment (blue)", pad=5)
  mask.set_xlabel("Chemical shift (ppm)", fontsize=7, labelpad=3)
  mask.spines["left"].set_visible(False)
  axes = [mask]
  max_delta = max(abs(d[m]) for d in deltas for m in ENDPOINTS)
  assert max_delta < .05, max_delta
  for panel, met in enumerate(("Glu", "Cr", "GABA", "Gln", "NAA", aggregate)):
    ax = fig.add_subplot(grid[1+panel//3, panel % 3])
    axes.append(ax)
    for y, delta in enumerate(deltas):
      ax.scatter(delta[met], y, s=24, facecolors="none" if y == 0 else "#0072B2",
                 edgecolors="#0072B2", linewidths=.8, zorder=3)
    ax.axvline(0, color="#777777", lw=.7, zorder=1)
    ax.set(yticks=range(4), ylim=(3.55, -.55), xlim=(-.05, .05), xticks=[-.04, 0, .04])
    ax.set_xticklabels(["−0.04", "0", "+0.04"])
    ax.set_yticklabels([d["stage"] for d in deltas] if panel % 3 == 0 else [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(f"{chr(98+panel)}   {aggregate_title + ' mean' if met == aggregate else met}", pad=7)
  fig.text(.575, .059, "Δ MAE (replacement − original); negative values indicate lower error", ha="center", fontsize=8)
  fig.text(.575, .022, "Pairing is by source export; quantifier initializations are not matched.", ha="center", fontsize=7, color="#555555")
  export(fig, axes, "figure3_local_replacement")
  if returned:
    phase_groups = [("Simulation (1 run)", [1000]), ("Envelope only (3)", [1005, 1006, 1007]),
                    ("OFF phase (4)", [1001, 1002, 1003, 1004]),
                    ("Shared phase + ON env. (3)", [1008, 1009, 1010])]
    fig, axes = plt.subplots(2, 3, figsize=(178 / 25.4, 114 / 25.4))
    fig.subplots_adjust(left=.27, right=.98, bottom=.15, top=.85, wspace=.24, hspace=.48)
    fig.text(.27, .957, "Envelope and phase-containing conditions", fontsize=9, weight="bold")
    fig.text(.27, .912, "One point per run; each run averages five fitted fold models", fontsize=7)
    for panel, (ax, met) in enumerate(zip(axes.flat, (aggregate, "GABA", "Cr", "Gln", "Glu", "NAA"))):
      for y, (_, runs) in enumerate(phase_groups):
        offset = np.linspace(-.23, .23, len(runs)) if len(runs)>1 else [0]
        color = "#777777" if y==0 else "#009E73" if y==1 else "#B35A00"
        ax.scatter([run_means[r][met] for r in runs], y+np.asarray(offset), s=12,
                   marker="s" if y==0 else "o", facecolors="none" if y==0 else color,
                   edgecolors=color, linewidths=.7, zorder=3)
      ax.set(yticks=range(4), ylim=(3.5, -.55), xlim=(0, .31), xticks=(0,.1,.2,.3))
      ax.set_yticklabels([g[0] for g in phase_groups] if panel%3==0 else [])
      ax.tick_params(axis="y", length=0)
      ax.spines["left"].set_visible(False)
      ax.grid(axis="x", color="#e4e4e4", lw=.5, zorder=0)
      ax.set_title(f"{chr(97+panel)}   {aggregate_title + ' mean' if met == aggregate else met}", pad=8)
    fig.text(.625, .07, "Mean absolute error in relative concentration", ha="center", fontsize=8)
    fig.text(.625, .025, "Shared phase also changes the ON envelope; historical run-to-export links remain incomplete.", ha="center", fontsize=6, color="#555555")
    export(fig, list(axes.flat), "figureS1_phase_conditions")
    with (args.outdir / "phase_source_data.csv").open("w", newline="") as stream:
      writer = csv.DictWriter(stream, fieldnames=["arm", "run", "fold", "endpoint", "value", "source_file"])
      writer.writeheader()
      for arm, runs in phase_groups:
        for row in raw_rows:
          if row["run"] in runs:
            for met in ENDPOINTS:
              writer.writerow(dict(arm=arm, run=row["run"], fold=row["fold"],
                                   endpoint=met, value=row[met], source_file=row["file"]))

  # Extended result figures.  These panels are deliberately descriptive:
  # points are training-run means, while single-run robustness pilots retain
  # their within-run fold SD only where it is explicitly labelled as such.
  extended_rows = []

  def add_source(figure, panel, condition, endpoint, value, *, run="", spread="",
                 spread_type="", n="", source=""):
    extended_rows.append(dict(figure=figure, panel=panel, condition=condition,
                              endpoint=endpoint, value=value, run=run,
                              spread=spread, spread_type=spread_type, n=n,
                              source=source))

  def ensure_run(run):
    if run in run_means:
      return run_means[run]
    if five_audit:
      run_means[run] = dict(five_audit["run_means"][str(run)])
      raw_rows.extend(x for x in five_audit["fold_rows"] if x["run"] == run)
      return run_means[run]
    fold_values = []
    for fold in range(5):
      path = root / f"KFold_5-{run}/fold-{fold}/benchmark_all_max_concentration_errors.json"
      data = json.loads(path.read_text())
      values = {m: float(data[m]["abserror"]["mean"]) for m in METS}
      values[aggregate] = float(np.mean([values[m] for m in (METS if five_audit else METS[:4])]))
      fold_values.append(values)
      raw_rows.append({"run": run, "fold": fold, "file": str(path), **values})
    run_means[run] = {m: float(np.mean([v[m] for v in fold_values])) for m in ENDPOINTS}
    run_means[run]["fold_sd"] = float(np.std([v[aggregate] for v in fold_values], ddof=1))
    return run_means[run]

  def panel_label(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", pad=7)

  # Figure 1: study-design schematic.
  fig, ax = plt.subplots(figsize=(178 / 25.4, 86 / 25.4))
  fig.subplots_adjust(left=.03, right=.98, bottom=.08, top=.88)
  ax.set_xlim(0, 12); ax.set_ylim(0, 4); ax.axis("off")
  fig.text(.03, .96, "Protected-ROI augmentation is selected before final evaluation",
           fontsize=9, weight="bold")
  cols = {"sim": "#E7E7E7", "real": "#DDECE4", "model": "#DCE7F3",
          "select": "#F7E5D8", "test": "#F3DEDE"}
  boxes = [
      (.25, 2.55, 2.0, .9, "Simulated spectra\n10,000 labelled rows", "sim"),
      (.25, .65, 2.0, .9, "Empirical donors\naugmentation only", "real"),
      (3.05, 1.60, 2.25, .9, "Protected ROI +\nnon-ROI sampler", "model"),
      (6.05, 1.60, 2.0, .9, "Train MRSNet\nwith inherited labels", "model"),
      (9.00, 2.55, 2.45, .9, "Selection set\n34 acquisitions", "select"),
      (9.00, .65, 2.45, .9, "Final benchmark\n144 acquisitions", "test"),
  ]
  for x, y, w, h, label, kind in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.03,rounding_size=.06",
                                fc=cols[kind], ec="#666666", lw=.8))
    ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=7)
  arrows = [((2.25,3.0),(3.05,2.25)), ((2.25,1.1),(3.05,1.95)),
            ((5.30,2.05),(6.05,2.05)), ((8.05,2.05),(9.00,3.0)),
            ((10.22,2.55),(10.22,1.55))]
  for a,b in arrows:
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=8,
                                 lw=.8,color="#666666",connectionstyle="arc3,rad=0"))
  ax.text(10.48, 2.04, "freeze\nconfiguration", fontsize=6, va="center", color="#555555")
  ax.text(.25, 3.70, "a   Data roles", fontsize=8, weight="bold")
  ax.text(3.05, 2.75, "b   Augmentation", fontsize=8, weight="bold")
  ax.text(6.05, 2.75, "c   Downstream test", fontsize=8, weight="bold")
  export(fig, [ax], "figure1_workflow")

  # Figure 3: component controls under the current protected-ROI strategy.
  component_main = [
      ("Simulation only", .1690, .0034, "neutral"),
      ("ROI texture only", .1877, .0027, "harm"),
      ("Fixed mean only", .1915, .0015, "harm"),
      ("Generator non-ROI only", .1531, .0009, "gain"),
      ("Texture + fixed mean", .1771, .0023, "harm"),
      ("Generator + empirical texture", .1487, .0021, "gain"),
  ]
  if five_audit:
    component_main = [(label, five_audit["component_groups"][label]["mean"],
                       five_audit["component_groups"][label]["sample_sd"], kind)
                      for label, _, _, kind in component_main]
  component_colors = {"neutral": "#777777", "harm": "#C96144", "gain": "#5185C0"}
  fig, ax = plt.subplots(figsize=(178 / 25.4, 78 / 25.4))
  fig.subplots_adjust(left=.33, right=.97, bottom=.22, top=.79)
  fig.text(.03, .95,
           "Historical component controls under differing training noise" if five_audit else "Sample-dependent non-ROI output carries the observed component benefit",
           fontsize=9, weight="bold")
  y = np.arange(len(component_main))
  for iy, (_, mean, sd, kind) in enumerate(component_main):
    ax.errorbar(mean, iy, xerr=sd, fmt="none",
                ecolor=component_colors[kind], elinewidth=.9, capsize=2)
  ax.scatter([x[1] for x in component_main], y, s=24,
             c=[component_colors[x[3]] for x in component_main], zorder=3)
  ax.set(yticks=y, yticklabels=[x[0] for x in component_main],
         ylim=(len(y)-.5, -.5), xlim=(.14, .20),
         xticks=[.14, .16, .18, .20])
  ax.tick_params(axis="y", length=0)
  ax.spines["left"].set_visible(False)
  ax.grid(axis="x", color="#e5e5e5", lw=.5)
  ax.set_xlabel(f"{aggregate_title} mean absolute error (lower is better)")
  for label, mean, sd, _ in component_main:
    add_source(3, "a", label, aggregate, mean, spread=sd,
               spread_type="sample SD (ddof=1) across 3 run means" if five_audit else "SD across 3 run means", n=3,
               source="experiments/DASHBOARD.md")
  fig.text(.33, .07,
           "Means ± sample SD across three training runs." if five_audit else "Points are means; error bars are SD across three training runs.",
           fontsize=6, color="#555555")
  export(fig, [ax], "figure3_component_controls")

  if returned:
    sampler_groups = [
        ("Empirical paste", [135, 136, 137], "#0072B2"),
        ("CycleGAN: weak D", [9, 55, 56], "#B35A00"),
        ("CycleGAN: reverse off", [166, 167, 168, 169], "#D47F32"),
        ("CycleGAN: modified D", [148, 149, 150], "#E2A15F"),
        ("ROI-locked CFM", [1050, 1051, 1052], "#8281B9"),
        ("ROI-locked real residual", [1056, 1057, 1058], "#55966B"),
    ]
    for _, runs, _ in sampler_groups:
      for run in runs:
        ensure_run(run)
    fig = plt.figure(figsize=(178 / 25.4, 100 / 25.4))
    gs = fig.add_gridspec(1, 2, left=.34, right=.98, bottom=.27, top=.81,
                          wspace=.48, width_ratios=(1.0, 1.30))
    fig.text(.03, .95,
             "Historical non-ROI samplers and metabolite trade-offs" if five_audit else "Distinct non-ROI samplers enter a similar aggregate range",
             fontsize=9, weight="bold")
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    for iy, (label, runs, color) in enumerate(sampler_groups):
      values = [run_means[r][aggregate] for r in runs]
      offsets = np.linspace(-.18, .18, len(runs))
      axa.scatter(values, iy + offsets, s=19, color=color, zorder=3)
      axa.plot([np.mean(values)-.004, np.mean(values)+.004], [iy, iy],
               color="#222222", lw=1.0, zorder=4)
      for run, value in zip(runs, values):
        add_source(4, "a", label, aggregate, value, run=run,
                   spread_type="run mean over five fitted folds",
                   n=len(runs), source="numeric provenance")
    axa.set(yticks=np.arange(len(sampler_groups)),
            yticklabels=[x[0] for x in sampler_groups],
            ylim=(len(sampler_groups)-.5, -.5), xlim=(.125, .17),
            xticks=[.13, .14, .15, .16, .17])
    axa.tick_params(axis="y", length=0)
    axa.spines["left"].set_visible(False)
    axa.grid(axis="x", color="#e5e5e5", lw=.5)
    axa.set_xlabel(f"{aggregate_title} mean absolute error")
    panel_label(axa, "a", "Aggregate range")

    profile_mets = ("Cr", "GABA", "Gln", "Glu", "NAA")
    xx = np.arange(len(profile_mets))
    for label, runs, color in sampler_groups:
      values = [np.mean([run_means[r][m] for r in runs])
                for m in profile_mets]
      axb.plot(xx, values, marker="o", ms=3, lw=.9,
               color=color, label=label)
      for met, value in zip(profile_mets, values):
        add_source(4, "b", label, met, value, n=len(runs),
                   source="numeric provenance")
    axb.set_xticks(xx, labels=profile_mets)
    axb.set_ylim(.03, .20)
    axb.set_yticks([.05, .10, .15, .20])
    axb.grid(axis="y", color="#e5e5e5", lw=.5)
    axb.set_ylabel("Mean absolute error")
    panel_label(axb, "b", "Metabolite profiles remain distinct")
    axb.legend(fontsize=5.2, ncol=2, loc="upper center",
               bbox_to_anchor=(.5, -.24), handlelength=1.4,
               columnspacing=.9)
    export(fig, [axa, axb], "figure4_nonroi_sampler_comparison")

    matched_main = [("Empirical high-pass", .1487, .0021),
                    ("Dose-matched white", .1485, .0031),
                    ("PSD-matched noise", .2112, .0071)]
    if five_audit:
      matched_main = [(label, five_audit["texture_groups"][label]["mean"],
                       five_audit["texture_groups"][label]["sample_sd"])
                      for label, _, _ in matched_main]
    boundary = [
        ("3.92 ppm edge", 129),
        ("3.95 ppm manual", 125),
        ("3.98 ppm shifted", 130),
        ("3.98 ppm wide", 128),
        ("FWHM rule", 134),
    ]
    for _, run in boundary:
      ensure_run(run)
    fig = plt.figure(figsize=(178 / 25.4, 116 / 25.4))
    gs = fig.add_gridspec(2, 2, left=.13, right=.98, bottom=.14, top=.84,
                          hspace=.58, wspace=.43)
    fig.text(.03, .96,
             "Historical local-replacement and ROI-texture checks" if five_audit else "Non-ROI context is functional while ROI treatment remains sensitive",
             fontsize=9, weight="bold")
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc, axd = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for lo, hi in [(3.65, 3.95), (2.85, 3.35), (1.80, 2.55)]:
      axa.axvspan(lo, hi, ymin=.18, ymax=.68, color="#bfbfbf", lw=0)
    axa.axvspan(3.35, 3.65, ymin=.18, ymax=.68, color="#0072B2", lw=0)
    axa.set(xlim=(4.5, 1), ylim=(0, 1), yticks=[],
            xticks=[4.5, 3.95, 3.65, 3.35, 2.85, 2.55, 1.8, 1])
    axa.set_xticklabels(["4.5", "3.95", "3.65", "3.35",
                         "2.85", "2.55", "1.8", "1.0"])
    axa.set_xlabel("Chemical shift (ppm)")
    axa.spines["left"].set_visible(False)
    panel_label(axa, "a", "Protected ROI and replaced segment")

    delta_mets = ("Glu", "Cr", "GABA", "Gln", "NAA", aggregate)
    matrix = np.asarray([[d[m] for m in delta_mets] for d in deltas])
    axb.imshow(matrix, cmap="RdBu_r", vmin=-.04, vmax=.04, aspect="auto")
    axb.set_xticks(np.arange(len(delta_mets)),
                   labels=["Glu", "Cr", "GABA", "Gln", "NAA", f"{aggregate_title}"])
    axb.set_yticks(np.arange(len(deltas)),
                   labels=[d["stage"] for d in deltas])
    axb.tick_params(length=0)
    for i in range(matrix.shape[0]):
      for j in range(matrix.shape[1]):
        axb.text(j, i, f"{matrix[i,j]:+.03f}" if five_audit else f"{matrix[i,j]:+.02f}",
                 ha="center", va="center", fontsize=5.2,
                 color="white" if five_audit and abs(matrix[i,j]) > .025 else "black")
        add_source(5, "b", deltas[i]["stage"], delta_mets[j],
                   matrix[i,j], run=deltas[i]["replacement_run"],
                   source="paired export comparison")
    panel_label(axb, "b", "Replacement changes metabolite errors")

    yy = np.arange(len(matched_main))
    axc.errorbar([x[1] for x in matched_main], yy,
                 xerr=[x[2] for x in matched_main], fmt="none",
                 ecolor="#777777", elinewidth=.8, capsize=2)
    axc.scatter([x[1] for x in matched_main], yy, s=21,
                c=["#5185C0", "#8EA9D4", "#C96144"], zorder=3)
    axc.set(yticks=yy, yticklabels=[x[0] for x in matched_main],
            ylim=(2.5, -.5), xlim=(.135, .225),
            xticks=[.14, .18, .22])
    axc.tick_params(axis="y", length=0)
    axc.spines["left"].set_visible(False)
    axc.grid(axis="x", color="#e5e5e5", lw=.5)
    axc.set_xlabel(f"{aggregate_title} mean absolute error")
    panel_label(axc, "c", "Simple ROI texture controls")
    for label, mean, sd in matched_main:
      add_source(5, "c", label, aggregate, mean, spread=sd,
                 spread_type="sample SD (ddof=1) across 3 run means" if five_audit else "SD across 3 run means", n=3,
                 source="experiments/DASHBOARD.md")

    vals = [run_means[r][aggregate] for _, r in boundary]
    axd.scatter(vals, np.arange(len(boundary)), s=22,
                c=["#777777", "#5185C0", "#C96144", "#C96144", "#8281B9"])
    axd.set(yticks=np.arange(len(boundary)),
            yticklabels=[x[0] for x in boundary],
            ylim=(len(boundary)-.5, -.5), xlim=(.14, .175),
            xticks=[.14, .15, .16, .17])
    axd.tick_params(axis="y", length=0)
    axd.spines["left"].set_visible(False)
    axd.grid(axis="x", color="#e5e5e5", lw=.5)
    axd.set_xlabel(f"{aggregate_title} mean absolute error")
    panel_label(axd, "d", "ROI boundary and rule pilots")
    for (label, run), value in zip(boundary, vals):
      add_source(5, "d", label, aggregate, value, run=run,
                 spread_type="single run mean over five fitted folds",
                 n=1, source="local benchmark JSON")
    fig.text(.56, .03,
             "Panel b: replacement - source. Panels c/d: lower error is better.",
             fontsize=6, ha="center", color="#555555")
    export(fig, [axa, axb, axc, axd], "figure5_local_roi_sensitivity")

  # Figure 4: construction controls and discriminator reproducibility.
  component = [
      ("Simulation only", .1690, .0034, "neutral"),
      ("ROI texture only", .1877, .0027, "harm"),
      ("Fixed mean only", .1915, .0015, "harm"),
      ("Generator non-ROI only", .1531, .0009, "gain"),
      ("Texture + fixed mean", .1771, .0023, "harm"),
      ("Generator + empirical texture", .1487, .0021, "gain"),
  ]
  matched = [("Empirical high-pass", .1487, .0021),
             ("Dose-matched white", .1485, .0031),
             ("PSD-matched coloured", .2112, .0071)]
  if five_audit:
    component = list(component_main)
    matched = [(label, five_audit["texture_groups"]["PSD-matched noise" if label == "PSD-matched coloured" else label]["mean"],
                five_audit["texture_groups"]["PSD-matched noise" if label == "PSD-matched coloured" else label]["sample_sd"])
               for label, _, _ in matched]
  d_mean = np.array([[.14015, .15227], [.14771, .15280]])
  d_sd = np.array([[.00036, .01077], [.01807, .01691]])
  if five_audit:
    for i, row in enumerate([[[148,149,150],[152,156,157]], [[160,161,162],[151,158,159]]]):
      for j, runs in enumerate(row):
        vals = [ensure_run(run)[aggregate] for run in runs]
        d_mean[i,j], d_sd[i,j] = np.mean(vals), np.std(vals, ddof=1)
  fig = plt.figure(figsize=(178 / 25.4, 112 / 25.4))
  gs = fig.add_gridspec(2, 2, height_ratios=(1.35, 1), left=.27, right=.98,
                        bottom=.18, top=.86, hspace=.48, wspace=.42)
  fig.text(.03, .96, "Performance depends on construction rather than empirical origin alone",
           fontsize=9, weight="bold")
  axa = fig.add_subplot(gs[:,0]); axb = fig.add_subplot(gs[0,1]); axc = fig.add_subplot(gs[1,1])
  colors = {"neutral":"#777777", "harm":"#C96144", "gain":"#5185C0"}
  y = np.arange(len(component))
  for iy, (_, mean, sd, kind) in enumerate(component):
    axa.errorbar(mean, iy, xerr=sd, fmt="none", ecolor=colors[kind],
                 elinewidth=.8, capsize=2)
  axa.scatter([x[1] for x in component], y, s=20,
              c=[colors[x[3]] for x in component], zorder=3)
  axa.set(yticks=y, yticklabels=[x[0] for x in component], ylim=(len(y)-.5,-.5),
          xlim=(.135,.205), xticks=[.14,.16,.18,.20])
  axa.tick_params(axis="y", length=0); axa.spines["left"].set_visible(False)
  axa.grid(axis="x", color="#e5e5e5", lw=.5)
  axa.set_xlabel(f"{aggregate_title} mean absolute error")
  panel_label(axa,"a","Component controls")
  for label, mean, sd, _ in component:
    add_source(4,"a",label,aggregate,mean,spread=sd,spread_type="sample SD (ddof=1) across 3 run means" if five_audit else "SD across 3 run means",
               n=3,source="experiments/DASHBOARD.md")
  yy=np.arange(3)
  axb.errorbar([x[1] for x in matched],yy,xerr=[x[2] for x in matched],fmt="none",
               ecolor="#5185C0",elinewidth=.8,capsize=2)
  axb.scatter([x[1] for x in matched],yy,s=20,c=["#5185C0","#8EA9D4","#C96144"],zorder=3)
  axb.set(yticks=yy,yticklabels=[x[0] for x in matched],ylim=(2.5,-.5),xlim=(.135,.225),
          xticks=[.14,.18,.22]); axb.tick_params(axis="y",length=0)
  axb.spines["left"].set_visible(False); axb.grid(axis="x",color="#e5e5e5",lw=.5)
  panel_label(axb,"b","Matched ROI texture")
  for label,mean,sd in matched:
    add_source(4,"b",label,aggregate,mean,spread=sd,spread_type="sample SD (ddof=1) across 3 run means" if five_audit else "SD across 3 run means",
               n=3,source="experiments/DASHBOARD.md")
  im=axc.imshow(d_mean,cmap="Blues_r",vmin=.135,vmax=.16,aspect="auto")
  axc.set_xticks([0,1],labels=["IN off","IN on"]); axc.set_yticks([0,1],labels=["SN on","SN off"])
  axc.tick_params(length=0)
  for i in range(2):
    for j in range(2):
      axc.text(j,i,f"{d_mean[i,j]:.4f}\n±{d_sd[i,j]:.4f}",ha="center",va="center",fontsize=6)
      add_source(4,"c",f"SN {'on' if i==0 else 'off'}, IN {'off' if j==0 else 'on'}",
                 aggregate,d_mean[i,j],spread=d_sd[i,j],spread_type="sample SD (ddof=1) across 3 run means" if five_audit else "SD across 3 run means",
                 n=3,source="manuscript discriminator table")
  panel_label(axc,"c","Discriminator 2 × 2")
  fig.text(.62,.025,"Means ± sample SD across three training runs." if five_audit else "Points are means; error bars are SD across three training runs.",fontsize=6,
           ha="center",color="#555555")
  export(fig,[axa,axb,axc],"figure4_construction_controls")

  if returned:
    # Figure 5: CFM funnel, using the independently returned fold audit.
    cfm_groups = [
        ("Same-batch simulation", [1029,1030,1031], "context"),
        ("Spectral CFM λ=0", [1038], "harm"),
        ("Spectral CFM λ=30", [1039], "harm"),
        ("Unlocked real residual", [1044,1046,1048], "harm"),
        ("Unlocked CFM residual", [1045,1047,1049], "harm"),
        ("Envelope control", [1053,1054,1055], "context"),
        ("ROI-locked CFM", [1050,1051,1052], "gain"),
        ("ROI-locked real residual", [1056,1057,1058], "gain"),
    ]
    fig=plt.figure(figsize=(178/25.4,122/25.4))
    gs=fig.add_gridspec(2,2,left=.25,right=.98,bottom=.18,top=.86,wspace=.32,hspace=.47)
    fig.text(.03,.96,"Historical CFM residual placement and dose comparisons" if five_audit else "Residual placement and dose distinguish useful from harmful CFM constructions",
             fontsize=9,weight="bold")
    axa=fig.add_subplot(gs[:,0]); axb=fig.add_subplot(gs[0,1]); axc=fig.add_subplot(gs[1,1])
    for iy,(label,runs,kind) in enumerate(cfm_groups):
      vals=[run_means[r][aggregate] for r in runs]
      offs=np.linspace(-.18,.18,len(vals)) if len(vals)>1 else [0]
      col={"context":"#777777","harm":"#C96144","gain":"#5185C0"}[kind]
      axa.scatter(vals,iy+np.asarray(offs),s=18,c=col,marker="s" if len(vals)==1 else "o")
      for r,v in zip(runs,vals):
        add_source(5,"a",label,aggregate,v,run=r,spread_type="run mean over five folds",
                   n=len(runs),source="returned evidence package")
    axa.axvline(float(np.mean([run_means[r][aggregate] for r in [1029,1030,1031]])) if five_audit else .16622,color="#aaaaaa",lw=.6,ls="--")
    axa.set(yticks=np.arange(len(cfm_groups)),yticklabels=[x[0] for x in cfm_groups],
            ylim=(len(cfm_groups)-.5,-.5),xlim=(.125,.275),xticks=[.15,.20,.25])
    axa.tick_params(axis="y",length=0); axa.spines["left"].set_visible(False)
    axa.grid(axis="x",color="#e5e5e5",lw=.5); axa.set_xlabel(f"{aggregate_title} mean absolute error")
    panel_label(axa,"a","Construction funnel")
    trio=[("Envelope control",[1053,1054,1055],"#777777"),
          ("Locked CFM",[1050,1051,1052],"#5185C0"),
          ("Locked real residual",[1056,1057,1058],"#99C290")]
    xx=np.arange(5)
    for label,runs,col in trio:
      vals=[np.mean([run_means[r][m] for r in runs]) for m in METS]
      axb.plot(xx,vals,marker="o",ms=3,lw=1,label=label,color=col)
      for m,v in zip(METS,vals): add_source(5,"b",label,m,v,n=3,source="returned evidence package")
    axb.set_xticks(xx,labels=METS); axb.set_ylim(0,.24); axb.set_yticks([0,.1,.2])
    axb.grid(axis="y",color="#e5e5e5",lw=.5); axb.legend(fontsize=5.5,ncol=1,loc="upper right")
    panel_label(axb,"b","Metabolite trade-offs")
    follow=[("Paired OFF/ON",[1059,1060,1061]),("Upgraded, dose-matched",[1068,1069,1070]),
            ("Same-batch control",[1063,1065,1067]),("Correlated ON texture",[1071,1072,1073])]
    for iy,(label,runs) in enumerate(follow):
      vals=[run_means[r][aggregate] for r in runs]; offs=np.linspace(-.15,.15,3)
      axc.scatter(vals,iy+offs,s=17,c="#8281B9" if iy in (0,1,3) else "#777777")
      for r,v in zip(runs,vals): add_source(5,"c",label,aggregate,v,run=r,n=3,
          source="returned evidence package")
    axc.set(yticks=np.arange(4),yticklabels=[x[0] for x in follow],ylim=(3.5,-.5),
            xlim=(.135,.165),xticks=[.14,.15,.16]); axc.tick_params(axis="y",length=0)
    axc.spines["left"].set_visible(False); axc.grid(axis="x",color="#e5e5e5",lw=.5)
    panel_label(axc,"c","Follow-up constructions")
    fig.text(.62,.025,"Each point is one training-run mean over five fitted fold models.",
             fontsize=6,ha="center",color="#555555")
    export(fig,[axa,axb,axc],"figure5_cfm_funnel")

  # Figure 6: two diagnostic interventions and their paired downstream checks.
  for r in [202,203,204,205,206,207,208,209,210,211,212,213]: ensure_run(r)
  fig,axes=plt.subplots(2,2,figsize=(178/25.4,108/25.4))
  fig.subplots_adjust(left=.13,right=.98,bottom=.14,top=.85,wspace=.35,hspace=.52)
  fig.text(.03,.96,"Large spectral-diagnostic changes need not change downstream error",
           fontsize=9,weight="bold")
  ax=axes[0,0]; vals=[18.2,2.45]; ax.bar([0,1],vals,color=["#777777","#5185C0"],width=.58)
  ax.set_xticks([0,1],labels=["Base","+ Δμ"]); ax.set_ylabel("C2ST logit gap"); ax.set_ylim(0,20)
  ax.text(1,3.1,"≈87% lower",ha="center",fontsize=6); panel_label(ax,"a","Mean-gap correction")
  add_source(6,"a","Base","C2ST logit gap",18.2,source="2026-09 C2ST record (range midpoint)")
  add_source(6,"a","+ dmu","C2ST logit gap",2.45,source="2026-09 C2ST record (range midpoint)")
  ax=axes[0,1]
  pairs=[(202,203),(204,205),(206,207)]
  for i,(a,b) in enumerate(pairs):
    ax.plot([0,1],[run_means[a][aggregate],run_means[b][aggregate]],marker="o",ms=4,lw=.8,color="#777777")
    for cond,r in [("Control",a),("+ Δμ",b)]: add_source(6,"b",cond,aggregate,run_means[r][aggregate],run=r,n=3,source="local benchmark JSON")
  ax.set_xticks([0,1],labels=["Control","+ Δμ"]); ax.set_xlim(-.3,1.3); ax.set_ylim(.125,.17)
  ax.set_ylabel(f"{aggregate_title} mean absolute error"); panel_label(ax,"b","Paired downstream runs")
  ax=axes[1,0]; ax.bar([0,1],[135,57],color=["#777777","#5185C0"],width=.58)
  ax.set_xticks([0,1],labels=["As loaded","Imaginary sign aligned"]); ax.set_ylabel("ROI Fréchet distance")
  ax.set_ylim(0,150); panel_label(ax,"c","Donor phase convention")
  for label,val in [("As loaded",135),("Imaginary sign aligned",57)]: add_source(6,"c",label,"ROI Frechet distance",val,source="2026-09 C2ST record")
  ax=axes[1,1]; pairs=[(208,209),(210,211),(212,213)]
  for a,b in pairs:
    ax.plot([0,1],[run_means[a][aggregate],run_means[b][aggregate]],marker="o",ms=4,lw=.8,color="#777777")
    for cond,r in [("As loaded",a),("Sign aligned",b)]: add_source(6,"d",cond,aggregate,run_means[r][aggregate],run=r,n=3,source="local benchmark JSON")
  ax.set_xticks([0,1],labels=["As loaded","Sign aligned"]); ax.set_xlim(-.3,1.3); ax.set_ylim(.135,.16)
  ax.set_ylabel(f"{aggregate_title} mean absolute error"); panel_label(ax,"d","Paired downstream runs")
  export(fig,list(axes.flat),"figure6_diagnostics")

  # Figure 7: preprocessing sensitivity of the two fixed quantifiers.
  prep={k:{1:[],9:[]} for k in ("preprocessing_official","preprocessing_osprey")}
  prep_met={k:{1:{m:[] for m in ENDPOINTS},9:{m:[] for m in ENDPOINTS}}
            for k in prep}
  for row in provenance["rows"]:
    method=row.get("method"); run=row.get("run")
    if five_audit:
      row = {**row, aggregate: float(np.mean([row[m] for m in METS]))}
    if method in prep and run in (1,9):
      prep[method][run].append(row[aggregate])
      for m in ENDPOINTS: prep_met[method][run][m].append(row[m])
  assert all(len(prep[k][r])==5 for k in prep for r in (1,9))
  fig=plt.figure(figsize=(178/25.4,93/25.4)); gs=fig.add_gridspec(1,3,left=.09,right=.98,bottom=.2,top=.82,wspace=.43,width_ratios=(1,1.35,.85))
  fig.text(.03,.95,"Fixed quantifiers are sensitive to phantom preprocessing",fontsize=9,weight="bold")
  axa,axb,axc=[fig.add_subplot(gs[0,i]) for i in range(3)]
  for x,r,label,col in [(0,1,"Simulation-trained","#777777"),(1,9,"CycleGAN-trained","#5185C0")]:
    for f,(a,b) in enumerate(zip(prep["preprocessing_official"][r],prep["preprocessing_osprey"][r])):
      axa.plot([x-.14,x+.14],[a,b],color=col,lw=.8,marker="o",ms=3)
      add_source(7,"a",label,"four_met official",a,run=f,spread_type="fold result",source="numeric provenance")
      add_source(7,"a",label,"four_met Osprey",b,run=f,spread_type="fold result",source="numeric provenance")
  axa.set_xticks([-.14,.14,.86,1.14],labels=["Orig.","Osp.","Orig.","Osp."],rotation=55,ha="right")
  axa.set_xlim(-.45,1.45); axa.set_ylim(.13,.235); axa.set_ylabel(f"{aggregate_title} mean absolute error")
  panel_label(axa,"a","Same five fitted models")
  delta=np.array([[np.mean(prep_met["preprocessing_osprey"][r][m])-np.mean(prep_met["preprocessing_official"][r][m]) for m in METS] for r in (1,9)])
  im=axb.imshow(delta,cmap="RdBu_r",vmin=-.08,vmax=.08,aspect="auto")
  axb.set_xticks(np.arange(5),labels=METS); axb.set_yticks([0,1],labels=["Simulation","CycleGAN"]); axb.tick_params(length=0)
  for i in range(2):
    for j in range(5): axb.text(j,i,f"{delta[i,j]:+.02f}",ha="center",va="center",fontsize=5.5)
  panel_label(axb,"b","Osprey − original MAE")
  slopes=np.array([[.563,.284],[.722,-.030]])
  for i,(label,col) in enumerate([("Simulation","#777777"),("CycleGAN","#5185C0")]):
    axc.plot([0,1],slopes[i],marker="o",ms=4,lw=1,color=col,label=label)
    for cond,val in zip(("Original","Osprey"),slopes[i]): add_source(7,"c",f"{label}, {cond}","Cr fitted slope",val,source="Osprey analysis record")
  axc.axhline(0,color="#aaaaaa",lw=.6); axc.set_xticks([0,1],labels=["Original","Osprey"],rotation=25,ha="right")
  axc.set_ylim(-.1,.8); axc.set_ylabel("Cr fitted slope"); axc.legend(fontsize=5.5)
  panel_label(axc,"c","Cr prediction slope")
  export(fig,[axa,axb,axc],"figure7_preprocessing")

  # Supplementary Figure S2: robustness controls.
  for r in [125,126,127,128,129,130,134,186,187,188,189,190,191,192,193,194,195,196,197,198,199,200,201]: ensure_run(r)
  fig,axes=plt.subplots(2,3,figsize=(178/25.4,114/25.4))
  fig.subplots_adjust(left=.12,right=.98,bottom=.15,top=.84,wspace=.39,hspace=.55)
  fig.text(.03,.95,"Historical ROI, donor-pool and training-balance checks" if five_audit else "ROI sensitivity contrasts with stable aggregate donor and balance comparisons",fontsize=9,weight="bold")
  ax=axes[0,0]; runs=[125,126,127]; ax.plot([0,.02,.04],[run_means[r][aggregate] for r in runs],marker="o",lw=1,color="#5185C0")
  ax.set_xlabel("Cosine taper width (ppm)"); ax.set_ylabel(f"{aggregate_title} MAE"); ax.set_ylim(.135,.158); panel_label(ax,"a","Taper pilot")
  for x,r in zip([0,.02,.04],runs): add_source("S2","a",f"taper {x}",aggregate,run_means[r][aggregate],run=r,n=1,source="local benchmark JSON")
  ax=axes[0,1]; labels=["3.92\n(narrow)","3.95\n(manual)","3.98\n(shift)","3.98\n(wide)"]; runs=[129,125,130,128]
  ax.scatter(np.arange(4),[run_means[r][aggregate] for r in runs],c=["#777777","#5185C0","#C96144","#C96144"],s=22)
  ax.set_xticks(np.arange(4),labels=labels); ax.set_ylim(.14,.175); ax.set_ylabel(f"{aggregate_title} MAE"); panel_label(ax,"b","Upper Cr-region edge")
  for lab,r in zip(labels,runs): add_source("S2","b",lab.replace("\n"," "),aggregate,run_means[r][aggregate],run=r,n=1,source="local benchmark JSON")
  ax=axes[0,2]; ax.bar([0,1],[run_means[125][aggregate],run_means[134][aggregate]],color=["#5185C0","#C96144"],width=.58)
  ax.set_xticks([0,1],labels=["Manual","FWHM rule"]); ax.set_ylim(.135,.17); ax.set_ylabel(f"{aggregate_title} MAE"); panel_label(ax,"c","Automatic ROI retrain")
  for lab,r in [("Manual",125),("FWHM rule",134)]: add_source("S2","c",lab,aggregate,run_means[r][aggregate],run=r,n=1,source="local benchmark JSON")
  ax=axes[1,0]; pools=[("Mixed",[186,189,192]),("MEGA-PRESS",[187,190,193]),("PRESS",[188,191,194])]
  for i,(lab,runs) in enumerate(pools):
    ax.scatter(np.full(3,i)+[-.1,0,.1],[run_means[r][aggregate] for r in runs],s=16,color=["#777777","#5185C0","#8281B9"][i])
    for r in runs: add_source("S2","d",lab,aggregate,run_means[r][aggregate],run=r,n=3,source="local benchmark JSON")
  ax.set_xticks(range(3),labels=[x[0] for x in pools],rotation=25,ha="right"); ax.set_ylim(.135,.152); ax.set_ylabel(f"{aggregate_title} MAE"); panel_label(ax,"d","Paste donor pool")
  ax=axes[1,1]; domains=[("1:1 MP",[195,197,199]),("1:1 mixed",[196,198,200]),("10,000 SIM",[166,167,168,169])]
  for i,(lab,runs) in enumerate(domains):
    vals=[ensure_run(r)[aggregate] for r in runs]; ax.scatter(np.full(len(vals),i)+np.linspace(-.12,.12,len(vals)),vals,s=16,color=["#5185C0","#8281B9","#777777"][i])
    for r,v in zip(runs,vals): add_source("S2","e",lab,aggregate,v,run=r,n=len(runs),source="local benchmark JSON")
  ax.set_xticks(range(3),labels=[x[0] for x in domains],rotation=48,ha="right"); ax.set_ylim(.125,.175); ax.set_yticks([.13,.15,.17]); ax.set_ylabel(f"{aggregate_title} MAE"); panel_label(ax,"e","Training balance")
  ax=axes[1,2]; vals=[run_means[201][aggregate],run_means[195][aggregate]]; ax.plot([50,500],vals,marker="o",lw=1,color="#5185C0")
  ax.set_xticks([50,500]); ax.set_xlabel("Generator epochs"); ax.set_ylim(.135,.145); ax.set_ylabel(f"{aggregate_title} MAE"); panel_label(ax,"f","One-seed epoch check")
  for ep,r in [(50,201),(500,195)]: add_source("S2","f",f"epoch {ep}",aggregate,run_means[r][aggregate],run=r,n=1,source="local benchmark JSON")
  export(fig,list(axes.flat),"figureS2_robustness")

  # Supplementary Figure S3: three-corner mixture.
  for r in range(214,220): ensure_run(r)
  pairs=[(214,215),(216,217),(218,219)]
  fig=plt.figure(figsize=(178/25.4,92/25.4)); gs=fig.add_gridspec(1,3,left=.10,right=.98,bottom=.18,top=.82,wspace=.42,width_ratios=(.9,1.35,1))
  fig.text(.03,.95,"Historical mixture and a declared descriptive additive reference" if five_audit else "Equal-share data mixing averages the three source error profiles",fontsize=9,weight="bold")
  axa,axb,axc=[fig.add_subplot(gs[0,i]) for i in range(3)]
  for a,b in pairs:
    axa.plot([0,1],[run_means[a][aggregate],run_means[b][aggregate]],marker="o",ms=4,lw=.8,color="#777777")
    for cond,r in [("S1 control",a),("Three-corner mix",b)]: add_source("S3","a",cond,aggregate,run_means[r][aggregate],run=r,n=3,source="local benchmark JSON")
  axa.set_xticks([0,1],labels=["S1 control","Mix"],rotation=25,ha="right"); axa.set_xlim(-.3,1.3); axa.set_ylim(.14,.152); axa.set_ylabel(f"{aggregate_title} MAE"); panel_label(axa,"a","Paired run means")
  mets=("Cr","GABA","Gln","Glu","NAA",aggregate); xx=np.arange(len(mets))
  for i,(a,b) in enumerate(pairs):
    ds=[run_means[b][m]-run_means[a][m] for m in mets]; axb.plot(xx,ds,marker="o",ms=3,lw=.8,color=["#5185C0","#8281B9","#55966B"][i])
    for m,v in zip(mets,ds): add_source("S3","b",f"pair {i+1}",m,v,run=f"{a}->{b}",n=3,source="local benchmark JSON")
  axb.axhline(0,color="#777777",lw=.7); axb.set_xticks(xx,labels=[f"{aggregate_title}" if m==aggregate else m for m in mets],rotation=35,ha="right")
  axb.set_ylabel("Δ MAE (mix − control)"); axb.set_ylim(-.06,.07); panel_label(axb,"b","Metabolite redistribution")
  predicted={"Cr":.193,"GABA":.122,"Gln":.137,"Glu":.160,"NAA":np.nan,aggregate:.153}
  if five_audit:
    predicted = five_audit["additive_reference"]["values"]
  obs={m:np.mean([run_means[b][m] for _,b in pairs]) for m in mets}
  for m in (METS + (aggregate,) if five_audit else ("Cr","GABA","Gln","Glu",aggregate)):
    axc.scatter(predicted[m],obs[m],s=24,label=f"{aggregate_title}" if m==aggregate else m)
    if five_audit and m in ("Gln", aggregate):
      axc.annotate(aggregate_title if m == aggregate else m,
                   xy=(predicted[m], obs[m]), xytext=(4, 8) if m == "Gln" else (-10, 0),
                   textcoords="offset points", fontsize=6, va="center", ha="left" if m == "Gln" else "right",
                   arrowprops={"arrowstyle":"-", "lw":.5, "color":"#555555"})
    else:
      axc.text(predicted[m]+(.002 if five_audit else .001),obs[m],aggregate_title if m==aggregate else m,fontsize=5.5,va="center")
    add_source("S3","c","equal-share prediction",m,predicted[m],source="three-corner record")
    add_source("S3","c","observed mix",m,obs[m],n=3,source="local benchmark JSON")
  axc.plot([.105,.205],[.105,.205],color="#aaaaaa",lw=.7,ls="--"); axc.set_xlim(.105,.205); axc.set_ylim(.105,.205); axc.set_xticks([.12,.16,.20]); axc.set_yticks([.14,.17,.20])
  axc.set_xlabel("Equal-share prediction"); axc.set_ylabel("Observed mix mean"); panel_label(axc,"c","Additive reference")
  export(fig,[axa,axb,axc],"figureS3_three_corner")

  with (args.outdir / "extended_source_data.csv").open("w",newline="") as stream:
    fields=["figure","panel","condition","endpoint","value","run","spread","spread_type","n","source"]
    writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows(extended_rows)
  summary = {"aggregate_endpoint": aggregate, "five_met_audit_sha256": hashlib.sha256(args.five_met_audit.read_bytes()).hexdigest() if five_audit else None, "run_means": run_means, "replacement_deltas": deltas,
             "mean_delta": {m: float(np.mean([d[m] for d in deltas])) for m in ENDPOINTS},
             "uncertainty": "Individual run means shown; no inferential confidence intervals.",
             "source_sha256": five_audit["source_sha256"] if five_audit else file_hashes,
             "provenance_sha256": hashlib.sha256(args.provenance.read_bytes()).hexdigest(),
             "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "truth_check": "Original 90-file and returned 365-file audits check reference arrays separately; sample independence is unresolved." if returned else "All 90 files have identical 144x5 reference concentration arrays; sample independence is unresolved."}
  if returned:
    summary["returned_provenance_sha256"] = hashlib.sha256(args.returned_provenance.read_bytes()).hexdigest()
    summary["returned_source_hashes"] = returned["source_hashes"]
  (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  (args.outdir / "qa.json").write_text(json.dumps(qa, indent=2) + "\n")
  print(json.dumps({"outdir": str(args.outdir), "raw_files": len(raw_rows),
                    "mean_delta": summary["mean_delta"], "qa": qa}, indent=2))


if __name__ == "__main__":
  main()
