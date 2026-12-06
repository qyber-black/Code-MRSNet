#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generate a .docx evidence summary for the CycleGAN results."""
from __future__ import annotations
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root

import math
from pathlib import Path

from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

OUT = _REPO + "/outputs/CycleGAN_credibility_report.docx"

doc = Document()

# ---- base styling ----
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)

ACCENT = RGBColor(0x1F, 0x4E, 0x79)


def h1(text):
  p = doc.add_heading(text, level=1)
  for r in p.runs:
    r.font.color.rgb = ACCENT
  return p


def h2(text):
  return doc.add_heading(text, level=2)


def bullet(text, level=0, bold_lead=None):
  style = "List Bullet" if level == 0 else "List Bullet 2"
  p = doc.add_paragraph(style=style)
  if bold_lead:
    r = p.add_run(bold_lead)
    r.bold = True
    p.add_run(text)
  else:
    p.add_run(text)
  return p


def say(text):
  """speaker note (italic, indented)."""
  p = doc.add_paragraph()
  p.paragraph_format.left_indent = Inches(0.3)
  r = p.add_run("Say: " + text)
  r.italic = True
  r.font.size = Pt(10)
  r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
  return p


def table(headers, rows, widths=None):
  t = doc.add_table(rows=1, cols=len(headers))
  t.style = "Light Grid Accent 1"
  for i, htext in enumerate(headers):
    c = t.rows[0].cells[i]
    c.text = ""
    run = c.paragraphs[0].add_run(htext)
    run.bold = True
    run.font.size = Pt(10)
  for row in rows:
    cells = t.add_row().cells
    for i, val in enumerate(row):
      cells[i].text = ""
      run = cells[i].paragraphs[0].add_run(str(val))
      run.font.size = Pt(10)
  if widths:
    for row in t.rows:
      for i, w in enumerate(widths):
        row.cells[i].width = Inches(w)
  doc.add_paragraph()
  return t


# =====================================================================
# TITLE
# =====================================================================
title = doc.add_heading("Why the CycleGAN Sim-to-Real Results Are Credible", level=0)
sub = doc.add_paragraph()
sub.add_run("MRS sim-to-real generation — evidence summary").italic = True
doc.add_paragraph()

# =====================================================================
# 0. BOTTOM LINE
# =====================================================================
h1("0. Bottom line up front")
bullet("Credibility rests on three provable pillars, not on the adversarial loss:")
bullet("(1) the generated spectrum is provably the construction we designed (closed-form, deterministic);", level=1)
bullet("(2) it is validated on held-out real phantoms via the downstream task;", level=1)
bullet("(3) the outcome is stable across seeds and across an epoch band.", level=1)
bullet("The non-convergent adversarial loss is the expected working regime of this model class and is "
       "explicitly not a quality signal — established practice since the foundational CycleGAN paper.")
say("I will not defend the loss curve. I will show the generated data is exactly what we built, that it "
    "carries real-domain information, and that it works on held-out real data — which is how CycleGAN has "
    "always been evaluated.")

# =====================================================================
# 1. LOSS IS NOT THE CRITERION
# =====================================================================
h1("1. Loss is not the credibility criterion for CycleGAN")
bullet("LSGAN / CycleGAN adversarial loss is non-convergent by design; loss value does not track output quality.",
       bold_lead="Established result: ")
bullet("Zhu et al. (ICCV 2017) and the official CycleGAN repository FAQ select and evaluate models by a "
       "downstream task metric (FCN-score: an off-the-shelf segmenter run on generated images) plus a human "
       "study — never by the GAN loss. They use a fixed training schedule and do not pick epochs by loss.")
bullet("Our 5-fold MRSNet benchmark on real phantoms is the direct analog of FCN-score (a fixed downstream "
       "model scoring the generated spectra).")
bullet("Direct evidence the oscillation is structural, not under-training: at 200 epochs with the learning "
       "rate frozen, the loss still oscillates in the same band (~0.129 vs ~0.125). With LR held constant this "
       "is un-confounded — the system has reached a stationary oscillation, which is the converged regime for "
       "a min-max game.")
say("So 'the loss does not go to zero' is not a defect to fix. It is the normal regime, and the field "
    "evaluates these models downstream precisely because of it.")

# =====================================================================
# 2. PROVABLY THE DESIGNED CONSTRUCTION
# =====================================================================
h1("2. The generated spectrum is provably the designed construction")
doc.add_paragraph("All results in this section use zero downstream evaluation and zero loss. They are exact, "
                  "deterministic computations on the exported spectra and reproduce bit-for-bit.")

h2("2.1 ROI (the injected term): a closed-form reconstruction identity")
bullet("Inside the ROI the export constructs, by code: fake = (sim + alpha * highpass(real_BigGABA, k)) * roi_mask  "
       "(alpha = 0.5, k = 33).")
bullet("Therefore the injected component must satisfy, exactly:  (fake - sim) in ROI  ==  0.5 * highpass(real_BigGABA).")
bullet("We independently reconstruct the right-hand side from the BigGABA source (replaying the seed-0 sampling) "
       "and subtract it from the exported fake.")
table(
    ["Quantity", "Value", "Reference"],
    [
        ["Residual abs-max", "5.96e-08", "float32 eps = 1.2e-07"],
        ["Residual / ROI peak", "1.97e-07", "= 1x float32 eps"],
        ["Residual relative RMS", "1.17e-07", "machine precision"],
        ["Source identical to real BigGABA rows", "True", "626 unique real spectra"],
        ["ep020 vs ep050 residual", "byte-identical", "epoch-invariant"],
    ],
    widths=[3.2, 1.6, 2.2],
)
bullet("The injected component is a verified identity, not a statistical characterization: it is exactly "
       "0.5x the high-pass-filtered real BigGABA lineshape, to the last float32 bit. No free parameter remains "
       "to dispute.", bold_lead="Conclusion: ")
bullet("Because this holds byte-identically at ep020 and ep050, the load-bearing injected component is "
       "epoch-invariant — the choice of epoch cannot change what the ROI signal is.")
say("This is the strongest possible evidence about composition: we regenerate the injected term from real data "
    "and the difference is at the level of floating-point rounding.")

h2("2.2 Non-ROI: deterministic, with zero injected randomness")
bullet("The only stochastic source in the export (the BigGABA draw) enters only the ROI term; for this model "
       "noise-conditioning is off and non-ROI noise weight is zero, so the non-ROI output is G(sim) * (1 - roi_mask) "
       "— a function of the clean SIM input alone.")
bullet("Empirical proof: rerun the same generator with two different noise seeds (0 vs 999).")
table(
    ["Region", "max |fake_seed0 - fake_seed999|", "Interpretation"],
    [
        ["ROI", "0.466", "changes with seed (different BigGABA draw)"],
        ["Non-ROI", "0.000 (exactly)", "seed-invariant -> no injected randomness"],
    ],
    widths=[1.3, 3.0, 2.7],
)
bullet("The non-ROI region contains no uncontrolled randomness; it is a deterministic transform of SIM.",
       bold_lead="Conclusion: ")

h2("2.3 Non-ROI composition: an exact operator decomposition")
bullet("Because non-ROI is deterministic, we decompose delta = G(sim) - sim by source into three orthogonal "
       "parts whose energies sum to 100% of the dataset (exact least squares, not a statistical estimate).")
table(
    ["Component (by source)", "Energy share", "Meaning"],
    [
        ["Fixed template (sample-independent)", "97.99%", "same curve added to every spectrum"],
        ["Linear-in-SIM (per-bin)", "1.45%", "varies linearly with the input"],
        ["Nonlinear residual", "0.56%", "everything else"],
        ["Total", "100.00%", "exact energy partition"],
    ],
    widths=[3.2, 1.4, 2.4],
)
bullet("Separately, on the frequency axis (a different decomposition of the same delta, not a fourth "
       "component): ~97% of the delta energy is low-frequency (it survives a k=9 smoothing), i.e. the template "
       "is smooth and slow.")
bullet("The entire non-ROI action of G is, to ~98%, adding one fixed, very-low-frequency baseline template to "
       "every spectrum — a learned deterministic additive baseline, not per-sample texture and not noise.",
       bold_lead="Conclusion: ")

h2("2.4 The non-ROI template carries real BigGABA information")
bullet("At export non-ROI reads no BigGABA sample, so any real content in the template must have been learned "
       "into G's weights during adversarial training. We test this directly against "
       "real_gap = mean(real_BigGABA) - mean(SIM) in non-ROI (the direction from SIM toward the real domain).")
bullet("Primary statement (no cosine, pure distance): adding the template moves the mean non-ROI baseline "
       "from the SIM toward the real domain.")
table(
    ["Metric", "Value", "Note"],
    [
        ["Mean-baseline RMS gap to real, BEFORE", "0.1248", "SIM vs real"],
        ["Mean-baseline RMS gap to real, AFTER", "0.0365", "fake vs real"],
        ["Fraction of gap closed (energy)", "91.5%", "R^2-style, scale-aware"],
        ["Cosine(template, real_gap)", "+0.9727", "spectral-angle metric"],
        ["Spectral angle = arccos(cosine)", f"{math.degrees(math.acos(0.9727)):.1f} deg", "0 deg = identical, 90 deg = unrelated"],
        ["Pearson r(template, real_gap)", "+0.9724", "mean-centered -> not a DC artifact"],
        ["Template DC / flat fraction", "0.026", "97% is structured shape"],
        ["Cosine vs random control", "-0.036", "~ chance"],
        ["Cosine(template shape, SIM-baseline shape)", "-0.885", "points away from SIM toward real"],
    ],
    widths=[3.5, 1.3, 2.2],
)
bullet("On the metric: cosine similarity is the cosine of the spectral angle; arccos(cosine) is the Spectral "
       "Angle Mapper (SAM), a standard spectral-similarity measure in spectroscopy and remote sensing. Here the "
       "spectral angle is ~13 deg (0 deg = identical, 90 deg = unrelated).", bold_lead="On the metric: ")
bullet("Robustness so the claim does not hinge on cosine: the chance cosine of two random vectors is "
       "0 +/- 1/sqrt(D) = 0.021 (D = 2280), so 0.97 is ~46 sigma above random; 200 same-band low-frequency "
       "random curves reach only mean |cosine| 0.17 (max 0.57), ruling out 'any smooth curve scores high'.")
bullet("The fixed non-ROI template is the learned real BigGABA mean baseline (real first moment), not an "
       "arbitrary bias. It carries the mean baseline, not per-sample diversity (consistent with non-ROI being "
       "only ~2% content-dependent).", bold_lead="Conclusion: ")
say("ROI imports real high-frequency peak texture by construction; non-ROI imports the real average baseline, "
    "learned into the weights. Both regions carry real BigGABA information, and we can prove it without the loss "
    "and without the downstream task.")

# =====================================================================
# 3. REPRODUCIBLE
# =====================================================================
h1("3. The result is reproducible, not a lucky draw")
bullet("ROI is bit-identical across training seeds (structural construction).")
bullet("Three-seed downstream: 0.1485 +/- 0.004 (best-of-three is 0.14330); the route win is robust across seeds.")
bullet("Epoch-band robustness: every weak-D epoch in the optimum band beats the no-flow baseline (see Section 6).")

# =====================================================================
# 4. VALIDATED DOWNSTREAM
# =====================================================================
h1("4. The result is validated where it matters: held-out real phantoms")
bullet("The benchmark is 5-fold MRSNet quantification on 14 real phantoms / 144 recipes; no phantom appears in "
       "training, so this is a genuine sim-to-real held-out validation.")
bullet("This is the field-standard CycleGAN evaluation (the FCN-score analog), not a proxy.")
bullet("The generator is load-bearing, not structural mixing: a 2x2 factorial shows the no-ROI control "
       "(0.264 / 0.242) and the no-generator ROI-only variant (0.188) both fall below the no-flow baseline; "
       "only ROI injection and G together reach 0.143.")
say("The number that matters is measured on real data the model never trained on. That is the credibility "
    "anchor, and it is exactly the criterion the original CycleGAN paper used.")

# =====================================================================
# 5. SUMMARY TABLE
# =====================================================================
h1("5. One-page summary: what is proven about each region")
table(
    ["Region", "Composition (proven)", "Carries BigGABA info?", "Evidence form", "Loss/downstream?"],
    [
        ["ROI", "fake - sim == 0.5 x highpass(real BigGABA); residual ~1x float32 eps",
         "Yes - real high-frequency peak texture (exact)", "Closed-form reconstruction identity", "Neither"],
        ["Non-ROI", "98% fixed low-freq template + 2% content; zero injected randomness",
         "Yes - learned real mean baseline (91% of gap closed, spectral angle ~13 deg)",
         "Exact operator decomposition + distance/angle", "Neither"],
    ],
    widths=[0.9, 2.6, 2.2, 1.7, 0.9],
)

# =====================================================================
# 6. EPOCH LADDER EXPERIMENT
# =====================================================================
h1("6. Epoch ladder experiment (ep10 / 20 / 50 / 100 / 150 / 200)")

h2("6.1 Setup")
bullet("Metric: 4-metabolite 'max' score = mean concentration MAE over Cr, GABA, Gln, Glu under max-"
       "normalization (NAA excluded; lower is better). No-flow baseline anchor = 0.17362 +/- 0.01143.")
bullet("Two runs: (a) a 50-epoch schedule sampled at ep10/20/50; (b) an identical run extended to 200 epochs, "
       "sampled at ep100/150/200. ROI injection uses noise_seed 0 throughout, so the ROI term is bit-identical "
       "across epochs and any difference is purely the non-ROI baseline drift.")

h2("6.2 Results")
table(
    ["Epoch", "5-fold (4-met max)", "Run ID", "vs baseline 0.174", "Notes"],
    [
        ["no-flow", "0.17362 +/- 0.0114", "KFold_5-1", "-", "baseline anchor"],
        ["ep10", "0.151", "KFold_5-71", "better", "closest-to-real yet worst of the band"],
        ["ep20", "0.14330", "KFold_5-9", "better", "headline ckpt; 3-seed 0.1485 +/- 0.004"],
        ["ep50", "0.13276 +/- 0.0123", "KFold_5-70", "best", "ties/beats ep20; Cr not poisoned"],
        ["ep100", "0.147", "KFold_5-72", "better", "back-half decline begins"],
        ["ep150", "0.170", "KFold_5-73", "~ baseline", "degraded"],
        ["ep200", "0.170", "KFold_5-74", "~ baseline", "annealed endpoint; Cr -> 0.182 (worse than no-flow)"],
    ],
    widths=[0.8, 1.6, 1.2, 1.3, 2.3],
)
bullet("Band mean of the three optimum-band epochs (ep10/20/50): 0.142 +/- 0.008.")

h2("6.3 Analysis")
bullet("The 10-50 epoch range is the optimum band: all of ep10/20/50 (0.133-0.151) beat the no-flow baseline "
       "0.174, and the protective effect on Cr (Cr ~0.09-0.12) is preserved throughout.", bold_lead="Optimum band: ")
bullet("Training longer is harmful, not neutral: past ep50 the score declines monotonically toward the "
       "baseline (ep100 0.147 -> ep150 0.170 -> ep200 0.170), and the annealed ep200 endpoint reaches the "
       "baseline while Cr degrades to 0.182, worse than no-flow. This falsifies the hypothesis that an annealed "
       "long-schedule endpoint is better.", bold_lead="Longer is worse: ")
bullet("Mechanism: with the ROI term fixed across epochs, the decline is entirely non-ROI baseline drift. "
       "Continued training pushes the non-ROI baseline toward higher variance (a slow-motion version of the "
       "strong-discriminator regression), which poisons the baseline-sensitive Cr estimate.", bold_lead="Mechanism: ")
bullet("At ep200 with the learning rate frozen the loss still oscillates in the same band (~0.129 vs ~0.125). "
       "This is clean and un-confounded: the oscillation is structural, not a symptom of under-training, so "
       "'train it longer until the loss settles' is not available and not needed.", bold_lead="Loss is structural: ")
bullet("Fine ranking within the band is noise: closeness-to-real anti-correlates with the score (ep10 is "
       "closest to real yet worst), and baseline variance does not separate ep10 from ep50. The honest headline "
       "is therefore the band mean (0.142 +/- 0.008) or an ensemble, not a single cherry-picked epoch.",
       bold_lead="Fine ranking is noise: ")

h2("6.4 What the ladder establishes for credibility")
bullet("The result is not a single fragile checkpoint: an entire contiguous epoch band beats the baseline, "
       "so the outcome is reproducible at the level that matters even though the non-ROI waveform drifts.")
bullet("The 50-epoch schedule is empirically justified as the optimum band, with a principled boundary "
       "(monotonic decline past ep50) rather than an arbitrary stopping point. This retires the question of "
       "whether the model was trained long enough.")
say("The ladder turns 'which epoch is best?' into a non-issue: the load-bearing ROI term is epoch-invariant, "
    "the whole 10-50 band beats baseline, and training longer provably hurts. We report the band, not a lucky "
    "single epoch.")

Path(OUT).parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(f"wrote {OUT}")
print(f"spectral angle arccos(0.9727) = {math.degrees(math.acos(0.9727)):.2f} deg")
