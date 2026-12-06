# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generate a Word report on the CycleGAN non-ROI component decomposition."""
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root
import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = _REPO + "/outputs/CycleGAN_nonROI_component_report.docx"

doc = Document()

# ---- base style ----
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)


def h(text, level=1):
  doc.add_heading(text, level=level)


def p(text, italic=False, bold=False, size=None):
  par = doc.add_paragraph()
  run = par.add_run(text)
  run.italic = italic
  run.bold = bold
  if size:
    run.font.size = Pt(size)
  return par


def bullet(text):
  doc.add_paragraph(text, style="List Bullet")


def fig(fname, caption, width=6.0):
  path = os.path.join(HERE, fname)
  if os.path.exists(path):
    doc.add_picture(path, width=Inches(width))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9)


def table(headers, rows):
  t = doc.add_table(rows=1, cols=len(headers))
  t.style = "Light Grid Accent 1"
  hdr = t.rows[0].cells
  for i, hd in enumerate(headers):
    hdr[i].text = hd
    for par in hdr[i].paragraphs:
      for run in par.runs:
        run.bold = True
  for row in rows:
    cells = t.add_row().cells
    for i, val in enumerate(row):
      cells[i].text = str(val)
  return t


# ============================================================== TITLE
title = doc.add_heading("", level=0)
trun = title.add_run("Decomposition of the CycleGAN Non-ROI Component")
trun.font.size = Pt(22)
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
srun = sub.add_run("What the generator does outside the spectral region of interest, and why it matters for downstream metabolite quantification")
srun.italic = True
srun.font.size = Pt(12)
meta = doc.add_paragraph()
meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
mrun = meta.add_run("MRS sim-to-real generation — CycleGAN Probe T (ep020), 10,000 exported samples — 2026-06-08")
mrun.font.size = Pt(10)
mrun.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

# ============================================================== 1. SUMMARY
h("1. Executive summary", 1)
p("In the ROI-noise-injection CycleGAN, the spectral region of interest (ROI) is locked by "
  "construction (peaks = sim + structured real lineshape texture). Everything the generator does "
  "in the remaining non-ROI region is a deterministic function of the input SIM spectrum alone "
  "(no random noise is injected there). This makes the non-ROI transform exactly decomposable as "
  "an operator, not merely statistically.")
p("The central finding is that the non-ROI transform — credited by the 2×2 factorial with "
  "roughly two thirds to three quarters of the downstream improvement (≈ −0.04 in 4-met max MAE) "
  "— is mechanistically a single fixed low-frequency baseline curve added to every spectrum "
  "(≈ 98% of the energy), plus a low-rank (≈ 2%) content-dependent wobble. It is NOT a per-sample "
  "style-transfer engine.", )
p("Two reviewer-facing reframes follow from this decomposition and the causal experiments built on top of it:")
bullet("The non-ROI benefit is BASELINE AUGMENTATION, not domain matching. Generated non-ROI realism "
       "anti-correlates with downstream accuracy across both epochs and discriminator strength.")
bullet("The benefit splits per metabolite: GABA/Glu accept any energy-matched perturbation (augmentation), "
       "whereas Cr and Gln require the specific learned non-ROI structure and revert to baseline when it is scrambled.")

# ============================================================== 2. SETUP
h("2. Setup and definitions", 1)
p("Let sim be the input simulated spectrum and G(sim) the CycleGAN generator output. The non-ROI "
  "delta is")
eq = doc.add_paragraph()
eqr = eq.add_run("delta(non-ROI) = G(sim) − sim  =  m + L + N")
eqr.bold = True
eqr.font.name = "Consolas"
bullet("m — fixed, sample-INDEPENDENT template: the same curve added to every spectrum's non-ROI region.")
bullet("L — linear-in-SIM term: a per-bin diagonal slope b·(sim − sim̄).")
bullet("N — nonlinear residual.")
p("The three components are orthogonal, so their energy fractions sum exactly to 1. Because no noise "
  "is injected in the non-ROI region, delta depends on sim alone; the energies below are exact, not "
  "statistical estimates. The non-ROI region is 1,140 bins per channel (55.7% of the spectrum); the "
  "analysis covers all 10,000 exported samples of the ep020 Probe T export.")

# ============================================================== 3. ENERGY DECOMP
h("3. Additive energy decomposition", 1)
p("The exact orthogonal split of the non-ROI delta energy, at the headline epoch (ep020) and across "
  "the epoch ladder (ep010 / ep050) for robustness:")
table(
    ["Component", "ep010", "ep020 (headline)", "ep050"],
    [
        ["m — fixed template", "98.28%", "97.99%", "99.21%"],
        ["L — linear-in-SIM", "0.72%", "1.45%", "0.28%"],
        ["N — nonlinear residual", "1.00%", "0.56%", "0.52%"],
        ["content-dependent (L+N)", "1.72%", "2.01%", "0.79%"],
        ["template RMS ‖m‖", "0.148", "0.099", "0.211"],
    ],
)
p("Reading: across all three epochs the fixed template m carries 98–99% of the non-ROI energy. The "
  "“98% fixed template” claim is epoch-robust. The content-dependent part (L+N) is always ≤ 2%.", italic=False)
p("Frequency content of the total delta: ≈ 97% of the energy lies below the k=129 band (low-frequency "
  "baseline offset, with a large excursion near the −4..−4.5 ppm spectrum edge); only ~11% sits above "
  "k=129. The template is a smooth low-frequency baseline shape, NOT a peak-level edit.")
fig("nonroi_decomp_structure_ep020.png",
    "Figure 1. Nine-panel structure of the non-ROI transform at ep020 (real channel): "
    "template curve m, linear slope b, PCA scree/modes, 3D score scatter, sample×bin heatmap, and energy pie.")

# ============================================================== 4. UNIVERSALITY
h("4. Template universality — it is a near-fixed operator", 1)
p("The 98% is not driven by a few high-amplitude samples. Per-sample similarity of each raw delta "
  "dᵢ to the shared template m:")
table(
    ["Quantity", "Real channel", "Imag channel"],
    [
        ["per-sample cosine to m (mean)", "0.967", "0.993"],
        ["per-sample cosine to m (median)", "0.972", "—"],
        ["per-sample cosine to m (5th pct)", "0.943", "—"],
        ["per-sample energy-fraction by m (mean)", "93.6%", "98.6%"],
        ["per-sample energy-fraction by m (5th pct)", "88.9%", "—"],
    ],
)
p("All 10,000 deltas overlay tightly on the same shape (same peaks/troughs at the same ppm), with only "
  "a negligible tail down to cosine 0.16. The dataset-total 98% is energy-weighted, so high-amplitude "
  "samples are even more template-like than the unweighted 93.6%. Conclusion: non-ROI G is a near-fixed "
  "baseline-shaping operator, not per-sample style transfer.")
fig("nonroi_template_universality_ep020.png",
    "Figure 2. Overlay of all per-sample non-ROI deltas on the shared template, with cosine and "
    "energy-fraction histograms (ep020, real channel).")

# ============================================================== 5. CONTENT-DEPENDENT PART
h("5. The 2% content-dependent part is low-rank", 1)
p("PCA of the variable part (L+N) shows even the ~2% content-dependent slice is low-rank, dominated by "
  "one smooth mode:")
table(
    ["Mode", "Real channel", "Imag channel"],
    [
        ["PC1", "54.5%", "52.8%"],
        ["PC2", "10.8%", "18.9%"],
        ["PC3", "6.5%", "9.5%"],
        ["top-3 cumulative", "72%", "81%"],
        ["PCs for 90% variance", "9", "6"],
        ["effective / participation rank", "~3.1", "~3.1"],
    ],
)
p("Spatial identity of PC1 (characterized 2026-06-08): NOT a global baseline mode but a localized "
  "feature at the ROI lower boundary (~2.55–2.66 ppm), just outside the ROI 2.55 edge, abutting the "
  "Cr 3.03 / Glu–NAA region. The real PC1 is a high-frequency seam oscillation (80% of its energy in "
  "130 bins, 82 sign-changes); the imag PC1 is smooth at the same location (low-freq 71%). It is a "
  "deterministic seam effect of the ROI-mask transition combined with input content, not learned "
  "global style.")
p("Important framing note — this is NOT label leakage. The generator never receives concentration "
  "labels (CycleGAN G consumes spectra only), so no leakage channel exists by construction. Because "
  "delta is a deterministic function of sim and sim = render(concentration), delta predicting "
  "concentration is mathematically trivial (so does sim itself). The PC1 alignment with a Cr↔NAA "
  "concentration contrast merely means the non-ROI delta varies most along the input's Cr/NAA axis. "
  "Reviewer-safe statement: “G has no label access; the non-ROI is purely a deterministic function "
  "of the input SIM spectrum, and its 2% sample variation is a low-rank image of input content.”",
  italic=False)

# ============================================================== 6. NOT GAUSSIAN
h("6. The non-ROI is not Gaussian noise (and not any common noise family)", 1)
p("Against a variance-matched i.i.d. Gaussian null (real channel), four orthogonal diagnostics all "
  "point the opposite way:")
table(
    ["Diagnostic", "Non-ROI (real)", "Gaussian null"],
    [
        ["shared-template energy", "93.1%", "0.01%"],
        ["PCA PC1 of variable part", "54.5%", "2.3%"],
        ["autocorr first zero-crossing", "~13 bins", "1 bin"],
        ["low-freq power (first 5 FFT bins)", "10.8%", "0.69%"],
    ],
)
p("Placed on the two axes that distinguish noise families — spectral colour (power-law exponent) and "
  "marginal tail (excess kurtosis):")
bullet("Spectral exponent ≈ −2.22 (real) / −2.14 (imag): brown/red noise (1/f²), steeper than pink (−1), not white (0).")
bullet("Excess kurtosis 28.8 (real) / 31.4 (imag): far heavier-tailed than uniform (−1.2), Gaussian (0), "
       "Laplacian (+3), or impulsive/shot (~8).")
p("No common standard noise occupies the “steeply-coloured AND ultra-heavy-tailed” region the non-ROI "
  "sits in: colored noises (pink/brown) have Gaussian marginals, and heavy-tailed noises (Laplacian/"
  "impulsive) have flat white spectra. The cause is that delta is the pushforward of the sim "
  "distribution through a smooth (low-pass) deterministic operator — smoothness gives the brown "
  "spectrum, sim's sparse-peak structure gives the heavy tails. Combined with being deterministic and "
  "98% shared template, no i.i.d. noise model applies. The imag channel is even more structured "
  "(per-sample cosine 0.993, low-freq power 47.1%, autocorr never crosses zero within 60 lags).")
fig("nonroi_vs_noise_families_ep020_real.png",
    "Figure 3. Non-ROI variable part placed on the spectral-colour vs marginal-tail plane against "
    "common noise families (ep020, real channel).")

# ============================================================== 7. TEMPLATE SOURCE
h("7. What the template represents — a partial baseline shift toward the real domain", 1)
p("Testing m against the empirical sim→real(BigGABA) first-moment gap (mean(real) − mean(sim)):")
table(
    ["Quantity", "Value (ep020, real ch)"],
    [
        ["cosine, template vs real mean-gap (full)", "0.973"],
        ["cosine, template vs real mean-gap (shape only)", "0.974"],
        ["Pearson r, template vs real mean-gap", "0.972"],
        ["cosine vs random control", "−0.04"],
        ["fraction of sim→real mean gap closed by template", "91.5%"],
        ["RMS sim→real gap BEFORE", "0.125"],
        ["RMS fake→real gap AFTER", "0.036"],
        ["cosine significance above chance", "46.4 σ"],
    ],
)
p("Direction confirmed at 46σ above chance: the 98% template IS a first-moment (mean) baseline shift "
  "toward the real domain (AdaIN-style domain matching), and it closes a large fraction of the "
  "mean-gap. But the magnitude is epoch-dependent: regression slopes are ep010 = 1.33 (overshoot), "
  "ep020 = 0.61 (undershoot), ep050 = 1.88 (overshoot). The match DIRECTION is epoch-robust "
  "(cosine ~0.85 real / ~0.96 imag across epochs); the match MAGNITUDE wanders. ep020 happens to be "
  "the minimum-magnitude / minimum-variance frame.")
p("Paper-safe claims: cite the template fraction (98%) and the match DIRECTION (epoch-robust). Do NOT "
  "cite a specific match percentage as a law — the earlier “60% partial match” is an ep020-specific "
  "coincidence and has been retracted as universal.", italic=False)

# ============================================================== 8. AUGMENTATION
h("8. Mechanism — augmentation, not domain matching", 1)
p("Although the operator is descriptively a mean shift toward real, the downstream benefit does NOT "
  "come from matching real. Generated non-ROI realism (1-Wasserstein closure to real, real channel) "
  "decreases monotonically with epoch while downstream accuracy improves monotonically:")
table(
    ["Configuration", "non-ROI realism (W1 closure)", "4-met max MAE"],
    [
        ["no-flow baseline", "0% (no perturbation)", "0.174"],
        ["ep050", "16.0%", "0.133 (best)"],
        ["ep020", "35.6%", "0.143"],
        ["ep010", "68.9%", "0.151"],
        ["strong-D", "88%", "0.168"],
    ],
)
p("More-realistic non-ROI is worse on BOTH the epoch axis and the discriminator-strength axis. The "
  "curve is a biased-U: some perturbation is needed (no-flow is bad), but among perturbations, less "
  "realistic = better. This is corroborated against the actual evaluation set: sim non-ROI is already "
  "nearest the phantom eval set (W1 = 0.017, vs 0.045 to BigGABA), and the generator pushes the fake "
  "AWAY from phantom every epoch — further away = better downstream. So “match real” is falsified "
  "against both BigGABA and the phantom eval set. The non-ROI acts as baseline augmentation: perturbing "
  "the already-phantom-close sim baseline forces MRSNet toward baseline-invariance, improving phantom "
  "generalization; stronger perturbation (ep050, largest ‖m‖) is better, as long as it stays below "
  "the Cr threshold.")
fig("nonroi_realism_vs_downstream.png",
    "Figure 4. Non-ROI realism (W1 closure to real) anti-correlates with downstream 4-met max MAE "
    "across epochs and discriminator strength.")

# ============================================================== 9. PER-MET SPLIT
h("9. Causal experiment — the benefit splits per metabolite", 1)
p("A controlled artificial export (KFold_5-81) keeps the ROI bit-identical to ep050 but replaces the "
  "non-ROI with a phase-scrambled, energy-matched version of the ep050 template (same magnitude and "
  "spectral colour, scrambled phase, cosine to the real template 0.51/0.18). Comparing the artificial "
  "(scrambled) export to the real ep050 export and the no-flow baseline isolates whether each "
  "metabolite needs the SPECIFIC learned non-ROI structure or merely an energy-matched perturbation:")
table(
    ["Metabolite", "no-flow", "ep050 (real non-ROI)", "scrambled (artificial)", "verdict"],
    [
        ["Cr", "0.166", "0.098", "0.177", "structure-dependent (poisoned by scrambling)"],
        ["Gln", "0.209", "0.147", "0.209", "structure-dependent (reverts to baseline)"],
        ["GABA", "0.154", "0.121", "0.119", "augmentation (survives scrambling)"],
        ["Glu", "0.165", "0.164", "0.146", "augmentation (survives scrambling)"],
        ["4-met max", "0.174", "0.133", "0.163", "net worse: Cr poison dominates"],
    ],
)
p("Interpretation: the non-ROI does two separable things.")
bullet("Augmentation metabolites (GABA, Glu): direction-agnostic baseline augmentation — they survive "
       "scrambling (tie or slightly better) and still beat no-flow. Any energy-matched perturbation works.")
bullet("Structure-dependent metabolites (Cr, Gln): require the specific learned gentle non-ROI structure. "
       "Scrambling reverts both to baseline (Cr 0.098→0.177; Gln 0.147→0.209 = exact no-flow). The same "
       "non-ROI→Cr poisoning seen with a strong discriminator appears here, despite the ROI being bit-identical.")
p("CycleGAN's improvement over no-flow is therefore driven by the structure-dependent pair Cr + Gln "
  "(each ≈ −0.06, both fragile) plus GABA augmentation (≈ −0.03); Glu is flat. “Only Cr” understates it: "
  "Cr and Gln are the load-bearing pair sharing the same fragile structure-dependence.")

# ============================================================== 10. WHY CR
h("10. Why Cr needs the specific structure", 1)
p("Two probes localize the mechanism. A local-target test shows the learned non-ROI is BigGABA-directed "
  "everywhere (cosine 0.73–0.96 with BigGABA−sim) but NOT phantom-directed (cosine ~0.2, −0.50 near "
  "Cr), so “local phantom-baseline correction near Cr” is falsified — Cr protection is not via matching "
  "the eval distribution. A saliency probe (mean |dCr/dinput| of the ep050 model over 144 phantoms) "
  "shows the Cr reading is ~50% baseline-sensitive: 0.51–0.54 of Cr's input-gradient lies in non-ROI "
  "bins, clustered at ~2.6 ppm, just below the Cr 3.03 peak. At those Cr-critical bins the scrambled "
  "template differs from the learned one by ~0.06–0.07, i.e. scrambling disturbs exactly the baseline "
  "Cr leans on.")
p("Mechanistic story: the Cr quantifier reads roughly half of its signal off the baseline (especially "
  "near 2.6 ppm). Training on a smooth, consistent learned non-ROI keeps that reading calibrated and "
  "transferable; scrambling (or a high-variance strong-D non-ROI) forces reliance on non-transferable "
  "baseline features, and Cr reverts to baseline. This is about consistency and transferability, not "
  "realism (the learned template is not phantom-directed).")
fig("cr_saliency_nonroi.png",
    "Figure 5. Cr input-gradient saliency over 144 phantoms: ~50% of the sensitivity is in non-ROI bins, "
    "clustered near 2.6 ppm just below the Cr 3.03 peak.")

# ============================================================== 11. CONCLUSIONS
h("11. Conclusions", 1)
bullet("The non-ROI transform is an exact additive operator: ~98% a single fixed low-frequency baseline "
       "template (epoch-robust), plus a ~2% low-rank content-dependent wobble. It is not per-sample style transfer.")
bullet("The template is a partial first-moment baseline shift toward the real domain (direction robust at 46σ; "
       "magnitude epoch-dependent). It is not Gaussian or any common noise family (deterministic, brown-spectrum, "
       "ultra-heavy-tailed).")
bullet("The downstream benefit is baseline augmentation, not domain matching: non-ROI realism anti-correlates "
       "with accuracy across epochs and discriminator strength, and the generator moves away from the phantom eval set.")
bullet("The benefit splits per metabolite: GABA/Glu accept any energy-matched perturbation; Cr and Gln require the "
       "specific learned structure and are poisoned by scrambling. Cr+Gln are the load-bearing fragile pair.")
bullet("The 2% PC1 content variation is a deterministic ROI-seam feature at ~2.6 ppm, not label leakage — the "
       "generator has no label access; the non-ROI is a deterministic image of the input SIM spectrum.")

# ============================================================== APPENDIX
h("Appendix A. Reproduction tools and artifacts", 1)
p("All scripts and artifacts live under models/cyclegan/GAN_check/ (CycleGAN Probe T, ep020 unless noted):")
bullet("decompose_nonroi_transform.py → nonroi_transform_decomp_ep0{10,20,50}.json (scalar energies)")
bullet("visualize_nonroi_decomp.py → nonroi_decomp_structure_ep020.png (9-panel structure)")
bullet("nonroi_template_universality.py → nonroi_template_universality_ep020.png")
bullet("nonroi_distribution.py → nonroi_distribution_ep020_{real,imag}.png")
bullet("nonroi_vs_noise_families.py → nonroi_vs_noise_families_ep020_{real,imag}.png")
bullet("nonroi_vs_gaussian.py → nonroi_vs_gaussian_ep020.png")
bullet("nonroi_template_source.py / probe_nonroi_template_vs_biggaba.py → nonroi_template_vs_biggaba_ep020.json")
bullet("build_artificial_nonroi_export.py → cycle_gan_run/probe_t_ep050_artif/ (scrambled-control export, KFold_5-81)")
bullet("cr_saliency_nonroi.py → cr_saliency_nonroi.png (Cr baseline-sensitivity saliency)")
bullet("nonroi_realism_vs_downstream.png / nonroi_distance_from_phantom_vs_downstream.png (augmentation curves)")

doc.save(OUT)
print("WROTE", OUT)
