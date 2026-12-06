# CycleGAN sim-to-real route

> SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University\
> SPDX-License-Identifier: AGPL-3.0-or-later

## Current reporting metric (2026-10-05)

Use **5-met MAE (Cr/GABA/Gln/Glu/NAA)** as the report headline; default official
max normalization, with all-five breakdowns and fold/seed sample SD. See
`CLAUDE.md` in the repository root. Four-metabolite values, “best” rankings and
GABA-first gates in the dated descriptions below are historical/frozen evidence;
do not relabel their numbers or silently alter executed protocols.


A 1D CycleGAN that maps simulated MRS spectra (domain A) toward the real
experimental domain (domain B), producing augmented training data for the
downstream MRSNet quantifier. The generated spectra are evaluated by training
MRSNet 5-fold on them and benchmarking on held-out phantoms.

## Result

Project-best benchmark: **KFold_5-9 = 0.14330 ± 0.00456** (4-met max-norm,
5-fold), delivered by structural ROI noise injection. The primary objective GABA
reaches ~0.131 (−15% vs baseline) and the win is carried by GABA, Gln, and Glu.
3-seed headline 0.1485 ± 0.004.

Honest scope: the 4-met/GABA result does not require the generator — a
non-generative per-sample real-baseline paste ties it (0.14293) with a better
GABA (0.118). The generator's differentiated value is confined to Cr (~0.093),
the secondary metabolite in this project.

## Mechanism

The generator is split into an in-ROI region (metabolite peaks) and a non-ROI
region (baseline / lineshape texture), handled differently:

- **In-ROI** is structurally locked, not learned:
  `fake_exp[ROI] = real_sim[ROI] + alpha * highpass(real_BigGABA)[ROI]`.
  The generator cannot alter peak amplitudes, which removes the
  concentration-drift failure mode of adversarial training.
- **Non-ROI** is the generator's learned baseline/lineshape style.
- **ROI-masked discriminator**: the experiment discriminator sees `x * (1 - roi_mask)`,
  so it is blind to concentration and only pushes the non-ROI baseline toward realism.
- **Weak discriminator** (shrunk width, low `lr_D_sim`, `g_steps=2`, detached
  cycle_exp): the adversarial term acts as a light regulariser, not a realism
  engine. The non-convergent loss is the intended working regime.

The injected ROI signal is real, structured peak texture (not white/Gaussian);
`fake - sim` inside the ROI equals `0.5 * highpass(real BigGABA)` to float32 eps.

## Running the experiment

A single entry point reproduces the full pipeline; edit the CONFIG block at the
top, then select stages:

```bash
./run_cyclegan_experiment.sh all          # train -> sweep -> export -> eval
./run_cyclegan_experiment.sh train         # CycleGAN training only
./run_cyclegan_experiment.sh export eval   # export joblib, then MRSNet 5-fold
./run_cyclegan_experiment.sh figures       # regenerate analysis figures
```

Stages:

| Stage   | What it does | Tool |
|---------|--------------|------|
| train   | Train G_sim_to_exp with ROI noise injection | `models/cyclegan/cyclegan_train_torch.py` |
| sweep   | Extract best-epoch (ep020) generator weights | `GAN_check/sweep_cyclegan_checkpoints.py` |
| export  | Generate the fake-spectra joblib for MRSNet | `GAN_check/export_cyclegan_mrsnet_gan.py` |
| eval    | MRSNet 5-fold training + per-fold phantom benchmark | `mrsnet.py` (via `run-tfgpu.sh`) |
| figures | Regenerate analysis/paper figures | scripts under `GAN_check/` |

## Code navigation

| File | Role |
|------|------|
| `run_cyclegan_experiment.sh` | Unified, arg-driven experiment entry (start here) |
| `models/cyclegan/gan_main.py` | CLI dispatcher (`--entry train/test/plot`) |
| `GAN_options.py` | All argparse option definitions |
| `models/cyclegan/cyclegan_train_torch.py` | Training loop, lane setup, checkpoint/validation logic |
| `mrsnet/gan_torch/cyclegan_1d.py` | Model primitives: generators, discriminators, GAN loss, training core |
| `mrsnet/generative_data.py` | Shared data loading (SIM / BigGABA / benchmark) helpers |
| `GAN_check/export_cyclegan_mrsnet_gan.py` | Export generated spectra to a joblib |
| `GAN_check/figures/` | Key paper figures + `README.md` mapping each figure to its script |

## Paired ROI acquisition diagnostics

`GAN_check/analysis/probe_roi_paired_acquisition_subspace.py` fits a protected,
low-rank paired ON/OFF transport using the existing seed-143 BigGABA training
pool. It evaluates cross-fit stability and concentration/Cr/NAA-width safety on
separate SIM identities. Optional modes diagnose shared OFF normalisation,
projective anchors, radial anchor coordinates and circular phase coordinates.
These are upstream feasibility checks; the script does not launch CycleGAN or
downstream MRSNet training. It requires existing SIM exports, donor parameters
and the source dataset. Inspect the complete options from the repository root:

```bash
.venv/bin/python models/cyclegan/GAN_check/analysis/probe_roi_paired_acquisition_subspace.py --help
```

The source is also imported by the physical-identifiability diagnostics for its
frozen quantifier helpers. Preserve historical receipts and source hashes when
changing it; numerical feasibility does not establish benchmark efficacy.

## Physical ROI diagnostics

`GAN_check/analysis/probe_roi_physical_identifiability.py` checks synthetic
native-FID/ROI parameter recovery, phase observability, export safety and
quantifier nuisance sensitivity. It reuses the existing renderer, source loader
and quantifier helpers. Run it from the repository root; `--help` lists the modes.

The plans under `experiments/2026-10-roi-physical-identifiability/` include
`phase_observable_plan.md`,
`native_export_safety_plan.md`, `phase_gauge_attribution_plan.md`,
`q_nuisance_calibration_plan.md`, `profiled_q_plan.md`,
`phase_consistency_plan.md` and `component_shape_phase_plan.md`.
Its original recovery design is recorded in `plan.md`. These are source-side
experiment contracts; several are verified against frozen hashes. Preserve
their bytes when consolidating prose. Historical receipts, basis/source banks,
the water reader and generated arrays remain local inputs under `outputs/`.

These checks establish synthetic feasibility only. They do not launch CycleGAN
or downstream MRSNet training; organising the files does not require retraining.

## Key training knobs (defaults in the script reproduce Probe T)

| Flag | Meaning |
|------|---------|
| `--cyc_roi_noise_inject` | Enable structural ROI noise injection |
| `--cyc_roi_noise_alpha` | Injected real-noise scale in the ROI (0.5 is the concave optimum) |
| `--cyc_keep_roi_ppm_ranges` | ppm windows that define the locked ROI |
| `--cyc_exp_discriminator_view roi_mask` | ROI-masked discriminator (blind to concentration) |
| `--cyc_weak_discriminator`, `--lr_D_sim`, `--cyc_g_steps` | Weak-D regime |
| `--cyc_lambda_cycle_exp`, `--cyc_detach_cycle_exp` | Asymmetric, detached cycle_exp |

The headline checkpoint is **epoch 20** of a 50-epoch schedule; epochs 10-50 all
beat the no-flow baseline (outcome-reproducible), and training past epoch 50
degrades back toward baseline.
