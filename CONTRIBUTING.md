# Repository layout & conventions

> SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University\
> SPDX-License-Identifier: AGPL-3.0-or-later

This project is a shared MRSNet quantification base plus several **generative
sim-to-real routes** (CycleGAN, Flow, REG, and future models). To keep it
sustainable as models are added, follow the layout and rules below.

## Layout

```
mrsnet/                 Shared base: quantifier (cnn/autoencoder/ae_quantifier/qnet),
                        data (dataset/spectrum/basis/molecules), benchmark
                        (analyse/compare/selection). Installed editable (import mrsnet.* anywhere).
  gan_torch/            Shared GAN primitives only (cyclegan_1d, image_pool, lr_scheduler).
models/                 One self-contained directory per generative model.
  cyclegan/             cyclegan_train_torch, gan_main, pretrain_FCAE, clean_fft_plot, README, and
                        GAN_check/ (export_cyclegan_mrsnet_gan, sweep, test, analysis/, figures/)
  flow/                 (self-contained flow route)
  reg/                  (REG route — lives on route/reg branch)
  <newmodel>/           A new model = a new directory here. Do not touch other models.
tools/                  Cross-model utilities (visualize, aggregate, estimate_noise, ...).
experiments/            Cross-model records: DASHBOARD, DECISIONS, index, per-route write-ups.
mrsnet.py, run.py       Top-level generic entry points.
run_cyclegan_experiment.sh   CycleGAN orchestration entry (stays at root; its REPO_ROOT logic
                             assumes it sits at the repo root).
```

## Rules (what makes it sustainable)

1. **Shared code has one home and one owner.** Anything used by more than one model
   — the MRSNet base, GAN primitives, data loading, the benchmark protocol — lives
   under `mrsnet/` and evolves there only. Do not fork it per model.
2. **Each model is self-contained under `models/<name>/`.** Its training / export /
   eval code goes there and nowhere else. A model-specific GAN variant (e.g.
   `reg_cyclegan_1d.py`) belongs in `models/reg/`, not in the shared `mrsnet/gan_torch/`.
3. **A new model = a new `models/<name>/` directory.** Never add model code to the repo
   root or to another model's directory.
4. **Cross-model records stay in `experiments/`.** The DASHBOARD compares all routes at
   once; keep it in one place.

## Reporting

Reports and current result summaries use **5-met MAE**, including NAA, with
normalization and fold/seed uncertainty stated. The complete reporting rule is
in `CLAUDE.md`; historical 4-met results retain their original labels.

## Running

Run everything **from the repository root** (`python models/cyclegan/gan_main.py ...`).
Scripts under `models/<name>/` that import the root-level `GAN_options` carry a small
`sys.path` bootstrap so they resolve the repo root regardless of CWD.
`mrsnet` is an editable install, so `import mrsnet.*` — including the shared data helpers in
`mrsnet/generative_data.py` — works from anywhere without a bootstrap.

## Branches

Each model is developed on its own branch off the shared base
(`cyclegan-review`, `route/flow`, `route/reg`; new models branch from the base too).
`master` is the group's protected mainline; it is merged only after a route is mature
and reviewed. A model branch should only add its own `models/<name>/` directory and
records — **it must not modify shared code**, otherwise the shared base diverges across
branches (which has already happened for `cyclegan_1d.py` / `GAN_options.py` and is
pending consolidation).

## Pending consolidation (known debt)

- `GAN_options.py` is shared base code (used by cyclegan + reg; flow does not use it) but
  still sits at the repo root. It should move into `mrsnet/` too, but it carries
  CycleGAN-specific ROI options that should first be split out to `models/cyclegan/` —
  deferred until it can be done with test coverage. (`GAN_fuction.py` was moved to
  `mrsnet/generative_data.py` on 2026-07-25; it was clean shared data code with no
  model-specific parts, so it moved without splitting.)
- The shared files `cyclegan_1d.py` and `GAN_options.py` have **diverged** between
  `cyclegan-review` and `route/flow`+`route/reg` — in both cases because CycleGAN-specific
  code (the ROI-noise generator, the ROI options) was added into them. Before the next
  cross-branch merge, pull those CycleGAN-specific parts out into `models/cyclegan/` so the
  shared originals converge. The other shared files — `generative_data.py`, `dataset.py`,
  `analyse.py` — are essentially unchanged across branches.
