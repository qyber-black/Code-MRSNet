# Flow Framework

> SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University\
> SPDX-License-Identifier: AGPL-3.0-or-later

This directory contains a standalone flow-based domain-adaptation framework for the `SIM -> EXP` MRS problem. It does not modify the existing GAN training code.

## Design

The framework explicitly separates:

- `content`: metabolite-driven structure that should remain stable
- `residual`: experimental nuisance such as baseline drift, line broadening, phase, shift, and noise floor

The target synthesis path is:

```text
c -> PM -> x_content -> E_c -> z_c
masked real or residual-like view -> StyleEncoder -> s
eps, z_c, c, s -> RectifiedFlow -> z_r
z_r, z_c -> ResidualDecoder -> r_hat
x_fake = D_c(z_c) + r_hat
```

## Data Policy

- `SIM_clean / SIM_aug / BigGABA_real` are used for training.
- `benchmark_real` is reserved for final evaluation only.
- No stage assumes that a shared autoencoder latent is additive. Residuals are defined in spectrum space first, then encoded with a dedicated residual branch.

## Training Stages

1. `train_qpm.py`
   Trains a SIM-only teacher quantifier and fits the linear physics model.
2. `train_autoencoder.py`
   Trains the content autoencoder on `PM(c)` and `SIM_clean`.
3. `train_flow.py`
   Trains the residual autoencoder, masked style encoder, and conditional rectified flow.
   Stage D uses controlled synthetic nuisance for warm start.
   Stage E uses BigGABA pseudo-content only as weak conditioning.
4. `eval_flow.py`
   Runs benchmark-blind evaluation and reports concentration preservation plus domain-gap metrics.

## Execution

Recommended invocation style:

```bash
MPLCONFIGDIR=/tmp/mplconfig python -m flow.train_qpm --sim-path <path> --biggaba-root <path> --mode off --output-dir flow_runs/qpm
MPLCONFIGDIR=/tmp/mplconfig python -m flow.train_autoencoder --sim-path <path> --biggaba-root <path> --mode off --qpm-ckpt flow_runs/qpm/qpm_best.pt --lambda-teacher 0.0 --output-dir flow_runs/content_ae
MPLCONFIGDIR=/tmp/mplconfig python -m flow.train_flow --sim-path <path> --biggaba-root <path> --mode off --sample-steps 4 --max-val-batches 8 --qpm-ckpt flow_runs/qpm/qpm_best.pt --ae-ckpt flow_runs/content_ae/content_ae_best.pt --output-dir flow_runs/flow
MPLCONFIGDIR=/tmp/mplconfig python -m flow.eval_flow --sim-path <path> --biggaba-root <path> --benchmark-path data/benchmark --mode off --sampling-steps 4 --qpm-ckpt flow_runs/qpm/qpm_best.pt --ae-ckpt flow_runs/content_ae/content_ae_best.pt --flow-ckpt flow_runs/flow/flow_best.pt --output-dir flow_runs/eval
```

## Recommended Presets

The current `off` experiments have split into two useful targets:

- `presets/off_domain_gap_optimal.json`
  Uses the conservative residual + legacy quantifier distillation setup that gives the best benchmark domain gap.
- `presets/off_quant_balanced.json`
  Uses the auxiliary quantifier + feature distillation setup that gives the best quantification tradeoff while staying better than the SIM baseline on benchmark SWD.

The curated benchmark comparison lives in:

- `benchmark_compare_20260413.json`
- `benchmark_compare_20260413.md`

You can regenerate the markdown report with:

```bash
python -m flow.generate_benchmark_report --compare-json flow/benchmark_compare_20260413.json --output-md flow/benchmark_compare_20260413.md
```

## Current Scope

The first implementation favors explicit module boundaries and executable training loops over maximum model complexity. It is intended to be the clean base for later experiments such as stronger uncertainty estimation, style-bank sampling, or richer decoder adaptation.
