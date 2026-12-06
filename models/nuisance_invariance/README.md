# Counterfactual nuisance-invariant quantification

> SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University\
> SPDX-License-Identifier: AGPL-3.0-or-later

## Current reporting metric (2026-10-05)

Use **5-met MAE (Cr/GABA/Gln/Glu/NAA)** as the report headline; default official
max normalization, with all-five breakdowns and fold/seed sample SD. See
`CLAUDE.md` in the repository root. Four-metabolite values, “best” rankings and
GABA-first gates in the dated descriptions below are historical/frozen evidence;
do not relabel their numbers or silently alter executed protocols.


This route treats the simulator as an intervention engine, not as a generator
that must imitate the marginal BigGABA distribution.  For each concentration
vector `c`, it constructs multiple spectra `x(c, nuisance_k)` and asks the
quantifier to agree across nuisance interventions while retaining supervised
accuracy.

The first experiment has three controlled arms:

1. `clean_erm`: clean SIM only.
2. `randomized_erm`: the same fixed nuisance-view bank used by arm 3, without
   an invariance penalty.
3. `counterfactual_invariant`: randomized ERM plus within-content prediction
   variance, `lambda_cf * mean((q_k - mean_k(q_k))^2)`.

The primary causal contrast is arm 3 versus arm 2.  They share the same rows,
labels, fold assignments, view bank, initialization, architecture, optimizer,
and training schedule.  Thus their only intended difference is the
counterfactual penalty.  The clean arm repeats its clean input to the same view
count, keeping forward-pass count matched. `peakshape_sim_a1_seed3101.joblib`
is never used to train these models; it is a held-out peak-shape intervention
challenge evaluated only on each model's held-out fold contents.

## Fold-0 kill gate

Run from the repository root on a host where TensorFlow sees a GPU:

```bash
bash models/nuisance_invariance/run_fold0_pilot.sh
```

The launcher refuses long CPU training.  It creates a two-view bank, trains all
three arms from identical initial weights on fold 0, runs the official phantom
benchmark with `--norm max`, and measures clean-to-A1 prediction stability.
Training labels remain `sum` normalized to match the established CAEQ protocol.

The pilot advances to five folds only if the counterfactual arm improves the
official 4-met-max result or clearly reduces clean-to-A1 instability without a
material accuracy cost.  A lower stability score by itself is not sufficient:
a constant or signal-suppressed predictor is stable but scientifically useless.

## Outputs and interpretation

Generated data and models stay under `outputs/nuisance_invariance/`. Each arm
is saved as a normal MRSNet CAEQ folder (`model.keras` plus `mrsnet.json`). A
relative symlink under `data/model/.../counterfactual_views_v1/` exposes the
same files through the legacy directory grammar parsed by `mrsnet.py
benchmark`; no model is copied. Because the benchmark CLI also writes results
through that path, its JSON files resolve back into the arm's output folder.
`a1_challenge.json` reports:

- clean and A1 MAE under sum-normalized SIM labels;
- counterfactual stability score, the mean prediction SD over the clean/A1 pair;
- mean absolute clean-to-A1 prediction shift.

The official phantom `--norm max` benchmark remains the downstream decision
metric.  The A1 metrics diagnose whether the model became robust to an unseen
peak-shape mechanism; they do not replace the benchmark. `pilot_summary.json`
reports the prespecified counterfactual-minus-randomized contrast and labels its
direction as improvement in both endpoints, accuracy only, stability only, or
neither. It explicitly remains a single-fold kill gate, not an efficacy claim.


Summary commands share existing entry points:

- `python -m models.nuisance_invariance.summarize_pilot --comparison pilot`:
  the original counterfactual single-fold contrast (also the default).
- `--comparison domain`: randomized minus standard-noisy on one fold.
- `--comparison domain-fivefold --folds 0 1 2 3 4`: paired fold summaries,
  sample SD and exact sign-flip p values.
- `python -m models.nuisance_invariance.analysis.benchmark_glu_attribution
  --gate boundary` or `--gate structured-glx`: the original predeclared gates.

Pass `--model-root`, `--output`, and, for pilot/domain summaries, `--challenge-json`.
Schemas, arm names, endpoints, thresholds and single-fold interpretation limits are
unchanged. Historical script names remain local compatibility wrappers; current
launch scripts use the canonical entry points directly.
