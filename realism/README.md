# realism — measuring how real a candidate spectra set is

> SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University\
> SPDX-License-Identifier: AGPL-3.0-or-later

Route-neutral. Nothing here trains or defines a generative model; it only measures datasets and
records what the measurements said. Any producer can be scored: clean SIM, physics-flow, CycleGAN
exports, the bridge, the non-generative per-sample paste, or anything added later.

The protocol these tools implement is `experiments/GENERATED_SPECTRA_VALIDATION_PROTOCOL.md`
(section 2 = realism panel, section 3 = concentration preservation, section 8 = this
implementation). Cross-route research decisions stay in `experiments/DECISIONS.md`, per
`CONTRIBUTING.md`. Run records live with every other campaign under `experiments/YYYY-MM-topic/`
(`runs.md` + `summary.md`; moved out of `realism/experiments/` 2026-09-06):
`2026-08-realism-baseline`, `2026-09-c2st-attention`.

## Layout

```text
realism/
├── two_sample_panel.py            realism panel: D&C, P&R, C2ST, MMD + permutation
├── realism_gap_decomposition.py   splits a gap by ppm band and by physical axis
├── export_candidate.py            builds candidate exports (envelope / mask_bands / broaden / phase)
├── lcm_probe.py                   concentration-preservation probe (disqualify-only, not a predictor)
├── sweep_linewidth.py, gpu_ops.py per-axis sweeps and GPU kernels
├── backfill_metrics.py            every surviving export × every metric → one wide table
├── plot_backfill_trends.py        trend pages from the wide table
├── extract_quantifier_features.py + quantifier_feature_metrics.py   frozen-CAEQ feature-space metrics
└── phantom_reference_metrics.py   phantom-referenced ph_* columns
```

Generated artifacts never live here — matrices cache to `outputs/cache/two_sample_panel/` and
results write to `outputs/realism/`.

## Running

```bash
# realism panel; sim:/biggaba: load through the same preprocessing the exports use
./.venv/bin/python realism/two_sample_panel.py \
    --real "biggaba:/home/newintern/Projects/data-biggaba/processed_big_gaba" \
    --fake "sim:data/sim-spectra/fid-a-2d_2000_4096/.../10000-1" \
    --label clean_SIM --max_n 400 --n_perm_c2st 0 \
    --json_out outputs/realism/<name>.json

# where the gap lives, once the matrices are cached
./.venv/bin/python realism/realism_gap_decomposition.py
```

First run of a `sim:` source pays ~40 min to deserialise the 10000-spectrum joblib; it is cached
afterwards and later runs are seconds. `--n_perm_c2st 0` skips the C2ST permutation null, which is
the expensive part; the REAL-vs-REAL row is the calibration that matters.

## Two things to know before reading any number

**Read against the REAL-vs-REAL row, never against 0.5 or 1.0.** On 2048-point spectra a classifier
separates any two finite samples more easily as dimension grows, so the attainable bar is the
reference set split in half, not the textbook ideal.

**Realism alone is not admissible.** An unconditional two-sample distance is minimised by
collapsing the generated concentration distribution onto the reference's narrower band, which
destroys the labels while every number here improves. Pair any realism claim with the
concentration-preservation probe of protocol section 3.

## Current state (2026-08-14)

**Baseline gap.** Clean SIM vs BigGABA is fully separable (C2ST 1.000 against a 0.492 bar; all four
manifold metrics 0.000; MMD^2 1.0953); dominant physical axes = line width (SIM 0.29x real) and
inverted high-frequency content (3.60x). At this distance D&C / P&R / C2ST sit on floors/ceilings —
use MMD^2 and per-axis distances while improving. See `experiments/2026-08-realism-baseline/`.

**Acceptance rule (DECISIONS 08-12).** The realism panel *nominates* components; acceptance = 3-seed
end-to-end downstream A/B vs the standing candidate, one component at a time. The LCM probe is
disqualify-only — its positive signals predicted nothing in three clean instances.

**Component ladder: CLOSED 08-14 (DECISIONS 08-14).** Standing candidate = **clean SIM + real
BigGABA envelope (alpha=1, held-out donors, no phase) = 0.15628 ± 0.00239** vs no-flow 0.16954 —
the only arm ever to beat the baseline (GABA 0.1129 ties project best, Gln 0.1244 project best;
open damage Cr +0.060, NAA +0.043). Six components on top of it all rejected at 3 seeds: phase
(+0.028), mask2/mask3 (+0.013/+0.015), bout (+0.027), PC-transport alpha=0.25 (+0.009; alpha=1
LCM-disqualified). Band-local accounts of the Cr/NAA damage are falsified twice over. Live lead =
alpha axis: alpha=2.0 ties alpha=1 with Cr −0.022 / NAA −0.011 (`KFold_5-1011..1016`).

**Metric backfill (`runs.md (run_metric_backfill_thismachine)`): complete, 79 rows × 190 columns.** Best
realism→downstream predictor = in-vivo fine-scale band-GABA MMD (`iv_mmd2_s0.25_bGABA`, Spearman
≈ +0.62 aggregate). Quantifier-feature space falsified (signal decays with task depth,
0.62→0.46→0.29→0); phantom reference ties in-vivo; composites closed. Pre-registration DEFERRED
(user decision 08-14); only LCM per-metabolite pairing / CRLB remains unexplored.
