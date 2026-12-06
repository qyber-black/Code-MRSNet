# Benchmark Compare

> SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University\
> SPDX-License-Identifier: AGPL-3.0-or-later

## Protocol

- `sim_path`: `/home/jiayuxu/Projects/code-mrs-net-dev-sim/data/sim-spectra/fid-a-2d_2000_4096/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/random/1.0-adc_normal-0.0-0.1/10000-4`
- `mode`: `off`
- `benchmark_path`: `data/benchmark`
- `target_spec_len`: `2048`
- `val_ratio`: `0.1`
- `val_seed`: `42`

## Selected Runs

| Role | Run | Benchmark SWD | Relative Improvement | Primary Quant MAE | Legacy Quant MAE | Content L1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SIM baseline | sim_baseline | 0.04291 | 0.00000 | - | - | - |
| Legacy REG best quant | legacy_reg_teacher_style_50ep | 0.05570 | -0.29793 | 0.07182 | - | - |
| Flow domain-gap-optimal | flow_warmup_qpmv2_clamp002_legacydistill | 0.03989 | 0.07045 | 0.24990 | 0.23807 | 0.02885 |
| Flow quant-balanced | flow_warmup_qpmv2_clamp002_auxfeat_legacydistill | 0.04141 | 0.03510 | 0.20816 | 0.23695 | 0.02878 |

## Conclusions

- Best domain-gap flow is `flow_warmup_qpmv2_clamp002_legacydistill` with benchmark SWD `0.03989` and relative improvement `0.07045`.
- Best quant-balanced flow is `flow_warmup_qpmv2_clamp002_auxfeat_legacydistill` with aux quant MAE `0.20816` while keeping relative improvement `0.03510`.
- Legacy REG still dominates absolute quantification with primary quant MAE `0.07182`, but its benchmark SWD is worse than the SIM baseline.

## Sources

- `sim_baseline`: `/tmp/flow_eval_benchmark_v10_full_10000_clamp002/summary.json`
- `legacy_reg_baseline_50ep`: `/tmp/legacy_reg_baseline_50ep_eval/summary.json`
- `legacy_reg_teacher_style_50ep`: `/tmp/legacy_reg_teacher_style_50ep_eval/summary.json`
- `flow_warmup_clamp002`: `/tmp/flow_eval_benchmark_v10_full_10000_clamp002/summary.json`
- `flow_warmup_clamp002_lambda_conc16`: `/tmp/flow_eval_benchmark_v11_full_10000_clamp002_lconc16/summary.json`
- `flow_warmup_qpmv2_clamp002_lambda_conc16`: `/tmp/flow_eval_benchmark_v12_full_10000_qpmv2_clamp002_lconc16/summary.json`
- `flow_warmup_qpmv2_clamp002_legacydistill`: `/tmp/flow_eval_benchmark_v14_full_10000_legacydistill/summary.json`
- `flow_warmup_qpmv2_clamp002_auxq_legacydistill`: `/tmp/flow_eval_benchmark_v15_full_10000_auxq_legacy/summary.json`
- `flow_warmup_qpmv2_clamp002_auxfeat_legacydistill`: `/tmp/flow_eval_benchmark_v16_full_10000_auxfeat_legacy/summary.json`
