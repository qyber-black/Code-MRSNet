# CFM route — spectral conditional flow matching with a frozen-quantifier label anchor

> SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University\
> SPDX-License-Identifier: AGPL-3.0-or-later

## Current reporting metric (2026-10-05)

Use **5-met MAE (Cr/GABA/Gln/Glu/NAA)** as the report headline; default official
max normalization, with all-five breakdowns and fold/seed sample SD. See
`CLAUDE.md` in the repository root. Four-metabolite values, “best” rankings and
GABA-first gates in the dated descriptions below are historical/frozen evidence;
do not relabel their numbers or silently alter executed protocols.


Opened 2026-08-13. Separate research route (CONTRIBUTING: new model = new `models/<name>/`);
no CycleGAN ROI machinery, no realism-route mechanisms — the label constraint here is the
frozen quantifier, one of the three verified label-protection implementations.

## Hypothesis (single, falsifiable)

The two negatives pressing on free-form spectral generation — k=10 quantile matching and
PC-transport v1 (`experiments/2026-08-realism-baseline/run_{pca_quantile_boundary,
pc_transport_v1}.md`) — both failed with a LINEAR label anchor that reads R²=0.041 from the
transported coefficients. This route tests whether a NONLINEAR anchor (a conv quantifier,
val r≈0.93 incl. on envelope-substituted views) holds the labels where the linear one could not.

## Design

- `train_q_robust.py` — the anchor Q: QEncoder1D on clean SIM + the three envelope-only
  exports as label-preserving views (clean-only Q fails acceptance: envelope Gln/Glu r≈0.43).
- `train_cfm.py` — unconditional OT-CFM (minibatch exact OT, L2 cost), clean SIM (10000) →
  BigGABA donor half (318, rng-12345 perm[:318]; scoring half never touched).
- `export_cfm.py` — Euler ODE + per-step Q-guidance `x -= (lam/N) grad ||Q(x)-y||²`;
  lam=0 = pure transport (disqualification control), one training serves all lam.

## Pre-registered protocol

- lam bracket chosen by LCM gate only (`realism/lcm_probe.py`; disqualify mean4<0.55 or any
  met r<0.2); ALL surviving lam points go downstream — no realism-based selection (realism
  metrics recorded descriptively only; they do not predict downstream, DECISIONS 08-12).
- Verdict = 3-seed 5-fold MRSNet benchmark vs SAME-BATCH anchors (no-flow rerun +
  envelope-only), primary GABA ≤0.113 or paired bootstrap excluding zero; secondary 4-met
  (t + 3/3 direction); Cr/NAA always co-reported; tie = reject; no single-seed decisions.
- Failure criterion: no lam passes gate AND ≥ties envelope-only downstream → spectral
  generation closed (third negative), return to the physics-nuisance plan.

## Artifacts

`outputs/cfm/` — q_robust/, cfm_s{seed}.pt, cand_cfm_lam{L}_s{seed}.joblib. Logs in
`outputs/cfm_*.log`. Records in `experiments/` per mrs-experiment-recorder once results exist.
