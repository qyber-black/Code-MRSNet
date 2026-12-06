# Paired Off/On Flow Design

> SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University\
> SPDX-License-Identifier: AGPL-3.0-or-later

This directory is an isolated design track for a paired `edit_off/edit_on`
generator. It does **not** modify the current single-lane `flow/train_flow.py`
or `flow/export_mrsnet_gan.py` path.

## Why this exists

The current results show a stable pattern:

- single-lane `edit_off` flow helps downstream
- replacing `edit_on` independently hurts dual-lane downstream
- `off flow + original on` is currently the best dual-lane strategy

That points to a structural issue: the current pipeline learns `off` and `on`
independently, then merges them later. The dual-lane downstream model depends
on the pair relation, especially:

- shared frequency drift / phase drift
- shared baseline behaviour
- plausible `difference = edit_on - edit_off`
- edited-peak changes that remain physically consistent

## Design goal

Generate a **paired residual** for each sample:

- `r_off`
- `r_on`

under one shared condition bundle:

- concentration label
- paired content anchors
- paired or shared style token

so that the model can be trained against:

- lane-wise realism
- lane-wise concentration consistency
- cross-lane difference consistency

## Proposed data model

Each paired sample is represented as:

- `sim_off`: `(N, 2, L)`
- `sim_on`: `(N, 2, L)`
- `concentration`: `(N, M)`

Derived tensors:

- `content_off`
- `content_on`
- `content_diff = content_on - content_off`
- `style_view = concat(mask(off), mask(on), mask(on - off))`

For BigGABA paired real spectra, only true `MP_EDIT_ON.csv` / `MP_EDIT_OFF.csv`
pairs are kept.

## Proposed model

1. Shared or lightly coupled content encoders produce:
   - `z_content_off`
   - `z_content_on`
   - optionally `z_content_diff`
2. A paired style encoder sees stacked nuisance-heavy views from both lanes.
3. A paired rectified flow predicts one joint velocity field over:
   - `z_res_off`
   - `z_res_on`
4. A paired residual decoder reconstructs:
   - `delta_off`
   - `delta_on`
5. Output spectra:
   - `fake_off = content_off + delta_off`
   - `fake_on = content_on + delta_on`

## Minimum new losses

Lane-wise losses:

- residual reconstruction
- concentration consistency
- keep-close regularization
- ROI protection

Cross-lane losses:

- `difference_consistency(fake_on - fake_off, content_on - content_off)`
- residual-balance loss so one lane does not absorb everything
- optional shared-drift prior for phase / baseline style

## Recommended rollout order

1. Add paired loaders and paired model components.
2. Build a dry-run trainer that only checks shapes and batch assembly.
3. Train a synthetic-only paired warmup.
4. Add paired BigGABA adaptation.
5. Export a dual-lane `gan_path` directly, without post-hoc merging.

## Non-goals for this directory

- No changes to existing single-lane runs.
- No replacement of `flow/train_flow.py`.
- No replacement of `flow/export_mrsnet_gan.py`.

Those can happen later, after this paired branch proves useful.
