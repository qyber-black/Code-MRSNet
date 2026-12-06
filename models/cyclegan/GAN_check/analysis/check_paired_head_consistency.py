# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""On B1.2 ckpt, run forward over the SIM dataset to compute per-sample
netQ(fake_off) and netQ_paired(sim_on, fake_off) concentration readouts.
Report per-metabolite mean signed difference and abs difference, plus
correlation/agreement structure to test whether the two heads disagree more
on Glu than on other metabolites — which would mean the consistency loss
pulls netQ in the wrong direction on Glu specifically.

Comparison: also run the same on A1 (which has no netQ_paired) to anchor.
"""

from __future__ import annotations
import os as _os
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../.."))  # repository root

from pathlib import Path

import numpy as np
import torch

from mrsnet.generative_data import build_sim_reg_arrays, export_ds_with_concentrations
from mrsnet.gan_torch.reg_cyclegan_1d import load_reg_model_for_inference

REPO = Path(_REPO)
SIM_PATH = (
    REPO
    / "data/sim-spectra/fid-a-2d_2000_2048/siemens/123.23/2.0/Cr-GABA-Gln-Glu-NAA/megapress/random/1.0-adc_normal-0.0-0.03/10000-1"
)
B12_DIR = REPO / "models/cyclegan/GAN_check/reg_v1_pilot/B1_lambda3p0"
TARGET_LEN = 2048
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 64

print(f"[glu-consistency] device={DEVICE}")
model = load_reg_model_for_inference(str(B12_DIR), "OFF_REG", DEVICE)
model.eval()
print(
    f"[glu-consistency] cfg paired_joint_q={model.cfg.paired_joint_q}, "
    f"q_aux_channels={model.cfg.q_aux_channels}, lambda_q_ensemble={model.cfg.lambda_q_ensemble}"
)
mets = list(["Cr", "GABA", "Gln", "Glu", "NAA"])

print("[glu-consistency] loading SIM off (clean) + on (clean) + diff (clean)")
sim_ds, sim_on, conc_on, sim_off, conc_off = build_sim_reg_arrays(
    str(SIM_PATH), "paired", TARGET_LEN, force_clean=True, normalise=True, norm="none"
)
diff_arr, _ = export_ds_with_concentrations(sim_ds, "difference", TARGET_LEN, normalise=True, norm="none")
print(f"[glu-consistency] sim_off={sim_off.shape} sim_on={sim_on.shape} diff={diff_arr.shape}")
N = sim_off.shape[0]

q_target = np.asarray(conc_off, dtype=np.float32)  # 10000 x 5
netq_pred = np.empty_like(q_target)         # netQ(fake_off) -> physics quantity
netq_paired_pred = np.empty_like(q_target)  # netQ_paired(sim_on, fake_off) -> physics quantity

with torch.no_grad():
  for start in range(0, N, BATCH):
    stop = min(start + BATCH, N)
    sim_b = torch.from_numpy(np.asarray(sim_off[start:stop], dtype=np.float32)).to(DEVICE)
    on_b = torch.from_numpy(np.asarray(sim_on[start:stop], dtype=np.float32)).to(DEVICE)
    aux_b = torch.from_numpy(np.asarray(diff_arr[start:stop], dtype=np.float32)).to(DEVICE)
    out = model.forward_step(sim_b, q_aux_input=aux_b, paired_sim_on=on_b)
    # 6-tuple: pred, ideal, fake, rec, joint_pred, joint_rec
    _, _, _, rec_params, _joint_pred, joint_rec = out
    rec_q = model.physics.param_to_quantity(rec_params).cpu().numpy().astype(np.float32)
    joint_q = model.physics.param_to_quantity(joint_rec).cpu().numpy().astype(np.float32)
    netq_pred[start:stop] = rec_q
    netq_paired_pred[start:stop] = joint_q

# Per-metabolite stats
print("\n=== B1.2: netQ vs netQ_paired on fake_off (over 10000 SIM samples) ===")
print(
    f"{'met':<6}{'netQ MAE':>11}{'paired MAE':>13}"
    f"{'mean diff':>13}{'std diff':>11}{'|diff| mean':>13}{'corr':>8}"
)
for i, m in enumerate(mets):
  mae_q = float(np.mean(np.abs(netq_pred[:, i] - q_target[:, i])))
  mae_p = float(np.mean(np.abs(netq_paired_pred[:, i] - q_target[:, i])))
  diff = netq_pred[:, i] - netq_paired_pred[:, i]
  mean_d = float(np.mean(diff))
  std_d = float(np.std(diff))
  abs_d = float(np.mean(np.abs(diff)))
  corr = float(np.corrcoef(netq_pred[:, i], netq_paired_pred[:, i])[0, 1])
  print(
      f"{m:<6}{mae_q:>11.5f}{mae_p:>13.5f}"
      f"{mean_d:>13.5f}{std_d:>11.5f}{abs_d:>13.5f}{corr:>8.4f}"
  )

# Bias direction: do they pull same direction or opposite?
print("\n=== Each head's signed bias relative to ground-truth conc ===")
print(f"{'met':<6}{'netQ bias':>11}{'paired bias':>13}{'same dir?':>11}")
for i, m in enumerate(mets):
  nq_bias = float(np.mean(netq_pred[:, i] - q_target[:, i]))
  np_bias = float(np.mean(netq_paired_pred[:, i] - q_target[:, i]))
  same = (nq_bias * np_bias) > 0
  print(f"{m:<6}{nq_bias:>11.5f}{np_bias:>13.5f}{('yes' if same else 'NO'):>11}")
