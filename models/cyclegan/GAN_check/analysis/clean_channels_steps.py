# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the channel axis (run_clean_core_channels), queued after the axis runs.

Generator training and bank export need CUDA torch, the FCNN/CAEQ fits TensorFlow on the GPU:
the scheduler runs under the TF interpreter (sys.executable), and the torch stages use
MRSNET_TORCH_PYTHON (set by the launcher; falls back to sys.executable).
"""

import os
import sys

from models.cyclegan.GAN_check.analysis import run_clean_core as core
from models.cyclegan.GAN_check.analysis import run_clean_core_channels as ch
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted, py, whole  # noqa: F401

BASE = "outputs/cycle_gan_run/clean_core_channels_20261201_v1"
ME = "models.cyclegan.GAN_check.analysis.run_clean_core_channels"


def torch_py(*args):
  """Command for a CUDA-torch stage."""
  return [os.environ.get("MRSNET_TORCH_PYTHON") or sys.executable, "-m", ME, *map(str, args)]


def steps():
  """Freeze (by hand), per block J/H/L generators and exports, assembly, the fits, then the analysis."""
  s = [whole("channels-freeze", (), None, ((f"{BASE}/launch.json", None),), gpu=False,
             note="run once by hand: run_clean_core_channels freeze")]
  for b in core.BLOCKS:
    for g in ch.GENERATORS:
      s.append(whole(f"channels-gan:{b}/{g}", ("channels-freeze",), torch_py("gan", "--block", b, "--generator", g),
                     ((f"{BASE}/{b}/{g}/gan_step.json", ch.GAN_STATUS),), note="G50"))
      s.append(whole(f"channels-export:{b}/{g}", (f"channels-gan:{b}/{g}",),
                     torch_py("export", "--block", b, "--generator", g),
                     ((f"{BASE}/{b}/caeq/banks/{g}_export.json", None),)))
    s.append(whole(f"channels-assemble:{b}", tuple(f"channels-export:{b}/{g}" for g in ch.GENERATORS),
                   py(ME, "assemble", "--block", b), ((f"{BASE}/{b}/caeq/suite_export_acceptance.json", None),),
                   gpu=False))
  for b in core.BLOCKS:
    for q in core.REPEATS:
      for arm, letter in ch.FCNN_ARMS.items():
        s.append(whole(f"channels-fcnn:{b}/{arm}/Q{q}", (f"channels-assemble:{b}",),
                       py(ME, "fcnn", "--block", b, "--arm", arm, "--repeat", q),
                       ((f"{BASE}/fcnn/{b}/{arm}/Q{q}/cell_status.json", ch.CELL_STATUS),)))
        s.append(whole(f"channels-caeq:{b}/{letter}/Q{q}", (f"channels-assemble:{b}",),
                       py(ME, "caeq", "--block", b, "--arm", letter, "--repeat", q),
                       ((f"{BASE}/{b}/caeq/cell_status/{letter}_Q{q}.json", ch.CELL_STATUS),)))
  cells = [st.name for st in s if st.name.startswith(("channels-fcnn:", "channels-caeq:"))]
  s.append(whole("channels-analyse", tuple(cells), py(ME, "analyse"), ((f"{BASE}/analysis/receipt.json", None),),
                 gpu=False, requires=tuple(ch.core_cells())))
  return s
