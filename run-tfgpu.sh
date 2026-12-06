#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later
# Launcher for the TensorFlow-GPU interpreter.
#
# Historically this pointed at a separate .venv-tfgpu holding tf-nightly[and-cuda],
# whose CUDA/cuDNN libs shipped as pip wheels under site-packages/nvidia/*/lib and
# needed LD_LIBRARY_PATH assembled by hand or TF fell back to CPU silently.
# The conda env `mrsnet` carries TF 2.20 with its CUDA stack already resolvable,
# so the wrapper became a thin exec kept only so existing PY_TF="./run-tfgpu.sh"
# call sites keep working.
#
# 2026-08-10: that thin version silently fell back to $HERE/.venv (the PyTorch venv,
# TF 2.15 with no CUDA) on any host where the conda env is absent, and MRSNet then ran
# a 5-fold on CPU — same maths, ~4x the wall clock, and no error to notice it by. The
# resolution order below restores the .venv-tfgpu path with its LD_LIBRARY_PATH so a
# missing conda env degrades to the GPU venv rather than to CPU. Selection is announced
# on stderr because a silent CPU fallback is exactly what went wrong.
#
# Order: $MRSNET_PYTHON  >  conda env `mrsnet`  >  .venv-tfgpu (+CUDA libs)  >  .venv
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_announce() { [[ -n "${MRSNET_PYTHON_QUIET:-}" ]] || echo "[run-tfgpu] interpreter: $1" >&2; }

# 1. Explicit override always wins.
if [[ -n "${MRSNET_PYTHON:-}" ]]; then
  _announce "\$MRSNET_PYTHON=${MRSNET_PYTHON}"
  exec "${MRSNET_PYTHON}" "$@"
fi

# 2. conda env `mrsnet`, if this host has one.
for _c in "${CONDA_PREFIX:-}/envs/mrsnet" "${HOME}/miniconda3/envs/mrsnet" \
          "${HOME}/anaconda3/envs/mrsnet" "/opt/conda/envs/mrsnet"; do
  if [[ -x "${_c}/bin/python" ]]; then
    _announce "conda env mrsnet (${_c})"
    exec "${_c}/bin/python" "$@"
  fi
done

# 3. .venv-tfgpu. Its CUDA/cuDNN ship as pip wheels, so LD_LIBRARY_PATH must be
#    assembled or TF registers no GPU and drops to CPU without failing.
if [[ -x "${HERE}/.venv-tfgpu/bin/python" ]]; then
  _cuda_libs="$(ls -d "${HERE}"/.venv-tfgpu/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')"
  if [[ -n "${_cuda_libs}" ]]; then
    export LD_LIBRARY_PATH="${_cuda_libs}${LD_LIBRARY_PATH:-}"
    _announce ".venv-tfgpu (+$(printf '%s' "${_cuda_libs}" | tr ':' '\n' | grep -c .) CUDA lib dirs)"
  else
    _announce ".venv-tfgpu (no bundled CUDA libs found — TF may fall back to CPU)"
  fi
  exec "${HERE}/.venv-tfgpu/bin/python" "$@"
fi

# 4. Last resort: the PyTorch venv. TF here has no CUDA, so say so loudly.
echo "[run-tfgpu] WARNING: falling back to .venv (PyTorch venv); its TensorFlow has no CUDA," >&2
echo "[run-tfgpu]          so MRSNet will run on CPU. Set MRSNET_PYTHON to override." >&2
exec "${HERE}/.venv/bin/python" "$@"
