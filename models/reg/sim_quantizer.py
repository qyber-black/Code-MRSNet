# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from mrsnet.basis import Basis
from mrsnet.dataset import Dataset
from mrsnet.gan_torch.cyclegan_1d import _as_cl


class LinearLCMQuantizer1D(nn.Module):
  def __init__(self, basis: np.ndarray, ridge: float = 1e-4, nonnegative: bool = True):
    super().__init__()
    basis_arr = np.asarray(basis, dtype=np.float32)
    if basis_arr.ndim != 3:
      raise ValueError('basis must have shape (M, C, L)')
    basis_flat = basis_arr.reshape(basis_arr.shape[0], -1)
    reg = max(float(ridge), 1e-8) * np.eye(basis_flat.shape[0], dtype=np.float32)
    gram = basis_flat @ basis_flat.T
    quantizer = basis_flat.T @ np.linalg.inv(gram + reg)

    self.ridge = float(ridge)
    self.nonnegative = bool(nonnegative)
    self.register_buffer('basis', torch.from_numpy(basis_arr))
    self.register_buffer('quantizer', torch.from_numpy(quantizer.astype(np.float32)))

  @classmethod
  def from_data(
      cls,
      spectra: np.ndarray,
      concentrations: np.ndarray,
      ridge: float = 1e-4,
      nonnegative: bool = True,
  ) -> 'LinearLCMQuantizer1D':
    spec = _as_cl(spectra)
    conc = np.asarray(concentrations, dtype=np.float32)
    if spec.shape[0] != conc.shape[0]:
      raise ValueError('spectra and concentrations must have the same number of samples')
    spec_flat = spec.reshape(spec.shape[0], -1)
    reg = max(float(ridge), 1e-8) * np.eye(conc.shape[1], dtype=np.float32)
    basis_flat = np.linalg.solve((conc.T @ conc) + reg, conc.T @ spec_flat)
    basis = basis_flat.reshape(conc.shape[1], spec.shape[1], spec.shape[2])
    return cls(basis=basis, ridge=ridge, nonnegative=nonnegative)

  def estimate_concentrations(self, spectra: torch.Tensor) -> torch.Tensor:
    spec_flat = spectra.reshape(spectra.shape[0], -1)
    conc = spec_flat @ self.quantizer
    if self.nonnegative:
      conc = torch.clamp_min(conc, 0.0)
    return conc

  def reconstruct(self, concentrations: torch.Tensor) -> torch.Tensor:
    return torch.einsum('bm,mcl->bcl', concentrations, self.basis)


def _repo_data_dirs() -> tuple[Path, list[str]]:
  repo_root = Path(__file__).resolve().parents[2]
  path_basis = repo_root / 'data' / 'basis'
  search_basis = [str(repo_root / 'data' / 'basis-dist')]
  return path_basis, search_basis


def parse_sim_path_basis_params(sim_path: str | Path) -> dict:
  sim_path = Path(sim_path).resolve()
  parts = sim_path.parts
  if 'sim-spectra' in parts:
    rel_parts = parts[parts.index('sim-spectra') + 1:]
  else:
    rel_parts = parts[-9:]
  if len(rel_parts) < 6:
    raise ValueError(f'Unable to parse simulation basis metadata from path: {sim_path}')

  match = re.fullmatch(r'(.+)_([0-9]+)_([0-9]+)', rel_parts[0])
  if match is None:
    raise ValueError(f'Unable to parse source/sample metadata from path segment: {rel_parts[0]}')

  linewidth_str = rel_parts[3]
  return {
      'source': match.group(1),
      'sample_rate': int(match.group(2)),
      'samples': int(match.group(3)),
      'manufacturer': rel_parts[1],
      'omega': float(rel_parts[2]),
      'linewidth': None if linewidth_str.lower() == 'none' else float(linewidth_str),
      'metabolites': rel_parts[4].split('-'),
      'pulse_sequence': rel_parts[5],
  }


def build_basis_spectra_from_sim_path(
    sim_path: str | Path,
    acquisition: str,
    target_len: int,
    metabolite_names: Optional[list[str]] = None,
) -> tuple[np.ndarray, dict]:
  params = parse_sim_path_basis_params(sim_path)
  if metabolite_names is None:
    metabolite_names = list(params['metabolites'])
  else:
    metabolite_names = list(metabolite_names)

  path_basis, search_basis = _repo_data_dirs()
  basis = Basis(
      metabolites=sorted(metabolite_names),
      source=params['source'],
      manufacturer=params['manufacturer'],
      omega=params['omega'],
      linewidth=params['linewidth'],
      pulse_sequence=params['pulse_sequence'],
      sample_rate=params['sample_rate'],
      samples=params['samples'],
  ).setup(str(path_basis), search_basis=search_basis)

  basis_rows = []
  for metabolite in metabolite_names:
    one_hot = {name: 1.0 if name == metabolite else 0.0 for name in metabolite_names}
    spectra, _ = basis.combine(one_hot, f'basis_{metabolite}')
    exported = Dataset._export_spectra(
        spectra,
        [acquisition],
        ['real', 'imaginary'],
        high_ppm=-4.5,
        low_ppm=-1,
        n_fft_pts=target_len,
        normalise=False,
    )
    basis_rows.append(exported[0])

  return np.stack(basis_rows, axis=0).astype(np.float32), {
      'source': params['source'],
      'manufacturer': params['manufacturer'],
      'omega': params['omega'],
      'linewidth': params['linewidth'],
      'pulse_sequence': params['pulse_sequence'],
      'sample_rate': params['sample_rate'],
      'samples': params['samples'],
      'metabolites': metabolite_names,
      'acquisition': acquisition,
      'target_spec_len': int(target_len),
  }


def evaluate_quantizer_mae(
    quantizer: LinearLCMQuantizer1D,
    spectra: np.ndarray,
    concentrations: np.ndarray,
    batch_size: int,
    device: torch.device,
    metabolite_names: Optional[list[str]] = None,
) -> dict:
  spec = _as_cl(spectra)
  conc = np.asarray(concentrations, dtype=np.float32)
  if spec.shape[0] != conc.shape[0]:
    raise ValueError('spectra and concentrations must have the same number of samples')
  if spec.shape[0] <= 0:
    raise ValueError('evaluation arrays must not be empty')
  if metabolite_names is not None and len(metabolite_names) != conc.shape[1]:
    raise ValueError('metabolite_names must match the concentration dimension')

  concentration_mae_sum = 0.0
  reconstruction_mae_sum = 0.0
  num_samples = 0
  per_metabolite_mae_sum = np.zeros(conc.shape[1], dtype=np.float64)

  quantizer.eval()
  with torch.no_grad():
    for start in range(0, spec.shape[0], batch_size):
      end = min(start + batch_size, spec.shape[0])
      spec_batch = torch.from_numpy(spec[start:end]).to(device)
      conc_batch = torch.from_numpy(conc[start:end]).to(device)
      pred_conc = quantizer.estimate_concentrations(spec_batch)
      recon_spec = quantizer.reconstruct(pred_conc)
      abs_conc_err = torch.abs(pred_conc - conc_batch)
      batch_count = end - start
      concentration_mae_sum += float(abs_conc_err.mean().item()) * batch_count
      reconstruction_mae_sum += float(torch.abs(recon_spec - spec_batch).mean().item()) * batch_count
      per_metabolite_mae_sum += abs_conc_err.mean(dim=0).cpu().numpy().astype(np.float64) * batch_count
      num_samples += batch_count

  denom = max(1, num_samples)
  metrics = {
      'concentration_mae': concentration_mae_sum / denom,
      'reconstruction_mae': reconstruction_mae_sum / denom,
      'num_samples': int(num_samples),
  }
  if metabolite_names is not None:
    metrics['per_metabolite_mae'] = {
        metabolite_names[idx]: float(per_metabolite_mae_sum[idx] / denom)
        for idx in range(len(metabolite_names))
    }
  return metrics


def save_quantizer_metrics(metrics: dict, out_path: str | Path) -> None:
  out_path = Path(out_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  with open(out_path, 'w') as f:
    json.dump(metrics, f, indent=2)


def build_and_evaluate_quantizer(
    fit_spectra: np.ndarray,
    fit_concentrations: np.ndarray,
    eval_train_spectra: np.ndarray,
    eval_train_concentrations: np.ndarray,
    eval_val_spectra: Optional[np.ndarray],
    eval_val_concentrations: Optional[np.ndarray],
    batch_size: int,
    val_batch_size: int,
    ridge: float,
    nonnegative: bool,
    device: torch.device,
    metabolite_names: Optional[list[str]] = None,
) -> tuple[LinearLCMQuantizer1D, dict]:
  quantizer = LinearLCMQuantizer1D.from_data(
      fit_spectra,
      fit_concentrations,
      ridge=ridge,
      nonnegative=nonnegative,
  ).to(device)
  metrics = {
      'train': evaluate_quantizer_mae(
          quantizer,
          eval_train_spectra,
          eval_train_concentrations,
          batch_size,
          device,
          metabolite_names=metabolite_names,
      ),
      'config': {
          'ridge': float(ridge),
          'nonnegative': bool(nonnegative),
      },
  }
  if eval_val_spectra is not None and eval_val_concentrations is not None:
    metrics['val'] = evaluate_quantizer_mae(
        quantizer,
        eval_val_spectra,
        eval_val_concentrations,
        val_batch_size,
        device,
        metabolite_names=metabolite_names,
    )
  return quantizer, metrics
