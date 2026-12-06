# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CycleGAN-local five-arm input contract; no training or scoring at import.

Canonical storage is [row, OFF/ON, real/imaginary, frequency]. All spectra
arrive already built, in explicitly supplied compatible units. This module
adds no ADC noise and draws no donors. GAN preparation retains its declared
protected-region scale; final MRSNet inputs use the shared full-band OFF scale.
Callers must freeze source identities, units, splits and settings before runs.
"""
from __future__ import annotations

from contextlib import contextmanager
import numpy as np

ROI_RANGES = "3.95:3.65,3.35:2.85,2.55:1.80"
CAEQ_ARCH = "caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
METABOLITES = ("Cr", "GABA", "Gln", "Glu", "NAA")
RESTRICTED_ARMS = frozenset(("B", "E"))
ARMS = frozenset(("A", "B", "C", "D", "E"))
CAEQ_OVERRIDES = {
    "caeq_weight_ramp": False, "caeq_weight_ae": 1.0, "caeq_weight_q": 0.1,
    "use_adaptive_huber": False,
    "base_learning_rate": 1e-4, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8,
    "optimizer_clipnorm": 1.0, "optimizer_clipvalue": 0.0,
    "es_monitor_metric_caeq": "q_mae", "es_min_delta": 1e-8,
    "early_stopping_patience": 25, "caeq_weight_ramp_warmup_epochs": 25,
    "lr_monitor_metric_caeq": "loss", "reduce_lr_patience": 20,
    "caeq_weight_ramp_cooldown": 5, "reduce_lr_min_lr": 1e-7,
}


def split_manifest_indices(path, source_rows: list[dict]) -> tuple[np.ndarray, np.ndarray, dict]:
  """Read a complete source-bound split; never regenerate a holdout in a trainer."""
  import csv
  import hashlib
  from pathlib import Path
  path = Path(path)
  payload = path.read_bytes()
  rows = list(csv.DictReader(payload.decode().splitlines()))
  if not source_rows or len(rows) != len(source_rows):
    raise ValueError("split must cover every source row exactly once")
  for i, (row, source) in enumerate(zip(rows, source_rows)):
    if int(source['source_index']) != i or any(row.get(k) != str(v) for k, v in source.items()):
      raise ValueError("split identity, label or source hash differs from bound source")
    if row.get('role') not in ('TRAIN', 'SIM_VALIDATION'):
      raise ValueError("unknown split role")
  train = np.array([i for i, r in enumerate(rows) if r['role'] == 'TRAIN'], dtype=np.int64)
  validation = np.array([i for i, r in enumerate(rows) if r['role'] == 'SIM_VALIDATION'], dtype=np.int64)
  _partition(train, validation, len(rows))
  if len({r['OFF_id'] for r in rows}) != len(rows) or any(r['OFF_id'] != r['ON_id'] for r in rows):
    raise ValueError("OFF/ON source identities must agree and be unique")
  for field in ('clean_array_sha256', 'noisy_array_sha256'):
    if {rows[i][field] for i in train} & {rows[i][field] for i in validation}:
      raise ValueError("source content crosses TRAIN/validation")
  return train, validation, {'manifest': str(path.resolve()),
                            'manifest_sha256': hashlib.sha256(payload).hexdigest(),
                            'TRAIN': len(train), 'SIM_VALIDATION': len(validation)}


def _partition(train: np.ndarray, validation: np.ndarray, n: int) -> None:
  for indices in (train, validation):
    if not isinstance(indices, np.ndarray) or indices.ndim != 1 or indices.dtype.kind not in 'iu' or not len(indices):
      raise ValueError("explicit nonempty integer TRAIN/validation indices required")
  joined = np.concatenate((train, validation))
  if len(joined) != n or not np.array_equal(np.sort(joined), np.arange(n)):
    raise ValueError("TRAIN/validation must partition every source row without overlap")


def caeq_split_data(data: list, train: np.ndarray, validation: np.ndarray) -> tuple[list, list]:
  """Use the same source membership for every CAEQ arm and both target heads."""
  if len(data) != 3 or any(len(array) != len(data[0]) for array in data):
    raise ValueError("CAEQ input/clean-target/label population mismatch")
  _partition(train, validation, len(data[0]))
  return [a[train] for a in data], [a[validation] for a in data]


def prepare_gan_off(noisy: np.ndarray, train: np.ndarray, validation: np.ndarray,
                    donor_train: np.ndarray, donor_validation: np.ndarray,
                    ledger: dict) -> dict:
  """Explicit OFF-only GAN entry in P-scaled units; output must undo SIM scale.

  Donors must already use the adopted shared complex scalar. Pool membership
  is explicit; this helper never deduplicates, chooses subjects or draws a split.
  """
  _pair(noisy)
  _partition(train, validation, len(noisy))
  scaled, scale = finalise_pair(noisy, protected_mask(noisy.shape[-1]), False)
  result = {'sim_off': scaled[:, 0], 'train_indices': train.copy(),
            'validation_indices': validation.copy(), 'sim_input_scale': scale,
            'donor_train': donor_train, 'donor_validation': donor_validation,
            'ledger': dict(ledger)}
  validate_gan_off(result, noisy.shape[-1])
  return result


def prepare_gan_on(noisy: np.ndarray, train: np.ndarray, validation: np.ndarray,
                   donor_train_on: np.ndarray, donor_train_off: np.ndarray,
                   donor_validation_on: np.ndarray, donor_validation_off: np.ndarray,
                   ledger: dict) -> dict:
  """Explicit ON-only GAN entry using the paired OFF protected scalar.

  The simulated ON acquisition and each measured donor ON acquisition retain
  their amplitude relative to the corresponding OFF acquisition.  Callers
  therefore supply jointly scaled donor ON/OFF pairs rather than independently
  normalised ON spectra.
  """
  _pair(noisy)
  _partition(train, validation, len(noisy))
  scaled, scale = finalise_pair(noisy, protected_mask(noisy.shape[-1]), False)
  result = {
      'sim_on': scaled[:, 1],
      'train_indices': train.copy(),
      'validation_indices': validation.copy(),
      'sim_input_scale': scale,
      'donor_train': donor_train_on,
      'donor_train_off': donor_train_off,
      'donor_validation': donor_validation_on,
      'donor_validation_off': donor_validation_off,
      'ledger': dict(ledger),
  }
  validate_gan_on(result, noisy.shape[-1])
  return result


def normalise_donor_off(off: np.ndarray, floor: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
  """Adopted donor convention; retain signed complex channels and full support."""
  if (off.ndim != 3 or off.shape[1] != 2 or off.dtype != np.float32
          or not len(off) or not np.isfinite(off).all() or not np.isfinite(floor) or floor <= 0):
    raise ValueError('invalid native donor OFF rows or scale floor')
  mask = protected_mask(off.shape[-1])
  scale = np.hypot(off[:, 0], off[:, 1])[:, mask].max(axis=1)
  if np.any(scale < floor):
    raise ValueError('unusable donor ROI scalar; do not clamp or drop donors')
  result = off / scale[:, None, None]
  if not np.isfinite(result).all():
    raise ValueError('nonfinite scaled donor')
  return result, scale


def normalise_donor_pair(on: np.ndarray, off: np.ndarray,
                         floor: float = 1e-8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Jointly scale measured ON/OFF using the protected complex OFF maximum."""
  for name, array in (("ON", on), ("OFF", off)):
    if (not isinstance(array, np.ndarray) or array.ndim != 3 or array.shape[1] != 2
            or array.dtype != np.float32 or not len(array)
            or not np.isfinite(array).all()):
      raise ValueError(f'invalid native donor {name} rows')
  if on.shape != off.shape:
    raise ValueError('paired donor ON/OFF shape mismatch')
  scaled_off, scale = normalise_donor_off(off, floor=floor)
  scaled_on = on / scale[:, None, None]
  if not np.isfinite(scaled_on).all():
    raise ValueError('nonfinite jointly scaled donor ON')
  return scaled_on.astype(np.float32, copy=False), scaled_off, scale


def validate_gan_off(data: dict, length: int) -> None:
  import hashlib
  import json
  arrays = [data[k] for k in ('sim_off', 'donor_train', 'donor_validation')]
  for array in arrays:
    if (not isinstance(array, np.ndarray) or array.ndim != 3 or array.shape[1:] != (2, length)
            or array.dtype != np.float32 or not len(array) or not np.isfinite(array).all()):
      raise ValueError("GAN entry requires nonempty finite float32 OFF real/imag rows")
    peak = np.hypot(array[:, 0], array[:, 1])[:, protected_mask(length)].max(axis=1)
    if not np.allclose(peak, 1, rtol=8*np.finfo(np.float32).eps, atol=8*np.finfo(np.float32).eps):
      raise ValueError("GAN/donor entry must use the adopted protected complex scalar")
  _partition(data['train_indices'], data['validation_indices'], len(arrays[0]))
  scale = np.asarray(data['sim_input_scale'])
  if scale.shape != (len(arrays[0]),) or not np.isfinite(scale).all() or np.any(scale < 1e-8):
    raise ValueError("GAN input/return scale ledger is invalid")
  for train, validation in ((arrays[0][data['train_indices']], arrays[0][data['validation_indices']]),
                             (arrays[1], arrays[2])):
    hashes = {hashlib.sha256(row.tobytes()).digest() for row in train}
    if any(hashlib.sha256(row.tobytes()).digest() in hashes for row in validation):
      raise ValueError("GAN train/validation content overlap")
  if not data['ledger'].get('manifest_sha256'):
    raise ValueError("GAN entry requires a source-bound manifest ledger")
  json.dumps(data['ledger'], allow_nan=False)


def validate_gan_on(data: dict, length: int) -> None:
  """Validate a manifest-bound ON lane with paired-OFF donor scaling."""
  import hashlib
  import json
  arrays = [data[k] for k in (
      'sim_on', 'donor_train', 'donor_train_off',
      'donor_validation', 'donor_validation_off')]
  for array in arrays:
    if (not isinstance(array, np.ndarray) or array.ndim != 3
            or array.shape[1:] != (2, length) or array.dtype != np.float32
            or not len(array) or not np.isfinite(array).all()):
      raise ValueError('GAN entry requires nonempty finite float32 paired ON/OFF rows')
  if arrays[1].shape != arrays[2].shape or arrays[3].shape != arrays[4].shape:
    raise ValueError('paired donor ON/OFF population mismatch')
  mask = protected_mask(length)
  for off in (arrays[2], arrays[4]):
    peak = np.hypot(off[:, 0], off[:, 1])[:, mask].max(axis=1)
    if not np.allclose(peak, 1, rtol=8*np.finfo(np.float32).eps,
                       atol=8*np.finfo(np.float32).eps):
      raise ValueError('paired donor entry must use the adopted protected OFF scalar')
  _partition(data['train_indices'], data['validation_indices'], len(arrays[0]))
  scale = np.asarray(data['sim_input_scale'])
  if scale.shape != (len(arrays[0]),) or not np.isfinite(scale).all() or np.any(scale < 1e-8):
    raise ValueError('GAN input/return scale ledger is invalid')
  for train_rows, validation_rows in (
      (arrays[0][data['train_indices']], arrays[0][data['validation_indices']]),
      (arrays[1], arrays[3]),
      (arrays[2], arrays[4]),
  ):
    hashes = {hashlib.sha256(row.tobytes()).digest() for row in train_rows}
    if any(hashlib.sha256(row.tobytes()).digest() in hashes for row in validation_rows):
      raise ValueError('GAN train/validation content overlap')
  if not data['ledger'].get('manifest_sha256'):
    raise ValueError('GAN entry requires a source-bound manifest ledger')
  json.dumps(data['ledger'], allow_nan=False)


def restore_gan_acquisition(generated: np.ndarray, scale: np.ndarray) -> np.ndarray:
  """Undo only the recorded shared OFF entry scale before native-unit assembly."""
  if (generated.ndim != 3 or generated.shape[1] != 2 or generated.dtype != np.float32
          or scale.shape != (len(generated),) or not np.isfinite(generated).all()
          or not np.isfinite(scale).all() or np.any(scale < 1e-8)):
    raise ValueError("invalid generator output/entry scales")
  result = generated * scale[:, None, None]
  if not np.isfinite(result).all():
    raise ValueError("nonfinite native-unit generator output")
  return result


def restore_gan_off(generated: np.ndarray, scale: np.ndarray) -> np.ndarray:
  """Backward-compatible OFF wrapper for the shared acquisition restore."""
  return restore_gan_acquisition(generated, scale)


def parse_roi_ranges(ranges_str: str) -> list[tuple[float, float]]:
  """Move the existing diagnostic range parser here for a Torch-free boundary."""
  windows = []
  for part in (ranges_str or "").strip().split(","):
    part = part.strip()
    if not part or ":" not in part:
      continue
    lo_s, hi_s = part.split(":", 1)
    lo, hi = float(lo_s.strip()), float(hi_s.strip())
    if lo > 0.0 and hi > 0.0:
      lo, hi = -lo, -hi
    windows.append((min(lo, hi), max(lo, hi)))
  return windows


def build_roi_mask(length: int, ranges_str: str) -> np.ndarray:
  """Existing NumPy diagnostic mask; equality with Torch exporter is tested.

  Train/eval processes do not need Torch. Augmentation/filter/G calls remain
  in the Torch environment. Only hard-mask construction is moved, not GAN code.
  """
  ppm = np.linspace(-4.5, -1.0, num=length)
  mask = np.zeros(length, dtype=bool)
  for lo, hi in parse_roi_ranges(ranges_str):
    mask |= (ppm >= lo) & (ppm <= hi)
  return mask


def protected_mask(length: int = 2048) -> np.ndarray:
  return build_roi_mask(length, ROI_RANGES)


def _pair(pair: np.ndarray) -> None:
  if not isinstance(pair, np.ndarray) or pair.ndim != 4 or pair.shape[1:3] != (2, 2):
    raise ValueError("expected [row, OFF/ON, real/imaginary, frequency]")
  if not pair.shape[0] or pair.shape[-1] < 2 or pair.dtype not in (np.dtype("float32"), np.dtype("float64")):
    raise ValueError("expected nonempty float32/float64 paired spectra")
  if not np.isfinite(pair).all():
    raise ValueError("nonfinite export; stop block without dropping rows")


def finalise_pair(pair: np.ndarray, protected: np.ndarray, restricted: bool,
                  floor: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
  """One built-OFF ROI magnitude scalar for both acquisitions/complex channels."""
  _pair(pair)
  if protected.dtype != np.bool_ or protected.shape != (pair.shape[-1],) or not protected.any():
    raise ValueError("expected a nonempty binary protected mask")
  if not np.isfinite(floor) or floor <= 0:
    raise ValueError("floor must be finite and positive")
  scale = np.hypot(pair[:, 0, 0, protected], pair[:, 0, 1, protected]).max(axis=-1)
  if not np.isfinite(scale).all() or np.any(scale < floor):
    raise ValueError("unusable ROI scale; stop block, do not clamp or replace rows")
  numerator = pair.copy()
  if restricted:
    numerator[..., ~protected] = 0
  with np.errstate(over="ignore", invalid="ignore"):
    inp = numerator / scale[:, None, None, None]
  if not np.isfinite(inp).all():
    raise ValueError("nonfinite final input; stop block")
  return inp, scale


def finalise_mrsnet_pair(pair: np.ndarray, protected: np.ndarray, restricted: bool,
                         floor: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
  """Apply the MRSNet full-band complex-OFF scale, then optional ROI masking."""
  _pair(pair)
  if protected.dtype != np.bool_ or protected.shape != (pair.shape[-1],) or not protected.any():
    raise ValueError("expected a nonempty binary protected mask")
  if not np.isfinite(floor) or floor <= 0:
    raise ValueError("floor must be finite and positive")
  scale = np.hypot(pair[:, 0, 0], pair[:, 0, 1]).max(axis=-1)
  if not np.isfinite(scale).all() or np.any(scale < floor):
    raise ValueError("unusable full-band OFF scale; stop block, do not clamp or replace rows")
  numerator = pair.copy()
  if restricted:
    numerator[..., ~protected] = 0
  with np.errstate(over="ignore", invalid="ignore"):
    inp = numerator / scale[:, None, None, None]
  if not np.isfinite(inp).all():
    raise ValueError("nonfinite final MRSNet input; stop block")
  return inp, scale


def build_matched_pairs(noisy: np.ndarray, donor_off: np.ndarray,
                        mean_sim_off: np.ndarray, generator_off: np.ndarray | None = None,
                        alpha: float = 0.5, kernel: int = 33) -> dict[str, np.ndarray]:
  """Build once; C/E share paste and C/D/E share exactly the supplied texture.

  OFF is augmented; the same noisy ON is retained in every arm. No conversion
  between donor and simulation amplitude units is guessed here. mean_sim_off
  must be defined on the declared training SIM population, never test data.
  A historical generator output is suitable only for a labelled debug replay.
  """
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import (
      _assemble_roi_off, _highpass, _paste_nonroi_baseline,
  )
  _pair(noisy)
  expected = (noisy.shape[0], 2, noisy.shape[-1])
  for name, array, shape in (("donor", donor_off, expected),
                             ("SIM mean", mean_sim_off, expected[1:]),
                             ("G output", generator_off, expected)):
    if array is None and name == "G output":
      continue
    if not isinstance(array, np.ndarray) or array.shape != shape or array.dtype != noisy.dtype or not np.isfinite(array).all():
      raise ValueError(f"{name} shape/dtype/finiteness mismatch; no row truncation")
  if not np.isfinite(alpha) or alpha < 0 or kernel < 1 or kernel % 2 != 1 or kernel // 2 >= noisy.shape[-1]:
    raise ValueError("invalid texture strength or reflect filter kernel")
  mask = protected_mask(noisy.shape[-1])
  hp = _highpass(torch.from_numpy(donor_off.copy()), kernel).numpy()
  baseline_off = _paste_nonroi_baseline(noisy[:, 0], donor_off, mean_sim_off)
  source = noisy.copy()
  paste = noisy.copy()
  paste[:, 0] = _assemble_roi_off(noisy[:, 0], baseline_off, mask, hp, alpha)
  pairs = {"A": source, "B": source, "C": paste, "E": paste}
  if generator_off is not None:
    learned = noisy.copy()
    learned[:, 0] = _assemble_roi_off(noisy[:, 0], generator_off, mask, hp, alpha)
    pairs["D"] = learned
  for array in pairs.values():
    _pair(array)
    array.setflags(write=False)
  return pairs


def export_rows(spectra: list, indices: np.ndarray, length: int = 2048) -> np.ndarray:
  """Read selected native SIM/measured rows through MRSNet, without normalising."""
  from mrsnet.dataset import Dataset
  idx = np.asarray(indices)
  if idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx) or len(np.unique(idx)) != len(idx):
    raise ValueError("explicit nonempty unique integer row indices required")
  if np.any(idx < 0) or np.any(idx >= len(spectra)):
    raise ValueError("row index outside source; do not truncate")
  arr = np.stack([Dataset._export_spectra(
      spectra[int(i)], ["edit_off", "edit_on"], ["real", "imaginary"],
      -4.5, -1.0, length, False) for i in idx]).astype(np.float32)
  _pair(arr)
  return arr


def _restricted(arm: str) -> bool:
  if arm not in ARMS:
    raise ValueError(f"unknown arm {arm!r}")
  return arm in RESTRICTED_ARMS


def measured_rows(folder: str, indices: np.ndarray, concentrations: str | None = None) -> tuple[np.ndarray, list[str]]:
  """Native measured entry -> raw paired rows -> evaluation_input; no predictions.

  Reuse the shared DICOM/CSV and B0-correction implementation, then bypass
  only its legacy full-band scaling. Eligibility/grouping remain run settings.
  """
  from pathlib import Path
  from mrsnet.dataset import Dataset
  if not Path(folder).is_dir():
    raise ValueError("measured source folder not found")
  ds = Dataset("matched_measured")
  ds.load_dicoms(folder, concentrations=concentrations, metabolites=list(METABOLITES), verbose=0)
  pair = export_rows(ds.spectra, indices)
  names = [str(ds.spectra[int(i)]["edit_off"].id) for i in indices]
  return pair, names


def _mrsnet_order(pair: np.ndarray) -> np.ndarray:
  # Convert ONLY datatype axis; shared CAEQ reshapes acquisitions x datatype.
  return np.ascontiguousarray(pair[:, :, [1, 0], :])


def evaluation_input(measured_pair: np.ndarray, arm: str,
                     floor: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
  """Untouched measured pair -> MRSNet full-band scale then arm restriction."""
  _pair(measured_pair)
  u, s = finalise_mrsnet_pair(
      measured_pair, protected_mask(measured_pair.shape[-1]), _restricted(arm), floor)
  return _mrsnet_order(u), s


def training_data(pairs: dict[str, np.ndarray], clean_pair: np.ndarray,
                   concentrations: np.ndarray, arm: str, floor: float = 1e-8) -> tuple[list, dict]:
  """Shared MRSNet CAEQ input/clean-target/sum-label tuple, no legacy re-export.

  Input and clean target each use their OWN full-band complex-OFF scalar,
  followed by that arm's restriction. Donor-dependent input scales do not
  rescale clean targets. Full and restricted targets differ only by masking.
  """
  restricted = _restricted(arm)
  if arm not in pairs:
    raise ValueError("arm was not built; no implicit generator substitute")
  _pair(clean_pair)
  if pairs[arm].shape != clean_pair.shape or pairs[arm].dtype != clean_pair.dtype:
    raise ValueError("clean/noisy row, shape or dtype mismatch")
  labels = np.asarray(concentrations, dtype=np.float64)
  if labels.shape != (clean_pair.shape[0], len(METABOLITES)) or not np.isfinite(labels).all() or np.any(labels < 0):
    raise ValueError("expected finite nonnegative labels in explicit metabolite order")
  totals = labels.sum(axis=1, keepdims=True)
  if not np.isfinite(totals).all() or np.any(totals <= 0):
    raise ValueError("unusable sum-label denominator; no row rejection")
  mask = protected_mask(clean_pair.shape[-1])
  u, s = finalise_mrsnet_pair(pairs[arm], mask, restricted, floor)
  target, clean_scale = finalise_mrsnet_pair(clean_pair, mask, restricted, floor)
  y = (labels / totals).astype(np.float32)
  return [_mrsnet_order(u), _mrsnet_order(target), y], {"input_scale": s, "clean_target_scale": clean_scale}


@contextmanager
def fixed_caeq_config():
  """Temporarily configure the existing shared trainer, without editing Cfg/files.

  Use in a dedicated run process; this is not thread-safe. Environment/AMP
  choices are not silently replaced and must be saved by the run manifest.
  """
  from mrsnet.cfg import Cfg
  saved = {k: (k in Cfg.val, Cfg.val.get(k)) for k in CAEQ_OVERRIDES}
  Cfg.val.update(CAEQ_OVERRIDES)
  try:
    yield dict(CAEQ_OVERRIDES)
  finally:
    for k, (present, value) in saved.items():
      if present:
        Cfg.val[k] = value
      else:
        Cfg.val.pop(k, None)
