#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Replay archived OFF exports to audit preprocessing behavior, without training.

This verifies persisted array behavior, not the identity of the source revision
actually executed in July. It never selects data or settings by benchmark error.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import (
    _assemble_roi_off, _build_g_sim_to_exp, _highpass, _load_model_config,
    _paste_nonroi_baseline,
)


def sha(path):
  h = hashlib.sha256()
  with Path(path).open('rb') as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
      h.update(chunk)
  return h.hexdigest()


def write(path, value):
  Path(path).write_text(json.dumps(value, indent=2) + '\n')


class Error:
  def __init__(self):
    self.maximum = self.square = self.reference_square = 0.
    self.rows = 0

  def add(self, actual, reference):
    delta = np.asarray(actual, np.float64) - reference
    self.maximum = max(self.maximum, float(np.abs(delta).max()))
    self.square += float(np.square(delta).sum())
    self.reference_square += float(np.square(np.asarray(reference, np.float64)).sum())
    self.rows += len(delta)

  def result(self):
    return {'rows': self.rows, 'max_abs': self.maximum,
            'relative_rms': float(np.sqrt(self.square / self.reference_square))}


def audit(out):
  assert not out.exists(), 'Use a fresh output directory'
  assert out.is_relative_to((ROOT / 'outputs').resolve())
  assert Path('/media/jiayuxu/data').is_mount(), 'Artifact disk is not mounted'
  torch.set_num_threads(2)
  assert torch.cuda.is_available()
  torch.backends.cudnn.allow_tf32 = True
  block = ROOT / 'outputs/cycle_gan_run/matched_five_arm_20261006/block01'
  cfg = json.loads((block / 'launch.json').read_text())
  prep = Path(cfg['paths']['prep'])
  folder = ROOT / 'outputs/cycle_gan_run'
  croot = folder / 'cyc_5met_4096sobol_per_sample_baseline_off'
  droot = folder / 'cyc_5met_4096sobol_snStrongD_off_seed123'
  cpath = croot / 'per_sample_baseline_off.joblib'
  dpath = droot / 'cyc_5met_4096sobol_snStrongD_off_seed123_off.joblib'
  csummary = cpath.with_suffix('.summary.json')
  dsummary = dpath.with_suffix('.summary.json')
  for path in (csummary, dsummary):
    summary = json.loads(path.read_text())
    assert summary['sim_data'] == 'clean' and summary['noise_seed'] == 0
    assert summary['roi_noise_alpha'] == .5 and summary['roi_noise_kernel'] == 33
  checkpoint = droot / 'checkpoint_sweep/exports/ep020'
  out.mkdir(parents=True)
  # Evidence plan precedes full GAN inference. A CPU paste/ROI pilot has already
  # been inspected; these are float32 replay tolerances, not biological gates.
  inputs = [Path(__file__), block/'launch.json', block/'clean_native.npy',
            prep/'noisy_native.npy', prep/'donor_pool_engineering.npz', cpath, dpath,
            csummary, dsummary, checkpoint/'OFF_EXP_G.pth', checkpoint/'OFF_model_config.json',
            droot/'s1_armA.log', ROOT/'mrsnet/dataset.py',
            ROOT/'models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py',
            ROOT/'mrsnet/generative_data.py']
  bound = {str(p.resolve()): sha(p) for p in inputs}
  historic = subprocess.check_output(['git', 'show', '8e24880:mrsnet/dataset.py'], cwd=ROOT, text=True)
  (out/'dataset_8e24880.py').write_text(historic)
  exporter = subprocess.check_output(['git', 'show', '5d3f55f:GAN_check/export_cyclegan_mrsnet_gan.py'], cwd=ROOT, text=True)
  (out/'exporter_5d3f55f.py').write_text(exporter)
  plan = {'status': 'AUDIT_PLAN_BEFORE_FULL_GAN_REPLAY', 'created_unix': time.time(),
          'scope': 'All10000 historical paste and GAN OFF arrays; 128 deterministic paired loader rows per arm',
          'tolerances': {'max_abs': 5e-6, 'relative_rms': 5e-6},
          'prior_inspection': 'v1 full replay used direct division and did not pass GAN/nonROI; fixed128-row diagnosis matches old mag/phase roundtrip with TF32=True exactly. No benchmark-based selection.',
          'normalisation_arithmetic': 'Mirror archived Dataset._export_spectra: complex64 abs/angle, in-place magnitude scaling, complex64 magnitude*exp(1j*phase)',
          'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda,
                          'cudnn': torch.backends.cudnn.version(),
                          'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32},
          'bound_sha256': bound,
          'limits': ['Behavioral replay does not certify exact historical executed source revision',
                     'Loader checks use primary verified native noisy ON cache; original historical training tensor bytes unavailable',
                     'Historical entire-SIM paste mean is used for replay only; sensitivity keeps TRAIN-only mean',
                     'Historical ep020 G is used for this audit only; sensitivity must keep primary G50'],
          'no_training': True, 'no_benchmark_evaluation': True}
  write(out/'plan.json', plan)
  print('Plan and evidence hashes saved', flush=True)
  clean = np.load(block/'clean_native.npy', mmap_mode='r')
  noisy = np.load(prep/'noisy_native.npy', mmap_mode='r')
  with np.load(prep/'donor_pool_engineering.npz') as d:
    raw = d['raw_off']; protected_donors = d['scaled_off']
  donors = raw / (np.max(np.abs(raw), axis=-1, keepdims=True) + np.float32(1e-8))
  # The archived exporter calls Dataset.export(normalise=True). Direct complex
  # division is mathematically equivalent but NOT bitwise equivalent to its
  # float32 magnitude/phase roundtrip. G can amplify that rounding difference.
  complex_off = clean[:, 0, 0] + 1j*clean[:, 0, 1]
  magnitude = np.abs(complex_off); phase = np.angle(complex_off)
  scale = magnitude.max(axis=1)
  magnitude /= scale[:, None]
  normalized = magnitude*np.exp(1j*phase)
  sim = np.stack([normalized.real, normalized.imag], axis=1)
  mean = torch.from_numpy(sim.mean(axis=0))
  mb = mi.protected_mask(); mask = torch.from_numpy(mb.astype(np.float32))
  assignments = np.random.default_rng(0).choice(len(donors), len(sim), replace=True)
  exports = {a: joblib.load(p, mmap_mode='r')['edit_off'][:, 0] for a, p in [('C', cpath), ('D', dpath)]}
  assert exports['C'].shape == exports['D'].shape == sim.shape == (10000, 2, 2048)
  model = _build_g_sim_to_exp(_load_model_config(checkpoint, 'OFF')).to('cuda').eval()
  model.load_state_dict(torch.load(checkpoint/'OFF_EXP_G.pth', map_location='cpu', weights_only=True))
  tests = {name: Error() for name in ('paste_full', 'gan_full', 'gan_roi', 'gan_nonroi',
           'wrong_donor_protected_scale_roi', 'wrong_sim_native_scale_roi', 'wrong_G_output_native_restore_nonroi')}
  for start in range(0, len(sim), 16):
    sl = slice(start, start + 16)
    source = torch.from_numpy(sim[sl]); donor = torch.from_numpy(donors[assignments[sl]])
    hp = _highpass(donor, 33)
    base = _paste_nonroi_baseline(source, donor, mean[None], mask)
    with torch.no_grad(): generated = model(source.to('cuda')).cpu()
    paste = _assemble_roi_off(source, base, mask, hp, .5).numpy()
    gan = _assemble_roi_off(source, generated, mask, hp, .5).numpy()
    tests['paste_full'].add(paste, exports['C'][sl])
    tests['gan_full'].add(gan, exports['D'][sl])
    tests['gan_roi'].add(gan[..., mb], exports['D'][sl][..., mb])
    tests['gan_nonroi'].add(gan[..., ~mb], exports['D'][sl][..., ~mb])
    hp_wrong = _highpass(torch.from_numpy(protected_donors[assignments[sl]]), 33)
    tests['wrong_donor_protected_scale_roi'].add((source + .5*hp_wrong).numpy()[..., mb], exports['D'][sl][..., mb])
    tests['wrong_sim_native_scale_roi'].add((clean[sl, 0] + .5*hp.numpy())[..., mb], exports['D'][sl][..., mb])
    tests['wrong_G_output_native_restore_nonroi'].add((generated.numpy()*scale[sl, None, None])[..., ~mb], exports['D'][sl][..., ~mb])
    if start % 2000 == 0: print('Historical export replay', start + len(source), flush=True)
  # Execute only the archived static loader function, without importing the old
  # module. Stub spectra supply the already verified native noisy ON cache.
  cls = next(n for n in ast.parse(historic).body if isinstance(n, ast.ClassDef) and n.name == 'Dataset')
  func = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_export_spectra_with_gan_cache')
  func.decorator_list = []
  ns = {'np': np}
  exec(compile(ast.fix_missing_locations(ast.Module(body=[func], type_ignores=[])), '<archived loader>', 'exec'), ns)
  loader = ns[func.name]
  class Spectrum:
    def __init__(self, value): self.value = value
    def rescale_fft(self, **kwargs): return self.value[0] + 1j*self.value[1], None
  ids = np.linspace(0, 9999, 128, dtype=int)
  loader_tests = {}
  for arm in 'CD':
    errors = Error()
    for i in ids:
      s = {'edit_off': Spectrum(noisy[i, 0]), 'edit_on': Spectrum(noisy[i, 1])}
      actual = loader(s, {'edit_off': exports[arm]}, int(i), ['edit_off', 'edit_on'], ['imaginary', 'real'], -4.5, -1., 2048, True)
      pair = noisy[i].copy(); pair[0] = exports[arm][i]
      denom = np.hypot(pair[0, 0], pair[0, 1]).max()
      errors.add(actual[None], mi._mrsnet_order((pair/denom)[None]))
    loader_tests[arm] = errors.result()
  result = {k: v.result() for k, v in tests.items()}
  within = lambda v: v['max_abs'] <= 5e-6 and v['relative_rms'] <= 5e-6
  replay_pass = all(within(result[k]) for k in ('paste_full', 'gan_full', 'gan_roi', 'gan_nonroi'))
  loader_pass = all(within(v) for v in loader_tests.values())
  controls_rejected = all(not within(v) for k, v in result.items() if k.startswith('wrong_'))
  receipt = {'status': 'PASS' if replay_pass and loader_pass and controls_rejected else 'FAIL',
             'historical_array_behavior_verified': replay_pass, 'archived_loader_behavior_verified': loader_pass,
             'negative_controls_rejected': controls_rejected, 'comparisons': result, 'loader': loader_tests,
             'plan_sha256': sha(out/'plan.json'), 'limits': plan['limits'],
             'historical_executed_revision_certified': False, 'completed_unix': time.time()}
  write(out/'receipt.json', receipt)
  print(json.dumps(receipt, indent=2), flush=True)
  assert receipt['status'] == 'PASS', 'Review mismatch; never relax thresholds to close the audit'


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output', required=True, type=Path)
  args = parser.parse_args()
  audit(args.output.resolve())
