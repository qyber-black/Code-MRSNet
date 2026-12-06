#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Frozen five-arm series statistics and same-basis concentration diagnostics.

Reuses native pair construction, the frozen OFF LCM probe, saved CAEQ models,
and SciPy's paired Wilcoxon implementation. Never trains or selects a model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import scipy
from scipy.stats import PermutationMethod, wilcoxon

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write

MET = list(mi.METABOLITES)
ENDPOINTS = ['5met', *MET]
BLOCKS = ['block01', 'block02', 'block03']


def read(path):
  return json.loads(Path(path).read_text())


def csv_write(path, rows):
  with Path(path).open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


def binding(out):
  cfg = read(out / 'plan.json')
  for path, digest in cfg['bound_sha256'].items():
    if sha(path) != digest:
      raise RuntimeError('frozen follow-up source/input changed: ' + path)
  return cfg


def freeze(out, training, settings):
  if out.exists() or not out.is_relative_to((ROOT / 'outputs').resolve()):
    raise ValueError('choose a NEW directory under outputs/')
  s = read(settings)
  summary = read(training / 'three_block_summary.json')
  audit = read(training / 'three_block_summary_independent_check.json')
  assert audit['status'] == 'PASS' and sha(training / 'three_block_summary.json') == audit['summary_sha256']
  primary = (ROOT / s['fidelity']['probe_freezing_receipt']).parent
  probe = read(primary / 'probe_freeze.json')
  from models.cyclegan.GAN_check.analysis.probe_matched_fidelity import ComplexOffProbe
  assert hashlib.sha256(inspect.getsource(ComplexOffProbe).encode()).hexdigest() == probe['class_source_sha256']
  assert probe['versions'] == {'numpy': np.__version__, 'scipy': scipy.__version__}
  assert sha(primary / 'probe_basis.npz') == probe['basis_sha256']
  receipt = read(primary / 'receipt.json')
  bound = {str(Path(__file__)): sha(__file__), str(settings): sha(settings)}
  for relative, digest in receipt['output_sha256'].items():
    path = primary / relative
    assert sha(path) == digest, path
    bound[str(path)] = digest
  for block in BLOCKS:
    cfg = read(training / block / 'launch.json')
    assert read(training / block / 'status.json')['status'] == 'BLOCK_COMPLETE'
    bound.update(cfg['source_sha256'])
    for name in ['launch.json', 'gan_completion.json', 'export_acceptance.json', 'benchmark_completion.json', 'benchmark_native.npz']:
      path = training / block / name
      bound[str(path)] = sha(path)
    for repeat in (1, 2):
      for arm in 'ABCDE':
        folder = training / block / 'CAEQ' / f'Q{repeat}' / arm
        for name in ['completion.json', 'mrsnet.json', 'benchmark_all_max_concentration_errors.json', 'model.keras']:
          path = folder / name
          bound[str(path)] = sha(path)
    prep = Path(cfg['paths']['prep'])
    for path in [prep / 'donor_pool_engineering.npz', prep / block / 'construction.npz']:
      bound[str(path)] = sha(path)
  for path in [training / 'three_block_summary.json', training / 'three_block_summary_independent_check.json',
               primary / 'probe_freeze.json', primary / 'receipt.json', ROOT / s['statistics']['series_manifest']]:
    bound[str(path)] = sha(path)
  for path, digest in bound.items():
    assert sha(path) == digest, path
  out.mkdir(parents=True)
  (out / 'settings_snapshot.json').write_bytes(settings.read_bytes())
  shutil.copyfile(__file__, out / 'analysis_source.py')
  write(out / 'plan.json', {
      'authorization': '2026-10-07 user: 好的，继续; T4/T5 and manuscript synchronization',
      'training': str(training), 'primary': str(primary), 'statistics': s['statistics'],
      'probe': probe['probe_config'], 'bound_sha256': bound,
      'runtime': {'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__,
                  'blas_threads': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')}},
      'wilcoxon_runtime': {'alternative': 'less', 'zero_method': 'wilcox', 'correction': False,
          'method': 'PermutationMethod(n_resamples=inf,batch=2048); exhaustive paired sign flips',
          'ties': 'average ranks for exactly equal absolute float64 differences',
          'differences': 'compute float64 left-minus-right once; no additional rounding',
          'all_zero': 'statistic0,p1; zero effective nonzero pairs', 'multiplicity': 'none; all30tests reported',
          'source': 'https://docs.scipy.org/doc/scipy-1.16.1/reference/generated/scipy.stats.wilcoxon.html',
          'interpretation': 'conditional14series comparisons; symmetry/exchangeability assumptions; known E4/E9 dependence is not removed'},
      'fidelity_readouts': {'independent_probe': 'full built OFF/P scale BEFORE restricted mask; A/B and C/E share diagnostic',
          'probe_normalization': 'sum fraction and calibrated source coefficient after undoing known P scale; not mM',
          'quantifier': 'each saved arm-specific CAEQ on its own full/restricted OFF/ON input; sum-fraction predictions, max endpoint separately',
          'slopes': 'six-level target sweep per block,target,ADCsigma,slot; OLS recovered vs assigned target; raw and sum fraction separately',
          'failure_policy': 'record every failed fit and residual/grid state; NaN numeric archive, no fallback zero; valid-count denominators',
          'no_acceptance_threshold': 'descriptive diagnostic, not a physical calibration or a tuned fidelity gate'},
      'created_unix': time.time(), 'optional_tasks': 'T5b/T6/T7 excluded'})
  print('[freeze] series runtime and same-basis diagnostics frozen', flush=True)


def exact_wilcoxon(d):
  if not np.isfinite(d).all():
    raise ValueError('nonfinite paired difference')
  nonzero = d[d != 0]
  if not len(nonzero):
    return 0., 1.
  result = wilcoxon(nonzero, alternative='less', zero_method='wilcox', correction=False,
                    method=PermutationMethod(n_resamples=np.inf, batch=2048), nan_policy='raise')
  return float(result.statistic), float(result.pvalue)


def statistics(out):
  cfg = binding(out)
  training = Path(cfg['training'])
  rows = list(csv.DictReader((ROOT / cfg['statistics']['series_manifest']).open(newline='')))
  assert len(rows) == 144
  series = np.array([r['series'] for r in rows])
  unique = sorted(set(series)); assert len(unique) == 14
  error = np.empty((3, 2, 5, 144, 5), dtype=np.float64)
  for bi, block in enumerate(BLOCKS):
    with np.load(training / block / 'benchmark_native.npz') as data:
      assert data['ids'].tolist() == [r['acquisition_id'] for r in rows]
      reference = data['reference'] / data['reference'].max(axis=1, keepdims=True)
    for ri in range(2):
      for ai, arm in enumerate('ABCDE'):
        f = read(training / block / 'CAEQ' / f'Q{ri+1}' / arm / 'benchmark_all_max_concentration_errors.json')
        pred, true = np.array(f['predicted']), np.array(f['true'])
        np.testing.assert_allclose(true, reference, rtol=0, atol=1e-14)
        assert pred.shape == (144, 5) and np.isfinite(pred).all() and f['norm'] == 'max'
        error[bi, ri, ai] = np.abs(pred - true)
        np.testing.assert_allclose(error[bi, ri, ai].mean(), f['total']['abserror']['mean'], rtol=0, atol=1e-14)
  block_errors = error.mean(axis=1)
  averaged = block_errors.mean(axis=0)
  extended = np.concatenate((averaged.mean(axis=-1, keepdims=True), averaged), axis=-1)
  per_series = np.stack([extended[:, series == name].mean(axis=1) for name in unique], axis=1)
  np.savez(out / 'benchmark_error_arrays.npz', per_model_absolute_error=error,
           block_absolute_error=block_errors, series_summary=per_series, series=np.array(unique))
  series_rows = []
  for ai, arm in enumerate('ABCDE'):
    for si, name in enumerate(unique):
      series_rows.append({'arm': arm, 'series': name, 'acquisitions': int(np.sum(series == name)),
                          **dict(zip(ENDPOINTS, per_series[ai, si].tolist()))})
  csv_write(out / 'series_errors.csv', series_rows)
  contrasts = []
  for label, direction in cfg['statistics']['paired_test_directions'].items():
    assert direction == 'less'
    left, right = label.split('-'); li, ri = 'ABCDE'.index(left), 'ABCDE'.index(right)
    for ei, endpoint in enumerate(ENDPOINTS):
      d = per_series[li, :, ei] - per_series[ri, :, ei]
      stat, p = exact_wilcoxon(d)
      block_d = block_errors[:, li] - block_errors[:, ri]
      headline_d = block_d.mean(axis=(1, 2)) if ei == 0 else block_d[:, :, ei-1].mean(axis=1)
      contrasts.append({'contrast': label, 'endpoint': endpoint, 'alternative': direction,
          'series_n': 14, 'nonzero_n': int(np.count_nonzero(d)), 'W_positive': stat, 'p_unadjusted': p,
          'mean_series_difference': float(d.mean()), 'lower_series': int(np.sum(d < 0)),
          'tie_series': int(np.sum(d == 0)), 'higher_series': int(np.sum(d > 0)),
          'strict_lower_fraction_all14': float(np.mean(d < 0)),
          'acquisition_weighted_difference': float(headline_d.mean()),
          'paired_block_difference_sampleSD': float(headline_d.std(ddof=1))})
  csv_write(out / 'paired_series_tests.csv', contrasts)
  interaction = per_series[2] - per_series[0] - (per_series[4] - per_series[1])
  block_interaction = block_errors[:, 2] - block_errors[:, 0] - (block_errors[:, 4] - block_errors[:, 1])
  inter_rows = []
  for ei, endpoint in enumerate(ENDPOINTS):
    bd = block_interaction.mean(axis=(1, 2)) if ei == 0 else block_interaction[:, :, ei-1].mean(axis=1)
    inter_rows.append({'endpoint': endpoint, 'formula': '(C-A)-(E-B)',
        'mean_series_difference': float(interaction[:, ei].mean()),
        'acquisition_weighted_difference': float(bd.mean()), 'block_sampleSD': float(bd.std(ddof=1)),
        'negative_series': int(np.sum(interaction[:, ei] < 0)), 'zero_series': int(np.sum(interaction[:, ei] == 0)),
        'positive_series': int(np.sum(interaction[:, ei] > 0)), 'inference': 'descriptive; no interaction p value'})
  csv_write(out / 'interaction.csv', inter_rows)
  omission = []
  for name in unique:
    keep = series != name
    for ai, arm in enumerate('ABCDE'):
      b = block_errors[:, ai][:, keep]
      for ei, endpoint in enumerate(ENDPOINTS):
        values = b.mean(axis=(1, 2)) if ei == 0 else b[:, :, ei-1].mean(axis=1)
        omission.append({'omitted_series': name, 'arm': arm, 'endpoint': endpoint,
            'remaining_acquisitions': int(keep.sum()), 'mean': float(values.mean()),
            'block_sampleSD': float(values.std(ddof=1))})
  csv_write(out / 'leave_one_series_out.csv', omission)
  write(out / 'statistics_receipt.json', {'status': 'SERIES_STATISTICS_COMPLETE', 'series_count': 14,
      'common_acquisitions': 144, 'complete_blocks': 3, 'models': 30,
      'tests': contrasts, 'interaction': inter_rows,
      'failure_counts': {'planned_GAN': 3, 'completed_GAN': 3, 'failed_GAN': 0,
          'planned_CAEQ': 30, 'completed_CAEQ': 30, 'failed_CAEQ_training': 0,
          'eligible_benchmark_predictions': 4320, 'prediction_failures': 0,
          'unusable_normalizations': 0, 'excluded_acquisitions': 0,
          'completed_series': 14, 'incomplete_series': 0,
          'postrun_audit_attempts': 4, 'failed_postrun_audit_attempts': 1,
          'recovery_setup_failures': 1, 'preparation_counts': 'not identifiable; do not equate14series with14preparations'},
      'scope': cfg['statistics']['dependence_limit'], 'runtime': cfg['wilcoxon_runtime'],
      'output_sha256': {p.name: sha(p) for p in out.glob('*.csv')}, 'completed_unix': time.time()})
  print('[statistics] all30 directional tests and14series omissions complete', flush=True)


def build_fidelity(out):
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _build_g_sim_to_exp, _load_model_config
  cfg = binding(out); training, primary = Path(cfg['training']), Path(cfg['primary'])
  assert torch.cuda.is_available()
  torch.set_num_threads(2)
  with np.load(primary / 'challenge_clean.npz') as c:
    raw_labels = c['labels']; targets = c['targets']
  ledger, complex_inputs = [], []
  for block in BLOCKS:
    trained = read(training / block / 'launch.json'); prep = Path(trained['paths']['prep'])
    done = read(training / block / 'gan_completion.json')
    assert sha(done['checkpoint']) == done['checkpoint_sha256']
    checkpoint = torch.load(done['checkpoint'], map_location='cpu', weights_only=False)
    assert checkpoint['epoch'] == 50
    generator = _build_g_sim_to_exp(_load_model_config(training / block / 'GAN', 'OFF')).to('cuda')
    generator.load_state_dict(checkpoint['model_state']['G_sim_to_exp']); generator.eval()
    with np.load(primary / block / 'challenge_source.npz') as c:
      noisy = c['noisy_pairs']; train_donors = c['donor_train_indices']
    source_rows = list(csv.DictReader((primary / block / 'challenge_manifest.csv').open(newline='')))
    labels = raw_labels[[int(r['concentration_index']) for r in source_rows]]
    donors_ix = np.array([int(r['donor_inventory_index']) for r in source_rows]); assert np.isin(donors_ix, train_donors).all()
    with np.load(prep / 'donor_pool_engineering.npz') as c: donors = c['scaled_off']
    with np.load(prep / block / 'construction.npz') as c: mean = c['mean_sim_off']
    scaled, scalar = mi.finalise_pair(noisy, mi.protected_mask(), False)
    outputs = []
    with torch.no_grad():
      for start in range(0, 360, 32):
        outputs.append(generator(torch.from_numpy(scaled[start:start+32, 0]).to('cuda')).cpu().numpy())
    native_generated = mi.restore_gan_off(np.concatenate(outputs).astype('float32'), scalar)
    pairs = mi.build_matched_pairs(noisy, donors[donors_ix], mean, native_generated)
    np.savez(out / f'{block}_fidelity_pairs.npz', A=pairs['A'], C=pairs['C'], D=pairs['D'], labels_raw=labels)
    for arm in 'ACD':
      before_mask, scale = mi.finalise_pair(pairs[arm], mi.protected_mask(), False)
      z = before_mask[:, 0, 0].astype('float64') + 1j * before_mask[:, 0, 1].astype('float64')
      for row, source in enumerate(source_rows):
        idx = len(complex_inputs); complex_inputs.append(z[row])
        delta = before_mask[row] - scaled[row]
        native_delta = pairs[arm][row] - noisy[row]
        def rms(a): return float(np.sqrt(np.mean(a.astype('float64')**2)))
        ledger.append({'probe_row': idx, 'block': block, 'construction': arm,
            'identity': source['identity'], 'concentration_index': int(source['concentration_index']),
            'target': source['target'], 'sigma': float(source['sigma']), 'draw_slot': int(source['draw_slot']),
            'donor_inventory_index': int(source['donor_inventory_index']), 'source_pair_sha256': source['pair_sha256'],
            'input_OFF_complex_sha256': hashlib.sha256(z[row].tobytes()).hexdigest(),
            'built_OFF_P_scale': float(scale[row]), 'source_OFF_P_scale': float(scalar[row]),
            'normalized_OFF_ROI_delta_RMS': rms(delta[0, :, mi.protected_mask()]),
            'normalized_OFF_nonROI_delta_RMS': rms(delta[0, :, ~mi.protected_mask()]),
            'native_OFF_ROI_delta_RMS': rms(native_delta[0, :, mi.protected_mask()]),
            'native_OFF_nonROI_delta_RMS': rms(native_delta[0, :, ~mi.protected_mask()]),
            'ON_exactly_retained': bool(np.array_equal(pairs[arm][row, 1], noisy[row, 1])),
            **{m: float(labels[row, k]) for k, m in enumerate(MET)}})
    np.testing.assert_array_equal(pairs['C'][..., mi.protected_mask()], pairs['D'][..., mi.protected_mask()])
    assert all(np.array_equal(pairs[a][:, 1], noisy[:, 1]) for a in 'ACD')
    del generator
  inputs = np.array(complex_inputs)
  np.save(out / 'probe_inputs.npy', inputs)
  csv_write(out / 'fidelity_input_manifest.csv', ledger)
  write(out / 'fidelity_build_receipt.json', {'status': '1080_CHALLENGE_SOURCE_ROWS_TRANSFORMED',
      'probe_rows': len(ledger), 'constructions': 'A(original),C(paste),D(G50); B=A/C=E before restriction',
      'ON_preserved': True, 'C_D_retained_ROI_equal': True,
      'torch': torch.__version__, 'cuda': torch.version.cuda,
      'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
      'artifact_sha256': {p.name: sha(p) for p in out.glob('*fidelity_pairs.npz')},
      'probe_inputs_sha256': sha(out / 'probe_inputs.npy'), 'manifest_sha256': sha(out / 'fidelity_input_manifest.csv')})
  print('[fidelity-build]1080sources and3240original/transformed probe inputs saved', flush=True)


def worker_init(primary, inputs):
  global PROBE, INPUTS
  from models.cyclegan.GAN_check.analysis.probe_matched_fidelity import ComplexOffProbe
  with np.load(Path(primary) / 'probe_basis.npz') as b: basis = b['calibrated']
  PROBE = ComplexOffProbe(basis)
  INPUTS = np.load(inputs, mmap_mode='r')


def worker_fit(row):
  try:
    return row, PROBE.fit(INPUTS[row]), None
  except Exception:
    return row, None, traceback.format_exc()


def probes(out, workers):
  cfg = binding(out)
  build = read(out / 'fidelity_build_receipt.json')
  assert sha(out / 'probe_inputs.npy') == build['probe_inputs_sha256']
  rows = list(csv.DictReader((out / 'fidelity_input_manifest.csv').open(newline='')))
  # Memoize identical numeric OFF inputs; all source/donor/draw rows remain in
  # the output population, including identical zero-noise source spectra.
  groups = {}
  for i, r in enumerate(rows): groups.setdefault(r['input_OFF_complex_sha256'], []).append(i)
  unique = [ix[0] for ix in groups.values()]
  n = len(rows); coefficients = np.full((n, 5), np.nan); baseline = np.full((n, 4), np.nan)
  residual = np.full((n, 2048), np.nan + 1j*np.nan); meta = [None] * n
  completed = 0; started = time.time()
  with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
       initializer=worker_init, initargs=(cfg['primary'], str(out / 'probe_inputs.npy'))) as pool:
    for row, fit, failure in pool.map(worker_fit, unique, chunksize=1):
      ix = groups[rows[row]['input_OFF_complex_sha256']]
      if fit is not None:
        for i in ix:
          coefficients[i] = fit['coefficients']; baseline[i] = fit['baseline_coefficients']; residual[i] = fit['residual']
          meta[i] = {k: v for k, v in fit.items() if k not in ('coefficients', 'baseline_coefficients', 'residual')}
      else:
        for i in ix: meta[i] = {'failure': failure}
      completed += 1
      if completed == 1 or completed % 25 == 0:
        write(out / 'probe_progress.json', {'unique_fits_completed': completed, 'unique_fits_budget': len(unique),
            'elapsed_seconds': time.time()-started, 'workers': workers, 'pid': os.getpid()})
        print(f'[probe] {completed}/{len(unique)} unique OFF fits', flush=True)
  np.savez(out / 'probe_results.npz', coefficients=coefficients, baseline=baseline, residual=residual,
           unique_fit_rows=np.array(unique))
  write(out / 'probe_solver_states.json', meta)
  write(out / 'probe_completion.json', {'status': 'FROZEN_OFF_PROBE_COMPLETE', 'rows': n,
      'unique_fits': len(unique), 'valid': int(np.sum(np.isfinite(coefficients).all(axis=1))),
      'failed': int(np.sum(~np.isfinite(coefficients).all(axis=1))), 'elapsed_seconds': time.time()-started,
      'output_sha256': {name: sha(out / name) for name in ['probe_results.npz', 'probe_solver_states.json']}})


def quantifiers(out):
  cfg = binding(out)
  from models.cyclegan.GAN_check.analysis.run_matched_five_arm import tf_environment
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  tf, _ = tf_environment(out)
  for block in BLOCKS:
    expected = read(Path(cfg['training']) / block / 'tensorflow_environment.json')
    assert expected['tensorflow'] == tf.__version__ and expected['keras'] == tf.keras.__version__
    assert expected['numpy'] == np.__version__
  readouts = []
  for block in BLOCKS:
    with np.load(out / f'{block}_fidelity_pairs.npz') as d:
      pairs = {k: d[k] for k in 'ACD'}; labels = d['labels_raw']
    for repeat in (1, 2):
      for arm in 'ABCDE':
        folder = Path(cfg['training']) / block / 'CAEQ' / f'Q{repeat}' / arm
        done = read(folder / 'completion.json'); assert sha(folder / 'model.keras') == done['model_sha256']
        model = AutoencoderQuantifier.load(str(folder))
        pair = pairs['A' if arm in 'AB' else 'C' if arm in 'CE' else 'D']
        inputs, _ = mi.evaluation_input(pair, arm)
        pred = model.predict(inputs, verbose=0)
        assert pred.shape == (360, 5) and np.isfinite(pred).all() and np.all(pred.sum(axis=1) > 0)
        np.savez(out / f'{block}_Q{repeat}_{arm}_challenge_predictions.npz',
            prediction_raw=pred, prediction_sum=pred/pred.sum(axis=1, keepdims=True),
            prediction_max=pred/pred.max(axis=1, keepdims=True),
            truth_raw=labels, truth_sum=labels/labels.sum(axis=1, keepdims=True),
            truth_max=labels/labels.max(axis=1, keepdims=True))
        readouts.append({'block': block, 'repeat': repeat, 'arm': arm,
            'challenge_rows': 360, '5met_sum_fraction_MAE': float(np.abs(pred/pred.sum(axis=1, keepdims=True)-labels/labels.sum(axis=1, keepdims=True)).mean()),
            '5met_max_fraction_MAE': float(np.abs(pred/pred.max(axis=1, keepdims=True)-labels/labels.max(axis=1, keepdims=True)).mean())})
        tf.keras.backend.clear_session()
  csv_write(out / 'quantifier_challenge_MAE.csv', readouts)
  write(out / 'quantifier_completion.json', {'status': '30_SAVED_QUANTIFIER_CHALLENGE_READOUTS_COMPLETE',
      'predictions': 10800, 'failures': 0, 'training_performed': False,
      'scope': 'separate same-basis quantifier diagnostic; not an independent probe or measured benchmark',
      'output_sha256': {p.name: sha(p) for p in out.glob('*challenge_predictions.npz')}})


def summarize_fidelity(out):
  cfg = binding(out)
  rows = list(csv.DictReader((out / 'fidelity_input_manifest.csv').open(newline='')))
  states = read(out / 'probe_solver_states.json')
  with np.load(out / 'probe_results.npz') as r:
    coeff, residual, unique_fit_rows = r['coefficients'], r['residual'], r['unique_fit_rows']
  truth = np.array([[float(r[m]) for m in MET] for r in rows])
  scales = np.array([float(r['built_OFF_P_scale']) for r in rows])
  recovered_raw = coeff * scales[:, None]
  fractions = coeff / coeff.sum(axis=1, keepdims=True)
  truth_fraction = truth / truth.sum(axis=1, keepdims=True)
  valid = np.isfinite(recovered_raw).all(axis=1) & np.isfinite(fractions).all(axis=1)
  estimates, slopes = [], []
  for construction in 'ACD':
    for sigma in (0., .01, .025):
      ix = np.array([i for i, r in enumerate(rows) if r['construction'] == construction and float(r['sigma']) == sigma])
      good = ix[valid[ix]]
      for kind, prediction, target in [('raw_source_coefficient', recovered_raw, truth), ('sum_fraction', fractions, truth_fraction)]:
        for k, met in enumerate(MET):
          e = prediction[good, k] - target[good, k]
          block_mae, block_bias = [], []
          for block in BLOCKS:
            bix = np.array([i for i in good if rows[i]['block'] == block], dtype=int)
            be = prediction[bix, k] - target[bix, k]
            block_mae.append(float(np.abs(be).mean()) if len(bix) else np.nan)
            block_bias.append(float(be.mean()) if len(bix) else np.nan)
          estimates.append({'construction': construction, 'sigma': sigma, 'readout': kind,
              'metabolite': met, 'eligible': len(ix), 'valid': len(good), 'failed': len(ix)-len(good),
              'bias': float(e.mean()) if len(good) else None, 'MAE': float(np.abs(e).mean()) if len(good) else None,
              'block_MAE_mean': float(np.mean(block_mae)) if np.isfinite(block_mae).all() else None,
              'block_MAE_sampleSD': float(np.std(block_mae, ddof=1)) if np.isfinite(block_mae).all() else None,
              'block_bias_sampleSD': float(np.std(block_bias, ddof=1)) if np.isfinite(block_bias).all() else None,
              'mean_complex_residual_RMS': float(np.sqrt(np.mean(np.abs(residual[good])**2, axis=1)).mean()) if len(good) else None})
        for block, met, slot in itertools.product(BLOCKS, MET, range(4)):
          selected = np.array([i for i in ix if rows[i]['block'] == block and rows[i]['target'] == met and int(rows[i]['draw_slot']) == slot])
          assert len(selected) == 6
          good_sweep = selected[valid[selected]]; k = MET.index(met)
          slope = intercept = None
          if len(good_sweep) == 6:
            slope, intercept = np.polyfit(target[good_sweep, k], prediction[good_sweep, k], 1)
          slopes.append({'block': block, 'construction': construction, 'sigma': sigma,
              'target': met, 'slot': slot, 'readout': kind, 'levels': 6, 'valid_levels': len(good_sweep),
              'slope': None if slope is None else float(slope), 'intercept': None if intercept is None else float(intercept)})
  csv_write(out / 'probe_recovery_errors.csv', estimates)
  csv_write(out / 'probe_recovery_slopes.csv', slopes)
  quantifier_errors, quantifier_slopes = [], []
  for arm, sigma, norm in itertools.product('ABCDE', (0., .01, .025), ('sum', 'max')):
    per_block = []
    for block in BLOCKS:
      source_rows = list(csv.DictReader((Path(cfg['primary']) / block / 'challenge_manifest.csv').open(newline='')))
      selected = np.array([i for i, row in enumerate(source_rows) if float(row['sigma']) == sigma])
      per_repeat = []
      for repeat in (1, 2):
        with np.load(out / f'{block}_Q{repeat}_{arm}_challenge_predictions.npz') as pred:
          prediction, target = pred[f'prediction_{norm}'], pred[f'truth_{norm}']
        e = prediction[selected] - target[selected]
        per_repeat.append(np.stack((e.mean(axis=0), np.abs(e).mean(axis=0))))
        for met, slot in itertools.product(MET, range(4)):
          sweep = np.array([i for i in selected if source_rows[i]['target'] == met and int(source_rows[i]['draw_slot']) == slot])
          assert len(sweep) == 6
          k = MET.index(met)
          slope, intercept = np.polyfit(target[sweep, k], prediction[sweep, k], 1)
          quantifier_slopes.append({'block': block, 'repeat': repeat, 'arm': arm, 'sigma': sigma,
              'normalization': norm, 'target': met, 'slot': slot, 'levels': 6,
              'slope': float(slope), 'intercept': float(intercept)})
      per_block.append(np.mean(per_repeat, axis=0))
    per_block = np.array(per_block)
    extended = np.concatenate((per_block.mean(axis=-1, keepdims=True), per_block), axis=-1)
    for k, endpoint in enumerate(ENDPOINTS):
      quantifier_errors.append({'arm': arm, 'sigma': sigma, 'normalization': norm, 'endpoint': endpoint,
          'source_rows': 360, 'model_row_predictions': 720, 'blocks': 3, 'nested_Q_per_block': 2,
          'bias_mean': float(extended[:, 0, k].mean()), 'bias_block_sampleSD': float(extended[:, 0, k].std(ddof=1)),
          'MAE_mean': float(extended[:, 1, k].mean()), 'MAE_block_sampleSD': float(extended[:, 1, k].std(ddof=1))})
  csv_write(out / 'quantifier_challenge_errors.csv', quantifier_errors)
  csv_write(out / 'quantifier_challenge_slopes.csv', quantifier_slopes)
  np.savez(out / 'probe_recovery_readouts.npz', recovered_raw=recovered_raw, recovered_sum_fraction=fractions,
           truth_raw=truth, truth_sum_fraction=truth_fraction, valid=valid)
  write(out / 'fidelity_summary.json', {'status': 'PRIMARY_TRANSFORM_PROBE_AND_QUANTIFIER_DIAGNOSTICS_COMPLETE',
      'source_pairs': 1080, 'probe_rows': len(rows), 'valid_probe_rows': int(valid.sum()),
      'failed_probe_rows': int((~valid).sum()), 'probe_scope': cfg['fidelity_readouts'],
      'population_row_grid_solve_failures': int(sum(r.get('failed_grid_solves', 0) for r in states)),
      'unique_fit_grid_solve_failures': int(sum(states[i].get('failed_grid_solves', 0) for i in unique_fit_rows)),
      'errors': estimates, 'slopes': slopes,
      'quantifier_readouts': read(out / 'quantifier_completion.json'),
      'interpretation': 'same-basis OFF probe estimates; not physical mM calibration, scanner fidelity or proof that distortion causes benchmark changes',
      'completed_unix': time.time()})


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--stage', required=True, choices=['freeze', 'statistics', 'build', 'probes', 'quantifiers', 'summary'])
  parser.add_argument('--output', required=True, type=Path)
  parser.add_argument('--training', type=Path, default=ROOT / 'outputs/cycle_gan_run/matched_five_arm_20261006')
  parser.add_argument('--settings', type=Path, default=ROOT / 'experiments/2026-10-matched-protocol/settings_draft.json')
  parser.add_argument('--workers', type=int, default=6)
  args = parser.parse_args(); out = args.output.resolve()
  try:
    if args.stage == 'freeze': freeze(out, args.training.resolve(), args.settings.resolve())
    elif args.stage == 'statistics': statistics(out)
    elif args.stage == 'build': build_fidelity(out)
    elif args.stage == 'probes': probes(out, args.workers)
    elif args.stage == 'quantifiers': quantifiers(out)
    elif args.stage == 'summary': summarize_fidelity(out)
  except Exception:
    if out.exists(): write(out / f'failure_{args.stage}.json', {'traceback': traceback.format_exc(), 'failed_unix': time.time()})
    raise
