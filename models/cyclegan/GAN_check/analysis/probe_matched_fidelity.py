#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independent OFF-only LCM details and native development acceptance.

Reuse the existing FID-A basis and broadening reference. This route-local
extension retains residuals and solver state; it never reads phantom outcomes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from realism.lcm_probe import gaussian_broaden_columns, load_basis_matrix
from models.cyclegan import matched_inputs as mi


class ComplexOffProbe:
  """Same complex constrained grid as the CPU reference, with explicit failures."""
  def __init__(self, basis: np.ndarray, sigmas=(0, .5, 2, 5, 9, 14, 20),
               phases=tuple(range(0, 360, 20)), poly_deg=1, max_iter=60):
    if (basis.ndim != 2 or not np.isfinite(basis).all() or not basis.shape[1]
            or basis.shape[0] < 2 or poly_deg < 0 or max_iter < 1
            or not len(sigmas) or not len(phases)
            or not np.isfinite(sigmas).all() or min(sigmas) < 0
            or not np.isfinite(phases).all()):
      raise ValueError('invalid probe basis or solver grid')
    self.n, self.n_met, self.max_iter = basis.shape[0], basis.shape[1], max_iter
    poly = np.stack([np.linspace(-1, 1, self.n) ** d for d in range(poly_deg + 1)], axis=1)
    zero = np.zeros_like(poly)
    baseline = np.concatenate((np.concatenate((poly, zero)), np.concatenate((zero, poly))), axis=1)
    self.bounds = (np.r_[np.zeros(self.n_met), np.full(baseline.shape[1], -np.inf)], np.inf)
    self.designs = []
    for sigma in sigmas:
      broadened = gaussian_broaden_columns(basis, sigma)
      for phase in phases:
        b = broadened * np.exp(1j * np.deg2rad(phase))
        design = np.concatenate((np.concatenate((b.real, b.imag)), baseline), axis=1)
        self.designs.append((float(sigma), float(phase), design))

  def fit(self, y: np.ndarray) -> dict:
    if y.shape != (self.n,) or not np.isfinite(y).all() or not np.any(np.abs(y) > 0):
      raise ValueError('invalid probe spectrum; no default zero coefficients')
    target = np.r_[y.real, y.imag]
    best, failed = None, 0
    for sigma, phase, design in self.designs:
      sol = lsq_linear(design, target, bounds=self.bounds, max_iter=self.max_iter)
      if not sol.success or not np.isfinite(sol.x).all() or not np.isfinite(sol.cost):
        failed += 1
        continue
      if best is None or sol.cost < best['cost']:
        residual = design @ sol.x - target
        best = {'coefficients': sol.x[:self.n_met].copy(),
                'baseline_coefficients': sol.x[self.n_met:].copy(),
                'residual': residual[:self.n] + 1j * residual[self.n:],
                'cost': float(sol.cost), 'residual_rms': float(np.sqrt(np.mean(residual ** 2))),
                'sigma_bins': sigma, 'phase_degrees': phase,
                'solver_status': int(sol.status), 'solver_message': str(sol.message),
                'solver_iterations': int(sol.nit), 'solver_optimality': float(sol.optimality)}
    if best is None:
      raise RuntimeError('all probe grid solves failed; no concentration readout')
    best['failed_grid_solves'] = failed
    best['grid_solves'] = len(self.designs)
    if not np.isfinite(best['coefficients'].sum()) or best['coefficients'].sum() <= 0:
      raise RuntimeError('invalid recovered concentration denominator')
    return best


def development_acceptance(outdir: Path, settings_path: Path) -> dict:
  from mrsnet.basis import Basis
  from mrsnet.cfg import Cfg
  outdir = outdir.resolve()
  if not outdir.is_relative_to((REPO / 'outputs').resolve()) or outdir.exists():
    raise ValueError('select a NEW directory under outputs/')
  settings = json.loads(settings_path.read_text())
  sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
  source_manifest = REPO / settings['simulation']['verified_source_content_manifest']
  with source_manifest.open(newline='') as stream:
    source_rows = list(csv.DictReader(stream))
  known = {tuple(float(r[m]) for m in mi.METABOLITES) for r in source_rows}
  challenge = settings['execution_proposal']['fidelity']
  challenge_vectors = set()
  for k, met in enumerate(mi.METABOLITES):
    for value in challenge['one_at_a_time_levels'][met]:
      vector = list(challenge['anchor_raw_source_coefficients'])
      vector[k] = value
      challenge_vectors.add(tuple(vector))
  rng = np.random.default_rng(2026100601)
  labels = rng.uniform(.05, .6, (20, 5))
  labels[:, 4] = rng.uniform(.8, .95, 20)
  labels[:4, 1] = [.005, .01, .015, .02]
  if any(tuple(v) in known or tuple(v) in challenge_vectors for v in labels):
    raise ValueError('development identity overlaps training or primary challenge')
  if Cfg.val['path_basis'] is None:
    Cfg.init(str(REPO / 'mrsnet.py'))
  native = Basis(metabolites=list(mi.METABOLITES), source='fid-a-2d', manufacturer='siemens',
                 omega=123.23, linewidth=2, pulse_sequence='megapress', sample_rate=2000,
                 samples=4096).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
  unscaled = load_basis_matrix(list(mi.METABOLITES), 2048)
  # rescale_fft exports stored FFT; native combination weights get_f(), which
  # includes Spectrum.scale. Calibrate from source fields, never fitted errors.
  component_scales = np.array([native.spectra[m]['edit_off'].scale for m in mi.METABOLITES])
  basis = unscaled * component_scales[None, :]
  probe = ComplexOffProbe(basis)
  outdir.mkdir(parents=True)
  np.savez(outdir / 'basis.npz', calibrated=basis, reference_unscaled=unscaled,
           component_scales=component_scales)
  results, inputs, residuals, recovered = [], [], [], []
  tolerance = 5e-5  # clean native + float32 adapter numerical acceptance only
  for i, label in enumerate(labels):
    spectra, _ = native.combine(label.tolist(), f'probe-development-{i:02d}')
    pair = mi.export_rows([spectra], np.array([0], dtype=np.int64))
    for gain in (1.0, 3.0):
      scaled, scalar = mi.finalise_pair(pair * np.float32(gain), mi.protected_mask(), False)
      y = scaled[0, 0, 0].astype(np.float64) + 1j * scaled[0, 0, 1]
      fit = probe.fit(y)
      fraction = fit['coefficients'] / fit['coefficients'].sum()
      raw = fit['coefficients'] * float(scalar[0]) / gain
      fraction_error = float(np.abs(fraction - label / label.sum()).max())
      raw_error = float(np.abs(raw - label).max())
      results.append({'id': f'dev-{i:02d}-gain{gain:g}', 'source_coefficients': label.tolist(),
                      'gain': gain, 'input_scalar': float(scalar[0]),
                      'max_fraction_error': fraction_error, 'max_raw_coefficient_error': raw_error,
                      **{k: v for k, v in fit.items() if not isinstance(v, np.ndarray)}})
      inputs.append(y); residuals.append(fit['residual']); recovered.append(raw)
    print(f'[probe-development] {2*(i+1)}/40', flush=True)
  passed = all(r['max_fraction_error'] < tolerance and r['max_raw_coefficient_error'] < tolerance for r in results)
  np.savez(outdir / 'development.npz', inputs=inputs, residuals=residuals,
           recovered_raw_coefficients=recovered, labels=np.repeat(labels, 2, axis=0))
  report = {'status': 'PASS_NATIVE_OFF_PROBE_DEVELOPMENT' if passed else 'FAIL_NATIVE_OFF_PROBE_DEVELOPMENT',
            'examples': 40, 'numerical_tolerance': tolerance, 'results': results,
            'calibration_rule': 'reference basis columns times native Spectrum.scale from source fields',
            'component_scales': component_scales.tolist(), 'development_seed': 2026100601,
            'source_sha256': {str(p): sha(p) for p in (source_manifest, settings_path, Path(__file__),
                                REPO / 'realism/lcm_probe.py', REPO / 'mrsnet/basis.py', REPO / 'mrsnet/spectrum.py')},
            'output_sha256': {p.name: sha(p) for p in outdir.glob('*.npz')},
            'scope': 'clean native, low-GABA, identity and common-gain internal consistency; OFF-only',
            'neural_training_performed': False, 'phantom_predictions_computed': False,
            'primary_challenge_or_T4_completed': False, 'primary_probe_frozen': False}
  (outdir / 'receipt.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
  if not passed:
    raise RuntimeError('native probe acceptance failed; retain receipt and revise on development only')
  return report


def native_noisy_pair(native, label, identity: str, sigma: float,
                      standard_draws: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Reuse native ADC noise with explicit, paired-sweep draws; no global RNG use."""
  from unittest.mock import patch
  from mrsnet.spectrum import Spectrum
  if (not np.isfinite(sigma) or sigma < 0 or standard_draws.shape != (2, 2, 4096)
          or not np.isfinite(standard_draws).all()):
    raise ValueError('invalid noise level or OFF/ON complex ADC draws')
  spectra, _ = native.combine(list(label), identity)
  adc_maxima = []
  for acquisition, key in enumerate(('edit_off', 'edit_on')):
    spec = spectra[key]
    adc, _ = spec.get_t()
    adc_maxima.append(float(np.abs(adc).max()))
    channels = iter(standard_draws[acquisition])

    def fixed_normal(mu, sd, size):
      if mu != 0 or sd != sigma or size != 4096:
        raise ValueError('native noise contract changed')
      return mu + sd * next(channels)

    # The same native method is exercised with fixed Gaussian real/imag
    # draws. Its FFT, ADC amplitude and Spectrum.scale rules are unchanged.
    with patch('numpy.random.normal', fixed_normal):
      spec.add_noise_adc_normal(mu=0, sigma=sigma)
    if next(channels, None) is not None:
      raise ValueError('native noise method did not consume both complex draws')
  # Dataset.add_noise also rebuilds DIFF and corrects the shared B0 after ADC
  # noise. Keep that native preprocessing, including its dependence on noise.
  spectra['difference'] = Spectrum.comb(1.0, spectra['edit_on'], -1.0, spectra['edit_off'],
      identity + '_difference', 'difference')
  Spectrum.correct_b0_multi(spectra)
  shifts = np.array([spectra[key].b0_shift_ppm for key in ('edit_off', 'edit_on')])
  return mi.export_rows([spectra], np.array([0], dtype=np.int64))[0], np.array(adc_maxima), shifts


def primary_preparation(outdir: Path, settings_path: Path) -> dict:
  """Freeze existing donor membership/probe and generate source challenge pairs.

  This does not fit a GAN/quantifier or run the primary augmented probe. The
  controlled coefficient sweeps cover observed marginal ranges, not a claim
  of joint phantom population support or scanner-calibrated noise/SNR.
  """
  import inspect
  import scipy
  from mrsnet.basis import Basis
  from mrsnet.cfg import Cfg
  outdir = outdir.resolve()
  if not outdir.is_relative_to((REPO / 'outputs').resolve()) or outdir.exists():
    raise ValueError('select a NEW directory under outputs/')
  sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
  settings = json.loads(settings_path.read_text())
  prep = (REPO / settings['final_input']['full_C_E_engineering_receipt']).parent
  prepared = json.loads((prep / 'receipt.json').read_text())
  development = REPO / 'outputs/analysis/matched_protocol_20261006/probe_development_v1'
  dev_receipt = json.loads((development / 'receipt.json').read_text())
  if dev_receipt['status'] != 'PASS_NATIVE_OFF_PROBE_DEVELOPMENT':
    raise ValueError('clean native development acceptance required')
  for name, expected in dev_receipt['output_sha256'].items():
    if sha(development / name) != expected:
      raise ValueError('development arrays changed')
  required = ['donor_pool_engineering.npz', 'blocks.json']
  for block in settings['execution_proposal']['replication']['blocks']:
    required += [f"{block['id']}/construction.npz", f"{block['id']}/simulation_split_candidate.csv"]
  for name in required:
    if sha(prep / name) != prepared['output_sha256'][name]:
      raise ValueError(f'prepared source changed: {name}')
  inventory = REPO / settings['metadata']['donor_current_source_inventory']
  decision = settings['shared_augmentation']['primary_donor_pool_decision']
  if not decision['author_approved'] or sha(inventory) != decision['inventory_sha256']:
    raise ValueError('all636 donor decision is not source-bound')
  from models.cyclegan import donor_pool
  donor_rows = list(csv.DictReader(inventory.open(newline='')))
  donor_pool.selection_of(donor_rows)
  for row in donor_rows:
    if sha(row['source_path']) != row['OFF_file_sha256']:
      raise ValueError('donor source file differs from inventory')
  source_manifest = REPO / settings['simulation']['verified_source_content_manifest']
  source_rows = list(csv.DictReader(source_manifest.open(newline='')))
  known = {tuple(float(r[m]) for m in mi.METABOLITES) for r in source_rows}
  with np.load(development / 'development.npz') as d:
    dev_labels = d['labels'][::2].copy()
  config = settings['execution_proposal']['fidelity']
  if (config['draw_slots'] != 4 or config['adc_noise']['sigma_levels'] != [0, .01, .025]
          or config['metabolite_order'] != list(mi.METABOLITES)):
    raise ValueError('challenge draw/ADC/metabolite configuration changed')
  labels, targets = [], []
  for k, met in enumerate(mi.METABOLITES):
    for value in config['one_at_a_time_levels'][met]:
      v = np.array(config['anchor_raw_source_coefficients'], dtype=np.float64)
      v[k] = value
      labels.append(v); targets.append(met)
  labels = np.array(labels)
  if len(labels) != 30 or len(set(map(tuple, labels))) != 30:
    raise ValueError('expected30 unique concentration vectors')
  if any(tuple(v) in known or tuple(v) in set(map(tuple, dev_labels)) for v in labels):
    raise ValueError('challenge concentration identity overlaps training/development')
  training_labels = np.array(list(known))
  if not ((labels >= training_labels.min(axis=0)).all() and (labels <= training_labels.max(axis=0)).all()):
    raise ValueError('challenge coefficients exceed training marginal ranges')
  benchmark = REPO / settings['metadata']['benchmark_series_manifest']
  benchmark_rows = list(csv.DictReader(benchmark.open(newline='')))
  reference = np.array([json.loads(r['reference_max_normalised']) for r in benchmark_rows])
  relative = labels / labels.max(axis=1, keepdims=True)
  if not ((relative >= reference.min(axis=0)-1e-12).all() and (relative <= reference.max(axis=0)+1e-12).all()):
    raise ValueError('challenge exceeds documented benchmark marginal ranges')
  if Cfg.val['path_basis'] is None:
    Cfg.init(str(REPO / 'mrsnet.py'))
  native = Basis(metabolites=list(mi.METABOLITES), source='fid-a-2d', manufacturer='siemens',
                 omega=123.23, linewidth=2, pulse_sequence='megapress', sample_rate=2000,
                 samples=4096).setup(Cfg.val['path_basis'], search_basis=Cfg.val['search_basis'])
  basis = load_basis_matrix(list(mi.METABOLITES), 2048)
  scales = np.array([native.spectra[m]['edit_off'].scale for m in mi.METABOLITES])
  basis = basis * scales[None, :]
  with np.load(development / 'basis.npz') as d:
    np.testing.assert_array_equal(basis, d['calibrated'])
  outdir.mkdir(parents=True)
  (outdir / 'settings_snapshot.json').write_bytes(settings_path.read_bytes())
  np.savez(outdir / 'probe_basis.npz', calibrated=basis, component_scales=scales)
  source_hashes = {str(p): sha(p) for p in (settings_path, source_manifest, inventory,
      benchmark, Path(__file__), REPO / 'realism/lcm_probe.py', REPO / 'mrsnet/basis.py',
      REPO / 'mrsnet/spectrum.py', REPO / 'mrsnet/dataset.py', REPO / 'models/cyclegan/matched_inputs.py')}
  procedure = {k: v for k, v in config['probe'].items() if k not in ('missing_capability', 'frozen')}
  procedure['implementation'] = 'models/cyclegan/GAN_check/analysis/probe_matched_fidelity.py::ComplexOffProbe'
  freeze = {'status': 'PROBE_GLOBAL_SETTINGS_FROZEN_BEFORE_PRIMARY_CHALLENGE',
            'probe_config': procedure, 'class_source_sha256': hashlib.sha256(inspect.getsource(ComplexOffProbe).encode()).hexdigest(),
            'basis_sha256': sha(outdir / 'probe_basis.npz'), 'clean_development_receipt': str(development / 'receipt.json'),
            'clean_development_receipt_sha256': sha(development / 'receipt.json'),
            'versions': {'numpy': np.__version__, 'scipy': scipy.__version__},
            'source_sha256': source_hashes,
            'scope': 'matched basis OFF-only transform diagnostic, sum-fraction and calibrated raw-coefficient readouts; no scanner accuracy claim'}
  # Fixed defaults are the approved development grid; reject config drift.
  pc = config['probe']
  if pc['baseline_polynomial_degree'] != 1 or pc['max_iter'] != 60 or pc['gaussian_sigma_bins'] != [0, .5, 2, 5, 9, 14, 20] or pc['phase_degrees'] != '0..340 step20':
    raise ValueError('probe config differs from accepted development implementation')
  (outdir / 'probe_freeze.json').write_text(json.dumps(freeze, indent=2) + '\n')
  clean = []
  for i, label in enumerate(labels):
    spectra, _ = native.combine(label.tolist(), f'challenge-clean-{i:02d}')
    clean.append(mi.export_rows([spectra], np.array([0], dtype=np.int64))[0])
  clean = np.array(clean)
  np.savez(outdir / 'challenge_clean.npz', pairs=clean, labels=labels, targets=np.array(targets))
  # New noisy development controls exercise the already-frozen probe; errors
  # are descriptive. They do not tune the grid or gate on a phantom score.
  probe = ComplexOffProbe(basis)
  dev_rng = np.random.default_rng(2026100607)
  dev_draws = dev_rng.normal(size=(4, 2, 2, 4096))
  dev_results, dev_inputs, dev_residuals = [], [], []
  for j, label_i in enumerate((0, 5, 10, 15)):
    label = dev_labels[label_i]
    for sigma in config['adc_noise']['sigma_levels']:
      pair, maxima, shifts = native_noisy_pair(native, label, f'noisy-dev-{label_i}', sigma, dev_draws[j])
      scaled, scalar = mi.finalise_pair(pair[None], mi.protected_mask(), False)
      y = scaled[0, 0, 0].astype(np.float64) + 1j * scaled[0, 0, 1]
      result = probe.fit(y)
      fraction = result['coefficients'] / result['coefficients'].sum()
      dev_results.append({'development_label_index': label_i, 'label': label.tolist(),
          'sigma': sigma, 'input_scalar': float(scalar[0]), 'adc_maxima': maxima.tolist(),
          'post_noise_B0_shift_ppm': shifts.tolist(),
          'fraction_mae': float(np.abs(fraction - label/label.sum()).mean()),
          'recovered_coefficients': result['coefficients'].tolist(),
          **{k: v for k, v in result.items() if not isinstance(v, np.ndarray)}})
      dev_inputs.append(pair); dev_residuals.append(result['residual'])
      print(f'[noisy-development] {len(dev_results)}/12', flush=True)
  np.savez(outdir / 'noisy_development.npz', pairs=dev_inputs, residuals=dev_residuals,
           standard_draws=dev_draws, labels=dev_labels[[0, 5, 10, 15]])
  (outdir / 'noisy_development.json').write_text(json.dumps({'results': dev_results,
      'seed': 2026100607, 'all_fits_valid': True, 'error_role': 'descriptive development diagnostic; no tuned accuracy threshold'}, indent=2) + '\n')
  blocks = []
  fields = ['block', 'challenge_row', 'identity', 'concentration_index', 'target', 'sigma', 'sigma_index',
            'draw_slot', 'donor_inventory_index', 'donor_OFF_file_sha256', 'standard_draw_sha256',
            'OFF_ADC_max', 'ON_ADC_max', 'OFF_B0_shift_ppm', 'ON_B0_shift_ppm', 'pair_sha256']
  for block in settings['execution_proposal']['replication']['blocks']:
    folder = outdir / block['id']; folder.mkdir()
    construction = prep / block['id'] / 'construction.npz'
    with np.load(construction) as d:
      ti, vi = d['donor_train_indices'], d['donor_validation_indices']
      assignment = d['donor_assignment']
    if not np.array_equal(np.sort(np.r_[ti, vi]), np.arange(len(donor_rows))):
      raise ValueError('donor roles do not partition the donor inventory')
    groups = np.array([r['named_site_subject_group_candidate'] for r in donor_rows])
    if set(groups[ti]) & set(groups[vi]) or not np.isin(assignment, ti).all():
      raise ValueError('donor validation group or file entered TRAIN draws')
    roles = {int(i): 'DONOR_TRAIN' for i in ti}
    roles.update({int(i): 'DONOR_VALIDATION' for i in vi})
    with (folder / 'donor_split.csv').open('w', newline='') as f:
      writer = csv.DictWriter(f, fieldnames=['inventory_index', 'source_path', 'OFF_file_sha256',
          'named_site_subject_group_candidate', 'role'])
      writer.writeheader()
      writer.writerows({'inventory_index': i, 'role': roles[i],
          **{k: r[k] for k in ('source_path','OFF_file_sha256','named_site_subject_group_candidate')}}
          for i, r in enumerate(donor_rows))
    donor_seed, noise_seed = np.random.SeedSequence(block['challenge_seed']).spawn(2)
    slots = np.random.default_rng(donor_seed).choice(ti, size=4, replace=False)
    draws = np.random.default_rng(noise_seed).normal(size=(5, 3, 4, 2, 2, 4096))
    pairs, ledger = [], []
    for i, label in enumerate(labels):
      k = i // 6
      for si, sigma in enumerate(config['adc_noise']['sigma_levels']):
        for slot in range(4):
          identity = f"{block['id']}-challenge-{i:02d}-sigma{si}-slot{slot}"
          draw = draws[k, si, slot]
          pair, maxima, shifts = native_noisy_pair(native, label, identity, sigma, draw)
          if sigma == 0:
            np.testing.assert_array_equal(pair, clean[i])
          donor_i = int(slots[slot])
          ledger.append(dict(zip(fields, [block['id'], len(pairs), identity, i, targets[i],
              sigma, si, slot, donor_i, donor_rows[donor_i]['OFF_file_sha256'],
              hashlib.sha256(draw.tobytes()).hexdigest(), maxima[0], maxima[1], shifts[0], shifts[1],
              hashlib.sha256(pair.tobytes()).hexdigest()])))
          pairs.append(pair)
    pairs = np.array(pairs)
    if pairs.shape != (360, 2, 2, 2048) or not np.isfinite(pairs).all():
      raise ValueError('challenge source population incomplete or nonfinite')
    np.savez(folder / 'challenge_source.npz', noisy_pairs=pairs, standard_draws=draws,
             donor_slots=slots, donor_train_indices=ti, donor_validation_indices=vi)
    with (folder / 'challenge_manifest.csv').open('w', newline='') as f:
      writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(ledger)
    blocks.append({'block': block['id'], 'pairs': len(pairs), 'donor_TRAIN':len(ti),
        'donor_VALIDATION':len(vi), 'TRAIN_groups':len(set(groups[ti])), 'validation_groups':len(set(groups[vi])),
        'group_overlap':0, 'donor_split':str(folder/'donor_split.csv'),
        'donor_split_sha256':sha(folder/'donor_split.csv'), 'challenge_seed':block['challenge_seed'],
        'SIM_manifest':str(prep/block['id']/'simulation_split_candidate.csv'),
        'construction_source':str(construction), 'donor_draw_slots':slots.tolist()})
    print(f"[challenge-source] {block['id']}:360 pairs; donorTRAIN{len(ti)}/validation{len(vi)}", flush=True)
  report = {'status':'DONOR_SPLITS_AND_PROBE_FROZEN_PRIMARY_SOURCE_PAIRS_GENERATED',
      'blocks':blocks, 'source_pairs':1080, 'concentration_combinations':30,
      'donor_files':len(donor_rows), 'source_sha256':source_hashes, 'prepared_receipt_sha256':sha(prep/'receipt.json'),
      'output_sha256':{str(p.relative_to(outdir)):sha(p) for p in outdir.rglob('*') if p.is_file()},
      'donor_group_scope':'source site/subject labels kept together; session/cross-sequence person binding not certified; validation not advertised as proven unseen-person generalisation',
      'challenge_support':'controlled one-at-a-time coefficient sweeps within observed marginal bounds; not joint phantom-distribution support, mM calibration or scanner SNR calibration',
      'noise_rule':'native Spectrum.add_noise_adc_normal, DIFF=ON-OFF rebuild and shared B0 correction as in Dataset.add_noise; OFF/ON real/imag independent standard draws fixed across concentration levels; absolute amplitude follows each spectrum ADCmax/Spectrum.scale; B0 shifts logged per pair',
      'probe_frozen_before_challenge':True, 'neural_training_performed':False,
      'primary_augmentation_or_T4_completed':False, 'phantom_predictions_computed':False}
  (outdir/'receipt.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
  return report


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--settings', type=Path, default=REPO / 'experiments/2026-10-matched-protocol/settings_draft.json')
  parser.add_argument('--mode', choices=('development', 'primary-preparation'), default='development')
  args = parser.parse_args()
  if args.mode == 'primary-preparation':
    primary_preparation(args.output, args.settings)
  else:
    development_acceptance(args.output, args.settings)
