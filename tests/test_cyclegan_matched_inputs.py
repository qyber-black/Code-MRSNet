# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Matched-input audits; training only in the explicit opt-in GPU smoke test."""
from pathlib import Path
import contextlib
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import audit_paper_evidence_return as evidence_audit
from models.cyclegan.GAN_check.analysis import audit_ppm_roi_mask_norm as input_audit
from models.cyclegan.GAN_check.analysis.audit_paper_evidence_return import (
    audit_data_roles, phantom_file_metadata, phantom_identity, read_ods_identity_rows,
    audit_historical_runs, parse_caeq_history, prediction_absolute_errors,
    historical_row_bootstrap, METS,
    extended_condition_plan, audit_extended_history, phase1_definition, phase1_log_events,
)



@contextlib.contextmanager
def existing_outputs(repo):
  """Provide repo/outputs as an existing folder; remove it afterwards only if it was created here."""
  out = repo / "outputs"
  created = not out.exists()
  out.mkdir(exist_ok=True)
  try:
    yield out
  finally:
    if created:
      out.rmdir()

class MatchedInputTests(unittest.TestCase):
  def setUp(self):
    if os.environ.get('MATCHED_CAEQ_CACHE'):
      return  # cached-compile-only mode also works in the Torch-free TF env
    rng = np.random.default_rng(42)
    self.z = rng.normal(size=(4, 2, 2, 2048)).astype(np.float32)
    self.clean = self.z * np.float32(.9)
    self.donors = rng.normal(size=(4, 2, 2048)).astype(np.float32)
    self.g = rng.normal(size=(4, 2, 2048)).astype(np.float32)
    self.mask = mi.protected_mask()
    self.pairs = mi.build_matched_pairs(self.z, self.donors, self.z[:, 0].mean(axis=0), self.g)

  def test_shared_build_and_original_untouched(self):
    self.assertIs(self.pairs['A'], self.pairs['B'])
    self.assertIs(self.pairs['C'], self.pairs['E'])
    np.testing.assert_array_equal(self.pairs['A'], self.z)
    for array in self.pairs.values():
      self.assertFalse(array.flags.writeable)
      np.testing.assert_array_equal(array[:, 1], self.z[:, 1])
    np.testing.assert_array_equal(self.pairs['C'][..., self.mask], self.pairs['D'][..., self.mask])

  def test_postbuild_invariance_and_shared_channels_both_dtypes(self):
    for dtype in (np.float32, np.float64):
      for arm, pair in self.pairs.items():
        original = pair.astype(dtype)
        changed = original.copy()
        changed[..., ~self.mask] += 100
        u, s = mi.finalise_pair(original, self.mask, arm in mi.RESTRICTED_ARMS)
        v, t = mi.finalise_pair(changed, self.mask, arm in mi.RESTRICTED_ARMS)
        np.testing.assert_array_equal(s, t)
        np.testing.assert_array_equal(u[..., self.mask], v[..., self.mask])
        np.testing.assert_array_equal(u[..., self.mask], original[..., self.mask] / s[:, None, None, None])
        if arm in mi.RESTRICTED_ARMS:
          self.assertEqual(np.count_nonzero(u[..., ~self.mask]), 0)

  def test_paste_preserves_sum_first_rounding_and_noisy_on(self):
    for dtype, large in ((np.float32, 1e8), (np.float64, 1e16)):
      noisy = self.z.astype(dtype)
      noisy[:, 0] = large
      donor = -noisy[:, 0].copy()
      mean = np.ones_like(donor[0])
      pairs = mi.build_matched_pairs(noisy, donor, mean, alpha=0.0)
      # The old NumPy path adds cancelling SIM/donor before subtracting mean.
      np.testing.assert_array_equal(pairs['C'][:, 0, :, ~self.mask], -1.0)
      np.testing.assert_array_equal(pairs['C'][:, 0, :, self.mask], large)
      np.testing.assert_array_equal(pairs['C'][:, 1], noisy[:, 1])
      self.assertIs(pairs['C'], pairs['E'])
      self.assertNotIn('D', pairs)

  def test_training_evaluation_contract_and_target(self):
    labels = np.arange(1, 21, dtype=np.float64).reshape(4, 5)
    data = {a: mi.training_data(self.pairs, self.clean, labels, a) for a in mi.ARMS}
    for a in mi.ARMS:
      train, scale = data[a]
      equivalent, s = mi.evaluation_input(self.pairs[a], a)
      np.testing.assert_array_equal(train[0], equivalent)
      np.testing.assert_array_equal(scale['input_scale'], s)
      np.testing.assert_allclose(train[2].sum(axis=1), 1, atol=1e-7)
    for full, restricted in (('A', 'B'), ('C', 'E')):
      for field in (0, 1):
        np.testing.assert_array_equal(data[full][0][field][..., self.mask], data[restricted][0][field][..., self.mask])
        self.assertEqual(np.count_nonzero(data[restricted][0][field][..., ~self.mask]), 0)
    np.testing.assert_array_equal(data['A'][0][1], data['C'][0][1])
    u, _ = mi.finalise_mrsnet_pair(self.z, self.mask, False)
    np.testing.assert_array_equal(data['A'][0][0][:, :, 0], u[:, :, 1])
    np.testing.assert_array_equal(data['A'][0][0][:, :, 1], u[:, :, 0])

  def test_failures_never_drop_rows_or_silently_substitute_D(self):
    for tag in ('zero', 'tiny', 'nan'):
      bad = self.z.copy()
      if tag == 'nan':
        bad[0, 0, 0, 0] = np.nan
      else:
        bad[0, 0] = 0 if tag == 'zero' else 1e-10
      with self.assertRaises(ValueError):
        mi.finalise_pair(bad, self.mask, True)
    with self.assertRaises(ValueError):
      mi.build_matched_pairs(self.z, self.donors[:3], self.z[:, 0].mean(axis=0))
    with self.assertRaises(ValueError):
      mi.training_data(self.pairs, self.clean, np.zeros((4, 5)), 'A')
    with self.assertRaises(ValueError):
      mi.evaluation_input(self.z, 'unknown')
    no_D = mi.build_matched_pairs(self.z, self.donors, self.z[:, 0].mean(axis=0))
    self.assertNotIn('D', no_D)
    with self.assertRaises(ValueError):
      mi.training_data(no_D, self.clean, np.ones((4, 5)), 'D')

  def test_cfg_overrides_restore_even_after_exception(self):
    from mrsnet.cfg import Cfg
    original = dict(Cfg.val)
    with self.assertRaisesRegex(RuntimeError, 'test interruption'):
      with mi.fixed_caeq_config():
        self.assertFalse(Cfg.val['caeq_weight_ramp'])
        self.assertEqual(Cfg.val['caeq_weight_q'], .1)
        raise RuntimeError('test interruption')
    self.assertEqual(Cfg.val, original)

  def test_shared_donor_scalar_preserves_phase_and_positive_gain(self):
    tol = 8 * np.finfo(np.float32).eps
    for region in (self.mask, np.ones_like(self.mask)):
      pair, scale = mi.finalise_pair(self.z, region, False)
      gained, _ = mi.finalise_pair(self.z * np.float32(7), region, False)
      np.testing.assert_allclose(pair, gained, rtol=tol, atol=tol)
      np.testing.assert_array_equal(pair, self.z / scale[:, None, None, None])
      old_phase = np.arctan2(self.z[:, :, 1].astype(np.float64), self.z[:, :, 0].astype(np.float64))
      new_phase = np.arctan2(pair[:, :, 1].astype(np.float64), pair[:, :, 0].astype(np.float64))
      wrapped_error = np.angle(np.exp(1j * (old_phase - new_phase)))
      self.assertLess(float(np.abs(wrapped_error).max()), 2e-6)

  def test_full_band_donor_scalar_negative_control(self):
    changed = self.z.copy()
    changed[..., ~self.mask] += np.float32(100)
    for region, protected_only in ((self.mask, True), (np.ones_like(self.mask), False)):
      pair, scale = mi.finalise_pair(self.z, region, False)
      altered, other_scale = mi.finalise_pair(changed, region, False)
      difference = float(np.abs(pair[..., self.mask] - altered[..., self.mask]).max())
      if protected_only:
        np.testing.assert_array_equal(scale, other_scale)
        self.assertEqual(difference, 0)
      else:
        self.assertGreater(difference, .1)
        self.assertTrue(np.all(other_scale > scale))

  def test_full_sim_ab_checker_reuses_training_and_evaluation_contract(self):
    from models.cyclegan.GAN_check.analysis.audit_ppm_roi_mask_norm import check_simulation_ab
    labels = np.arange(1, 21, dtype=np.float64).reshape(4, 5)
    noisy_before = self.z.copy()
    clean_before = self.clean.copy()
    checks = check_simulation_ab(self.clean, self.z, labels)
    self.assertTrue(checks['checks_exact'])
    np.testing.assert_array_equal(self.z, noisy_before)
    np.testing.assert_array_equal(self.clean, clean_before)
    np.testing.assert_array_equal(checks['labels_sum'], (labels / labels.sum(axis=1, keepdims=True)).astype(np.float32))
    expected = np.hypot(self.z[:, 0, 0], self.z[:, 0, 1]).max(axis=-1)
    np.testing.assert_array_equal(checks['input_scale'], expected)

  def test_full_sim_ab_checker_does_not_drop_invalid_source_rows(self):
    from models.cyclegan.GAN_check.analysis.audit_ppm_roi_mask_norm import check_simulation_ab
    labels = np.ones((4, 5))
    for bad_labels in (np.zeros((4, 5)), np.ones((3, 5))):
      with self.assertRaises(ValueError):
        check_simulation_ab(self.clean, self.z, bad_labels)
    for bad in (self.z[:3], self.z * np.float32(1e-12)):
      with self.assertRaises(ValueError):
        check_simulation_ab(self.clean, bad, labels)

  def test_full_sim_cli_rejects_mixed_modes_before_data_loading(self):
    import subprocess
    repo = Path(__file__).resolve().parents[1]
    script = repo / 'models/cyclegan/GAN_check/analysis/audit_ppm_roi_mask_norm.py'
    result = subprocess.run([sys.executable, str(script), '--sim-contract-outdir',
                             'outputs/not-created-cli-test', '--sim-dir', 'missing',
                             '--source-adapter-cache', 'missing', '--t0-output', 'missing'],
                            capture_output=True, text=True)
    self.assertEqual(result.returncode, 2)
    self.assertIn('SIM contract requires', result.stderr)
    self.assertFalse((repo / 'outputs/not-created-cli-test').exists())

  def _split_rows(self, n=20):
    return [{'source_index': str(i), 'OFF_id': str(i), 'ON_id': str(i),
             **{m: '1.0' for m in mi.METABOLITES},
             'clean_array_sha256': hashlib.sha256(f'clean-{i}'.encode()).hexdigest(),
             'noisy_array_sha256': hashlib.sha256(f'noisy-{i}'.encode()).hexdigest()}
            for i in range(n)]

  def test_candidate_split_is_reproducible_complete_and_source_pair_grouped(self):
    rows = self._split_rows()
    before = json.dumps(rows, sort_keys=True)
    train, rank = input_audit.candidate_simulation_split(rows, 1729, .8)
    again, other_rank = input_audit.candidate_simulation_split(rows, 1729, .8)
    np.testing.assert_array_equal(train, again)
    np.testing.assert_array_equal(rank, other_rank)
    self.assertEqual(int(train.sum()), 16)
    np.testing.assert_array_equal(np.sort(rank), np.arange(20))
    np.testing.assert_array_equal(train, rank < 16)
    expected = np.arange(20)
    np.random.default_rng(1729).shuffle(expected)
    np.testing.assert_array_equal(np.flatnonzero(train), np.sort(expected[:16]))
    self.assertEqual(json.dumps(rows, sort_keys=True), before)
    changed, _ = input_audit.candidate_simulation_split(rows, 1730, .8)
    self.assertFalse(np.array_equal(train, changed))

  def test_candidate_split_rejects_invalid_parameters_and_empty_partitions(self):
    rows = self._split_rows()
    for seed in (-1, 2**32, True, 1.5):
      with self.assertRaises(ValueError):
        input_audit.candidate_simulation_split(rows, seed, .8)
    for fraction in (0, 1, -1, np.nan, np.inf, .0001, .9999):
      with self.assertRaises(ValueError):
        input_audit.candidate_simulation_split(rows, 1729, fraction)
    with self.assertRaises(ValueError):
      input_audit.candidate_simulation_split([], 1729, .8)

  def test_candidate_split_rejects_identity_label_or_content_leakage(self):
    for kind in ('index', 'pair', 'duplicate', 'nan', 'negative', 'zero', 'hash', 'content'):
      rows = self._split_rows()
      if kind == 'index':
        rows[1]['source_index'] = '0'
      elif kind == 'pair':
        rows[1]['ON_id'] = 'other'
      elif kind == 'duplicate':
        rows[1]['OFF_id'] = rows[1]['ON_id'] = '0'
      elif kind in ('nan', 'negative'):
        rows[1]['GABA'] = 'nan' if kind == 'nan' else '-1'
      elif kind == 'zero':
        rows[1].update({m: '0' for m in mi.METABOLITES})
      elif kind == 'hash':
        rows[1]['noisy_array_sha256'] = 'not-a-content-hash'
      else:
        train, _ = input_audit.candidate_simulation_split(rows, 1729, .8)
        t, v = np.flatnonzero(train)[0], np.flatnonzero(~train)[0]
        rows[v]['clean_array_sha256'] = rows[t]['clean_array_sha256']
      with self.subTest(kind=kind), self.assertRaises(ValueError):
        input_audit.candidate_simulation_split(rows, 1729, .8)

  def test_candidate_split_rejects_unbound_evidence_before_output_creation(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      contract = root / 'contract'
      contract.mkdir()
      (contract / 'receipt.json').write_text(json.dumps({
          'status': 'FULL_SIM_IDENTITY_AND_AB_CONTRACT_PASS_PARTIAL_T0_T1A',
          'manifest_sha256': 'unbound'}))
      (contract / 'independent_check.json').write_text(json.dumps({
          'status': 'PASS_FULL_SIM_AB_ONLY_NOT_COMPLETE_T0_T1A',
          'receipt_sha256': 'unbound'}))
      output = root / 'outputs' / 'new'
      with patch.object(input_audit, 'REPO', root), self.assertRaisesRegex(ValueError, 'not bound'):
        input_audit.audit_simulation_split(output, contract, 1729, .8)
      self.assertFalse(output.exists())

  def test_candidate_split_cli_rejects_missing_parameters_and_mixed_modes(self):
    import subprocess
    repo = Path(__file__).resolve().parents[1]
    script = repo / 'models/cyclegan/GAN_check/analysis/audit_ppm_roi_mask_norm.py'
    base = [sys.executable, str(script), '--sim-split-outdir', 'outputs/not-created-split-test']
    for options in ([], ['--sim-contract-dir', 'missing', '--split-seed', '1729',
                          '--train-fraction', '.8', '--t0-output', 'missing']):
      result = subprocess.run(base + options, capture_output=True, text=True)
      self.assertEqual(result.returncode, 2)
      self.assertIn('SIM split requires', result.stderr)
    self.assertFalse((repo / 'outputs/not-created-split-test').exists())

  @unittest.skipUnless(os.environ.get('MATCHED_CAEQ_COMPILE_SMOKE') == '1',
                       'opt-in TensorFlow shared-trainer compile interception')
  def test_existing_caeq_trainer_compiles_fixed_loss_without_fitting(self):
    import tensorflow as tf
    from mrsnet.ae_quantifier import AutoencoderQuantifier
    from mrsnet.cfg import Cfg
    repo = Path(__file__).resolve().parents[1]
    output = Path(os.environ['MATCHED_CAEQ_SMOKE_OUTDIR']).resolve()
    if not output.is_relative_to((repo / 'outputs').resolve()) or output.exists():
      raise ValueError('select a NEW compile smoke directory under outputs/')
    cache_path = os.environ.get('MATCHED_CAEQ_CACHE')
    if cache_path:
      with np.load(cache_path) as cache:
        data = [cache['E_input'], cache['E_target'], cache['E_labels_sum']]
    else:
      data, _ = mi.training_data(self.pairs, self.clean, np.ones((4, 5)), 'E')
    captured = {}
    class CompileCaptured(Exception):
      pass
    def intercept_fit(model, *args, **kwargs):
      config = model.get_compile_config()
      self.assertEqual(config['loss_weights'], {'ae': 1.0, 'q': .1})
      self.assertEqual(config['optimizer']['class_name'], 'Adam')
      self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 1e-4, places=10)
      self.assertTrue(all(value['class_name'] == 'Huber' for value in config['loss'].values()))
      callbacks = kwargs['callbacks']
      self.assertFalse(any(type(c).__name__ == '_CaeqWeightRamp' for c in callbacks))
      early = next(c for c in callbacks if isinstance(c, tf.keras.callbacks.EarlyStopping))
      lr = next(c for c in callbacks if isinstance(c, tf.keras.callbacks.ReduceLROnPlateau))
      self.assertEqual((early.monitor, early.patience, early.start_from_epoch), ('val_q_mae', 25, 25))
      self.assertTrue(early.restore_best_weights)
      self.assertEqual((lr.monitor, lr.patience), ('val_loss', 30))
      captured.update({'status': 'SHARED_CAEQ_COMPILE_INTERCEPTION_PASS_NO_FIT',
                       'compile_config': config, 'architecture': mi.CAEQ_ARCH,
                       'neural_training_performed': False,
                       'callbacks': {'early_monitor': early.monitor, 'early_patience': early.patience,
                                     'early_start_epoch': early.start_from_epoch,
                                     'restore_best_weights': True, 'lr_monitor': lr.monitor, 'lr_patience': lr.patience},
                       'tensorflow': tf.__version__,
                       'cached_input': cache_path,
                       'cached_input_sha256': hashlib.sha256(Path(cache_path).read_bytes()).hexdigest() if cache_path else None,
                       'n_rows': len(data[0]),
                       'source_sha256': {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in (Path(__file__), repo / 'models/cyclegan/matched_inputs.py',
                                                   repo / 'mrsnet/ae_quantifier.py')}})
      raise CompileCaptured()
    original = dict(Cfg.val)
    with patch.dict(Cfg.val, {'mixed_precision': False, 'mixed_precision_auto_policy': False}), mi.fixed_caeq_config():
      model = AutoencoderQuantifier(mi.CAEQ_ARCH, list(mi.METABOLITES), 'megapress',
                                    ['edit_off', 'edit_on'], ['imaginary', 'real'], 'sum')
      with patch.object(tf.keras.Model, 'fit', intercept_fit), self.assertRaises(CompileCaptured):
        model.train(data, data, epochs=1, batch_size=16, folder=str(output), verbose=0, image_dpi=[])
    self.assertEqual(Cfg.val, original)
    self.assertTrue(captured)
    (output / 'receipt.json').write_text(json.dumps(captured, indent=2, allow_nan=False) + '\n')

  @unittest.skipUnless(os.environ.get('MATCHED_CAEQ_GPU_SMOKE') == '1',
                       'opt-in two-epoch A/B GPU training/save/reload diagnostic')
  def test_existing_caeq_trainer_gpu_fit_save_reload(self):
    import tensorflow as tf
    from mrsnet.ae_quantifier import AutoencoderQuantifier
    from mrsnet.cfg import Cfg
    repo = Path(__file__).resolve().parents[1]
    output = Path(os.environ['MATCHED_CAEQ_SMOKE_OUTDIR']).resolve()
    if not output.is_relative_to((repo / 'outputs').resolve()) or output.exists():
      raise ValueError('select a NEW GPU smoke directory under outputs/')
    cache_path = Path(os.environ['MATCHED_CAEQ_CACHE']).resolve()
    five_arm_binding = os.environ.get('MATCHED_CAEQ_FIVE_ARM_BINDING')
    binding_path = (Path(five_arm_binding).resolve() if five_arm_binding else
                    repo / 'outputs/analysis/matched_protocol_20261004/caeq_compile_current_v1/receipt.json')
    binding = json.loads(binding_path.read_text())
    arms = tuple('ABCDE') if five_arm_binding else ('A', 'B')
    train_count, validation_count = (8, 2) if five_arm_binding else (6, 2)
    if five_arm_binding:
      self.assertTrue(binding_path.is_relative_to((repo/'outputs').resolve()))
      self.assertEqual(binding['status'], 'MATCHED_GAN_GPU_SMOKE_AND_FIVE_ARM_CACHE_PASS_NOT_T2_T3')
      self.assertEqual((binding['train_count'], binding['validation_count']), (8, 2))
    cache_hash = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    self.assertEqual(cache_hash, binding['cached_input_sha256'])
    devices = tf.config.list_physical_devices('GPU')
    self.assertTrue(devices, 'GPU required; no silent CPU fallback')
    for device in devices:
      tf.config.experimental.set_memory_growth(device, True)
    tf.keras.mixed_precision.set_global_policy('float32')
    with np.load(cache_path, allow_pickle=False) as cache:
      data = {arm: [cache[f'{arm}_{key}'].copy()
                    for key in ('input', 'target', 'labels_sum')] for arm in arms}
    mask = mi.protected_mask()
    for values in data.values():
      self.assertEqual([len(a) for a in values], [train_count+validation_count]*3)
      self.assertTrue(all(np.isfinite(a).all() for a in values))
    for index in (0, 1):
      np.testing.assert_array_equal(data['A'][index][..., mask], data['B'][index][..., mask])
      self.assertTrue((data['B'][index][..., ~mask] == 0).all())
    np.testing.assert_array_equal(data['A'][2], data['B'][2])
    if five_arm_binding:
      for index in (0, 1):
        np.testing.assert_array_equal(data['C'][index][..., mask], data['E'][index][..., mask])
        self.assertEqual(np.count_nonzero(data['E'][index][..., ~mask]), 0)
      np.testing.assert_array_equal(data['C'][0][..., mask], data['D'][0][..., mask])
      for arm in arms:
        np.testing.assert_array_equal(data[arm][2], data['A'][2])
    sources = (Path(__file__), repo / 'models/cyclegan/matched_inputs.py',
               repo / 'mrsnet/ae_quantifier.py', repo / 'mrsnet/cfg.py')
    source_hashes = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sources}
    receipt = {'status': 'RUNNING_AB_GPU_SMOKE_NOT_T2', 'scope': 'technical diagnostic only',
               'neural_training_performed': False, 'formal_T2_T3_started': False,
               'production_T0_T1a_completed': False, 'phantom_evaluation_performed': False,
               'donor_preprocessing_selected': bool(five_arm_binding), 'AMP_verified': False,
               'architecture': mi.CAEQ_ARCH, 'dtype_policy': 'float32',
               'epochs': 2, 'batch_size': 16, 'seed': 2026100603 if five_arm_binding else 20261005,
               'train_source_indices': list(range(train_count)),
               'validation_source_indices': list(range(train_count, train_count+validation_count)),
               'native_source_indices': binding.get('source_indices'),
               'split_scope': 'technical subset; not a primary block or convergence acceptance',
               'cached_input': str(cache_path), 'cached_input_sha256': cache_hash,
               'binding_receipt': str(binding_path),
               'binding_receipt_sha256': hashlib.sha256(binding_path.read_bytes()).hexdigest(),
               'tensorflow': tf.__version__, 'keras': tf.keras.__version__,
               'numpy': np.__version__, 'python': sys.version,
               'GPU_devices': [tf.config.experimental.get_device_details(d) for d in devices],
               'source_sha256': source_hashes, 'arms': {}}
    output.mkdir(parents=True)
    original_fit = tf.keras.Model.fit
    original_cfg = dict(Cfg.val)
    class FitCaptured(Exception):
      pass
    def weight_hash(weights):
      digest = hashlib.sha256()
      for weight in weights:
        digest.update(np.ascontiguousarray(weight).tobytes())
      return digest.hexdigest()
    try:
      for arm in arms:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(receipt['seed'])
        folder = output / arm
        folder.mkdir()
        values = data[arm]
        def fit_and_capture(model, *args, **kwargs):
          config = model.get_compile_config()
          self.assertEqual(config['loss_weights'], {'ae': 1., 'q': .1})
          self.assertEqual(config['optimizer']['class_name'], 'Adam')
          self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 1e-4, places=10)
          self.assertFalse(any(type(c).__name__ == '_CaeqWeightRamp' for c in kwargs['callbacks']))
          variable_devices = sorted({v.value.handle.device for v in model.trainable_variables})
          self.assertTrue(all('GPU:' in d for d in variable_devices))
          initial = model.get_weights()
          initial_hash = weight_hash(initial)
          receipt['fit_invoked'] = True
          history = original_fit(model, *args, **kwargs)
          receipt['neural_training_performed'] = int(model.optimizer.iterations.numpy()) > 0
          self.assertEqual(len(history.history['loss']), 2)
          self.assertTrue(all(np.isfinite(v).all() for v in history.history.values()))
          final = model.get_weights()
          self.assertTrue(all(np.isfinite(w).all() for w in final))
          delta = max(float(np.max(np.abs(a - b))) for a, b in zip(initial, final))
          self.assertGreater(delta, 0.)
          steps = int(model.optimizer.iterations.numpy())
          self.assertEqual(steps, 2)
          path = folder / 'caeq.keras'
          model.save(path)
          inputs = values[0][train_count:].reshape(validation_count, 4, 2048)
          before = [t.numpy() for t in model(inputs, training=False)]
          restored = tf.keras.models.load_model(path)
          after = [t.numpy() for t in restored(inputs, training=False)]
          self.assertEqual(int(restored.optimizer.iterations.numpy()), steps)
          for actual, expected in zip(after, before):
            self.assertTrue(np.isfinite(actual).all())
            np.testing.assert_allclose(actual, expected, rtol=8*np.finfo(np.float32).eps,
                                       atol=8*np.finfo(np.float32).eps)
          np.savez(folder / 'reload_check.npz', ae_before=before[0], q_before=before[1],
                   ae_after=after[0], q_after=after[1], validation_input=inputs)
          result = {'status': 'GPU_FIT_SAVE_RELOAD_PASS_DIAGNOSTIC',
                    'compile_config': config, 'optimizer_steps': steps,
                    'initial_weights_sha256': initial_hash,
                    'final_weights_sha256': weight_hash(final),
                    'max_weight_change': delta, 'variable_devices': variable_devices,
                    'history': {k: [float(x) for x in v] for k, v in history.history.items()},
                    'model_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'reload_check_sha256': hashlib.sha256((folder/'reload_check.npz').read_bytes()).hexdigest(),
                    'reload_max_difference': max(float(np.max(np.abs(a-b))) for a,b in zip(after,before))}
          receipt['arms'][arm] = result
          (folder / 'receipt.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
          raise FitCaptured()
        with patch.dict(Cfg.val, {'mixed_precision': False, 'mixed_precision_auto_policy': False}), mi.fixed_caeq_config():
          model = AutoencoderQuantifier(mi.CAEQ_ARCH, list(mi.METABOLITES), 'megapress',
                                        ['edit_off', 'edit_on'], ['imaginary', 'real'], 'sum')
          model.seed = model.shuffle_seed = receipt['seed']
          with patch.object(tf.keras.Model, 'fit', fit_and_capture), self.assertRaises(FitCaptured):
            model.train([v[:train_count] for v in values], [v[train_count:] for v in values],
                        epochs=2, batch_size=16, folder=str(folder), verbose=0, image_dpi=[])
      self.assertEqual(Cfg.val, original_cfg)
      self.assertEqual(len({receipt['arms'][arm]['initial_weights_sha256'] for arm in arms}), 1)
      self.assertEqual(cache_hash, hashlib.sha256(cache_path.read_bytes()).hexdigest())
      self.assertEqual(source_hashes, {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sources})
      receipt['status'] = ('FIVE_ARM_GPU_FIT_SAVE_RELOAD_PASS_NOT_T2_T3' if five_arm_binding
                           else 'AB_GPU_FIT_SAVE_RELOAD_PASS_NOT_T2')
    except Exception as exc:
      receipt['status'] = 'FAILED_AB_GPU_SMOKE_NOT_T2'
      receipt['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
      raise
    finally:
      (output / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')


class DataRoleMetadataTests(unittest.TestCase):
  def test_csv_header_stops_before_signal_payload(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / "EDIT_OFF.csv"
      path.write_bytes(b"WriteSpec2asc-v2\nID,E16-02\nSamples,2048\nt,0,1\n\xff\xff")
      result = phantom_file_metadata(path)
      self.assertEqual(result["ID"], "E16-02")
      self.assertNotIn("t", result["fields"])

  def test_csv_oversized_metadata_fails_closed(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / "EDIT_OFF.csv"
      path.write_bytes(b"ID," + b"x" * 1024 + b"\n")
      with self.assertRaises(ValueError):
        phantom_file_metadata(path)

  def test_dicom_requests_only_metadata(self):
    with patch("pydicom.dcmread") as read:
      read.return_value = type("Header", (), {"PatientID": "", "SOPInstanceUID": "1.2"})()
      result = phantom_file_metadata(Path("EDIT_OFF.ima"))
      self.assertEqual(result["SOPInstanceUID"], "1.2")
      self.assertTrue(read.call_args.kwargs["stop_before_pixels"])
      self.assertNotIn("SpectroscopyData", read.call_args.kwargs["specific_tags"])

  def test_csv_id_is_concatenated_without_changing_recipe(self):
    recipe = "E16/MEGA_RAW_Combi_WS_ON/RUN01"
    headers = {name: {"kind": "csv_header", "ID": "E16-02"} for name in ("OFF", "ON")}
    self.assertEqual(phantom_identity(recipe, headers), (recipe + "E16-02", recipe + "E16-02", "E16-02"))

  def test_inconsistent_csv_ids_rejected(self):
    headers = {"OFF": {"kind": "csv_header", "ID": "x"}, "ON": {"kind": "csv_header", "ID": "y"}}
    with self.assertRaises(ValueError):
      phantom_identity("recipe", headers)

  def test_dicom_empty_patient_id_native_trailing_slash_preserved(self):
    headers = {"OFF": {"kind": "dicom_selected_tags", "PatientID": ""}}
    self.assertEqual(phantom_identity("recipe", headers), ("recipe", "recipe/", ""))

  def test_dicom_nonempty_patient_id_native_rule(self):
    headers = {"OFF": {"kind": "dicom_selected_tags", "PatientID": "subject"}}
    self.assertEqual(phantom_identity("recipe", headers), ("recipe", "recipe", ""))

  def test_ods_keeps_duplicated_sample_ids_without_independence(self):
    document = '''<root xmlns:t="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
        xmlns:p="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
        <t:table t:name="Sheet1"><t:table-row>
        <t:table-cell><p:p>E2.05</p:p></t:table-cell>
        <t:table-cell><p:p>GABA03</p:p></t:table-cell></t:table-row>
        <t:table-row><t:table-cell><p:p>E2.05</p:p></t:table-cell>
        <t:table-cell><p:p>GABA04</p:p></t:table-cell></t:table-row>
        </t:table></root>'''
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / "phantoms.ods"
      with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("content.xml", document)
      rows = read_ods_identity_rows(path)
      self.assertEqual([r["sample_or_state_id"] for r in rows], ["E2.05", "E2.05"])
      self.assertEqual([r["recipe_name"] for r in rows], ["GABA03", "GABA04"])
      self.assertFalse(any(r["independent_preparation_asserted"] for r in rows))

  def test_existing_output_directory_rejected_before_source_read(self):
    repo = Path(__file__).resolve().parents[1]
    with existing_outputs(repo) as outputs, self.assertRaises(ValueError):
      audit_data_roles(Path("missing"), outputs, Path("missing"), Path("missing"))

  def test_outside_output_directory_rejected_before_source_read(self):
    with tempfile.TemporaryDirectory() as folder:
      with self.assertRaises(ValueError):
        audit_data_roles(Path("missing"), Path(folder) / "new", Path("missing"), Path("missing"))


class HistoricalAuditTests(unittest.TestCase):
  def test_history_counts_only_epoch_rows(self):
    rows = parse_caeq_history("Report\n,Train,Validation\nQ_MAE,.1,.2\n\nHistory\nval_q_mae,q_loss\n.3,.1\n.2,.1\n")
    self.assertEqual(len(rows), 2)
    self.assertEqual(float(rows[-1]["val_q_mae"]), .2)

  def test_history_without_marker_rejected(self):
    with self.assertRaises(ValueError):
      parse_caeq_history("val_q_mae\n.2\n")

  def test_nonfinite_history_rejected(self):
    with self.assertRaises(ValueError):
      parse_caeq_history("History\nval_q_mae\nnan\n")

  @staticmethod
  def payload(gaba):
    pred = np.array([[1, gaba, .2, .3, .4], [1, gaba, .2, .3, .4]])
    truth = np.array([[1, .5, .2, .3, .4], [1, .5, .2, .3, .4]])
    error = pred - truth
    return {"norm": "max", "predicted": pred.tolist(), "true": truth.tolist(),
            "error": error.tolist(), **{m: {"abserror": {"mean": float(np.abs(error[:, i]).mean())}} for i, m in enumerate(METS)}}

  def test_error_is_formed_before_models_are_averaged(self):
    left = prediction_absolute_errors(self.payload(.2), expected_rows=2)
    right = prediction_absolute_errors(self.payload(.8), expected_rows=2)
    self.assertAlmostEqual(float((left + right)[:, 1].mean() / 2), .3)
    # Averaging predictions first would erase this error and change the estimand.
    self.assertAlmostEqual((.2 + .8) / 2 - .5, 0)

  def test_wrong_population_or_normalisation_rejected(self):
    with self.assertRaises(ValueError):
      prediction_absolute_errors(self.payload(.2))
    data = self.payload(.2)
    data["norm"] = "sum"
    with self.assertRaises(ValueError):
      prediction_absolute_errors(data, expected_rows=2)

  def test_stored_absolute_error_mismatch_rejected(self):
    data = self.payload(.2)
    data["GABA"]["abserror"]["mean"] = .1
    with self.assertRaises(AssertionError):
      prediction_absolute_errors(data, expected_rows=2)

  def test_bootstrap_is_reproducible_and_constant_preserving(self):
    self.assertEqual(historical_row_bootstrap(np.ones(4) * .2), [.2, .2])
    values = np.array([.1, .2, .3, .4])
    self.assertEqual(historical_row_bootstrap(values), historical_row_bootstrap(values))

  def test_historical_output_guards_run_before_source_reads(self):
    repo = Path(__file__).resolve().parents[1]
    with existing_outputs(repo) as outputs, self.assertRaises(ValueError):
      audit_historical_runs(Path("missing"), outputs)
    with tempfile.TemporaryDirectory() as folder:
      with self.assertRaises(ValueError):
        audit_historical_runs(Path("missing"), Path(folder) / "new")


class ExtendedHistoricalAuditTests(unittest.TestCase):
  @staticmethod
  def row(run="", spread="", source="local benchmark JSON"):
    return {"run": run, "spread_type": spread, "source": source}

  def test_preprocessing_run_column_is_fold_not_training_run(self):
    rows = [self.row(str(f), "fold result") for f in range(5)]
    plan = extended_condition_plan(("7", "a", "CycleGAN-trained"), rows)
    self.assertEqual(plan["runs"], [9])
    self.assertEqual(plan["kind"], "preprocessing_folds")

  def test_preprocessing_invalid_fold_rejected(self):
    with self.assertRaises(ValueError):
      extended_condition_plan(("7", "a", "Simulation-trained"), [self.row("5", "fold result")])

  def test_fold_column_not_accepted_as_ordinary_run(self):
    with self.assertRaises(ValueError):
      extended_condition_plan(("S2", "a", "taper 0"), [self.row("0", "fold result")])

  def test_delta_retains_control_to_mix_direction(self):
    plan = extended_condition_plan(("S3", "b", "pair 2"), [self.row("216->217")])
    self.assertEqual(plan["runs"], [216, 217])
    self.assertEqual(plan["kind"], "paired_delta")
    with self.assertRaises(ValueError):
      extended_condition_plan(("S3", "b", "pair 2"), [self.row("217->216")])

  def test_saturated_sn_uses_recovered_runs_not_killed_stubs(self):
    plan = extended_condition_plan(("4", "c", "SN on, IN on"), [self.row()])
    self.assertEqual(plan["runs"], [152, 156, 157])

  def test_returned_and_local_roots_are_distinguished(self):
    self.assertEqual(extended_condition_plan(("5", "a", "Spectral CFM λ=0"), [self.row("1038")])["family"], "returned")
    self.assertEqual(extended_condition_plan(("S2", "a", "taper 0"), [self.row("125")])["family"], "local")

  def test_calculated_reference_is_not_observed_prediction(self):
    plan = extended_condition_plan(("S3", "c", "equal-share prediction"), [self.row(source="three-corner record")])
    self.assertEqual(plan["kind"], "calculated_reference_not_observed_run")
    self.assertEqual(plan["runs"], [])

  def test_unbound_component_is_not_guessed_from_a_number(self):
    plan = extended_condition_plan(("4", "a", "Simulation only"), [self.row(source="experiments/DASHBOARD.md")])
    self.assertEqual(plan["runs"], [])
    self.assertEqual(plan["kind"], "component_summary_unbound")

  def test_unknown_syntax_and_conditions_fail_closed(self):
    with self.assertRaises(ValueError):
      extended_condition_plan(("S2", "a", "taper 0"), [self.row("125/126")])
    with self.assertRaises(ValueError):
      extended_condition_plan(("X", "a", "future condition"), [self.row()])

  def test_output_guards_before_checkpoint_reads(self):
    repo = Path(__file__).resolve().parents[1]
    with existing_outputs(repo) as outputs, self.assertRaises(ValueError):
      audit_extended_history(Path("missing"), outputs, Path("missing"))
    with tempfile.TemporaryDirectory() as folder:
      with self.assertRaises(ValueError):
        audit_extended_history(Path("missing"), Path(folder) / "new", Path("missing"))


class Phase1DefinitionTests(unittest.TestCase):
  @staticmethod
  def definition(runs="[84,98,99]", spread="a.std()", root="data/model/example"):
    return f'''MD = "{root}"
ROWS = [("CycleGAN (real ROI texture)", {runs}, None)]
raise AssertionError("This source must never be executed")
def agg_4met(seeds, fname):
    a = np.array([1,2,3])
    return a.mean(), {spread}
'''

  def test_source_is_parsed_without_import_or_execution(self):
    result = phase1_definition(self.definition())
    self.assertEqual(result["groups"]["CycleGAN (real ROI texture)"], [84, 98, 99])
    self.assertEqual(result["aggregate_spread_ddof"], 0)

  def test_sd_definition_change_is_not_silently_accepted(self):
    with self.assertRaises(ValueError):
      phase1_definition(self.definition(spread="a.std(ddof=1)"))

  def test_duplicate_or_noninteger_runs_rejected(self):
    for runs in ("[84,84,99]", "[84,98,99.0]", "[84,99]"):
      with self.assertRaises(ValueError):
        phase1_definition(self.definition(runs=runs))

  def test_absolute_or_parent_model_root_rejected(self):
    for root in ("/tmp/model", "data/../model"):
      with self.assertRaises(ValueError):
        phase1_definition(self.definition(root=root))

  def test_repeated_figure_condition_is_one_actual_group(self):
    definition = phase1_definition(self.definition())
    row = {"run": "", "spread_type": "SD across 3 run means", "source": "experiments/DASHBOARD.md"}
    a = extended_condition_plan(("4", "a", "Generator + empirical texture"), [row], definition)
    b = extended_condition_plan(("4", "b", "Empirical high-pass"), [row], definition)
    self.assertEqual(a["runs"], b["runs"])
    self.assertEqual(a["phase1_arm"], "real")
    self.assertEqual(a["reported_spread_ddof"], 0)

  def test_named_log_records_preserve_ordinals_and_export_scope(self):
    text = '''################ 2026-06-28 13:28:57 ARM roi_only ################
---- export exists, skip: GAN_check/phase1_wave3/roi_only_off.joblib ----
>>> ARM roi_only seed-run 1 -> KFold_5-104
'''
    row = phase1_log_events(text)[0]
    self.assertEqual((row["arm"], row["run"], row["seed_run_ordinal_NOT_random_seed"]), ("roi_only", 104, 1))
    self.assertEqual(row["export_path_recorded_in_this_log"], "GAN_check/phase1_wave3/roi_only_off.joblib")
    self.assertFalse(row["full_original_run_root_binding_verified"])

  def test_prior_seed_evaluation_is_not_new_training_event(self):
    row = phase1_log_events('''################ 2026-06-26 12:00:00 ARM real ################
---- seed-1 KFold_5-84 selection already present (have=5), skip ----
''')[0]
    self.assertEqual(row["kind"], "PRIOR_SEED_EVALUATION_OR_EXISTENCE_RECORDED")
    self.assertEqual(row["run"], 84)

  def test_log_header_mismatch_fails_closed(self):
    with self.assertRaises(ValueError):
      phase1_log_events('''################ 2026-06-28 13:28:57 ARM roi_only ################
>>> ARM template_only seed-run 1 -> KFold_5-104
''')

  def test_baseline_event_requires_baseline_header(self):
    row = phase1_log_events('''################ 2026-06-23 17:21:19 NO-FLOW seed-run 1/3 : TRAIN ################
>>> seed-run 1 produced KFold_5-93
''')[0]
    self.assertEqual((row["arm"], row["run"]), ("simulation", 93))
    with self.assertRaises(ValueError):
      phase1_log_events(">>> seed-run 1 produced KFold_5-93\n")


class ConsolidatedAuditTests(unittest.TestCase):
  def run_cli(self, module, arguments):
    with patch.object(sys, 'argv', ['audit', *arguments]):
      module.main()

  def test_changed_nuisance_snapshot_is_rejected_before_execution(self):
    with tempfile.TemporaryDirectory() as folder:
      source = Path(folder) / 'changed.py'
      marker = Path(folder) / 'executed'
      source.write_text(f'from pathlib import Path\nPath({str(marker)!r}).touch()\n')
      with self.assertRaisesRegex(ValueError, 'source hash mismatch'):
        input_audit.load_frozen_nuisance_source(source)
      self.assertFalse(marker.exists())

  def test_explicit_snapshot_options_are_forwarded_only_to_their_modes(self):
    with patch.object(input_audit, 'audit_randomization_replay') as replay:
      self.run_cli(input_audit, ['--bank', 'bank.npy', '--randomization-replay-output', 'out.json',
                                '--nuisance-source', 'historical.py'])
      self.assertEqual(replay.call_args.kwargs, {'nuisance_source': Path('historical.py')})
    with patch.object(evidence_audit, 'audit_acquisition_metadata') as metadata:
      self.run_cli(evidence_audit, ['--acquisition-metadata-only', '--output', 'out.json',
                                   '--physical-source', 'physical.py'])
      self.assertEqual(metadata.call_args.kwargs['physical_source'], Path('physical.py'))
    for module, arguments in ((input_audit, ['--nuisance-source', 'old.py']),
                              (evidence_audit, ['--physical-source', 'old.py'])):
      with patch('sys.stderr'), self.assertRaises(SystemExit) as stopped:
        self.run_cli(module, arguments)
      self.assertEqual(stopped.exception.code, 2)

  def test_replay_dispatches_only_to_explicit_mode(self):
    with patch.object(input_audit, 'audit_randomization_replay') as replay:
      self.run_cli(input_audit, ['--bank', 'bank.npy', '--samples', '7',
                               '--randomization-replay-output', 'summary.json'])
    replay.assert_called_once_with(Path('bank.npy'), Path('summary.json'), 7)

  def test_replay_cli_default_prefix_remains_32(self):
    with patch.object(input_audit, 'audit_randomization_replay') as replay:
      self.run_cli(input_audit, ['--bank', 'bank.npy',
                               '--randomization-replay-output', 'summary.json'])
    self.assertEqual(replay.call_args.args[-1], 32)

  def test_replay_rejects_orphan_and_mixed_options(self):
    for arguments in (['--bank', 'bank.npy'], ['--samples', '2'],
                      ['--bank', 'bank.npy', '--randomization-replay-output', 'out.json',
                       '--t0-output', 'other.json']):
      with patch.object(input_audit, 'audit_randomization_replay') as replay, \
              patch('sys.stderr'), self.assertRaises(SystemExit) as stopped:
        self.run_cli(input_audit, arguments)
      self.assertEqual(stopped.exception.code, 2)
      replay.assert_not_called()

  def test_evidence_cli_still_requires_package_and_outdir(self):
    for arguments in ([], ['package'], ['--outdir', 'out']):
      with patch('sys.stderr'), self.assertRaises(SystemExit) as stopped:
        self.run_cli(evidence_audit, arguments)
      self.assertEqual(stopped.exception.code, 2)

  def test_acquisition_header_dispatch_never_enables_identity_recovery(self):
    with patch.object(evidence_audit, 'audit_acquisition_metadata') as audit:
      self.run_cli(evidence_audit, ['--acquisition-metadata-only', '--data-root', 'source',
                                  '--output', 'out.json', '--read-siemens-headers'])
    audit.assert_called_once_with(Path('source'), Path('out.json'),
                                  read_siemens_headers=True, recover_identity=False)

  def test_acquisition_legacy_option_aliases_select_explicit_identity_mode(self):
    with patch.object(evidence_audit, 'audit_acquisition_metadata') as audit:
      self.run_cli(evidence_audit, ['--acquisition-metadata-only', '--data_root', 'source',
                                  '--output', 'out.json', '--recover_split_identity'])
    self.assertEqual(audit.call_args.kwargs,
                     {'read_siemens_headers': False, 'recover_identity': True})

  def test_acquisition_options_reject_other_modes_and_missing_outputs(self):
    for arguments in (['--acquisition-metadata-only'],
                      ['--output', 'out.json'],
                      ['package', '--outdir', 'out', '--acquisition-metadata-only', '--output', 'out.json'],
                      ['--acquisition-metadata-only', '--output', 'out.json', '--data-roles-only'],
                      ['--acquisition-metadata-only', '--output', 'out.json',
                       '--read-siemens-headers', '--recover-split-identity']):
      with patch.object(evidence_audit, 'audit_acquisition_metadata') as audit, \
              patch('sys.stderr'), self.assertRaises(SystemExit) as stopped:
        self.run_cli(evidence_audit, arguments)
      self.assertEqual(stopped.exception.code, 2)
      audit.assert_not_called()

  def test_six_line_acquisition_header_does_not_read_signal_bytes(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'MP_EDIT_OFF.csv'
      header = (b'WriteSpec2asc-v2\nSampling_frequency,4000\nCenter_ppm,4.7\n'
                b'Transmitter_frequency,123.23\nTE,68\nSamples,4096\n')
      path.write_bytes(header + b'\xff\xff signal payload must not be decoded')
      result = evidence_audit.read_header(path)
      self.assertEqual(result['values']['TE'], 68)
      self.assertEqual(result['six_line_header_sha256'], hashlib.sha256(header).hexdigest())

  def test_protocol_header_keeps_conflicting_echo_times_unresolved(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'reference.dat'
      payload = (struct.pack('<I', 999) + b'\nalTE[0] = 68000\nalTE[0] = 80000\n'
                 b'sRXSPEC.alDwellTime[0] = 250000\n')
      path.write_bytes(struct.pack('<I', len(payload) + 4) + payload + b'raw signal')
      result = evidence_audit.read_siemens_protocol_headers(path)
      self.assertEqual(result['format'], 'VB')
      self.assertEqual(result['alTE_positive_values_us'], [68000, 80000])
      self.assertIsNone(result['protocol_TE_ms_if_unique'])
      self.assertEqual(result['dwell_time_positive_values_ns'], [250000])

  def test_protocol_header_rejects_out_of_file_boundaries(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'reference.dat'
      path.write_bytes(struct.pack('<II', 8 * 1024 * 1024 + 1, 999))
      with self.assertRaises(ValueError):
        evidence_audit.read_siemens_protocol_headers(path)

  def test_replay_rejects_existing_arrays_and_outside_output_before_source_read(self):
    with tempfile.TemporaryDirectory() as folder:
      repo = Path(folder)
      (repo / 'outputs').mkdir()
      output = repo / 'outputs' / 'summary.json'
      output.with_suffix('.npz').write_bytes(b'preserve original arrays')
      with patch.object(input_audit, 'REPO', repo):
        with self.assertRaises(FileExistsError):
          input_audit.audit_randomization_replay(Path('missing.npy'), output)
        with self.assertRaises(ValueError):
          input_audit.audit_randomization_replay(Path('missing.npy'), repo / 'outside.json')
      self.assertEqual(output.with_suffix('.npz').read_bytes(), b'preserve original arrays')

  def test_identity_helpers_keep_pairs_together_and_use_shared_off_scale(self):
    rng = np.random.default_rng(3101)
    off = rng.normal(size=(10, 2, 16)).astype(np.float32)
    off[9] = off[3]
    on = off * 3
    normal_on, normal_off = evidence_audit._normalise_acquisition_pair(on, off)
    np.testing.assert_array_equal(normal_on, (on / np.sqrt(
        np.square(off, dtype=np.float64).sum(axis=1)).max(axis=1)[:, None, None]).astype(np.float32))
    train_on, train_off, receipt = evidence_audit._acquisition_train_split(
        normal_on, normal_off, seed=143, heldout_fraction=.1)
    self.assertEqual((receipt['raw_pairs'], receipt['unique_pairs_by_off'],
                      receipt['training_pairs']), (10, 9, 8))
    np.testing.assert_allclose(train_on, train_off * 3, rtol=1e-6, atol=1e-6)


class ManifestIngestionTests(unittest.TestCase):
  def test_manifest_consumers_reject_changed_source_and_use_all_three_caeq_arrays(self):
    import csv
    rows = MatchedInputTests()._split_rows(10)
    train, rank = input_audit.candidate_simulation_split(rows, 31, .8)
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'split.csv'
      with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['role', *rows[0]])
        writer.writeheader()
        writer.writerows({'role': 'TRAIN' if t else 'SIM_VALIDATION', **r} for t, r in zip(train, rows))
      ti, vi, ledger = mi.split_manifest_indices(path, rows)
      data = [np.arange(10)[:, None] + offset for offset in (0, 100, 200)]
      training, validation = mi.caeq_split_data(data, ti, vi)
      for a, t, v in zip(data, training, validation):
        np.testing.assert_array_equal(t, a[np.flatnonzero(train)])
        np.testing.assert_array_equal(v, a[np.flatnonzero(~train)])
      self.assertEqual((ledger['TRAIN'], ledger['SIM_VALIDATION']), (8, 2))
      rows[0]['GABA'] = '2.0'
      with self.assertRaisesRegex(ValueError, 'differs'):
        mi.split_manifest_indices(path, rows)
      with self.assertRaises(ValueError):
        mi.caeq_split_data(data, ti, ti[:2])

  def test_gan_entry_restores_native_units_and_rejects_donor_leak(self):
    rng = np.random.default_rng(71)
    noisy = rng.normal(size=(10, 2, 2, 2048)).astype(np.float32)
    donors, _ = mi.finalise_pair(rng.normal(size=(6, 2, 2, 2048)).astype(np.float32), mi.protected_mask(), False)
    ti, vi = np.arange(8), np.arange(8, 10)
    data = mi.prepare_gan_off(noisy, ti, vi, donors[:4, 0], donors[4:, 0], {'manifest_sha256': 'a'*64})
    np.testing.assert_allclose(mi.restore_gan_off(data['sim_off'], data['sim_input_scale']), noisy[:, 0], atol=5e-7)
    with self.assertRaisesRegex(ValueError, 'overlap'):
      mi.prepare_gan_off(noisy, ti, vi, donors[:4, 0], donors[:2, 0], {'manifest_sha256': 'a'*64})
    with self.assertRaises(ValueError):
      mi.prepare_gan_off(noisy, ti, vi, donors[:4, 0]*2, donors[4:, 0], {'manifest_sha256': 'a'*64})

  def test_on_gan_entry_uses_shared_off_scale_and_restores_native_units(self):
    rng = np.random.default_rng(72)
    noisy = rng.normal(size=(10, 2, 2, 2048)).astype(np.float32)
    donor_off = rng.normal(size=(6, 2, 2048)).astype(np.float32)
    donor_on = (np.float32(2.5) * donor_off).astype(np.float32)
    scaled_on, scaled_off, scale = mi.normalise_donor_pair(donor_on, donor_off)
    np.testing.assert_allclose(scaled_on, np.float32(2.5) * scaled_off,
                               rtol=2e-7, atol=2e-7)
    ti, vi = np.arange(8), np.arange(8, 10)
    data = mi.prepare_gan_on(
        noisy, ti, vi,
        scaled_on[:4], scaled_off[:4], scaled_on[4:], scaled_off[4:],
        {'manifest_sha256': 'b' * 64},
    )
    np.testing.assert_allclose(
        mi.restore_gan_acquisition(data['sim_on'], data['sim_input_scale']),
        noisy[:, 1], atol=5e-7)
    np.testing.assert_allclose(data['donor_train'],
                               np.float32(2.5) * data['donor_train_off'],
                               rtol=2e-7, atol=2e-7)
    np.testing.assert_array_equal(scale.shape, (6,))
    with self.assertRaisesRegex(ValueError, 'overlap'):
      mi.prepare_gan_on(
          noisy, ti, vi,
          scaled_on[:4], scaled_off[:4], scaled_on[:2], scaled_off[:2],
          {'manifest_sha256': 'b' * 64},
      )

  def test_trainer_receives_shared_membership_without_legacy_loader_or_resplit(self):
    from models.cyclegan import cyclegan_train_torch as trainer
    from GAN_options import GANOptions
    rng = np.random.default_rng(81)
    noisy = rng.normal(size=(10, 2, 2, 2048)).astype(np.float32)
    donors, _ = mi.finalise_pair(rng.normal(size=(6, 2, 2, 2048)).astype(np.float32), mi.protected_mask(), False)
    ti, vi = np.array([0, 2, 4, 6, 8, 9, 1, 3]), np.array([5, 7])
    data = mi.prepare_gan_off(noisy, ti, vi, donors[:4, 0], donors[4:, 0], {'manifest_sha256': 'a'*64})
    with tempfile.TemporaryDirectory() as directory:
      opt = GANOptions().parse(['--mode', 'off', '--sim_data', 'noise', '--target_train_len', '10',
                                '--train_result', directory, '--n_epochs', '1'])
      with (patch.object(trainer, 'load_route_data', side_effect=AssertionError('legacy loader')),
           patch.object(trainer, '_split_holdout', side_effect=AssertionError('legacy resplit')),
           patch.object(trainer, 'save_lane_weights_unified'),
           patch.object(trainer, 'train_cyclegan_torch', return_value=(object(), {})) as fit):
        trainer.train_with_args(opt, matched_off=data)
      np.testing.assert_array_equal(fit.call_args.args[0], data['sim_off'][ti])
      np.testing.assert_array_equal(fit.call_args.kwargs['val_sim'], data['sim_off'][vi])
      np.testing.assert_array_equal(fit.call_args.kwargs['val_exp'], donors[4:, 0])
      config = json.loads((Path(directory) / 'run_config.json').read_text())
      self.assertEqual(config['lanes']['OFF']['sim_split_order'], 'explicit_shared_source_manifest')
      self.assertEqual(config['lanes']['OFF']['raw_id_overlap'], 0)

  def test_on_trainer_receives_paired_off_scaled_manifest_without_resplit(self):
    from models.cyclegan import cyclegan_train_torch as trainer
    from GAN_options import GANOptions
    rng = np.random.default_rng(82)
    noisy = rng.normal(size=(10, 2, 2, 2048)).astype(np.float32)
    donor_off = rng.normal(size=(6, 2, 2048)).astype(np.float32)
    donor_on = rng.normal(size=(6, 2, 2048)).astype(np.float32)
    donor_on, donor_off, _ = mi.normalise_donor_pair(donor_on, donor_off)
    ti, vi = np.array([0, 2, 4, 6, 8, 9, 1, 3]), np.array([5, 7])
    data = mi.prepare_gan_on(
        noisy, ti, vi,
        donor_on[:4], donor_off[:4], donor_on[4:], donor_off[4:],
        {'manifest_sha256': 'b' * 64},
    )
    with tempfile.TemporaryDirectory() as directory:
      opt = GANOptions().parse([
          '--mode', 'on', '--sim_data', 'noise', '--target_train_len', '10',
          '--train_result', directory, '--n_epochs', '1',
      ])
      with (patch.object(trainer, 'load_route_data', side_effect=AssertionError('legacy loader')),
            patch.object(trainer, '_split_holdout', side_effect=AssertionError('legacy resplit')),
            patch.object(trainer, 'save_lane_weights_unified'),
            patch.object(trainer, 'train_cyclegan_torch', return_value=(object(), {})) as fit):
        trainer.train_with_args(opt, matched_on=data)
      np.testing.assert_array_equal(fit.call_args.args[0], data['sim_on'][ti])
      np.testing.assert_array_equal(fit.call_args.kwargs['val_sim'], data['sim_on'][vi])
      np.testing.assert_array_equal(fit.call_args.kwargs['val_exp'], donor_on[4:])
      config = json.loads((Path(directory) / 'run_config.json').read_text())
      self.assertEqual(config['lanes']['ON']['sim_split_order'],
                       'explicit_shared_source_manifest')
      self.assertEqual(config['lanes']['ON']['raw_id_overlap'], 0)
      self.assertEqual(config['lanes']['ON']['normalisation'],
                       'shared protected complex OFF scalar for paired ON/OFF')


class IndependentProbeTests(unittest.TestCase):
  def test_reference_coefficients_and_explicit_residuals_agree(self):
    from models.cyclegan.GAN_check.analysis.probe_matched_fidelity import ComplexOffProbe
    from realism.lcm_probe import fit_one
    rng = np.random.default_rng(88)
    basis = rng.normal(size=(48, 5)) + 1j*rng.normal(size=(48, 5))
    coefficient = np.array([.2, .01, .3, .4, .8])
    y = basis @ coefficient + .03 + 1j*.02
    fit = ComplexOffProbe(basis, sigmas=(0,), phases=(0,)).fit(y)
    np.testing.assert_allclose(fit['coefficients'], fit_one(y, basis, (0,)), atol=1e-8)
    np.testing.assert_allclose(fit['coefficients'], coefficient, atol=1e-8)
    self.assertLess(np.max(np.abs(fit['residual'])), 1e-8)
    self.assertGreater(fit['solver_status'], 0)

  def test_nonconvergence_never_becomes_default_zero_concentrations(self):
    from types import SimpleNamespace
    from models.cyclegan.GAN_check.analysis import probe_matched_fidelity as probe
    instance = probe.ComplexOffProbe(np.eye(5, dtype=complex), sigmas=(0,), phases=(0,))
    with patch.object(probe, 'lsq_linear', return_value=SimpleNamespace(success=False)):
      with self.assertRaisesRegex(RuntimeError, 'all probe grid solves failed'):
        instance.fit(np.ones(5, dtype=complex))
    with self.assertRaises(ValueError):
      instance.fit(np.zeros(5, dtype=complex))


if __name__ == '__main__':
  if os.environ.get('MATCHED_CAEQ_GPU_SMOKE') == '1':
    unittest.main(defaultTest='MatchedInputTests.test_existing_caeq_trainer_gpu_fit_save_reload')
  elif os.environ.get('MATCHED_CAEQ_CACHE'):
    unittest.main(defaultTest='MatchedInputTests.test_existing_caeq_trainer_compiles_fixed_loss_without_fitting')
  else:
    unittest.main()
