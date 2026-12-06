#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Source-bound five-arm block: fresh G50, export acceptance, nested CAEQ fits.

Reuse shared trainers/scoring and the CycleGAN input contract. Separate Torch
and TensorFlow worker processes; benchmark predictions wait for all ten fits.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


def plain(value):
  if isinstance(value, dict):
    return {str(k): plain(v) for k, v in value.items()}
  if isinstance(value, (tuple, list)):
    return [plain(v) for v in value]
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, np.generic):
    return value.item()
  return value


def read(path):
  return json.loads(Path(path).read_text())


def binding(out):
  cfg = read(out / 'launch.json')
  for group in ('source_sha256', 'input_sha256'):
    for path, digest in cfg[group].items():
      if sha(path) != digest:
        raise RuntimeError('frozen source/input changed: ' + path)
  return cfg


def tf_environment(out):
  import tensorflow as tf
  from mrsnet.cfg import Cfg
  gpus = tf.config.list_physical_devices('GPU')
  if not gpus:
    raise RuntimeError('TensorFlow GPU required; no CPU fallback')
  for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
  tf.keras.mixed_precision.set_global_policy('float32')
  Cfg.init(str(ROOT / 'mrsnet.py'))
  Cfg.val['mixed_precision'] = Cfg.val['mixed_precision_auto_policy'] = False
  with tf.device('/GPU:0'):
    product = tf.linalg.matmul(tf.ones((2, 2)), tf.ones((2, 2)))
  if 'GPU:' not in product.device or not np.isfinite(product.numpy()).all():
    raise RuntimeError('GPU execution check failed')
  if not (out / 'tensorflow_environment.json').exists():
    write(out / 'tensorflow_environment.json', {
        'python': sys.version, 'executable': sys.executable, 'tensorflow': tf.__version__,
        'keras': tf.keras.__version__, 'numpy': np.__version__, 'policy': 'float32',
        'devices': [tf.config.experimental.get_device_details(g) for g in gpus],
        'execution_device': product.device, 'tf_build': tf.sysconfig.get_build_info(),
        'determinism': 'shared role seeds; bitwise determinism not asserted'})
  else:
    expected = read(out / 'tensorflow_environment.json')
    if expected['tensorflow'] != tf.__version__ or expected['keras'] != tf.keras.__version__ or expected['numpy'] != np.__version__:
      raise RuntimeError('frozen TensorFlow environment changed')
  return tf, Cfg


def freeze(out, settings_path, block_id):
  import joblib
  import torch
  from GAN_options import GANOptions
  from mrsnet.cfg import Cfg
  from mrsnet.dataset import Dataset
  if out.exists() or not out.is_relative_to((ROOT / 'outputs').resolve()):
    raise ValueError('choose a NEW block directory under outputs/')
  if not torch.cuda.is_available():
    raise RuntimeError('Torch GPU required')
  s = read(settings_path)
  closure_path = ROOT / s['fidelity']['source_preparation_closure_receipt']
  closure = read(closure_path)
  for path, digest in closure['sha256'].items():
    if sha(ROOT / path) != digest:
      raise RuntimeError('input preparation closure changed: ' + path)
  blocks = read(ROOT / s['replication']['block_manifest'])
  block = next(b for b in blocks if b['id'] == block_id)
  prep = (ROOT / s['final_input']['full_C_E_engineering_receipt']).parent
  prepared = read(prep / 'receipt.json')
  paths = ['noisy_native.npy', 'donor_pool_engineering.npz', f'{block_id}/construction.npz',
           f'{block_id}/simulation_split_candidate.csv']
  inputs = {str(prep / p): prepared['output_sha256'][p] for p in paths}
  for path, digest in inputs.items():
    if sha(path) != digest:
      raise RuntimeError('changed prepared array: ' + path)
  manifest = ROOT / s['simulation']['verified_source_content_manifest']
  rows = list(csv.DictReader(manifest.open(newline='')))
  ti, vi, _ = mi.split_manifest_indices(ROOT / block['SIM_manifest'], rows)
  if (len(ti), len(vi)) != (8000, 2000):
    raise RuntimeError('expected shared8000/2000 SIM split')
  donor_split = ROOT / block['donor_split_manifest']
  donor_roles = list(csv.DictReader(donor_split.open(newline='')))
  with np.load(prep / block_id / 'construction.npz') as c:
    dti, dvi = c['donor_train_indices'], c['donor_validation_indices']
    for i in dti:
      assert donor_roles[int(i)]['role'] == 'DONOR_TRAIN'
    for i in dvi:
      assert donor_roles[int(i)]['role'] == 'DONOR_VALIDATION'
    assert np.isin(c['donor_assignment'], dti).all()
  history = read(ROOT / 'outputs/analysis/matched_protocol_20261002/training_config_receipt.json')
  historical = history['gan_receipts']['training']
  source = Path(historical['path'])
  assert sha(source) == history['source_sha256'][str(source)]
  opt = GANOptions().parse([])
  for key, value in historical['contents']['options'].items():
    if hasattr(opt, key):
      setattr(opt, key, value)
  opt.mode = 'off'; opt.sim_data = 'noise'; opt.target_train_len = 10000
  opt.n_epochs = 50; opt.batch_size = 8; opt.seed = block['generator_seed']
  opt.train_result = str(out / 'GAN'); opt.ckpt_dir = ''
  opt.plot_history_after_train = False; opt.resume = False; opt.save_epoch_freq = 10
  opt.phantom_benchmark_path = ''; opt.biggaba_root = ''; opt.val_every = 1
  opt.sim_path = str(ROOT / s['simulation']['directory'])
  if opt.cyc_g_sim_to_exp_arch != 'resnet' or not opt.cyc_d_spectral_norm or not opt.cyc_d_no_norm or opt.cyc_g_sim_to_exp_noise_cond:
    raise RuntimeError('GAN architecture differs from adopted recipe')
  out.mkdir(parents=True)
  (out / 'settings_snapshot.json').write_bytes(settings_path.read_bytes())
  Cfg.init(str(ROOT / 'mrsnet.py'))
  # Verify all clean source rows once; downstream uses this native cache and
  # the already-bound noisy native cache, without legacy independent scaling.
  clean_path = ROOT / s['simulation']['directory'] / s['simulation']['clean_filename']
  contract = read(ROOT / s['simulation']['full_source_contract_receipt'])
  source_hashes = {str(Path(k).resolve()): v for k, v in contract['source_sha256'].items()}
  assert sha(clean_path) == source_hashes[str(clean_path.resolve())]
  clean = np.lib.format.open_memmap(out / 'clean_native.npy', mode='w+', dtype='float32', shape=(10000, 2, 2, 2048))
  spectra = joblib.load(clean_path)
  for start in range(0, 10000, 64):
    ix = np.arange(start, min(start + 64, 10000))
    batch = mi.export_rows(spectra, ix)
    for j, i in enumerate(ix):
      assert hashlib.sha256(batch[j].tobytes()).hexdigest() == rows[i]['clean_array_sha256']
    clean[ix] = batch
  clean.flush(); del spectra, clean
  assert sha(clean_path) == source_hashes[str(clean_path.resolve())]
  np.savez(out / 'membership_labels.npz', train=ti, validation=vi,
      labels_raw=np.array([[float(row[m]) for m in mi.METABOLITES] for row in rows]))
  # Load only the declared benchmark sequence inventory, then align native IDs
  # to the frozen144manifest; no model predictions or selection occur here.
  benchmark_manifest = ROOT / s['metadata']['benchmark_144_preparation_manifest']
  benchmark_rows = list(csv.DictReader(benchmark_manifest.open(newline='')))
  ds = Dataset('matched_benchmark144')
  series_variants = sorted({(r['series'], r['variant']) for r in benchmark_rows})
  for series, variant in series_variants:
    ds.load_dicoms(str(ROOT / 'data/benchmark' / series / variant),
        concentrations=str(ROOT / 'data/benchmark' / series),
        metabolites=list(mi.METABOLITES), verbose=0)
  index = {str(pair['edit_off'].id): i for i, pair in enumerate(ds.spectra)}
  assert len(index) == len(ds.spectra) == 144
  order = np.array([index[r['native_loader_id_before_historical_trailing_slash_strip']] for r in benchmark_rows])
  measured = mi.export_rows(ds.spectra, order)
  reference = np.array([json.loads(r['reference_raw_order_Cr_GABA_Gln_Glu_NAA']) for r in benchmark_rows])
  for j, i in enumerate(order):
    np.testing.assert_array_equal([ds.concentrations[i].get(m, 0) for m in mi.METABOLITES], reference[j])
  np.savez(out / 'benchmark_native.npz', pairs=measured, reference=reference,
      ids=np.array([r['acquisition_id'] for r in benchmark_rows]), series=np.array([r['series'] for r in benchmark_rows]))
  benchmark_hashes = {}
  for row in benchmark_rows:
    benchmark_hashes.update(json.loads(row['file_sha256']))
    benchmark_hashes[row['reference_source']] = sha(row['reference_source'])
  for path, digest in benchmark_hashes.items():
    assert sha(path) == digest
  inputs.update(benchmark_hashes)
  for path in (manifest, donor_split, source, closure_path, prep / 'receipt.json',
               ROOT / s['replication']['block_manifest'], out / 'clean_native.npy',
               out / 'membership_labels.npz', out / 'benchmark_native.npz', out / 'settings_snapshot.json'):
    inputs[str(path)] = sha(path)
  # Bind source contents, not just the branch HEAD. Shared code is read/copied.
  code = [Path(__file__), ROOT / 'mrsnet.py', ROOT / 'GAN_options.py', ROOT / 'run-tfgpu.sh',
          ROOT / 'models/cyclegan/matched_inputs.py', ROOT / 'models/cyclegan/cyclegan_train_torch.py',
          ROOT / 'models/cyclegan/GAN_check/export_cyclegan_mrsnet_gan.py',
          ROOT / 'models/cyclegan/GAN_check/analysis/run_roi_fixed_phase_downstream.py',
          *sorted((ROOT / 'mrsnet').rglob('*.py'))]
  if (ROOT / 'cfg.json').is_file():
    code.append(ROOT / 'cfg.json')
  snapshot = out / 'source_snapshot'
  for path in code:
    destination = snapshot / path.relative_to(ROOT)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, destination)
  launch = {'status': 'FORMAL_BLOCK_INPUTS_AND_EXECUTION_FROZEN',
      'protocol_version': 'matched-five-arm-groupstats-core-v1-20261006',
      'authorization': '2026-10-06 user: 开始', 'block': block, 'arms': list('ABCDE'),
      'scope': 'block01 of adopted3blocks; freshG50 then fullD acceptance,10nestedCAEQ fits then fixed144benchmark; no optionalT5b/T6/T7',
      'GAN_options': vars(opt), 'CAEQ': {'architecture': mi.CAEQ_ARCH, 'epochs':200,'batch_size':16,
          'overrides':mi.CAEQ_OVERRIDES,'dtype':'float32','AMP':False,'loss_weights':{'ae':1.0,'q':0.1},
          'es':{'monitor':'val_q_mae','patience':25,'min_delta':1e-8,'start_from_epoch':25,'restore_best_weights':True},
          'lr':{'monitor':'val_loss','factor':.5,'patience':30,'min_lr':1e-7}},
      'benchmark': {'rows':144,'norm':'max','headline':'official total.abserror.mean across5met',
          'metabolites':list(mi.METABOLITES),'preparation_IDs_required_for_core':False},
      'paths': {'prep':str(prep),'source_manifest':str(manifest),'donor_split':str(donor_split)},
      'source_sha256':{str(path):sha(path) for path in code}, 'input_sha256': inputs,
      'torch_environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,
          'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(0)},
      'seed_scope':'fixed role seeds; no assertion of cross-GPU bitwise determinism',
      'created_unix':time.time()}
  write(out / 'launch.json', plain(launch))
  print('[freeze] full10000clean +144native benchmark IDs/labels and donor membership verified', flush=True)


def freeze_reuse(out, primary_block):
  """Freeze a corrected run that reuses one completed block and its fixed G50."""
  if out.exists() or not out.is_relative_to((ROOT / 'outputs').resolve()):
    raise ValueError('choose a NEW block directory under outputs/')
  primary_block = primary_block.resolve()
  old = read(primary_block / 'launch.json')
  if read(primary_block / 'status.json')['status'] != 'BLOCK_COMPLETE':
    raise RuntimeError('primary source block is not complete')
  for path, digest in old['input_sha256'].items():
    if sha(path) != digest:
      raise RuntimeError('frozen primary input changed: ' + path)
  completed = read(primary_block / 'gan_completion.json')
  checkpoint = Path(completed['checkpoint'])
  required = [primary_block / 'launch.json', primary_block / 'gan_completion.json',
              primary_block / 'clean_native.npy', primary_block / 'membership_labels.npz',
              primary_block / 'benchmark_native.npz', primary_block / 'tensorflow_environment.json',
              primary_block / 'GAN/checkpoints/OFF_model_config.json', checkpoint]
  if any(not path.is_file() for path in required):
    raise RuntimeError('corrected run requires the complete primary block and fixed G50')
  if sha(checkpoint) != completed['checkpoint_sha256']:
    raise RuntimeError('fixed epoch-50 generator checkpoint changed')
  out.mkdir(parents=True)
  for name in ('membership_labels.npz', 'benchmark_native.npz', 'tensorflow_environment.json'):
    shutil.copyfile(primary_block / name, out / name)
  cfg = copy.deepcopy(old)
  cfg.update({
      'status': 'CORRECTED_FULLBAND_MRSNET_INPUTS_FROZEN',
      'protocol_version': 'matched-five-arm-fullband-mrsnet-v1-20261014',
      'authorization': '2026-10-14 user: first correct A-E; introduce no other variables',
      'scope': 'reuse fixed native inputs and epoch50 G; rebuild ABCDE with only final MRSNet denominator corrected; 10 CAEQ fits',
      'reuse_primary_block': str(primary_block),
      'normalisation_change': 'training input, own clean target and measured evaluation use full exported-band complex OFF maximum; B/E mask after scaling',
      'fixed_variables': ['SIM/noise rows', 'donors and assignments', 'HP33/alpha/ROI',
          'TRAIN/SIM_VALIDATION membership', 'epoch50 G and protected-scale G entry/return',
          'CAEQ architecture/loss/AMP/epochs/batch', 'Q initialisation/shuffle seeds',
          'native144 benchmark identities/references', 'official max concentration scoring'],
  })
  code = [Path(__file__), ROOT / 'models/cyclegan/matched_inputs.py',
          ROOT / 'mrsnet/dataset.py', ROOT / 'mrsnet/ae_quantifier.py', ROOT / 'mrsnet/analyse.py']
  cfg['source_sha256'] = {str(path): sha(path) for path in code}
  cfg['input_sha256'] = dict(old['input_sha256'])
  cfg['input_sha256'].update({str(path): sha(path) for path in required})
  write(out / 'launch.json', plain(cfg))
  print(f'[freeze-reuse] bound {primary_block.name} fixed G50 and native inputs', flush=True)


def gan(out):
  import torch
  from mrsnet.gan_torch.cyclegan_1d import CycleGANTorch
  from models.cyclegan.cyclegan_train_torch import train_with_args
  cfg = binding(out); block = cfg['block']; prep = Path(cfg['paths']['prep'])
  assert torch.cuda.is_available()
  torch.set_num_threads(2)
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False
  torch.backends.cudnn.benchmark = False
  with np.load(out / 'membership_labels.npz') as m:
    ti, vi = m['train'], m['validation']
  with np.load(prep / 'donor_pool_engineering.npz') as d:
    donor = d['scaled_off']
  with np.load(prep / block['id'] / 'construction.npz') as d:
    dti, dvi = d['donor_train_indices'], d['donor_validation_indices']
  rows = list(csv.DictReader(Path(cfg['paths']['source_manifest']).open(newline='')))
  _, _, ledger = mi.split_manifest_indices(ROOT / block['SIM_manifest'], rows)
  ledger.update({'block':block['id'],'donor_manifest_sha256':sha(cfg['paths']['donor_split']),
      'donor_group_scope':'source labels; not certified unseen-person/session', 'formal':True})
  gan_source = Path(cfg['paths'].get('base_pair', prep / 'noisy_native.npy'))
  noisy = np.load(gan_source, mmap_mode='r')
  data = mi.prepare_gan_off(noisy, ti, vi, donor[dti], donor[dvi], ledger)
  write(out / 'gan_entry.json', {'status':'FORMAL_GAN_RUNNING','pid':os.getpid(),
      'TRAIN':len(ti),'SIM_VALIDATION':len(vi),'donor_TRAIN':len(dti),'donor_VALIDATION':len(dvi),
      'seed':block['generator_seed'],'epochs':50,'GPU':torch.cuda.get_device_name(0)})
  original = CycleGANTorch.train_step
  steps = [0]
  def audited_step(model, *args, **kwargs):
    losses = original(model, *args, **kwargs)
    if not all(np.isfinite(float(v)) for v in losses.values()):
      raise RuntimeError('nonfinite GAN minibatch loss')
    steps[0] += 1
    if steps[0] == 1 or steps[0] % 50 == 0:
      report = {'stage':'GAN','epoch':int(model.current_epoch),'minibatches_completed':steps[0],
          'minibatches_per_epoch':1000,'epoch_budget':50,'losses':{k:float(v) for k,v in losses.items()},
          'pid':os.getpid(),'updated_unix':time.time()}
      write(out / 'progress.json', report)
      print(f"[GAN-progress] epoch={model.current_epoch}/50 minibatches={steps[0]}", flush=True)
    return losses
  with patch.object(CycleGANTorch, 'train_step', audited_step):
    train_with_args(SimpleNamespace(**cfg['GAN_options']), matched_off=data)
  history = read(out / 'GAN/OFF_history.json')
  assert steps[0] == 50000
  epoch50 = out / 'GAN/checkpoints/OFF_epoch050.pt'
  assert epoch50.is_file()
  write(out / 'gan_completion.json', {'status':'FORMAL_G50_COMPLETE','epochs':50,
      'minibatches':steps[0],'checkpoint':str(epoch50),'checkpoint_sha256':sha(epoch50),
      'unified_G_sha256':sha(out/'GAN/OFF_EXP_G.pth'),'history_sha256':sha(out/'GAN/OFF_history.json'),
      'history':history,'selection':'fixed epoch50, no benchmark-based selection'})


def export(out):
  import torch
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import _build_g_sim_to_exp, _load_model_config
  cfg = binding(out); block = cfg['block']; prep = Path(cfg['paths']['prep'])
  source_block = Path(cfg.get('reuse_primary_block', out))
  completed = read(source_block / 'gan_completion.json')
  assert sha(completed['checkpoint']) == completed['checkpoint_sha256']
  ckpt = torch.load(completed['checkpoint'], map_location='cpu', weights_only=False)
  assert int(ckpt['epoch']) == 50
  torch.set_num_threads(2)
  assert torch.cuda.is_available()
  spec = _load_model_config(source_block / 'GAN', 'OFF')
  generator = _build_g_sim_to_exp(spec).to('cuda')
  generator.load_state_dict(ckpt['model_state']['G_sim_to_exp']); generator.eval()
  comparison = _build_g_sim_to_exp(spec).to('cuda')
  comparison_state = (ckpt['model_state']['G_sim_to_exp'] if 'reuse_primary_block' in cfg else
                      torch.load(out/'GAN/OFF_EXP_G.pth',map_location='cpu',weights_only=True))
  comparison.load_state_dict(comparison_state); comparison.eval()
  noisy = np.load(prep/'noisy_native.npy',mmap_mode='r'); clean = np.load(source_block/'clean_native.npy',mmap_mode='r')
  with np.load(prep/'donor_pool_engineering.npz') as d:
    donors = d['scaled_off']
  with np.load(prep/block['id']/'construction.npz') as d:
    mean, assignment = d['mean_sim_off'], d['donor_assignment']
  with np.load(out/'membership_labels.npz') as d:
    labels = d['labels_raw']
  banks = out/'banks'; banks.mkdir()
  arrays = {arm:np.lib.format.open_memmap(banks/f'{arm}_input.npy',mode='w+',dtype='float32',shape=noisy.shape) for arm in 'ABCDE'}
  targets = {name:np.lib.format.open_memmap(banks/f'{name}_target.npy',mode='w+',dtype='float32',shape=noisy.shape) for name in ('full','restricted')}
  mask = mi.protected_mask(); reload_delta = 0.
  for start in range(0,10000,64):
    ix = np.arange(start,min(start+64,10000)); z = noisy[ix]
    scaled, scalar = mi.finalise_pair(z,mask,False)
    with torch.no_grad():
      output = generator(torch.from_numpy(scaled[:,0]).to('cuda')).cpu().numpy().astype(np.float32)
      if start == 0:
        again = comparison(torch.from_numpy(scaled[:,0]).to('cuda')).cpu().numpy()
        np.testing.assert_array_equal(output,again)
        reload_delta = float(np.abs(output-again).max())
    pairs = mi.build_matched_pairs(z,donors[assignment[ix]],mean,mi.restore_gan_off(output,scalar))
    for arm in 'ABCDE':
      data,scales = mi.training_data(pairs,clean[ix],labels[ix],arm)
      expected_scale = np.hypot(pairs[arm][:,0,0],pairs[arm][:,0,1]).max(axis=-1)
      clean_scale = np.hypot(clean[ix,0,0],clean[ix,0,1]).max(axis=-1)
      np.testing.assert_array_equal(scales['input_scale'],expected_scale)
      np.testing.assert_array_equal(scales['clean_target_scale'],clean_scale)
      arrays[arm][ix] = data[0]
      if arm == 'A': targets['full'][ix] = data[1]
      if arm == 'B': targets['restricted'][ix] = data[1]
    np.testing.assert_array_equal(arrays['A'][ix][...,mask],arrays['B'][ix][...,mask])
    np.testing.assert_array_equal(arrays['C'][ix][...,mask],arrays['E'][ix][...,mask])
    np.testing.assert_array_equal(pairs['C'][...,mask],pairs['D'][...,mask])
    assert np.count_nonzero(arrays['B'][ix][...,~mask]) == np.count_nonzero(arrays['E'][ix][...,~mask]) == 0
    for arm in ('C','D','E'):
      np.testing.assert_array_equal(pairs[arm][:,1],z[:,1])
    changed = pairs['D'].copy(); changed[...,~mask] += np.float32(100)
    invariant,invariant_scale = mi.finalise_pair(changed,mask,True)
    expected,expected_scale = mi.finalise_pair(pairs['D'],mask,True)
    np.testing.assert_array_equal(invariant,expected); np.testing.assert_array_equal(invariant_scale,expected_scale)
    if start % 2048 == 0: print(f'[full-export] {ix[-1]+1}/10000',flush=True)
  for value in (*arrays.values(),*targets.values()): value.flush()
  np.save(banks/'labels_sum.npy',(labels/labels.sum(axis=1,keepdims=True)).astype(np.float32))
  write(out/'export_acceptance.json',{'status':'FULL_FIVE_ARM_EXPORT_ACCEPTED','rows':10000,
      'GAN_export_epoch':50,'checkpoint_unified_reload_max_difference':reload_delta,
      'final_MRSNet_scale':'full_exported_band_complex_OFF_maximum',
      'restricted_order':'full-band scale before B/E masking',
      'shared_retained_A_B_C_D_E_pair_checks':True,'restricted_nonROI_exact_zero':True,
      'noisy_ON_unchanged':True,'postbuild_D_nonROI_invariance':True,
      'artifact_sha256':{p.name:sha(p) for p in banks.iterdir()},'checkpoint_sha256':completed['checkpoint_sha256']})


def caeq(out, arm, repeat):
  cfg = binding(out); tf,Cfg = tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  acceptance_path = (out/'suite_export_acceptance.json'
                     if (out/'suite_export_acceptance.json').is_file()
                     else out/'export_acceptance.json')
  accepted = read(acceptance_path); banks = out/'banks'
  names = [f'{arm}_input.npy',f"{'restricted' if arm in 'BE' else 'full'}_target.npy",'labels_sum.npy']
  for name in names: assert sha(banks/name) == accepted['artifact_sha256'][name]
  with np.load(out/'membership_labels.npz') as d: ti,vi = d['train'],d['validation']
  arrays = [np.load(banks/name,mmap_mode='r') for name in names]
  training,validation = mi.caeq_split_data(arrays,ti,vi)
  seed = cfg['block']['quantifier_initialisation_seeds'][repeat-1]
  shuffle_seed = cfg['block']['quantifier_shuffle_seeds'][repeat-1]
  tf.keras.utils.set_random_seed(seed)
  folder = out/'CAEQ'/f'Q{repeat}'/arm; folder.mkdir(parents=True)
  model = AutoencoderQuantifier(mi.CAEQ_ARCH,list(mi.METABOLITES),'megapress',
      ['edit_off','edit_on'],['imaginary','real'],'sum')
  model.seed = seed; model.shuffle_seed = shuffle_seed
  original_fit = tf.keras.Model.fit; captured = {}
  class Progress(tf.keras.callbacks.Callback):
    def on_epoch_end(self,epoch,logs=None):
      if not all(np.isfinite(float(v)) for v in (logs or {}).values()):
        raise RuntimeError('nonfinite CAEQ epoch metric')
      write(out/'progress.json',{'stage':'CAEQ','arm':arm,'repeat':repeat,'epoch':epoch+1,
          'budget':200,'metrics':{k:float(v) for k,v in (logs or {}).items()},'pid':os.getpid(),'updated_unix':time.time()})
  def fit(instance,*args,**kwargs):
    weights = instance.get_weights()
    initial = hashlib.sha256(b''.join(np.ascontiguousarray(w).tobytes() for w in weights)).hexdigest()
    initial_path = out/f'Q{repeat}_initial_weights.json'
    if initial_path.exists(): assert read(initial_path)['sha256'] == initial, 'different initial weights across arms'
    else: write(initial_path,{'sha256':initial,'seed':seed,'shuffle_seed':shuffle_seed})
    compile_cfg = instance.get_compile_config()
    assert compile_cfg['loss_weights'] == {'ae':1.,'q':.1}
    assert abs(float(instance.optimizer.learning_rate.numpy())-1e-4) < 1e-10
    es = next(c for c in kwargs['callbacks'] if isinstance(c,tf.keras.callbacks.EarlyStopping))
    lr = next(c for c in kwargs['callbacks'] if isinstance(c,tf.keras.callbacks.ReduceLROnPlateau))
    assert es.monitor == 'val_q_mae' and es.patience == 25 and es.start_from_epoch == 25 and es.restore_best_weights
    assert lr.monitor == 'val_loss' and lr.patience == 30
    kwargs['callbacks'].append(Progress())
    captured.update({'initial_sha256':initial,'compile':compile_cfg})
    history = original_fit(instance,*args,**kwargs)
    captured['history'] = {k:[float(x) for x in v] for k,v in history.history.items()}
    captured['actual_restored_epoch'] = int(es.best_epoch)+1
    captured['epochs_completed'] = len(history.history['loss'])
    captured['stop_reason'] = 'early_stopping' if es.stopped_epoch > 0 else 'epoch_cap'
    return history
  with mi.fixed_caeq_config(),patch.object(tf.keras.Model,'fit',fit):
    train_scores,val_scores = model.train(training,validation,epochs=200,batch_size=16,
        folder=str(folder),verbose=1,image_dpi=[],train_dataset_name=cfg['block']['id'])
  assert all(np.isfinite(w).all() for w in model.caeq.get_weights())
  before = model.predict(validation[0][:32],verbose=0)
  if not np.isfinite(before).all() or np.any(before.max(axis=1) <= 0): raise RuntimeError('invalid saved CAEQ prediction')
  model.save(str(folder)); restored = AutoencoderQuantifier.load(str(folder))
  after = restored.predict(validation[0][:32],verbose=0)
  np.testing.assert_allclose(before,after,rtol=8*np.finfo(np.float32).eps,atol=8*np.finfo(np.float32).eps)
  write(folder/'completion.json',plain({'status':'FORMAL_CAEQ_COMPLETE','arm':arm,'repeat':repeat,
      'seed':seed,'shuffle_seed':shuffle_seed,**captured,'train_scores':train_scores,'validation_scores':val_scores,
      'model_sha256':sha(folder/'model.keras'),'reload_max_difference':float(np.abs(after-before).max()),
      'benchmark_predictions_computed':False}))


def evaluate(out):
  cfg = binding(out); tf,_ = tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model
  for repeat in (1,2):
    for arm in 'ABCDE': assert (out/'CAEQ'/f'Q{repeat}'/arm/'completion.json').exists()
  with np.load(out/'benchmark_native.npz') as d:
    pairs,reference,ids = d['pairs'],d['reference'],d['ids'].tolist()
  results = {}
  for repeat in (1,2):
    for arm in 'ABCDE':
      folder = out/'CAEQ'/f'Q{repeat}'/arm
      done = read(folder/'completion.json'); assert sha(folder/'model.keras') == done['model_sha256']
      model = AutoencoderQuantifier.load(str(folder)); data,_ = mi.evaluation_input(pairs,arm)
      raw = model.predict(data,verbose=0)
      if not np.isfinite(raw).all() or np.any(raw.max(axis=1) <= 0): raise RuntimeError('unusable benchmark normalisation')
      # Reuse the official analysis, feeding exactly the native predictions
      # already checked above; no statistics implementation is forked.
      model.predict = lambda inp,verbose=0: raw.copy()
      analyse_model(model,data,reference.copy(),str(folder),'benchmark_all_max',id=ids,
          norm='max',save_conc=True,verbose=0,image_dpi=[],create_plots=False)
      official = read(folder/'benchmark_all_max_concentration_errors.json')
      assert official['norm'] == 'max' and len(official['predicted']) == 144
      results[f'Q{repeat}/{arm}']={'official_5met_MAE':official['total']['abserror']['mean'],
          'per_metabolite_MAE':{m:official[m]['abserror']['mean'] for m in mi.METABOLITES},
          'official_JSON_sha256':sha(folder/'benchmark_all_max_concentration_errors.json')}
      tf.keras.backend.clear_session()
  write(out/'benchmark_completion.json',{'status':'BLOCK_BENCHMARK_COMPLETE','results':results,
      'scope':'one of three training blocks; no cross-block SD or14series statistical verdict yet'})


def run(out):
  binding(out)
  assert (out/'tensorflow_environment.json').exists()
  write(out/'pipeline_launch.json',{'pid':os.getpid(),'started_unix':time.time(),'launch_sha256':sha(out/'launch.json')})
  stages = [('gan',None,None),('export',None,None)]
  stages += [('caeq',arm,repeat) for repeat in (1,2) for arm in 'ABCDE']
  stages += [('evaluate',None,None)]
  for stage,arm,repeat in stages:
    interpreter = [str(ROOT/'run-tfgpu.sh')] if stage in ('caeq','evaluate') else [sys.executable]
    command = interpreter + [str(Path(__file__).resolve()),'--stage',stage,'--output',str(out)]
    if arm: command += ['--arm',arm,'--repeat',str(repeat)]
    with (out/f"{stage}{'-Q'+str(repeat)+'-'+arm if arm else ''}.log").open('x') as stream:
      child = subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
      write(out/'status.json',{'status':'RUNNING','stage':stage,'arm':arm,'repeat':repeat,
          'pipeline_pid':os.getpid(),'worker_pid':child.pid,'updated_unix':time.time(),'command':command})
      code = child.wait()
    if code: raise RuntimeError(f'{stage} {arm}/{repeat} exited{code}; inspect stage log')
  write(out/'status.json',{'status':'BLOCK_COMPLETE','pipeline_pid':os.getpid(),'completed_unix':time.time()})


def run_reuse(out):
  binding(out)
  assert (out/'tensorflow_environment.json').exists()
  write(out/'pipeline_launch.json',{'pid':os.getpid(),'started_unix':time.time(),
      'launch_sha256':sha(out/'launch.json'),'scope':'corrected full-band MRSNet A-E; fixed G reused'})
  stages = [('export',None,None)]
  stages += [('caeq',arm,repeat) for repeat in (1,2) for arm in 'ABCDE']
  stages += [('evaluate',None,None)]
  for stage,arm,repeat in stages:
    interpreter = [str(ROOT/'run-tfgpu.sh')] if stage in ('caeq','evaluate') else [sys.executable]
    command = interpreter + [str(Path(__file__).resolve()),'--stage',stage,'--output',str(out)]
    if arm: command += ['--arm',arm,'--repeat',str(repeat)]
    with (out/f"{stage}{'-Q'+str(repeat)+'-'+arm if arm else ''}.log").open('x') as stream:
      child = subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
      write(out/'status.json',{'status':'RUNNING','stage':stage,'arm':arm,'repeat':repeat,
          'pipeline_pid':os.getpid(),'worker_pid':child.pid,'updated_unix':time.time(),'command':command})
      code = child.wait()
    if code: raise RuntimeError(f'{stage} {arm}/{repeat} exited{code}; inspect stage log')
  write(out/'status.json',{'status':'BLOCK_COMPLETE','pipeline_pid':os.getpid(),
      'scope':'corrected full-band MRSNet A-E; fixed G reused','completed_unix':time.time()})


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--stage',choices=('freeze','freeze-reuse','environment','run','run-reuse','gan','export','caeq','evaluate'),required=True)
  parser.add_argument('--output',type=Path,required=True)
  parser.add_argument('--settings',type=Path,default=ROOT/'experiments/2026-10-matched-protocol/settings_draft.json')
  parser.add_argument('--block',default='block01')
  parser.add_argument('--primary-block',type=Path)
  parser.add_argument('--arm',choices=list('ABCDE'))
  parser.add_argument('--repeat',type=int,choices=(1,2))
  args = parser.parse_args(); output = args.output.resolve()
  try:
    if args.stage == 'freeze': freeze(output,args.settings.resolve(),args.block)
    elif args.stage == 'freeze-reuse':
      if args.primary_block is None: raise ValueError('--primary-block is required')
      freeze_reuse(output,args.primary_block)
    elif args.stage == 'environment': tf_environment(output)
    elif args.stage == 'run-reuse': run_reuse(output)
    elif args.stage == 'run': run(output)
    elif args.stage == 'gan': gan(output)
    elif args.stage == 'export': export(output)
    elif args.stage == 'caeq': caeq(output,args.arm,args.repeat)
    elif args.stage == 'evaluate': evaluate(output)
  except Exception:
    if output.exists():
      write(output/f'failure_{args.stage}.json',{'stage':args.stage,'pid':os.getpid(),
          'traceback':traceback.format_exc(),'failed_unix':time.time()})
      if args.stage == 'run': write(output/'status.json',{'status':'FAILED','stage':'pipeline','failed_unix':time.time()})
    raise
