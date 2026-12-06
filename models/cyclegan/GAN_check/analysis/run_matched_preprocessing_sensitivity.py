#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""T2/T3 sensitivity; reuse each block's frozen G and matched CAEQ trainer.

Only export preprocessing changes. This is not a historical pipeline replay:
current source identities, TRAIN-only mean, donor assignments, reconstruction
targets, G50 weights, nested seeds and measured evaluation remain fixed.
"""
from __future__ import annotations
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from models.cyclegan import matched_inputs as mi
from models.cyclegan.GAN_check.analysis import run_matched_five_arm as primary
from models.cyclegan.GAN_check.analysis.run_roi_fixed_phase_downstream import sha, write


def load(path):
  return json.loads(Path(path).read_text())


def bind(out):
  plan = load(out / 'plan.json')
  for path, digest in plan['bound_sha256'].items():
    assert sha(path) == digest, 'sensitivity source changed: ' + path
  return plan, Path(plan['primary_block'])


def freeze(out, block, condition='noise_scale', anchor_check=None, joint_reference=None):
  assert not out.exists() and out.is_relative_to((ROOT / 'outputs').resolve())
  cfg = primary.binding(block)
  assert load(block / 'status.json')['status'] == 'BLOCK_COMPLETE'
  history = ROOT / 'outputs/cycle_gan_run/cyc_5met_4096sobol_snStrongD_off_seed123/cyc_5met_4096sobol_snStrongD_off_seed123_off.summary.json'
  paste = ROOT / 'outputs/cycle_gan_run/cyc_5met_4096sobol_per_sample_baseline_off/per_sample_baseline_off.summary.json'
  assert load(history)['sim_data'] == load(paste)['sim_data'] == 'clean'
  assert load(paste)['no_generator'] and load(paste)['nonroi_baseline'] == 'real_sample'
  for receipt in (history, paste):
    d = load(receipt)
    assert d['roi_noise_alpha'] == .5 and d['roi_noise_kernel'] == 33
  out.mkdir(parents=True)
  files = [Path(__file__), block/'launch.json', block/'gan_completion.json',
           block/'export_acceptance.json', block/'clean_native.npy',
           block/'membership_labels.npz', block/'benchmark_native.npz', history, paste,
           Path(cfg['paths']['prep'])/'donor_pool_engineering.npz',
           Path(cfg['block']['construction_source']), block/'tensorflow_environment.json']
  files += [block/f'Q{q}_initial_weights.json' for q in (1, 2)]
  files += [block/'banks'/n for n in ('full_target.npy', 'labels_sum.npy')]
  files += [block/'CAEQ'/f'Q{q}'/a/'benchmark_all_max_concentration_errors.json'
            for q in (1, 2) for a in 'ACD']
  checkpoint = Path(load(block/'gan_completion.json')['checkpoint'])
  files += [checkpoint, block/'GAN/checkpoints/OFF_model_config.json']
  bound = {str(p.resolve()): sha(p) for p in files}
  bound.update(cfg['source_sha256']); bound.update(cfg['input_sha256'])
  if anchor_check is not None:
    assert load(anchor_check)['status'] == 'PASS'
    bound[str(anchor_check.resolve())] = sha(anchor_check)
  plan = {
      'status': 'FROZEN_BEFORE_SENSITIVITY_FITS', 'version': 'T2T3-preprocessing-v1',
      'created_unix': time.time(), 'primary_block': str(block),
      'authorization': 'User continue after explicit advisor remaining-task review',
      'bound_sha256': bound, 'arms': ['C', 'D'], 'nested_repeats': [1, 2],
      'changes': {
          'SIM_OFF': 'cached clean OFF; divide by its full-band complex maximum before assembly and fixed-G entry',
          'donor_OFF': 'recorded legacy independent real/imag absolute full-band maxima +1e-8',
          'G_input': 'clean OFF in full-band-normalised export units; use unchanged block01 G50',
          'G_output': 'retain export units as in the legacy exporter; no native-unit undo before assembly',
          'built_input': 'full-band built OFF complex maximum shared by OFF/ON, before CAEQ',
          'ON': 'unchanged current cached noisy ON in native units, as the legacy OFF-cache loader fallback',
      },
      'fixed': ['all10000 sources', '8000/2000 membership', '636 donor inventory and block01 assignments',
                'TRAIN-only mean population', 'ROI windows, alpha .5 and HP33',
                'primary clean reconstruction targets and sum labels', 'G50 weights',
                '2 initialisations/shuffles and CAEQ200 recipe', 'native144 benchmark and primary P-scale evaluation'],
      'comparisons': ['C_sensitivity-C', 'C_sensitivity-A versus C-A',
                      'D_sensitivity-D', 'D_sensitivity-C versus D-C'],
      'report': 'descriptive single training block; errors before nested averaging; official max5met and all5met; no primary interval, new p-value or seed-SD',
      'limits': ['joint noise/scale diagnostic, not an individual causal decomposition',
                 'documented historical conventions, not proof of the executed historical source revision',
                 'legacy export OFF units and native ON units are intentionally logged; no silent amplitude bridge',
                 'current TRAIN-only mean and targets retained; not reproduction of historical models or training pipeline'],
  }
  plan['condition'] = condition
  plan['factors'] = {'noise_changed': condition in ('noise_only', 'noise_scale'),
                     'scale_changed': condition in ('scale_only', 'noise_scale')}
  if condition != 'noise_scale':
    plan['version'] = 'T2T3-preprocessing-factorial-v1'
    plan['authorization'] = 'User 2026-10-11: use old definitions and fill missing experiments'
    plan['changes'] = {
        'Noise': 'clean OFF' if plan['factors']['noise_changed'] else 'cached noisy OFF',
        'Scale': 'whole recorded legacy bundle' if plan['factors']['scale_changed'] else 'matched native assembly, P-complex donor/G/final scaling',
        'ON': 'cached noisy ON, unchanged before the condition-specific final common scalar',
        'TRAIN_mean': 'same TRAIN membership and mean rule, recomputed in the selected OFF assembly units',
    }
    plan['limits'][0] = 'single-block factorial diagnostic; historical Scale is a bundle, not only a final divisor'
  plan['anchor_check'] = str(anchor_check.resolve()) if anchor_check else None
  block_id = cfg['block']['id']
  plan['block_id'] = block_id
  if block_id != 'block01':
    plan['authorization'] = 'User 2026-10-12: complete the remaining two blocks, 24 CAEQ fits'
    plan['fixed'][2] = f'636 donor inventory and {block_id} assignments'
    if condition == 'noise_scale':
      plan['changes']['G_input'] = f'clean OFF in full-band-normalised export units; unchanged {block_id} G50'
  if condition in ('noise_only', 'scale_only'):
    if joint_reference is None:
      assert block_id == 'block01', 'other blocks require their own --joint-reference'
      joint = (ROOT/'outputs/cycle_gan_run/matched_preprocessing_sensitivity_20261007/v2').resolve()
      assert load(joint/'status.json')['status'] == 'SENSITIVITY_COMPLETE'
      reference_files = [joint/'completion.json'] + [
          joint/'CAEQ'/f'Q{q}'/a/'benchmark_all_max_concentration_errors.json'
          for q in (1,2) for a in 'CD']
    else:
      joint = joint_reference.resolve()
      reference_plan, reference_block = bind(joint)
      assert reference_block == block and reference_plan['condition'] == 'noise_scale'
      reference_files = [joint/'launch.json']
    plan['joint_reference'] = str(joint)
    for path in [joint/'plan.json'] + reference_files:
      bound[str(path)] = sha(path)
  write(out/'plan.json', plan)
  cfg = copy.deepcopy(cfg)
  cfg['scope'] = ('FIRST_BLOCK_PREPROCESSING_SENSITIVITY_NOT_PRIMARY' if block_id == 'block01'
                  else f'{block_id}_PREPROCESSING_FACTORIAL_NOT_PRIMARY')
  cfg['arms'] = ['C', 'D']
  cfg['source_sha256'][str(Path(__file__).resolve())] = sha(Path(__file__))
  write(out/'launch.json', cfg)
  for name in ('membership_labels.npz', 'benchmark_native.npz', 'tensorflow_environment.json',
               'Q1_initial_weights.json', 'Q2_initial_weights.json'):
    shutil.copyfile(block/name, out/name)
  (out/'banks').mkdir()
  for name in ('full_target.npy', 'labels_sum.npy'):
    shutil.copyfile(block/'banks'/name, out/'banks'/name)


def sources(out):
  plan, block = bind(out); cfg = load(block/'launch.json')
  clean = np.load(block/'clean_native.npy', mmap_mode='r')
  noisy = np.load(Path(cfg['paths']['prep'])/'noisy_native.npy', mmap_mode='r')
  with np.load(block/'membership_labels.npz') as d: ti = d['train']
  with np.load(Path(cfg['paths']['prep'])/'donor_pool_engineering.npz') as d: raw_donors = d['raw_off']
  with np.load(Path(cfg['block']['construction_source'])) as d: assignment = d['donor_assignment']
  noise_changed, scale_changed = factors(plan)
  off = clean[:,0] if noise_changed else noisy[:,0]
  mask = np.ones(off.shape[-1], dtype=bool) if scale_changed else mi.protected_mask()
  scale = np.hypot(off[:,0,mask], off[:,1,mask]).max(axis=1)
  assert np.isfinite(scale).all() and (scale >= 1e-8).all()
  sim = (off / scale[:,None,None]).astype(np.float32) if scale_changed else off
  mean = sim[ti].mean(axis=0, dtype=np.float64).astype(np.float32)
  return plan, block, clean, noisy, raw_donors, assignment, scale, sim, mean


def factors(plan):
  # Plans frozen before the factorial extension describe the joint condition.
  f = plan.get('factors', {'noise_changed': True, 'scale_changed': True})
  return f['noise_changed'], f['scale_changed']


def build(out):
  import torch
  from mrsnet.generative_data import apply_2ch_normalization
  from models.cyclegan.GAN_check.export_cyclegan_mrsnet_gan import (
      _build_g_sim_to_exp, _load_model_config, _highpass, _assemble_roi_off, _paste_nonroi_baseline)
  plan, block, clean, noisy, raw, assignment, entry, sim, mean = sources(out)
  torch.set_num_threads(2)
  assert torch.cuda.is_available()
  completion = load(block/'gan_completion.json')
  ckpt = torch.load(completion['checkpoint'], map_location='cpu', weights_only=False)
  assert int(ckpt['epoch']) == 50 and sha(completion['checkpoint']) == completion['checkpoint_sha256']
  g = _build_g_sim_to_exp(_load_model_config(block/'GAN', 'OFF')).to('cuda').eval()
  g.load_state_dict(ckpt['model_state']['G_sim_to_exp'])
  _, scale_changed = factors(plan)
  donors = apply_2ch_normalization(raw, method='max') if scale_changed else mi.normalise_donor_off(raw)[0]
  np.savez(out/'construction.npz', sim_entry_scale=entry, mean_train_clean_scaled=mean,
           donor_assignment=assignment, legacy_donors=donors)
  mask = torch.from_numpy(mi.protected_mask().astype(np.float32))
  generated = np.lib.format.open_memmap(out/'fixed_G_output.npy', mode='w+', dtype='float32', shape=sim.shape)
  banks = {a: np.lib.format.open_memmap(out/'banks'/f'{a}_input.npy', mode='w+', dtype='float32', shape=noisy.shape) for a in 'CD'}
  scales = np.zeros((10000, 2), dtype=np.float32)
  deltas = {a: 0. for a in 'CD'}
  old = {a: np.load(block/'banks'/f'{a}_input.npy', mmap_mode='r') for a in 'CD'}
  for start in range(0, 10000, 64):
    ix = np.arange(start, min(start+64,10000))
    source = torch.from_numpy(sim[ix]); donor = torch.from_numpy(donors[assignment[ix]])
    hp = _highpass(donor, 33)
    g_input = sim[ix] if scale_changed else sim[ix]/entry[ix,None,None]
    with torch.no_grad(): output = g(torch.from_numpy(g_input).to('cuda')).cpu().numpy()
    generated[ix] = output if scale_changed else mi.restore_gan_off(output,entry[ix])
    base = _paste_nonroi_baseline(source, donor, torch.from_numpy(mean).unsqueeze(0), mask)
    if not scale_changed:
      # Preserve the primary NumPy arithmetic order as well as its units.
      native = noisy[ix].copy(); native[:,0] = sim[ix]
      pairs = mi.build_matched_pairs(native, donors[assignment[ix]], mean, generated[ix])
    for col, a in enumerate('CD'):
      off = (_assemble_roi_off(source, base if a == 'C' else torch.from_numpy(generated[ix]), mask, hp, .5).numpy()
             if scale_changed else pairs[a][:,0])
      pair = noisy[ix].copy(); pair[:,0] = off
      if scale_changed:
        scalar = np.hypot(off[:,0],off[:,1]).max(axis=1)
        final = pair/scalar[:,None,None,None]
      else:
        final, scalar = mi.finalise_pair(pair, mi.protected_mask(), False)
      assert np.isfinite(pair).all() and (scalar >= 1e-8).all()
      scales[ix,col] = scalar
      banks[a][ix] = mi._mrsnet_order(final)
      deltas[a] = max(deltas[a], float(np.abs(banks[a][ix]-old[a][ix]).max()))
    if start % 2048 == 0: print('sensitivity export', ix[-1]+1, flush=True)
  generated.flush()
  for bank in banks.values(): bank.flush()
  np.save(out/'final_full_band_scales.npy', scales)
  if plan.get('condition', 'noise_scale') != 'baseline':
    assert all(v > 0 for v in deltas.values())
  write(out/'export_acceptance.json', {
      'status': 'SENSITIVITY_EXPORT_BUILT_PENDING_INDEPENDENT_CHECK', 'rows': 10000,
      'changed_input_max_abs': deltas, 'no_G_training': True,
      'checkpoint_sha256': completion['checkpoint_sha256'],
      'artifact_sha256': {p.name:sha(p) for p in (out/'banks').iterdir()}})


def verify(out):
  # Fresh process; NumPy reconstruction avoids production paste/HP/mask helpers.
  plan, block, clean, noisy, raw, assignment, entry, sim, mean = sources(out)
  _, scale_changed = factors(plan)
  with np.load(out/'construction.npz') as d:
    np.testing.assert_array_equal(d['sim_entry_scale'], entry)
    np.testing.assert_array_equal(d['donor_assignment'], assignment)
    np.testing.assert_array_equal(d['mean_train_clean_scaled'], mean)
    if scale_changed:
      donor = raw/(np.max(np.abs(raw),axis=2,keepdims=True)+np.float32(1e-8))
    else:
      donor_scale = np.hypot(raw[:,0,mi.protected_mask()], raw[:,1,mi.protected_mask()]).max(axis=1)
      donor = raw/donor_scale[:,None,None]
    np.testing.assert_array_equal(d['legacy_donors'], donor)
  ppm = np.linspace(4.5,1.,2048)
  mask = ((ppm<=3.95)&(ppm>=3.65))|((ppm<=3.35)&(ppm>=2.85))|((ppm<=2.55)&(ppm>=1.8))
  outputs = {a: np.load(out/'banks'/f'{a}_input.npy',mmap_mode='r') for a in 'CD'}
  g = np.load(out/'fixed_G_output.npy',mmap_mode='r')
  ledger = np.load(out/'final_full_band_scales.npy')
  tol = 32*np.finfo(np.float32).eps
  maximum = 0.
  for start in range(0,10000,64):
    ix = np.arange(start,min(start+64,10000)); d = donor[assignment[ix]]
    pad = np.pad(d.astype(np.float64),((0,0),(0,0),(16,16)),mode='reflect')
    low = np.lib.stride_tricks.sliding_window_view(pad,33,axis=-1).mean(axis=-1)
    hp = d.astype(np.float64)-low
    roi = sim[ix]+.5*hp
    for col,a in enumerate('CD'):
      paste = sim[ix]+(d-mean) if scale_changed else sim[ix]+d-mean
      off = np.where(mask,roi,paste if a=='C' else g[ix])
      pair = noisy[ix].astype(np.float64); pair[:,0] = off
      scale = np.hypot(off[:,0],off[:,1])[:,np.ones(2048,dtype=bool) if scale_changed else mask].max(axis=1)
      expected = (pair/scale[:,None,None,None])[:,:,[1,0],:]
      delta = float(np.abs(expected-outputs[a][ix]).max()); maximum=max(maximum,delta)
      np.testing.assert_allclose(outputs[a][ix],expected,rtol=tol,atol=tol)
      np.testing.assert_allclose(ledger[ix,col],scale,rtol=tol,atol=tol)
  for name in ('full_target.npy','labels_sum.npy'):
    assert sha(out/'banks'/name)==sha(block/'banks'/name)
  acceptance = load(out/'export_acceptance.json')
  for name,digest in acceptance['artifact_sha256'].items(): assert sha(out/'banks'/name)==digest
  assert sha(out/'benchmark_native.npz')==sha(block/'benchmark_native.npz')
  write(out/'input_independent_check.json', {'status':'PASS','rows_per_arm':10000,
      'arms':['C','D'],'max_abs_independent_reconstruction':maximum,'rtol_atol':float(tol),
      'common_labels_targets_membership_and_benchmark':True,
      'scope':'all source equations/scalars/ON identities; fixed-G weights hash verified; no claim of historical execution replay'})


def fit(out, arm, repeat):
  plan, _ = bind(out); assert load(out/'input_independent_check.json')['status']=='PASS'
  if plan.get('condition') in ('noise_only', 'scale_only') or plan.get('block_id', 'block01') != 'block01':
    assert plan['anchor_check'] and load(plan['anchor_check'])['status'] == 'PASS'
  primary.caeq(out,arm,repeat)
  path=out/'CAEQ'/f'Q{repeat}'/arm/'completion.json'; done=load(path)
  done['status']=('FIRST_BLOCK_SENSITIVITY_CAEQ_COMPLETE' if plan.get('block_id','block01')=='block01'
                  else 'BLOCK_SENSITIVITY_CAEQ_COMPLETE')
  done['scope']='not a primary block; primary G and CAEQ comparison seeds unchanged'
  write(path,done)


def evaluate(out):
  bind(out); tf,_=primary.tf_environment(out)
  from mrsnet.ae_quantifier import AutoencoderQuantifier
  from mrsnet.analyse import analyse_model
  for q in (1,2):
    for a in 'CD': assert load(out/'CAEQ'/f'Q{q}'/a/'completion.json')['status'] in (
        'FIRST_BLOCK_SENSITIVITY_CAEQ_COMPLETE','BLOCK_SENSITIVITY_CAEQ_COMPLETE')
  with np.load(out/'benchmark_native.npz') as d: pairs,reference,ids=d['pairs'],d['reference'],d['ids'].tolist()
  for q in (1,2):
    for a in 'CD':
      folder=out/'CAEQ'/f'Q{q}'/a
      assert sha(folder/'model.keras')==load(folder/'completion.json')['model_sha256']
      model=AutoencoderQuantifier.load(str(folder)); data,_=mi.evaluation_input(pairs,a)
      raw=model.predict(data,verbose=0)
      assert np.isfinite(raw).all() and (raw.max(axis=1)>0).all()
      model.predict=lambda inp,verbose=0:raw.copy()
      analyse_model(model,data,reference.copy(),str(folder),'benchmark_all_max',id=ids,
          norm='max',save_conc=True,verbose=0,image_dpi=[],create_plots=False)
      tf.keras.backend.clear_session()


def summarise(out):
  plan,block=bind(out); cells={}; hashes={}
  for label,root,arms in (('primary',block,'ACD'),('sensitivity',out,'CD')):
    for a in arms:
      errors=[]
      for q in (1,2):
        path=root/'CAEQ'/f'Q{q}'/a/'benchmark_all_max_concentration_errors.json'; d=load(path)
        assert d['norm']=='max' and len(d['predicted'])==144
        predicted=np.asarray(d['predicted']); reference=np.asarray(d['true'])
        p=predicted/predicted.max(axis=1,keepdims=True); r=reference/reference.max(axis=1,keepdims=True)
        e=np.abs(p-r)
        np.testing.assert_allclose(e.mean(),d['total']['abserror']['mean'],atol=1e-12,rtol=0)
        for i,m in enumerate(mi.METABOLITES): np.testing.assert_allclose(e[:,i].mean(),d[m]['abserror']['mean'],atol=1e-12,rtol=0)
        errors.append(e);hashes[str(path)]=sha(path)
      cells[f'{label}_{a}']=np.stack(errors).mean(axis=0).mean(axis=0)
  rows=[]
  for metric,index in [('5met',None)]+list(zip(mi.METABOLITES,range(5))):
    get=lambda key:float(cells[key].mean() if index is None else cells[key][index])
    row={'metric':metric,**{k:get(k) for k in cells}}
    row.update({'C_sensitivity_minus_C':get('sensitivity_C')-get('primary_C'),
                'C_sensitivity_minus_A':get('sensitivity_C')-get('primary_A'),
                'C_minus_A':get('primary_C')-get('primary_A'),
                'D_sensitivity_minus_D':get('sensitivity_D')-get('primary_D'),
                'D_sensitivity_minus_C':get('sensitivity_D')-get('primary_C'),
                'D_minus_C':get('primary_D')-get('primary_C')})
    rows.append(row)
  with (out/'comparison.csv').open('x',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
  write(out/'completion.json',{'status':'SENSITIVITY_COMPLETE','rows':rows,
      'prediction_files_sha256':hashes,'plan_sha256':sha(out/'plan.json'),
      'replication_unit':'one training block, 2 nested Q; no primary interval or independent-seed SD',
      'input_check':load(out/'input_independent_check.json')})


def run(out):
  bind(out)
  stages=[('build',None,None),('verify',None,None)]+[('fit',a,q) for q in (1,2) for a in 'CD']+[('evaluate',None,None),('summarise',None,None)]
  for stage,a,q in stages:
    interpreter=[str(ROOT/'run-tfgpu.sh')] if stage in ('fit','evaluate') else [str(ROOT/'.venv/bin/python')]
    cmd=interpreter+[str(Path(__file__).resolve()),'--stage',stage,'--output',str(out)]
    if a:cmd+=['--arm',a,'--repeat',str(q)]
    with (out/f'{stage}{"-Q"+str(q)+"-"+a if a else ""}.log').open('x') as log:
      child=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
      write(out/'status.json',{'status':'RUNNING','stage':stage,'arm':a,'repeat':q,
          'pipeline_pid':os.getpid(),'worker_pid':child.pid,'command':cmd,'updated_unix':time.time()})
      code=child.wait()
    if code:raise RuntimeError(f'{stage} {a}/{q} exited {code}')
  write(out/'status.json',{'status':'SENSITIVITY_COMPLETE','completed_unix':time.time()})


def factorial_summarise(out):
  plans = [bind(out/c)[0] for c in ('noise_only', 'scale_only')]
  assert all(load(out/c/'status.json')['status']=='SENSITIVITY_COMPLETE'
             for c in ('noise_only','scale_only'))
  assert plans[0]['primary_block']==plans[1]['primary_block']
  assert plans[0]['joint_reference']==plans[1]['joint_reference']
  roots = {'baseline':Path(plans[0]['primary_block']), 'noise_only':out/'noise_only',
           'scale_only':out/'scale_only', 'noise_scale':Path(plans[0]['joint_reference'])}
  assert load(roots['noise_scale']/'status.json')['status']=='SENSITIVITY_COMPLETE'
  cells = {}; hashes = {}; training = []
  for condition, root in roots.items():
    for arm in 'CD':
      errors = []
      for q in (1,2):
        folder = root/'CAEQ'/f'Q{q}'/arm
        path = folder/'benchmark_all_max_concentration_errors.json'; d = load(path)
        assert d['norm']=='max' and len(d['predicted'])==144
        # Official JSON stores the declared max-normalised predictions.
        e = np.abs(np.asarray(d['predicted'])-np.asarray(d['true']))
        np.testing.assert_allclose(e.mean(),d['total']['abserror']['mean'],atol=1e-12,rtol=0)
        for i,m in enumerate(mi.METABOLITES):
          np.testing.assert_allclose(e[:,i].mean(),d[m]['abserror']['mean'],atol=1e-12,rtol=0)
        errors.append(e); hashes[str(path)] = sha(path)
        done = load(folder/'completion.json')
        training.append({'condition':condition,'arm':arm,'repeat':q,
            **{k:done[k] for k in ('seed','shuffle_seed','epochs_completed',
                'actual_restored_epoch','stop_reason','train_scores','validation_scores')}})
      cells[condition,arm] = np.stack(errors).mean(axis=(0,1))
  rows = []; contrasts = []
  for metric,index in [('5met',None)]+list(zip(mi.METABOLITES,range(5))):
    for arm in 'CD':
      values = {c:float(cells[c,arm].mean() if index is None else cells[c,arm][index]) for c in roots}
      b,n,s,j = [values[c] for c in roots]
      rows.append({'arm':arm,'metric':metric,**values,'noise_minus_baseline':n-b,
          'scale_minus_baseline':s-b,'joint_minus_baseline':j-b,'interaction':j-n-s+b})
    contrasts.append({'metric':metric,**{c:float((cells[c,'D']-cells[c,'C']).mean()
        if index is None else (cells[c,'D']-cells[c,'C'])[index]) for c in roots}})
  for name, data in [('four_cell_comparison.csv',rows),('D_minus_C_by_condition.csv',contrasts)]:
    with (out/name).open('x',newline='') as f:
      writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
  write(out/'training_audit.json',training)
  new_fits = (4*len(load(out/'factorial_plan.json')['run_conditions'])
              if (out/'factorial_plan.json').exists() else 8)
  write(out/'completion.json',{'status':'FACTORIAL_COMPLETE','rows':rows,'D_minus_C':contrasts,
      'prediction_files_sha256':hashes,'new_fits':new_fits,'reused_fits':16-new_fits,
      'replication_unit':f'{roots["baseline"].name} with 2 nested Q; descriptive only, no independent-seed SD/CI or new tests',
      'headline':'official max-normalised 5-met MAE; all five metabolites retained',
      'scale_definition':'entire legacy preprocessing bundle; matched measured evaluation remains fixed'})


def run_factorial(out):
  queue = load(out/'factorial_plan.json') if (out/'factorial_plan.json').exists() else {}
  for path,digest in queue.get('bound_sha256',{}).items(): assert sha(path)==digest
  for condition in queue.get('run_conditions',('noise_only','scale_only')):
    write(out/'status.json',{'status':'RUNNING','condition':condition,'pipeline_pid':os.getpid(),
                            'updated_unix':time.time()})
    run(out/condition)
  factorial_summarise(out)
  write(out/'status.json',{'status':'FACTORIAL_COMPLETE','completed_unix':time.time()})


def study_summarise(out):
  plan = load(out/'study_plan.json')
  for path,digest in plan['bound_sha256'].items(): assert sha(path)==digest
  blocks = []; training = []; hashes = {}; reference = None
  for block_id,folder in plan['factorial_blocks'].items():
    folder = Path(folder); done = load(folder/'completion.json')
    assert load(folder/'status.json')['status']==done['status']=='FACTORIAL_COMPLETE'
    condition_plan=load(folder/'noise_only'/'plan.json')
    assert Path(condition_plan['primary_block']).name==block_id
    roots={'baseline':Path(condition_plan['primary_block']),'noise_only':folder/'noise_only',
           'scale_only':folder/'scale_only','noise_scale':Path(condition_plan['joint_reference'])}
    if block_id in plan['run_blocks']:
      for condition in ('noise_only','scale_only','noise_scale'): bind(roots[condition])
    scored={}
    for path,digest in done['prediction_files_sha256'].items():
      assert sha(path)==digest
      d = load(path); predicted=np.asarray(d['predicted']); true=np.asarray(d['true'])
      assert d['norm']=='max' and predicted.shape==true.shape==(144,5)
      if reference is None: reference=true
      np.testing.assert_array_equal(true,reference)
      error=np.abs(predicted-true)
      np.testing.assert_allclose(error.mean(),d['total']['abserror']['mean'],rtol=0,atol=1e-12)
      for i,m in enumerate(mi.METABOLITES):
        np.testing.assert_allclose(error[:,i].mean(),d[m]['abserror']['mean'],rtol=0,atol=1e-12)
      model_folder=Path(path).parent; model_done=load(model_folder/'completion.json')
      assert sha(model_folder/'model.keras')==model_done['model_sha256']
      scored[path]=np.r_[error.mean(),error.mean(axis=0)]
      hashes[path]=digest
    for row in done['rows']:
      i=['5met',*mi.METABOLITES].index(row['metric']); a=row['arm']
      values=[]
      for condition,root in roots.items():
        value=float(np.mean([scored[str(root/'CAEQ'/f'Q{q}'/a/
            'benchmark_all_max_concentration_errors.json')][i] for q in (1,2)]))
        np.testing.assert_allclose(row[condition],value,rtol=0,atol=1e-12)
        values.append(value)
      b,n,s,j=values
      for key,value in zip(('noise_minus_baseline','scale_minus_baseline','joint_minus_baseline','interaction'),
                           (n-b,s-b,j-b,j-n-s+b)):
        np.testing.assert_allclose(row[key],value,rtol=0,atol=1e-12)
    for row in done['D_minus_C']:
      for condition in roots:
        value=next(r[condition] for r in done['rows'] if r['arm']=='D' and r['metric']==row['metric'])-next(
            r[condition] for r in done['rows'] if r['arm']=='C' and r['metric']==row['metric'])
        np.testing.assert_allclose(row[condition],value,rtol=0,atol=1e-12)
    blocks.append(done)
    training += [{'block':block_id,**row} for row in load(folder/'training_audit.json')]
  assert len(blocks)==3 and len(hashes)==48
  rows=[]; contrasts=[]
  for arm in 'CD':
    for metric in ['5met',*mi.METABOLITES]:
      matched=[next(r for r in b['rows'] if r['arm']==arm and r['metric']==metric) for b in blocks]
      for name in ('baseline','noise_only','scale_only','noise_scale','noise_minus_baseline',
                   'scale_minus_baseline','joint_minus_baseline','interaction'):
        values=np.array([r[name] for r in matched])
        rows.append({'arm':arm,'metric':metric,'quantity':name,
            'mean':float(values.mean()),'sample_SD':float(values.std(ddof=1)),
            **{bid:float(v) for bid,v in zip(plan['factorial_blocks'],values)}})
  for metric in ['5met',*mi.METABOLITES]:
    matched=[next(r for r in b['D_minus_C'] if r['metric']==metric) for b in blocks]
    for condition in ('baseline','noise_only','scale_only','noise_scale'):
      values=np.array([r[condition] for r in matched])
      contrasts.append({'metric':metric,'condition':condition,'mean':float(values.mean()),
          'sample_SD':float(values.std(ddof=1)),
          **{bid:float(v) for bid,v in zip(plan['factorial_blocks'],values)}})
  for name,data in [('three_block_comparison.csv',rows),('three_block_D_minus_C.csv',contrasts)]:
    with (out/name).open('x',newline='') as f:
      writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
  write(out/'training_audit.json',training)
  write(out/'completion.json',{'status':'THREE_BLOCK_FACTORIAL_COMPLETE','rows':rows,'D_minus_C':contrasts,
      'official_prediction_files_sha256':hashes,'new_fits_this_extension':24,'total_four_cell_models':48,
      'replication_unit':'3 training blocks; average 2 nested Q before block mean/sampleSD(ddof=1)',
      'limits':'same source population and measured benchmark; no preparation-independence claim or new p-value',
      'headline':'official max-normalised 5-met MAE; all five targets retained'})


def run_study(out):
  plan=load(out/'study_plan.json')
  for path,digest in plan['bound_sha256'].items(): assert sha(path)==digest
  for block_id in plan['run_blocks']:
    write(out/'status.json',{'status':'RUNNING','block':block_id,'pipeline_pid':os.getpid(),
                            'updated_unix':time.time()})
    run_factorial(Path(plan['factorial_blocks'][block_id]))
  study_summarise(out)
  write(out/'status.json',{'status':'THREE_BLOCK_FACTORIAL_COMPLETE','completed_unix':time.time()})


if __name__=='__main__':
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--stage',required=True,choices=['freeze','run','build','verify','fit','evaluate','summarise',
                                               'run-factorial','factorial-summarise','run-study','study-summarise'])
  p.add_argument('--output',required=True,type=Path)
  p.add_argument('--primary-block',type=Path,default=ROOT/'outputs/cycle_gan_run/matched_five_arm_20261006/block01')
  p.add_argument('--condition',choices=['baseline','noise_only','scale_only','noise_scale'],default='noise_scale')
  p.add_argument('--anchor-check',type=Path)
  p.add_argument('--joint-reference',type=Path)
  p.add_argument('--arm',choices=['C','D']);p.add_argument('--repeat',type=int,choices=[1,2])
  args=p.parse_args();out=args.output.resolve()
  try:
    if args.stage=='freeze':freeze(out,args.primary_block.resolve(),args.condition,args.anchor_check,args.joint_reference)
    elif args.stage=='fit':fit(out,args.arm,args.repeat)
    else:globals()[args.stage.replace('-','_')](out)
  except Exception:
    if out.exists():
      failure={'status':'FAILED','stage':args.stage,'traceback':traceback.format_exc(),'unix':time.time()}
      write(out/f'failure_{args.stage}.json',failure)
      write(out/'status.json',failure)
    raise
