# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Plot verified frozen-source spectra and probe sweeps; never select on outcomes."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'outputs/analysis/matched_followup_20261007/v1'
FIG=OUT/'figures'
spec=importlib.util.spec_from_file_location('figure_style',Path(__file__).resolve().with_name("figure_style.py"))
style=importlib.util.module_from_spec(spec);spec.loader.exec_module(style)
style.apply_figure_style(sizes=(8,7,6),font='DejaVu Sans')
plt.rcParams['svg.fonttype']='none'
rows=list(csv.DictReader(open(OUT/'fidelity_input_manifest.csv')))
read=lambda name:json.loads((OUT/name).read_text())
for name in ('statistics_independent_check.json','fidelity_independent_check.json','summary_independent_check.json'):
  assert read(name)['status']=='PASS'
assert (FIG/'figure_contract.json').exists()
names={'A':'Original SIM','C':'Paste','D':'CycleGAN'}
colors={'A':'#555555','C':'#0072B2','D':'#D55E00'}
line_styles={'A':'-','C':'--','D':':'}
windows=((3.95,3.65),(3.35,2.85),(2.55,1.8))

def export(fig,stem):
  fig.canvas.draw()
  # Inspect exported labels as well as a full-size raster preview.
  for ext in ('pdf','svg','png','tiff'):
    fig.savefig(FIG/f'{stem}.{ext}',dpi=600 if ext=='tiff' else 200)
  plt.close(fig)

def write_csv(name,data):
  with (FIG/name).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

chosen=[r for r in rows if r['block']=='block01' and r['construction']=='A' and r['target']=='GABA'
        and float(r['GABA'])==.1 and float(r['sigma'])==.01 and int(r['draw_slot'])==0]
assert len(chosen)==1
r=chosen[0];local=int(r['probe_row'])%360
with np.load(OUT/'block01_fidelity_pairs.npz') as d:
  spectra={a:d[a][local,0]/float(r['source_OFF_P_scale']) for a in 'ACD'}
ppm=np.linspace(4.5,1,2048)
fig,axes=plt.subplots(3,2,figsize=(183/25.4,158/25.4),layout='constrained')
source_data=[]
for channel,channel_name in enumerate(('Real OFF','Imaginary OFF')):
  for arm in 'ACD':
    for rowix in (0,1):
      axes[rowix,channel].plot(ppm,spectra[arm][channel],color=colors[arm],linestyle=line_styles[arm],label=names[arm],lw=.9)
    if arm!='A':axes[2,channel].plot(ppm,spectra[arm][channel]-spectra['A'][channel],color=colors[arm],linestyle=line_styles[arm],label=names[arm],lw=.9)
    source_data.extend({'identity':r['identity'],'construction':arm,'channel':channel_name,'ppm':float(x),'amplitude_common_original_P_scale':float(y)} for x,y in zip(ppm,spectra[arm][channel]))
  axes[0,channel].set_title(f'{channel_name}: full spectrum')
  axes[1,channel].set_title(f'{channel_name}: GABA window')
  axes[2,channel].set_title(f'{channel_name}: after − original')
  zoom=(ppm>=2.85)&(ppm<=3.35)
  zoom_values=np.concatenate([spectra[a][channel,zoom] for a in 'ACD'])
  padding=max(float(np.ptp(zoom_values))*.08,1e-6)
  axes[1,channel].set_ylim(zoom_values.min()-padding,zoom_values.max()+padding)
  for rowix in range(3):
    ax=axes[rowix,channel]
    for hi,lo in windows:ax.axvspan(lo,hi,color='#dddddd',alpha=.35,zorder=-5)
    ax.set_xlim(3.35,2.85) if rowix==1 else ax.set_xlim(4.5,1)
    ax.set_xlabel('Chemical shift (ppm)');ax.margins(y=.08)
    style.panel_letter(ax,chr(ord('a')+2*rowix+channel),dx=-.09,dy=1.06)
  axes[2,channel].axhline(0,color='#888888',lw=.5,zorder=-2)
axes[0,0].legend(loc='upper left',ncol=1)
axes[0,0].set_ylabel('Common-scale amplitude')
axes[1,0].set_ylabel('Common-scale amplitude')
axes[2,0].set_ylabel('Signed amplitude difference')
export(fig,'matched_spectra')
write_csv('matched_spectra_source.csv',source_data)
(FIG/'illustrative_identity.json').write_text(json.dumps(r,indent=2)+'\n')

with np.load(OUT/'probe_recovery_readouts.npz') as d:
  recovered=d['recovered_raw'];truth=d['truth_raw']
fig,axes=plt.subplots(2,3,figsize=(183/25.4,113/25.4),layout='constrained',sharex=True,sharey='row')
curve_data=[]
for si,sigma in enumerate((0.,.01,.025)):
  for arm in 'ACD':
    ys=[]
    for block in ('block01','block02','block03'):
      for slot in range(4):
        ix=[i for i,r in enumerate(rows) if r['block']==block and r['construction']==arm and r['target']=='GABA'
            and float(r['sigma'])==sigma and int(r['draw_slot'])==slot]
        ix=sorted(ix,key=lambda i:truth[i,1]);assert len(ix)==6
        x,y=truth[ix,1],recovered[ix,1];ys.append(y)
        axes[0,si].plot(x,y,color=colors[arm],lw=.4,alpha=.2)
        axes[1,si].plot(x,y-x,color=colors[arm],lw=.4,alpha=.2)
        curve_data.extend({'block':block,'slot':slot,'construction':arm,'sigma':sigma,'source_GABA_coefficient':float(a),'probe_GABA_coefficient':float(b)} for a,b in zip(x,y))
    average=np.mean(ys,axis=0)
    axes[0,si].plot(x,average,color=colors[arm],linestyle=line_styles[arm],lw=1.3,label=names[arm])
    axes[1,si].plot(x,average-x,color=colors[arm],linestyle=line_styles[arm],lw=1.3)
  axes[0,si].plot([0,.4],[0,.4],color='#aaaaaa',lw=.6,zorder=-2)
  axes[1,si].axhline(0,color='#aaaaaa',lw=.6,zorder=-2)
  axes[0,si].set_title(f'ADC noise σ = {sigma:g}')
  axes[1,si].set_xlabel('Source GABA coefficient')
  for ri in range(2):
    axes[ri,si].set_xlim(-.015,.42);axes[ri,si].margins(y=.08)
    style.panel_letter(axes[ri,si],chr(ord('a')+ri*3+si),dx=-.12,dy=1.06)
axes[0,0].set_ylabel('Probe GABA coefficient')
axes[1,0].set_ylabel('Probe − source coefficient')
axes[0,0].legend(loc='upper left')
export(fig,'matched_GABA_recovery')
write_csv('matched_GABA_recovery_source.csv',curve_data)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(FIG/'render_receipt.json').write_text(json.dumps({'script_sha256':sha(Path(__file__)),
    'selection_independent_of_outcome':True,'display_offsets':False,'spectral_display_scale':'original OFF protected-region complex magnitude; shared across every displayed construction',
    'GABA_sweep_curves_per_construction_per_sigma':12,'curve_unit':'block/draw; dependent synthetic diagnostics, not biological replicates',
    'output_sha256':{p.name:sha(p) for p in FIG.iterdir() if p.is_file() and p.name!='render_receipt.json'}},indent=2)+'\n')
