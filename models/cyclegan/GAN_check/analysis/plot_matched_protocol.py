#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Vector diagram of verified primary data roles and construction/scale/mask order."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[4]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args(); out = args.output.resolve()
assert not out.exists() and out.is_relative_to((ROOT/'outputs').resolve())
out.mkdir(parents=True)
core = ROOT/'outputs/cycle_gan_run/matched_fullband_mrsnet_20261014_v1'
check = json.loads((core/'three_block_summary.json').read_text())
assert check['status'] == 'PASS'
assert check['normalisation'] == 'full exported-band complex OFF maximum; B/E mask after scaling'
assert check['training_blocks'] == 3 and check['models'] == 30
blocks = [json.loads((core/b/'launch.json').read_text()) for b in ('block01','block02','block03')]
sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
contract = {
    'claim':'Construction precedes full-band complex-OFF scaling and the downstream input restriction; measured evaluation remains separate.',
    'panels':{'a':'methodological bridge: source data roles','b':'anchor definition: matched construction, scale, and quantifier input'},
    'location':'main Methods; historical CycleGAN architecture diagram stays in historical appendix',
    'not_a_result_figure':True,
    'source_sha256':{str(core/b/'launch.json'):sha(core/b/'launch.json') for b in ('block01','block02','block03')},
    'core_check_sha256':sha(core/'three_block_summary.json'),
    'primary_only':'The separately launched historical-preprocessing sensitivity is not shown as a primary arm.',
}
(out/'figure_contract.json').write_text(json.dumps(contract,indent=2)+'\n')
spec=importlib.util.spec_from_file_location('figure_style',Path(__file__).resolve().with_name("figure_style.py"))
style=importlib.util.module_from_spec(spec);spec.loader.exec_module(style)
style.apply_figure_style(sizes=(8,7,6),font='DejaVu Sans')
plt.rcParams['svg.fonttype']='none'
fig=plt.figure(figsize=(183/25.4,159/25.4))
ax=fig.add_axes([.02,.02,.96,.96]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
texts=[]; boxes=[]
def text(x,y,value,role='base',**kwargs):
  t=ax.text(x,y,value,fontsize=8 if role=='base' else 7,ha='center',va='center',**kwargs)
  texts.append(t);return t
def box(x,y,w,h,value,color='#F5F5F5'):
  patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=0.01',
                      edgecolor='#666666',facecolor=color,linewidth=.7)
  ax.add_patch(patch);t=text(x+w/2,y+h/2,value);boxes.append((patch,t));return patch
def arrow(start,end):
  ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=8,linewidth=.7,color='#555555'))

text(.005,.975,'a',fontweight='bold',ha='left') if False else None
texts.append(ax.text(.005,.972,'a',fontsize=10,fontweight='bold',ha='left',va='center'))
text(.515,.972,'Training sources and measured evaluation')
box(.025,.812,.29,.115,'Labelled simulations\n10,000 OFF/ON pairs\n8,000 train / 2,000 validation', '#F1F1F1')
box(.355,.812,.29,.115,'Unlabelled donors\n636 OFF files\nUnpaired training / validation', '#EAF2F8')
box(.685,.812,.29,.115,'Measured phantom benchmark\n144 acquisitions / 14 series\nEvaluation of fitted CAEQs', '#FFF3E5')
text(.17,.772,'Inputs + clean targets + labels','small')
text(.5,.772,'Paste texture / unpaired GAN','small')
text(.83,.772,'Same scale + condition-specific mask','small')
ax.plot([.02,.98],[.735,.735],color='#BBBBBB',lw=.6)
texts.append(ax.text(.005,.705,'b',fontsize=10,fontweight='bold',ha='left',va='center'))
text(.515,.705,'Construction precedes scaling and input restriction')
text(.18,.653,'Build the full OFF/ON pair')
text(.50,.653,'One positive OFF scale')
text(.83,.653,'CAEQ input')
centres=(.542,.353,.164)
labels=('SIM\nCached noisy OFF/ON',
        'Empirical paste\nShared donor texture in ROI\nDonor deviation outside ROI',
        'CycleGAN\nSame ROI texture as paste\nG50 output outside ROI')
fills=('#F1F1F1','#EAF2F8','#FFF3E5')
for y,label,fill in zip(centres,labels,fills):
  box(.025,y-.055,.31,.11,label,fill)
  box(.395,y-.045,.21,.09,'Max complex OFF\nover full band\nShared by all channels')
  arrow((.343,y),(.387,y))
for y,label in ((.586,'NS–RS\nFull-spectrum input'),
                (.498,'NS–RS–$I^{R}$\nROI-only input'),
                (.397,'NP–RSH\nFull-spectrum input'),
                (.309,'NP–RSH–$I^{R}$\nROI-only input'),
                (.164,'NG–RSH\nFull-spectrum input')):
  box(.685,y-.034,.29,.068,label)
for y in centres[:2]:
  ax.plot([.614,.646,.646],[y,y,y+.044],color='#555555',lw=.7)
  ax.plot([.646,.646],[y,y-.044],color='#555555',lw=.7)
  arrow((.646,y+.044),(.677,y+.044));arrow((.646,y-.044),(.677,y-.044))
arrow((.614,.164),(.677,.164))
text(.5,.060,'ROI-only inputs zero all bins outside the protected windows.','small')
text(.5,.026,'All matched conditions retain the same noisy ON; measured spectra are not augmented.','small')
fig.canvas.draw();renderer=fig.canvas.get_renderer()
overlaps=[]
for i,t in enumerate(texts):
  bbox=t.get_window_extent(renderer)
  assert fig.bbox.contains(bbox.x0,bbox.y0) and fig.bbox.contains(bbox.x1,bbox.y1),t.get_text()
  for u in texts[i+1:]:
    if bbox.overlaps(u.get_window_extent(renderer)):overlaps.append((t.get_text(),u.get_text()))
assert not overlaps,overlaps
for patch,t in boxes:
  a=patch.get_window_extent(renderer);b=t.get_window_extent(renderer)
  assert a.contains(b.x0,b.y0) and a.contains(b.x1,b.y1),t.get_text()
for ext in ('pdf','svg','png'):
  fig.savefig(out/f'matched_protocol.{ext}',dpi=200)
plt.close(fig)
(out/'render_receipt.json').write_text(json.dumps({'status':'RENDERED_GEOMETRY_PASS_VISUAL_REVIEW_PENDING',
    'script_sha256':sha(Path(__file__)),'text_overlap_count':0,'all_text_inside_boxes':True,
    'output_sha256':{p.name:sha(p) for p in out.glob('matched_protocol.*')}},indent=2)+'\n')
