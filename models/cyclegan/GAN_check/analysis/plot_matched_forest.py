#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Plot frozen paired effects; do not rerun inference or add CFM comparisons."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
ORDER = ('C-A', 'B-A', 'E-B', 'C-E', 'D-C')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--source', type=Path, default=ROOT/'outputs/analysis/matched_fullband_t5_bootstrap_20261016/v2')
  parser.add_argument('--outdir', type=Path, required=True)
  parser.add_argument('--presentation', choices=('forest', 'benefit'), default='forest')
  args = parser.parse_args()
  assert not args.outdir.exists()
  assert args.outdir.resolve().is_relative_to((ROOT/'outputs').resolve())
  source = args.source
  assert json.loads((source/'independent_verification.json').read_text())['status'] == 'PASS'
  plan = json.loads((source/'plan.json').read_text())
  assert plan['contrasts'] == list(ORDER)
  assert plan['interval']['resamples'] == 10000
  args.outdir.mkdir(parents=True)
  contrasts = {r['contrast']: r for r in csv.DictReader((source/'paired_contrasts_with_CI.csv').open()) if r['endpoint'] == '5met'}
  interaction = next(r for r in csv.DictReader((source/'interaction_with_CI.csv').open()) if r['endpoint'] == '5met')
  assert set(contrasts) == set(ORDER)
  rows = []
  for contrast in ORDER:
    r = contrasts[contrast]
    rows.append(dict(contrast=contrast, label=contrast.replace('-', ' − '),
                     estimate=float(r['series_weighted_difference']),
                     lower=float(r['joint_series_block_bootstrap_CI95_lower']),
                     upper=float(r['joint_series_block_bootstrap_CI95_upper']),
                     analysis='prespecified', p_unadjusted=r['exact_one_sided_wilcoxon_p_unadjusted']))
  rows.append(dict(contrast=interaction['formula'], label='Interaction (descriptive)',
                   estimate=float(interaction['series_weighted_interaction']),
                   lower=float(interaction['joint_series_block_bootstrap_CI95_lower']),
                   upper=float(interaction['joint_series_block_bootstrap_CI95_upper']),
                   analysis='descriptive interaction', p_unadjusted=''))
  assert all(r['lower'] <= r['estimate'] <= r['upper'] for r in rows)
  with (args.outdir/'matched_paired_forest_source.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
  spec = importlib.util.spec_from_file_location('figure_style', Path(__file__).resolve().with_name("figure_style.py"))
  style = importlib.util.module_from_spec(spec); spec.loader.exec_module(style)
  style.apply_figure_style(sizes=(10, 9, 8), font='DejaVu Sans')
  plt.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'savefig.bbox': None})
  if args.presentation == 'benefit':
    style.apply_figure_style(sizes=(12, 11, 10), font='DejaVu Sans')
    fig, ax = plt.subplots(figsize=(7.8, 3.85))
    fig.subplots_adjust(left=.32, right=.76, bottom=.29, top=.84)
    labels = ['NP–RSH vs NS–RS',
              'NS–RS–$I^{R}$ vs NS–RS',
              'NP–RSH–$I^{R}$ vs NS–RS–$I^{R}$',
              'NP–RSH–$I^{R}$ vs NP–RSH',
              'NG–RSH vs NP–RSH']
    yy = np.arange(4, -1, -1)
    display_rows = []
    ax.axvline(0, color='#777777', lw=.8, zorder=1)
    for i, (y, row) in enumerate(zip(yy, rows[:5])):
      # Improvement is reference MAE minus candidate MAE. Reverse E/C only
      # to show the scientifically intended ROI restriction, not a new test.
      sign = 1 if row['contrast'] == 'C-E' else -1
      estimate = sign * row['estimate']
      low, high = sorted([sign * row['lower'], sign * row['upper']])
      resolved = low > 0
      color = '#2166AC' if resolved else '#B8BEC4'
      ax.barh(y, estimate, height=.42, color=color, edgecolor='none', zorder=2)
      ax.errorbar(estimate, y, xerr=[[estimate-low], [high-estimate]],
                  fmt='none', ecolor='#35424C', elinewidth=1.1, capsize=3, zorder=3)
      ax.text(1.20, y, 'Clear reduction' if resolved else 'Reduction uncertain',
              transform=ax.get_yaxis_transform(), ha='center', va='center',
              fontsize=11, color='#2166AC' if resolved else '#525960', clip_on=False)
      display_rows.append(dict(source_contrast=row['contrast'], comparison=labels[i].replace('\n', ' '),
                               mae_reduction=estimate, ci_lower=low, ci_upper=high,
                               conclusion='Clear reduction' if resolved else 'Reduction uncertain'))
    ax.set_yticks(yy, labels, fontsize=12)
    ax.tick_params(axis='y', length=0, pad=9)
    ax.spines['left'].set_visible(False)
    ax.set_ylim(-.55, 4.55)
    ax.set_xlim(-.013, .044)
    ax.set_xticks([0,.02,.04], ['0', '0.02', '0.04'])
    ax.grid(axis='x', color='#ededed', lw=.6)
    ax.set_axisbelow(True)
    ax.set_xlabel('MAE reduction (higher = better)', labelpad=7)
    fig.text(.02, .93, 'Comparison', fontsize=12, va='center')
    fig.text(.849, .93, 'Conclusion', fontsize=12, ha='center', va='center')
    fig.text(.32, .07, 'Interaction (descriptive): uncertain', fontsize=11,
             ha='left', va='center', color='#525960')
    (args.outdir/'benefit_display.json').write_text(json.dumps({
        'rows':display_rows,
        'classification_rule':'Clear reduction iff the frozen two-sided joint-bootstrap 95% interval for the oriented reduction lies entirely above zero; otherwise reduction uncertain. Not a claim of equivalence or multiplicity-adjusted significance.',
        'interaction':'original difference-in-differences; interval crosses zero; not plotted on the reduction axis',
        'p_values':'preserved in canonical source CSV; not used for display categories',
    }, indent=2)+'\n')
  else:
    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    fig.subplots_adjust(left=.30, right=.78, bottom=.23, top=.85)
    yy = np.array([5.6, 4.6, 3.6, 2.6, 1.6, .15])
    ax.axvline(0, color='#666666', ls='--', lw=.8, zorder=1)
    ax.axhline(.88, color='#c9c9c9', lw=.6)
    for y, row in zip(yy, rows):
      descriptive = row['analysis'] != 'prespecified'
      ax.errorbar(row['estimate'], y,
                  xerr=[[row['estimate']-row['lower']], [row['upper']-row['estimate']]],
                  fmt='D' if descriptive else 'o', color='#666666' if descriptive else '#2166AC',
                  markerfacecolor='white' if descriptive else '#2166AC',
                  markersize=5, capsize=3, elinewidth=1.3, markeredgewidth=1.1, zorder=3)
    # The original directional test asks whether the first arm has lower MAE.
    # Its p value is independent of whether the two-sided joint-bootstrap CI crosses zero.
    ax.text(1.22, 1.035, 'One-sided $p$\n(unadjusted)', transform=ax.transAxes,
            fontsize=9, va='bottom', ha='center', clip_on=False)
    for y, row in zip(yy, rows):
      value = f"{float(row['p_unadjusted']):.6f}" if row['p_unadjusted'] else '—'
      ax.text(1.22, y, value, transform=ax.get_yaxis_transform(),
              fontsize=9, va='center', ha='center', clip_on=False)
    ax.set_yticks(yy, [r['label'] for r in rows], fontsize=10)
    ax.tick_params(axis='y', length=0, pad=9)
    ax.set_ylim(-.45, 6.25)
    ax.set_xlim(-.044, .029)
    ticks=[-.04,-.02,0,.02]
    ax.set_xticks(ticks, ['−0.04', '−0.02', '0', '+0.02'])
    ax.set_xlabel('Paired difference in 5-met MAE (first − second)', labelpad=7)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', color='#ededed', linewidth=.6)
    ax.set_axisbelow(True)
    # Negative values favour the first arm for simple contrasts only; interaction has its own interpretation.
    ax.text(0, -.24, 'Negative contrasts: lower error in the first arm', transform=ax.transAxes,
            fontsize=9, va='top', ha='left')
  fig.canvas.draw(); renderer = fig.canvas.get_renderer()
  texts=[t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
  outside=[]; overlaps=[]
  for i,t in enumerate(texts):
    bb=t.get_window_extent(renderer)
    if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > fig.bbox.width or bb.y1 > fig.bbox.height: outside.append(t.get_text())
    for u in texts[i+1:]:
      if bb.overlaps(u.get_window_extent(renderer)): overlaps.append((t.get_text(),u.get_text()))
  assert not outside, outside
  assert not overlaps, overlaps
  for ext in ('pdf','svg','png'):
    fig.savefig(args.outdir/f'matched_paired_forest.{ext}', dpi=300)
  plt.close(fig)
  sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
  contract={
      'claim': 'Paired effects and uncertainty complement absolute matched performance.',
      'panel_role': 'paired effect-size estimation on 14 experimental series and 3 training blocks',
      'rows': rows, 'F_comparisons_included': False,
      'interaction_separated_and_descriptive': True,
      'presentation': args.presentation,
      'p_column': 'not displayed; original p values preserved in source CSV' if args.presentation == 'benefit' else 'Unadjusted exact one-sided Wilcoxon p; first arm lower MAE; 14 series after block averaging; interaction not tested',
      'interval': plan['interval'], 'point_estimate': plan['point_estimates']['primary'],
      'source_sha256': {str(source/n):sha(source/n) for n in ['plan.json','independent_verification.json','paired_contrasts_with_CI.csv','interaction_with_CI.csv']},
      'script_sha256': sha(Path(__file__)),
      'geometry': {'overlaps':overlaps,'outside':outside},
      'visual_review':'pending',
      'output_sha256':{p.name:sha(p) for p in args.outdir.glob('matched_paired_forest.*')},
  }
  (args.outdir/'figure_receipt.json').write_text(json.dumps(contract,indent=2)+'\n')
  print('Rendered six frozen effects; no F comparisons; geometry PASS.')


if __name__ == '__main__':
  main()
