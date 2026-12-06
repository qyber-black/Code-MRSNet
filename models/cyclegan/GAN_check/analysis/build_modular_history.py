# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Build the modular historical catalogue and regional Figure 3; no model execution.

Memberships come from Phase-1 ROWS, audited figure inventories, and named run
records. Metrics are recomputed from official max-normalised errors, averaging
the five folds within each run before summarising independent run means.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import numpy as np

REPO = Path(__file__).resolve().parents[4]
METS = ("Cr", "GABA", "Gln", "Glu", "NAA")
AUDIT = REPO / "outputs/manuscript/historical_five_met_figures_20261007/v4/completed_sources_v2/numeric_audit.json"


def digest(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--paper-dir", type=Path, required=True)
  parser.add_argument("--outdir", type=Path, required=True)
  args = parser.parse_args()
  args.outdir.mkdir(parents=True, exist_ok=False)
  paper = args.paper_dir
  backup = args.outdir / "before"
  backup.mkdir()
  for name in ("main.tex", "supplementary.tex", "development_records.tex", "response.tex"):
    shutil.copy2(paper / name, backup / name)
  before_response = digest(paper / "response.tex")
  audit = json.loads(AUDIT.read_text())
  assert audit["status"] == "PASS_OFFICIAL_FIVE_TARGET_RECOMPUTATION"
  old_rows = {(int(r["run"]), int(r["fold"])): r for r in audit["fold_rows"]}
  core = json.loads((REPO / "outputs/manuscript/component_rewrite_20260913/numeric_provenance.json").read_text())
  local_root = Path(core["source_root"])
  rows = []

  def add(module, name, runs, roi, nonroi, on="SIM noisy", family="", reference="", note=""):
    assert runs and len(runs) == len(set(runs))
    assert tuple(sorted(runs)) not in {tuple(sorted(x["runs"])) for x in rows}, name
    rows.append(dict(module=module, condition=name, runs=runs, roi=roi, nonroi=nonroi,
                     on=on, family=family, reference=reference, note=note))

  hp = r"SIM with $\mathrm{HP}_{33}$ texture"
  clean = "SIM clean"
  cyc = "CycleGAN"
  # Six source-defined regional component groups.
  add("Regional components", "Simulation reference", [93,94,95], "SIM noisy", "SIM noisy", family="Component", note="Original noisy-OFF reference; component arms use clean simulated OFF.")
  add("Regional components", "ROI texture only", [104,105,106], hp, clean, family="Component", reference="Simulation reference")
  add("Regional components", "Fixed mean only", [107,108,109], clean, "SIM with fixed donor-mean deviation", family="Component", reference="ROI texture only")
  add("Regional components", "Generator Non-ROI only", [110,111,112], clean, cyc, family="Component", reference="Generator with empirical texture")
  add("Regional components", "Texture with fixed mean", [87,96,97], hp, "SIM with fixed donor-mean deviation", family="Component", reference="ROI texture only")
  add("Regional components", "Generator with empirical texture", [84,98,99], hp, cyc, family="Component", reference="ROI texture only", note="Shared empirical-texture reference in both Figure 3 panels; counted once.")
  # Noise structure and the documented generic perturbation controls.
  add("ROI treatment", "RMS-matched white noise", [86,100,101], "SIM with white noise", cyc, family="Component", reference="Generator with empirical texture")
  add("ROI treatment", "PSD-matched coloured noise", [85,102,103], "SIM with phase-randomised donor PSD", cyc, family="Component", reference="Generator with empirical texture")
  add("ROI treatment", "ROI smoothing", [119,120,121], r"$x-0.5\,\mathrm{HP}_{9}(x)$", cyc, family="Component", reference="Generator Non-ROI only")
  add("ROI treatment", "ROI narrow attenuation", [122,123,124], "9-bin high-pass attenuation at half the ROI bins", cyc, family="Component", reference="Generator Non-ROI only")
  add("ROI treatment", "Full-band smoothing control", [113,114,115], "Smoothed SIM", "Smoothed SIM", family="Component", reference="Simulation reference", note="Standalone perturbation is not restricted to the ROI.")
  add("ROI treatment", "Full-band narrow-attenuation control", [116,117,118], "Attenuated SIM", "Attenuated SIM", family="Component", reference="Simulation reference", note="Standalone perturbation is not restricted to the ROI.")
  # Reused manual reference is recorded once, rather than once per pilot panel.
  for name, run in [("Manual ROI; hard edge",125),("Cosine taper 0.02 ppm",126),("Cosine taper 0.04 ppm",127),("Widened upper ROI",128),("Narrowed upper ROI",129),("Shifted upper ROI",130),("Automatic FWHM windows",134)]:
    add("ROI definition", name, [run], hp+"; varied mask", cyc+"; varied mask", family="ROI pilot", reference="Manual ROI; hard edge" if run!=125 else "", note="Generator retrained for automatic windows; other pilots change the export mask." if run==134 else "")
  # Different empirical constructions and learned Non-ROI sources.
  add("Non-ROI construction", "Historical simulation reference", [1], "SIM noisy", "SIM noisy", family="Early source", note="Single-run early baseline, distinct from the three-run component reference.")
  add("Non-ROI construction", "Empirical Paste", [135,136,137], hp, "SIM with per-donor deviation", family="Paste", reference="Historical simulation reference")
  add("Non-ROI construction", "Extrapolated-donor Paste", [141,143,144], hp, "SIM with extrapolated donor deviation", family="Paste", reference="Empirical Paste")
  add("Non-ROI construction", "Stronger donor extrapolation", [142], hp, "Extrapolation strength 1.0", family="Paste", reference="Empirical Paste")
  add("Non-ROI construction", "Paste-anchored CycleGAN; 50 epochs", [146,147], hp, "Paste with learned residual", family="Paste anchor", reference="Empirical Paste", note="The earlier 20-epoch run 145 is a separate condition.")
  add("Non-ROI construction", "Paste-anchored CycleGAN; 20 epochs", [145], hp, "Paste with learned residual", family="Paste anchor", reference="Paste-anchored CycleGAN; 50 epochs")
  add("Non-ROI construction", "Template-preconditioned CycleGAN", [131,132,133], hp, "CycleGAN trained on mean-corrected SIM", family="Template", reference="Generator with empirical texture")
  add("Non-ROI construction", "OFF-envelope substitution", [1005,1006,1007], "SIM high-pass with donor envelope", "SIM high-pass with donor envelope", family="Envelope", reference="Envelope-batch simulation")
  add("Non-ROI construction", "Nuisance/transport simulation reference", [1029,1030,1031], "SIM noisy", "SIM noisy", family="Nuisance / transport")
  add("Non-ROI construction", "Independent fitted nuisance", [1032,1033,1034], "Broadened, rotated, baseline-shifted SIM", "Same nuisance transform", family="Nuisance", reference="Nuisance/transport simulation reference")
  add("Non-ROI construction", "Joint fitted nuisance", [1035,1036,1037], "Jointly sampled nuisance transform", "Same nuisance transform", family="Nuisance", reference="Independent fitted nuisance")
  add("Non-ROI construction", "Residual-batch envelope control", [1053,1054,1055], "SIM with donor envelope", "SIM with donor envelope", family="CFM residual")
  add("Non-ROI construction", "Non-ROI donor residual", [1056,1057,1058], "Envelope control", "Envelope with projected donor residual", family="CFM residual", reference="Residual-batch envelope control")
  add("Non-ROI construction", "Non-ROI CFM residual", [1050,1051,1052], "Envelope control", "Envelope with generated residual", family="CFM residual", reference="Residual-batch envelope control")
  add("Non-ROI construction", "Upgraded-CFM batch control", [1063,1065,1067], "Envelope control", "Generated residual", family="CFM upgrade")
  add("Non-ROI construction", "Dose-matched upgraded CFM", [1068,1069,1070], "Envelope control", "Upgraded residual; dose multiplier 1.27", family="CFM upgrade", reference="Upgraded-CFM batch control")
  for name, run, ref in [("Local Paste screening",177,167),("Local Paste follow-up 1",183,166),("Local Paste follow-up 2",184,168),("Local Paste follow-up 3",185,169)]:
    add("Non-ROI construction", name, [run], hp, "CycleGAN; Paste at 3.65--3.35 ppm", family="Local replacement", reference=f"Source run {ref}", note=f"Corresponding source is run {ref}; downstream initialisation differs.")
  # Whole-spectrum and acquisition changes.
  add("Full-spectrum and OFF/ON", "Envelope-batch simulation", [1000], "SIM noisy", "SIM noisy", family="Envelope")
  add("Full-spectrum and OFF/ON", "OFF-envelope with OFF-only phase", [1001,1002,1003,1004], "Envelope and OFF phase", "Envelope and OFF phase", family="Envelope", reference="OFF-envelope substitution")
  add("Full-spectrum and OFF/ON", "Envelope with shared OFF/ON phase", [1008,1009,1010], "Envelope and shared phase", "Envelope and shared phase", on="Envelope; shared phase", family="Envelope", reference="OFF-envelope substitution")
  for name, run, strength in [("Full-spectrum CFM transport",1038,"0"),("Guided full-spectrum CFM transport",1039,"30")]:
    add("Full-spectrum and OFF/ON", name, [run], "Transported SIM", "Transported SIM", family="CFM transport", reference="Nuisance/transport simulation reference", note=f"Frozen-quantifier guidance strength {strength}; no ROI lock.")
  add("Full-spectrum and OFF/ON", "Full-spectrum donor residual", [1044,1046,1048], "Envelope with projected donor residual", "Same residual construction", family="CFM residual", reference="Residual-batch envelope control")
  add("Full-spectrum and OFF/ON", "Full-spectrum CFM residual", [1045,1047,1049], "Envelope with generated residual", "Same residual construction", family="CFM residual", reference="Residual-batch envelope control")
  add("Full-spectrum and OFF/ON", "Paired OFF/ON residual CFM", [1059,1060,1061], "Envelope with generated texture", "Envelope with generated texture", on="Envelope; CFM texture", family="CFM paired", reference="Non-ROI CFM residual")
  add("Full-spectrum and OFF/ON", "Correlated ON texture", [1071,1072,1073], "Envelope control", "Generated residual", on="Clean SIM; learned texture", family="CFM ON", reference="Upgraded-CFM batch control")
  # Training recipes change a generator; they are not new export geometries.
  for name, runs in [("Weak discriminator",[9,55,56]),("SN on; IN off",[148,149,150]),("SN on; IN on",[152,156,157]),("SN off; IN on",[151,158,159]),("SN off; IN off",[160,161,162]),("Forward adversarial loss off; strong D",[163,164,165]),("Reverse adversarial loss off; strong D",[166,167,168,169]),("Both adversarial losses off; weak D",[138]),("Forward adversarial loss off; weak D",[139]),("Reverse adversarial loss off; weak D",[140]),("Generator-first schedule; 5 epochs",[173,174,176]),("Generator-first schedule; 15 epochs",[170,171,172])]:
    add("Training and context", name, runs, hp, cyc, family="Generator training", note="SN: spectral normalisation; IN: InstanceNorm." if name.startswith("SN") else "")
  for name,runs in [("Paste; mixed donor pool",[186,189,192]),("Paste; MEGA-PRESS donor pool",[187,190,193]),("Paste; PRESS donor pool",[188,191,194])]:
    add("Training and context", name, runs, hp, "SIM with per-donor deviation", family="Donor pool", reference="Paste; mixed donor pool" if "mixed" not in name else "")
  for name,runs in [("1:1 MEGA-PRESS domain balance",[195,197,199]),("1:1 mixed domain balance",[196,198,200])]:
    add("Training and context", name, runs, hp, cyc, family="Domain balance", reference="Reverse adversarial loss off; strong D")
  add("Training and context", "50 generator epochs; 1:1 balance", [201], hp, cyc, family="Epoch pilot", reference="Source run 195", note="Run 195 is the corresponding 500-epoch seed and is included in the MEGA-PRESS 1:1 group.")
  add("Training and context", "Mixture-batch CycleGAN control", [214,216,218], hp, cyc, family="Row mixture")
  add("Training and context", "Three-source row mixture", [215,217,219], "Source-specific ROI", "CycleGAN / envelope / joint nuisance", family="Row mixture", reference="Mixture-batch CycleGAN control")

  # Validate/reuse official predictions. Additional historical rows are read-only.
  run_values, hashes, truth_ref = {}, {}, None
  for run in sorted({r for row in rows for r in row["runs"]}):
    folds=[]
    for fold in range(5):
      old = old_rows.get((run,fold))
      path = Path(old["file"]) if old else local_root / f"KFold_5-{run}/fold-{fold}/benchmark_all_max_concentration_errors.json"
      data = json.loads(path.read_text())
      assert data["norm"] == "max", path
      pred,truth = np.asarray(data["predicted"]),np.asarray(data["true"])
      assert pred.shape == truth.shape == (144,5) and np.isfinite(pred).all()
      if truth_ref is None: truth_ref=truth
      np.testing.assert_array_equal(truth,truth_ref)
      e=np.abs(pred-truth)
      vals={m:float(e[:,i].mean()) for i,m in enumerate(METS)}
      vals["five_met"]=float(e.mean())
      for m in METS: np.testing.assert_allclose(vals[m],data[m]["abserror"]["mean"],rtol=0,atol=1e-12)
      np.testing.assert_allclose(vals["five_met"],data["total"]["abserror"]["mean"],rtol=0,atol=1e-12)
      folds.append(vals);hashes[str(path)]=digest(path)
    run_values[run]={k:float(np.mean([f[k] for f in folds])) for k in (*METS,"five_met")}
  for i,row in enumerate(rows,1):
    row["id"]=f"H{i:02d}"
    row["n"]=len(row["runs"])
    row["means"]={k:float(np.mean([run_values[r][k] for r in row["runs"]])) for k in (*METS,"five_met")}
    row["run_sd"]={k:float(np.std([run_values[r][k] for r in row["runs"]],ddof=1)) if row["n"]>1 else None for k in (*METS,"five_met")}
  # Explicitly verify the eight previous table groups remain numerically unchanged.
  for group in (*audit["component_groups"].values(),*audit["texture_groups"].values()):
    row=next(x for x in rows if sorted(x["runs"])==sorted(group["runs"]))
    np.testing.assert_allclose(row["means"]["five_met"],group["mean"],rtol=0,atol=1e-12)
    np.testing.assert_allclose(row["run_sd"]["five_met"],group["sample_sd"],rtol=0,atol=1e-12)

  (args.outdir/"historical_conditions.json").write_text(json.dumps(rows,indent=2)+"\n")
  with (args.outdir/"historical_conditions.csv").open("w",newline="") as f:
    fields=["id","module","condition","roi","nonroi","on","family","reference","runs","n","five_met_mean","five_met_run_sd",*METS,"note"]
    w=csv.DictWriter(f,fields);w.writeheader()
    for row in rows:
      w.writerow({**{k:row[k] for k in fields if k in row},"runs":"/".join(map(str,row["runs"])),"five_met_mean":row["means"]["five_met"],"five_met_run_sd":row["run_sd"]["five_met"],**{m:row["means"][m] for m in METS}})

  # A landscape longtable keeps one catalogue, repeated headers and readable text.
  def esc(s):
    return s.replace("&",r"\&").replace("_",r"\_").replace("%",r"\%")
  header=r"Module & Condition & ROI treatment & Non-ROI treatment & ON & Comparison family / reference & $n$ & 5-met mean & Run SD & Cr & GABA & Gln & Glu & NAA\\\midrule"
  table=[r"% Generated by build_modular_history.py; values from official five-target max errors.",r"\begin{landscape}",r"\begingroup\fontsize{7.5}{9}\selectfont",r"\setlength{\tabcolsep}{2pt}",r"\renewcommand{\arraystretch}{1.14}",r"\setlength{\LTcapwidth}{\linewidth}",r"\begin{longtable}{@{}p{1.25cm}p{2.8cm}p{2.4cm}p{2.6cm}p{1.3cm}p{3.0cm}r*{7}{r}@{}}",r"\caption{Historical experiments grouped by the part of the construction or training procedure varied. Each row is one recorded condition, with its run IDs below the condition name. Means average the five fitted folds within each run and then average the run means. Run SD is the sample SD across those run means; a dash denotes one run. All errors use five targets and official max normalisation on the same 144-acquisition benchmark. Comparison families organise the records and do not assert matched training seeds across families.}\label{tab:supp-historical-component}\\",r"\toprule",header,r"\endfirsthead",r"\multicolumn{14}{l}{\textit{Table \thetable\ continued}}\\\toprule",header,r"\endhead",r"\midrule\multicolumn{14}{r}{\textit{Continued on next page}}\\\endfoot",r"\bottomrule\endlastfoot"]
  previous=None
  for row in rows:
    if previous!=row["module"]:
      if previous: table.append(r"\midrule")
      previous=row["module"]
    runs=", ".join(str(r) for r in row["runs"])
    name=esc(row["condition"])+r"\newline{\fontsize{6.5}{8}\selectfont "+row["id"]+"; runs "+runs+"}"
    ref=esc(row["family"])+(r"\newline vs. "+esc(row["reference"]) if row["reference"] else "")
    cells=[esc(row["module"]),name,row["roi"],esc(row["nonroi"]),esc(row["on"]),ref,str(row["n"]),f'{row["means"]["five_met"]:.4f}',f'{row["run_sd"]["five_met"]:.4f}' if row["n"]>1 else "--",*[f'{row["means"][m]:.4f}' for m in METS]]
    table.append(" & ".join(cells)+r"\\[2pt]")
  table.extend([r"\end{longtable}",r"\endgroup",r"\end{landscape}"])
  table_text="\n".join(table)+"\n"
  (args.outdir/"historical_experiments.tex").write_text(table_text)

  # Publication figure: true per-run points, with separate controlled questions.
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.text import Text
  spec=importlib.util.spec_from_file_location("figure_style",Path(__file__).resolve().with_name("figure_style.py"))
  style=importlib.util.module_from_spec(spec);spec.loader.exec_module(style)
  style.apply_figure_style(font="DejaVu Sans",sizes=(13,12,11))
  plt.rcParams.update({"svg.fonttype":"none","pdf.fonttype":42})
  fig,axes=plt.subplots(1,2,figsize=(10.5,4.2))
  fig.subplots_adjust(left=.27,right=.985,bottom=.20,top=.76,wspace=.72)
  fig.text(.025,.94,"Regional component experiments",weight="bold",fontsize=16)
  panel_specs=[
      ("a", "Vary Non-ROI source", "ROI: SIM with donor HP$_{33}$ texture",[("SIM",[104,105,106],"#777777"),("Fixed donor mean",[87,96,97],"#C96144"),("CycleGAN",[84,98,99],"#5185C0")]),
      ("b", "Vary ROI treatment", "Non-ROI: fixed CycleGAN construction",[("No added texture",[110,111,112],"#777777"),("Donor HP$_{33}$ texture",[84,98,99],"#5185C0"),("RMS-matched white",[86,100,101],"#55966B"),("PSD-matched coloured",[85,102,103],"#8281B9")])]
  figure_rows=[]
  for ax,(letter,title,fixed,groups) in zip(axes,panel_specs):
    ax.set_title(letter+"   "+title,loc="left",weight="bold",pad=40)
    ax.text(0,1.08,fixed,transform=ax.transAxes,fontsize=11)
    for iy,(name,runs,color) in enumerate(groups):
      vals=np.array([run_values[r]["five_met"] for r in runs])
      ax.scatter(vals,iy+np.array([-.12,0,.12]),color=color,s=40,zorder=3)
      ax.plot([vals.mean()]*2,[iy-.25,iy+.25],color="#222222",lw=1.5,zorder=4)
      for run,value in zip(runs,vals):figure_rows.append(dict(panel=letter,condition=name,run=run,five_met=float(value)))
    ax.set(yticks=range(len(groups)),yticklabels=[g[0] for g in groups],ylim=(len(groups)-.5,-.5),xlim=(.115,.195),xticks=[.12,.14,.16,.18])
    ax.tick_params(axis="y",length=0,labelleft=True)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x",color="#e6e6e6",lw=.6,zorder=0)
    ax.set_xlabel("5-met MAE (lower is better)")
  # Different numbers of categories require independent category axes.
  axes[0].set_ylim(2.5,-.5)
  axes[1].set_ylim(3.5,-.5)
  fig.text(.27,.035,"Dots: three training-run means per condition. Black ticks: condition means.",fontsize=10.5)
  fig.canvas.draw()
  renderer=fig.canvas.get_renderer()
  visible=[];outside=[];collisions=[]
  for t in fig.findobj(Text):
    if not t.get_visible() or not t.get_text().strip():continue
    b=t.get_window_extent(renderer)
    if b.width<1 or b.height<1:continue
    if b.x0<0 or b.y0<0 or b.x1>fig.bbox.width or b.y1>fig.bbox.height:outside.append(t.get_text())
    visible.append((t.get_text(),b))
  from matplotlib.transforms import Bbox
  for i,(a,ba) in enumerate(visible):
    for b,bb in visible[i+1:]:
      overlap=Bbox.intersection(ba,bb)
      if overlap is not None and overlap.width>1 and overlap.height>1:collisions.append([a,b])
  qa=dict(outside=outside,collisions=collisions)
  (args.outdir/"figure3_qa.json").write_text(json.dumps(qa,indent=2))
  assert not outside and not collisions,qa
  fig_name="figure3_regional_components_20261026"
  for ext in ("pdf","svg","png"):fig.savefig(args.outdir/f"{fig_name}.{ext}",dpi=300)
  plt.close(fig)
  with (args.outdir/"figure3_source.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,["panel","condition","run","five_met"]);w.writeheader();w.writerows(figure_rows)

  # Assertions guard edits to the active manuscript only.
  main_path=paper/"main.tex";main_text=main_path.read_text()
  old=r"\includegraphics[width=\linewidth]{figure3_component_controls_5met_20261007.pdf}"
  assert main_text.count(old)==1
  main_text=main_text.replace(old,r"\includegraphics[width=\linewidth]{"+fig_name+".pdf}")
  old_caption=r"\caption{Historical component controls. The conditions switch ROI texture, a fixed Non-ROI template and sample-specific generator output. Points show run means, and error bars show sample SD across three downstream quantifier runs. All five metabolite errors for these conditions and the related texture controls are provided in Supplementary Table~S1.}"
  new_caption=r"\caption{Regional component experiments. (a) Non-ROI source varies while the ROI retains the same simulated signal with donor $\mathrm{HP}_{33}$ texture. (b) ROI treatment varies while the Non-ROI uses the fixed CycleGAN construction. Texture amplitude is 0.5; white noise is RMS-matched and coloured noise is donor-PSD-matched. Each dot is one downstream training-run mean across five fitted folds on the same 144 acquisitions; black ticks show the condition mean. The same three empirical-texture runs appear in both panels. Training initialisations are not paired across conditions. The full historical catalogue, including the separate noisy-simulation reference, is in Supplementary Table~S1.}"
  assert old_caption in main_text;main_text=main_text.replace(old_caption,new_caption)
  start=main_text.index("The component experiment compared sample-specific output")
  end=main_text.index("\n\n\\begin{figure}",start)
  paragraph=r"The regional component experiments separated the Non-ROI source from the ROI treatment (Figure~\ref{fig:component-control}). With donor $\mathrm{HP}_{33}$ texture inside the ROI, retaining simulated Non-ROI gave five-metabolite MAE $0.1612\pm0.0020$, a fixed donor-mean correction gave $0.1543\pm0.0046$, and CycleGAN Non-ROI gave $0.1264\pm0.0023$. With the CycleGAN Non-ROI construction fixed, no added ROI texture gave $0.1378\pm0.0005$, empirical texture gave $0.1264\pm0.0023$, RMS-matched white noise gave $0.1297\pm0.0032$ and PSD-matched coloured noise gave $0.1780\pm0.0070$. Values are means $\pm$ sample SD across three training-run means. These comparisons show that both the Non-ROI source and the ROI treatment matter. The remaining component controls and the extended historical experiments are grouped by module in Supplementary Table~S1."
  main_text=main_text[:start]+paragraph+main_text[end:]
  old_method="Six conditions switched these components on or off. Each condition had three downstream quantifier runs, and each run averaged five fitted folds."
  new_method="The component controls switched these inputs on or off. Additional ROI controls replaced donor texture with RMS-matched white noise or donor-power-spectrum-matched coloured noise. Each condition had three downstream quantifier runs, and each run averaged five fitted folds. The historical catalogue groups regional components, ROI treatment, ROI definition, Non-ROI construction, OFF/ON treatment and training/context controls in Supplementary Table~S1."
  assert old_method in main_text;main_text=main_text.replace(old_method,new_method)

  supp_path=paper/"supplementary.tex";supp=supp_path.read_text()
  supp=supp.replace(r"\usepackage{booktabs,array,tabularx}",r"\usepackage{booktabs,array,tabularx,longtable,pdflscape}")
  start=supp.index(r"\section{Historical component and texture controls}")
  end=supp.index(r"\section{Matched arm interval estimates}",start)
  intro=r"""\section{Historical experiments by module}

Table~\ref{tab:supp-historical-component} collects the historical constructions in six modules. ROI treatment and Non-ROI treatment are specified separately so that conditions can be understood without relying on similar experiment names. The table retains the original comparison families and training-run counts. Each run averages five fitted folds on the same 144 acquisitions. The five-metabolite mean and its between-run sample SD occupy separate columns; individual-metabolite columns report means. These are descriptive historical summaries, separate from the matched A--F experiment.

In the component family, the simulation reference uses the original noisy OFF, while the switched-component conditions use clean simulated OFF before augmentation. Figure~3 therefore displays the component conditions in two panels with one regional construction held fixed. The empirical-texture condition is shared between panels and is listed only once in the catalogue. White noise is root-mean-square (RMS) matched; coloured noise matches the donor power spectral density (PSD). Donor texture denotes $0.5\,\mathrm{HP}_{33}$ throughout.

ROI-definition pilots include mask changes on fixed exports and a separately retrained automatic-window condition. In the historical CFM family, full-spectrum and Non-ROI residual conditions also differ in injected dose. These comparisons retain their recorded constructions. The 34-acquisition, four-metabolite selection scores and diagnostics with other endpoints remain in the development record.

\input{historical_experiments}

"""
  supp=supp[:start]+intro+supp[end:]
  # Keep archival prose and response text; add a short navigational module key.
  dev_path=paper/"development_records.tex";dev=dev_path.read_text()
  anchor="This appendix records the earlier exports, training runs and benchmark scores that motivate the comparisons in the main text."
  addition="\n\nThe companion supplementary material now collects the historical quantitative conditions in one modular catalogue (Table S1): regional components, ROI treatment, ROI definition, Non-ROI construction, full-spectrum and OFF/ON treatment, and training/context controls. Its row IDs and run IDs link each summary to the original records below. Conditions reused in several comparisons are listed once in that catalogue; this development record retains their detailed definitions and original statistical summaries."
  assert anchor in dev;dev=dev.replace(anchor,anchor+addition,1)
  # Install only after all data and layout assertions pass.
  (paper/"historical_experiments.tex").write_text(table_text)
  for ext in ("pdf","svg","png"):shutil.copy2(args.outdir/f"{fig_name}.{ext}",paper/"figures"/f"{fig_name}.{ext}")
  shutil.copy2(args.outdir/"historical_conditions.csv",paper/"historical_conditions.csv")
  shutil.copy2(args.outdir/"figure3_source.csv",paper/"figures"/"figure3_regional_components_source.csv")
  main_path.write_text(main_text);supp_path.write_text(supp);dev_path.write_text(dev)
  assert digest(paper/"response.tex")==before_response
  receipt=dict(conditions=len(rows),modules=sorted({r["module"] for r in rows}),runs=len(run_values),official_fold_files=len(hashes),new_training=False,new_predictions=False,source_sha256=hashes,audit_sha256=digest(AUDIT),response_unchanged=True,figure_qa=qa)
  (args.outdir/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
  print(json.dumps({k:v for k,v in receipt.items() if k!="source_sha256"},indent=2))


if __name__ == "__main__":
  main()
