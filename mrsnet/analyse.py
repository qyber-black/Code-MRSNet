# mrsnet/analyse.py - MRSNet - analyse model performance
#
# SPDX-FileCopyrightText: Copyright (C) 2019 Max Chandler, PhD student at Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2020-2025 Frank C Langbein <frank@langbein.org>, Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Model analysis and evaluation utilities for MRSNet.

This module provides functions for analyzing model performance,
including error analysis, visualization, and result reporting.
"""

import csv
import gc
import glob
import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import linregress

from mrsnet.cfg import Cfg


def _sns_histplot_safe(ax, data, kde=False, bins='auto', color=None):
  """Robust wrapper around seaborn.histplot to handle zero-range data.

  If the data range is zero (all values identical) numpy's bin edge
  computation can fail. This helper detects that case and draws a
  single-bin histogram with a small finite bin width.
  """
  d = np.asarray(data)
  # Filter to finite values only
  d = d[np.isfinite(d)]
  if d.size == 0:
    ax.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax.transAxes)
    return
  vmin = np.min(d)
  vmax = np.max(d)
  data_range = vmax - vmin
  # Treat extremely small ranges as zero-range
  rel_scale = max(1.0, abs(vmin), abs(vmax))
  if (not np.isfinite(data_range)) or (data_range <= 0) or (data_range / rel_scale < 1e-12):
    # Create a small symmetric bin around the value(s)
    base = 0.5 * (vmin + vmax)
    scale = max(1e-9, abs(base) * 1e-6, data_range * 0.5)
    binrange = (base - scale, base + scale)
    sns.histplot(d, ax=ax, kde=False, bins=1, binrange=binrange, color=color)
    ax.set_xlim(binrange)
    return
  try:
    sns.histplot(d, ax=ax, kde=kde, bins=bins, color=color)
  except ValueError:
    # Fallback: expand bin range and use a small number of bins
    scale = max(1e-9, abs(vmin) * 1e-6, data_range * 0.5)
    binrange = (vmin - scale, vmax + scale)
    safe_bins = 5 if isinstance(bins, str) else min(max(1, int(bins)), 10)
    sns.histplot(d, ax=ax, kde=False, bins=safe_bins, binrange=binrange, color=color)
    ax.set_xlim(binrange)


def analyse_model(model, inp, out, folder, prefix, id=None, save_conc=False, show_conc=False, norm=None,
                  verbose=0, image_dpi=[300], screen_dpi=96, create_plots=True, clean_spectra=None):
  """Analyze model performance and generate reports.

  Performs comprehensive analysis of model performance including error metrics,
  visualizations, and result reporting.

  Parameters
  ----------
      model: Model object with predict method
      inp (numpy.ndarray): Input data
      out (numpy.ndarray): Expected output data
      folder (str): Folder to save analysis results
      prefix (str): Prefix for saved files
      id (list, optional): List of sample IDs. Defaults to None
      save_conc (bool, optional): Whether to save concentrations. Defaults to False
      show_conc (bool, optional): Whether to show concentrations. Defaults to False
      norm (str, optional): Normalization method. Defaults to None
      verbose (int, optional): Verbosity level. Defaults to 0
      image_dpi (list, optional): DPI for saved images. Defaults to [300]
      screen_dpi (int, optional): DPI for screen display. Defaults to 96
      create_plots (bool, optional): Whether to create and save plots. Defaults to True
      clean_spectra (numpy.ndarray, optional): Clean spectra ground truth for dual-output analysis. Defaults to None

  Returns
  -------
      tuple: Analysis results (varies by model type)
  """
  pred_op = getattr(model, "predict", None)
  if not callable(pred_op):
    if verbose > 0:
      print("# Warning, model cannot be analysed as it has no prediction method")
    return None, None, None
  # Analyse data (assumed to be exported from dataset in format as used by model for train call)
  if not os.path.exists(folder):
    os.makedirs(folder)
  pre = model.predict(inp,verbose=verbose)

  if model.output == "spectra":
    # Analyse output spectra and errors, if possible, as we have a pure autoencoder
    # Spectra are already normalized during dataset export (normalise=True)
    return _analyse_spectra_error(model, pre, inp, out, folder, prefix, id, norm, verbose, image_dpi, screen_dpi, create_plots)

  if model.output != "concentrations":
    raise RuntimeError(f"Unknown output from model: {model.output} - cannot analyse")

  if norm == 'max':
    for i in range(pre.shape[0]):
      dpre = np.max(pre[i, :])
      if dpre != 0:
        pre[i] /= dpre
      if len(out) > 0:
        dout = np.max(out[i, :])
        if dout != 0:
          out[i] /= dout
  elif norm == 'sum':
    for i in range(pre.shape[0]):
      dpre = np.sum(pre[i, :])
      if dpre != 0:
        pre[i] /= dpre
      if len(out) > 0:
        dout = np.sum(out[i, :])
        if dout != 0:
          out[i] /= dout
  elif norm != 'none' and norm is not None:
    raise RuntimeError(f"Unknown norm {norm}")

  # Analyse if we have concentrations
  if len(out) > 0:
    info, error = _analyse_model_error(model, pre, out, folder, prefix, norm, verbose, image_dpi, screen_dpi, create_plots)
  else:
    info = None
    error = None

  # Check if this is a dual-output model (caeq_fc) that can also output spectra
  # Only analyze spectra reconstruction if we have clean spectra ground truth
  if hasattr(model, 'caeq') and model.model.startswith('caeq_') and clean_spectra is not None:
    # Dual-output model: analyze both concentration and spectra reconstruction
    if verbose > 0:
      print(f"# Analyzing dual-output model: {model.model}")

    # Temporarily change model output to get spectra predictions
    original_output = model.output
    model.output = "spectra"
    spectra_pred = model.predict(inp, verbose=verbose)

    # Analyze spectra reconstruction using clean spectra ground truth
    _, _, _ = _analyse_spectra_error(model, spectra_pred, inp, clean_spectra,
                                     folder, prefix, id, norm,
                                     verbose, image_dpi, screen_dpi, create_plots)

    # Restore original output type
    model.output = original_output

  # Store/print quantification results
  if save_conc:
    with open(os.path.join(folder, prefix+'_quantify.csv'), "w") as out_file:
      writer = csv.writer(out_file, delimiter=",")
      writer.writerows([[str(model).upper()+" Quantification Results"],
                        ["Metabolites", *model.metabolites],
                        ["Pulse Sequence", model.pulse_sequence],
                        [""]])
      if len(out) > 0:
        writer.writerow(['Metabolite', 'Predicted', 'Actual', 'Error'])
      else:
        writer.writerow(['Metabolite', 'Predicted'])
      for l in range(0,inp.shape[0]):
        if id is None:
          writer.writerow([f"Spectrum: {l}"])
        else:
          writer.writerow([f"Spectrum: {id[l]}"])
        if len(out) > 0:
          for k,m in enumerate(model.metabolites):
            writer.writerow([m, pre[l,k], out[l,k], pre[l,k]-out[l,k]])
        else:
          for k,m in enumerate(model.metabolites):
            writer.writerow([m, pre[l,k]])
  if show_conc:
    print(f"\n# {str(model).upper()} Quantification Results")
    print("Metabolites: "+", ".join(model.metabolites))
    print("Pulse Sequence: "+model.pulse_sequence)
    if len(out) > 0:
      print('\n                Predicted   Actual      Error')
    else:
      print('\n                Predicted')
    for l in range(0,inp.shape[0]):
      if id is None:
        print(f"Spectrum: {l}")
      else:
        print(f"Spectrum: {id[l]}")
      if len(out) > 0:
        for k,m in enumerate(model.metabolites):
          print(f'  {m:12s}  {pre[l,k]:8f}    {out[l,k]:8f}  {pre[l,k]-out[l,k]:8f}')
      else:
        for k,m in enumerate(model.metabolites):
          print(f'  {m:12s}  {pre[l,k]:8f}')

  # Final cleanup
  plt.close('all')
  gc.collect()

  return pre, info, error


def _analyse_model_error(model, pre, out, folder, prefix, norm, verbose, image_dpi, screen_dpi, create_plots=True):
  """Analyze model prediction errors.

  Parameters
  ----------
      model: Trained model
      pre: Predicted values
      out: Ground truth values
      folder (str): Output folder for results
      prefix (str): File prefix for output files
      norm (str): Normalization method used
      verbose (int): Verbosity level
      image_dpi (list): Image DPI settings
      screen_dpi (int): Screen DPI setting
      create_plots (bool): Whether to create and save plots
  """
  error = pre - out
  error_mean = np.mean(error,axis=0)
  error_std = np.std(error,axis=0)
  error_min = np.min(error,axis=0)
  error_max = np.max(error,axis=0)
  abserror = np.abs(error)
  abserror_mean = np.mean(abserror,axis=0)
  abserror_std = np.std(abserror,axis=0)
  abserror_min = np.min(abserror,axis=0)
  abserror_max = np.max(abserror,axis=0)
  info = { 'prefix': prefix, 'norm': norm }

  # Per metabolite plots/data
  if create_plots:
    fig, axes =  plt.subplots(2,len(model.metabolites)+1)
    fig.suptitle(f"Concentration Error Analysis ({prefix})")
  for l,m in enumerate(model.metabolites):
    try: # ignore regression failures
      slope, intercept, r_value, p_value, std_err = linregress(out[:,l], pre[:,l])
    except Exception:
      slope, intercept, r_value, p_value, std_err = np.nan, np.nan, np.nan, np.nan, np.nan
      print("**ERROR**: linear regression failed")
    info[m] = {
        'error': {
          'mean': error_mean[l],
          'std': error_std[l],
          'min': error_min[l],
          'max': error_max[l],
        },
        'abserror': {
          'mean': abserror_mean[l],
          'std': abserror_std[l],
          'min': abserror_min[l],
          'max': abserror_max[l],
        },
        'linreg': {
          'slope': slope,
          'intercept': intercept,
          'r_value': r_value,
          'p_value': p_value,
          'std_err': std_err
        }
      }
    if create_plots:
      axes[0,l].plot([0, 1], [0, 1], label='true line')
      sns.regplot(y=pre[:,l], x=out[:,l], ax=axes[0,l])
      axes[0,l].set_title(m)
      axes[0,l].set_xlabel("True")
      if l == 0:
        axes[0,l].set_ylabel("Predicted")
      if l == len(model.metabolites)//2:
        axes[0,l].set_title("True vs. Predicted\n\n"+m)
      axes[0,l].set_xlim([0,1])
      axes[0,l].set_ylim([0,1])

      _sns_histplot_safe(axes[1,l], error[:,l], kde=True)
      axes[1,l].set_xlabel("Error")
      if l == 0:
        axes[1,l].set_ylabel("Count")
      if l == len(model.metabolites)//2:
        axes[1,l].set_title("Error Distributions")
  info['true'] = out.tolist()
  info['predicted'] = pre.tolist()
  info['error'] = error.tolist()

  # Total plots/data
  error = np.reshape(error,np.prod(error.shape)) # Flatten on purpose and return value must be flat for overall error analysis used in cross validation (otherwise not used)
  terror_mean = np.mean(error)
  terror_std = np.std(error)
  terror_min = np.min(error)
  terror_max = np.max(error)
  abserror  = np.reshape(abserror,np.prod(abserror.shape))
  tabserror_mean = np.mean(abserror)
  tabserror_std = np.std(abserror)
  tabserror_min = np.min(abserror)
  tabserror_max = np.max(abserror)

  out_all = out.reshape(np.prod(out.shape))
  pre_all = pre.reshape(np.prod(pre.shape))
  with warnings.catch_warnings():
    warnings.filterwarnings('ignore')
    # ignores division by zero warnings, which will happen in the analysis
    slope, intercept, r_value, p_value, std_err = linregress(out_all,pre_all)
  info['total'] = {
      'error': {
        'mean': terror_mean,
        'std': terror_std,
        'min': terror_min,
        'max': terror_max,
      },
      'abserror': {
        'mean': tabserror_mean,
        'std': tabserror_std,
        'min': tabserror_min,
        'max': tabserror_max,
      },
      'linreg': {
        'slope': slope,
        'intercept': intercept,
        'r_value': r_value,
        'p_value': p_value,
        'std_err': std_err
      },
    }
  if verbose > 0:
    print(f"  Total mean absolute error ({prefix}): {info['total']['abserror']['mean']}")

  if create_plots:
    axes[0,len(model.metabolites)].plot([0, 1], [0, 1], label='true line')
    sns.regplot(y=pre_all, x=out_all, ax=axes[0,len(model.metabolites)])
    axes[0,len(model.metabolites)].set_title('Total')
    axes[0,len(model.metabolites)].set_xlabel("True")
    axes[0,len(model.metabolites)].set_xlim([0,1])
    axes[0,len(model.metabolites)].set_ylim([0,1])
    _sns_histplot_safe(axes[1,len(model.metabolites)], error, kde=True)
    axes[1,len(model.metabolites)].set_xlabel("Error")

    for f in glob.glob(os.path.join(folder, prefix + '_concentration_errors@*.png')):
      os.remove(f)
    for dpi in image_dpi:
      plt.savefig(os.path.join(folder, prefix + '_concentration_errors@'+str(dpi)+'.png'), dpi=dpi)
    if verbose >= 2:
      fig.set_dpi(screen_dpi)
      plt.show()

    # Clean up matplotlib resources
    plt.close(fig)
    plt.clf()
    plt.cla()

    # Force garbage collection
    gc.collect()

  # Save the JSON data
  with open(os.path.join(folder, prefix+"_concentration_errors.json"), 'w') as f:
    print(json.dumps(info, indent=2, sort_keys=True), file=f)

  return info, error

def _analyse_spectra_error(model, pre, inp, out, folder, prefix, id, norm, verbose, image_dpi, screen_dpi, create_plots=True):
  """Analyze spectra reconstruction errors from autoencoder.

  Parameters
  ----------
      model: Trained autoencoder model
      pre: Predicted spectra
      inp: Input spectra
      out: Ground truth spectra
      folder (str): Output folder for results
      prefix (str): File prefix for output files
      id (list): List of spectrum identifiers
      norm (str): Normalization method used
      verbose (int): Verbosity level
      image_dpi (list): Image DPI settings
      screen_dpi (int): Screen DPI setting
      create_plots (bool): Whether to create and save plots
  """
  # Analyse spectra output from autoencoder
  # Note: Spectra are already normalized during dataset export (normalise=True)
  # so predictions and ground truth should already be on the same scale
  if len(out) > 0:
    # Difference between predicted and actual spectra
    # Stats are over all spectra and frequency bins, hence tuple as axis
    # (first axis is spectrum id and 3rd/last axis is frequency bin; 1,2 is acquisition,datatype)
    if verbose > 0:
      print("# Analysing difference between predicted and actual spectra")
    error = pre - out
    error_mean = np.mean(error,axis=(0,3))
    error_std = np.std(error,axis=(0,3))
    error_min = np.min(error,axis=(0,3))
    error_max = np.max(error,axis=(0,3))
    abserror = np.abs(error)
    abserror_mean = np.mean(abserror,axis=(0,3))
    abserror_std = np.std(abserror,axis=(0,3))
    abserror_min = np.min(abserror,axis=(0,3))
    abserror_max = np.max(abserror,axis=(0,3))
    info = { 'prefix': prefix, 'norm': norm }
    # Per acquisition-datatype signal
    if create_plots:
      fig, axes =  plt.subplots(pre.shape[1],pre.shape[2]+1)
      if pre.shape[1] == 1:
        axes = axes.reshape((1,axes.shape[0])) # Subplot can change the indices; undo this
      fig.suptitle(f"Spectra Signal Prediction Error Analysis ({prefix})")
    for ac in range(0,pre.shape[1]):
      for dt in range(0,pre.shape[2]):
        if verbose > 0:
          print(f"  Signals for {model.acquisitions[ac]}-{model.datatype[dt]}")
        info[f"Signal-{model.acquisitions[ac]}-{model.datatype[dt]}"] = {
            'error': {
              'mean': error_mean[ac,dt],
              'std': error_std[ac,dt],
              'min': error_min[ac,dt],
              'max': error_max[ac,dt],
            },
            'abserror': {
              'mean': abserror_mean[ac,dt],
              'std': abserror_std[ac,dt],
              'min': abserror_min[ac,dt],
              'max': abserror_max[ac,dt],
            }
          }
        if create_plots:
          d = np.copy(error[:,ac,dt,:]).flatten()
          # Histogram over the full error distribution is expensive; so we sample to estimate, if configured
          if Cfg.val['analysis_spectra_error_dist_sampling'] < 100:
            sel = np.random.randint(0,d.shape[0],size=d.shape[0]*Cfg.val['analysis_spectra_error_dist_sampling']//100)
            d = d[sel]
          _sns_histplot_safe(axes[ac,dt], d.flatten())
          axes[ac,dt].set_title(f"Error Dist. Signal {model.acquisitions[ac]}-{model.datatype[dt]}")
          axes[ac,dt].set_xlabel("Error")
          if ac == 0:
            axes[ac,dt].set_ylabel("Count")
    # Total error
    error = np.reshape(error,np.prod(error.shape))
    terror_mean = np.mean(error)
    terror_std = np.std(error)
    terror_min = np.min(error)
    terror_max = np.max(error)
    abserror = np.reshape(abserror,np.prod(abserror.shape))
    tabserror_mean = np.mean(abserror)
    tabserror_std = np.std(abserror)
    tabserror_min = np.min(abserror)
    tabserror_max = np.max(abserror)
    info['total'] = {
        'error': {
          'mean': terror_mean,
          'std': terror_std,
          'min': terror_min,
          'max': terror_max,
        },
        'abserror': {
          'mean': tabserror_mean,
          'std': tabserror_std,
          'min': tabserror_min,
          'max': tabserror_max,
        }
      }
    if verbose > 0:
      print(f"  Total mean absolute error ({prefix}): {info['total']['abserror']['mean']}")
    if create_plots:
      d = error.flatten()
      # Histogram over the full error distribution is expensive; so we sample to estimate, if configured
      if Cfg.val['analysis_spectra_error_dist_sampling'] < 100:
        sel = np.random.randint(0,d.shape[0],size=d.shape[0]*Cfg.val['analysis_spectra_error_dist_sampling']//100)
        d = d[sel]
      _sns_histplot_safe(axes[0,pre.shape[2]], d)
      axes[0,pre.shape[2]].set_title("Total Error Dist.")
      axes[0,pre.shape[2]].set_xlabel("Error")

      for f in glob.glob(os.path.join(folder, prefix + '_spectra_errors@*.png')):
        os.remove(f)
      for dpi in image_dpi:
        plt.savefig(os.path.join(folder, prefix + '_spectra_errors@'+str(dpi)+'.png'), dpi=dpi)
      if verbose > 1:
        fig.set_dpi(screen_dpi)
        plt.show()

      # Clean up matplotlib resources
      plt.close(fig)

      # Force garbage collection
      gc.collect()

    # Save the JSON data
    with open(os.path.join(folder, prefix+"_spectra_errors.json"), 'w') as f:
      print(json.dumps(info, indent=2, sort_keys=True), file=f)
  else:
    info = None
    error = None

  # Plot and compare spectra
  if create_plots:
    path = os.path.join(folder, prefix+"_spectra")
    if not os.path.exists(path):
      os.makedirs(path)
    if verbose > 0:
      print("# Plot predicted spectra: "+path)
    if len(out) > 0:
      ss = min(pre.shape[0],Cfg.val['analysis_predicted_spectra_samples']) # Limit spectra if we have ground truth
    else:
      ss = pre.shape[0] # All spectra if no ground truth
    for s in range(0,ss):
      fig = _plot_predicted_spectra(model, prefix, s, inp[s,:,:,:], pre[s,:,:,:], out[s,:,:,:] if len(out) > 0 else [])
      for dpi in image_dpi:
        plt.savefig(os.path.join(path, f'spectrum_{s}@'+str(dpi)+'.png'), dpi=dpi)
      if verbose > 3:
        fig.set_dpi(screen_dpi)
        plt.show()

      # Clean up matplotlib resources for each spectrum
      plt.close(fig)

      # Periodic garbage collection for large datasets
      if s % 10 == 0:
        gc.collect()

  return pre, info, error

def _analyse_spectra_difference(inp_s,inp_e,id_s,id_e,datatype,noise,verbose):
  dpi=200
  for i in range(3):
    inp_simul = inp_s[:, i, 0, :]
    inp_exp = inp_e[:, i, 0, :]

    variance = np.var(inp_simul, axis=1)
    expected_variance = np.var(inp_exp, axis=1)
    std = np.std(inp_simul, axis=1)
    expected_std = np.std(inp_exp, axis=1)
    mean = np.std(inp_simul, axis=1)
    expected_mean = np.std(inp_exp, axis=1)

    x = np.linspace(0, variance.shape[0], variance.shape[0])
    y1 = variance

    fig, ax = plt.subplots()
    ax.plot(x, y1, label='Simulated Spectra')
    if i == 0:
      acquisition="DIFF"
    elif i == 1:
      acquisition = "EDIT-OFF"
    elif i == 2:
      acquisition = "EDIT-ON"
    ax.set_title(id_s+": "+'Variance of'+ ' ' + acquisition)
    ax.set_xlabel('Number of spectra')
    ax.set_ylabel(datatype[0].capitalize())
    ax.legend()
    fig.set_dpi(dpi)
    if verbose>3:
      plt.show()
    save_path = '/home/zien/Desktop/DIFF-ANA'
    file_name = noise.capitalize() + ' ' + id_s + ": " + 'Variance of' + ' ' + acquisition +"@"+str(dpi) + ".png"
    plt.savefig(os.path.join(save_path+"/"+file_name))

    x = np.linspace(0, expected_variance.shape[0], expected_variance.shape[0])
    y2 = expected_variance

    fig, ax = plt.subplots()
    ax.plot(x, y2, label='Experiment Spectra')

    ax.set_title(id_e+": "+'Variance of' + ' ' + acquisition)
    ax.set_xlabel('Number of spectra')
    ax.set_ylabel(datatype[0].capitalize())
    ax.legend()
    fig.set_dpi(dpi)
    if verbose > 3:
      plt.show()
    file_name1 = noise.capitalize() +' '+ id_e + ": " + 'Variance of' + ' ' + acquisition + "@" + str(dpi) + ".png"
    plt.savefig(os.path.join(save_path+"/"+file_name1))

    x = np.linspace(0, std.shape[0], std.shape[0])
    y1 = std

    fig, ax = plt.subplots()
    ax.plot(x, y1, label='Simulated Spectra')
    if i == 0:
      acquisition = "DIFF"
    elif i == 1:
      acquisition = "EDIT-OFF"
    elif i == 2:
      acquisition = "EDIT-ON"
    ax.set_title(id_s + ": " + 'Variance of' + ' ' + acquisition)
    ax.set_xlabel('Number of spectra')
    ax.set_ylabel(datatype[0].capitalize())
    ax.legend()
    fig.set_dpi(dpi)
    if verbose > 3:
      plt.show()
    save_path = '/home/zien/Desktop/DIFF-ANA'
    file_name = noise.capitalize() + ' ' + id_s + ": " + 'Std of' + ' ' + acquisition + "@" + str(dpi) + ".png"
    plt.savefig(os.path.join(save_path + "/" + file_name))

    x = np.linspace(0, expected_std.shape[0], expected_std.shape[0])
    y2 = expected_std

    fig, ax = plt.subplots()
    ax.plot(x, y2, label='Experiment Spectra')

    ax.set_title(id_e + ": " + 'Variance of' + ' ' + acquisition)
    ax.set_xlabel('Number of spectra')
    ax.set_ylabel(datatype[0].capitalize())
    ax.legend()
    fig.set_dpi(dpi)
    if verbose > 3:
      plt.show()
    file_name1 = noise.capitalize() + ' ' + id_e + ": " + 'Std of' + ' ' + acquisition + "@" + str(
      dpi) + ".png"
    plt.savefig(os.path.join(save_path + "/" + file_name1))

def _analyse_spectra_ttest(inp_s,inp_e):
  for i in range(3):
    inp_simul = inp_s[0, i, 0, :]
    inp_exp = inp_e[0, i, 0, :]
    if i == 0:
      acquisition = "DIFF"
    elif i == 1:
      acquisition = "EDIT-OFF"
    elif i == 2:
      acquisition = "EDIT-ON"
    print("For acquisition: ",acquisition)

    from scipy.stats import levene, bartlett
    bartlett_stat, bartlett_pvalue = bartlett(inp_exp, inp_simul)
    print("Bartlett's test statistic:", bartlett_stat)
    print("Bartlett's p-value:", bartlett_pvalue)
    from scipy.stats import ttest_ind
    hypothesis_value = 0
    t_statistic, p_value = ttest_ind(inp_exp, inp_simul)
    print("t-statistic:", t_statistic)
    print("p-value:", p_value)
    variance = np.var(inp_simul)
    expected_variance = np.var(inp_exp)
    if variance > expected_variance:
      print("The spectrum is likely a noise model")
    else:
      print("Good")
    if p_value < 0.05:
      print("The mean of the spectrum significantly differs from the assumed value, indicating valuable information.")
    else:
      print("The mean of the spectrum does not significantly differ from the assumed value, suggesting that it may be attributed to the noise model.")




# Plot difference
def _plot_predicted_spectra(model, prefix, s, inp, pre, out):
  """Plot predicted spectra comparison.

  Parameters
  ----------
      model: Trained model
      prefix (str): File prefix for output files
      s (int): Spectrum index
      inp: Input spectra
      pre: Predicted spectra
      out: Ground truth spectra

  Returns
  -------
      matplotlib.figure.Figure: Figure object
  """
  rs = pre.shape[0]*pre.shape[1]
  fig, axs = plt.subplots(rs,3)
  if rs == 1:
    axs = axs.reshape(1,3) # Undo subplot change of indices
  fig.suptitle(f"Spectra Signal Prediction ({prefix})")

  X = np.linspace(model.high_ppm, model.low_ppm, pre.shape[2], endpoint=True)  # noqa: N806

  r = 0
  for ac in range(0,pre.shape[0]):
    for dt in range(0,pre.shape[1]):
      axs[r,0].plot(X,inp[ac,dt,:])
      axs[r,0].set_title("Input "+model.acquisitions[ac])
      axs[r,0].set_ylabel(model.datatype[dt])
      if r == rs:
        axs[r,0].set_xlabel("Frequency (ppm)")

      axs[r,1].plot(X,pre[ac,dt,:])
      axs[r,1].set_title("Pred. "+model.acquisitions[ac])
      if r == rs:
        axs[r,1].set_xlabel("Frequency (ppm)")

      if len(out) > 0:
        axs[r,2].plot(X,out[ac,dt,:],color='#DC143C',label="True")
        axs[r,2].plot(X,pre[ac,dt,:],color='#4169E1',label="Pred")
      else:
        axs[r,2].plot(X,inp[ac,dt,:],color='#DC143C',label="Input")
        axs[r,2].plot(X,pre[ac,dt,:],color='#4169E1',label="Pred")
      axs[r,2].set_title("Diff. "+model.acquisitions[ac])
      if r == rs:
        axs[r,2].set_xlabel("Frequency (ppm)")
      axs[r,2].legend(loc='best')

      r += 1

  return fig
