# mrsnet/noise_model_fitter.py - Class for fitting noise models to MEGAPRESS spectra
#
# This module defines the GGNoiseModelFitter class, which fits generalised Gaussian distributions
# to the differences between experimental and simulated MEGAPRESS spectra. It supports three methods:
# - mle: maximum likelihood (the default)
# - curve_fit: bounded least-squares fit of the density to a histogram of the data
# - mcmc: posterior median and spread from Markov chain Monte Carlo sampling (emcee)
#
# SPDX-FileCopyrightText: Copyright (C) 2025 Frank C Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: Copyright (C) 2025 Oktay Karakus
# SPDX-FileCopyrightText: Copyright (C) 2025 Zien Ma
# SPDX-FileCopyrightText: Copyright (C) 2025 S Shermer <lw1660@gmail.com>, Swansea University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fit generalised Gaussian distributions to noise samples.

The density is shape / (2 scale Gamma(1/shape)) exp(-(|x - location| / scale)^shape),
as scipy.stats.gennorm. All methods keep the scale positive and the shape in
[SHAPE_MIN, SHAPE_MAX], and return a dict with location, scale, shape, the
goodness of fit of the density against a histogram of the data (r_squared,
mae_error_dist) and the method used.
"""

import numpy as np
from scipy import special
from scipy.optimize import curve_fit, minimize

SHAPE_MIN = 0.1
SHAPE_MAX = 10.0
SCALE_MIN = 1e-12
METHODS = ('mle', 'curve_fit', 'mcmc')


class GGNoiseModelFitter:
  """Fit a generalised Gaussian distribution to samples."""

  def __init__(self, fitting_method='mle', min_samples=4):
    """Set the fitting method (see METHODS) and the minimum number of finite samples."""
    if fitting_method not in METHODS:
      raise ValueError(f"Unknown fitting method {fitting_method}; use one of {METHODS}")
    self.fitting_method = fitting_method
    self.min_samples = min_samples

  @staticmethod
  def gen_gaussian(x, loc, scale, shape):
    """Evaluate the generalised Gaussian density at x."""
    scale = max(float(scale), SCALE_MIN)
    shape = float(np.clip(shape, SHAPE_MIN, SHAPE_MAX))
    z = np.abs(np.asarray(x, dtype=np.float64) - loc) / scale
    log_norm = np.log(shape) - np.log(2.0 * scale) - special.gammaln(1.0 / shape)
    with np.errstate(over='ignore', under='ignore'):
      return np.exp(log_norm - z ** shape)

  def fit(self, errors):
    """Fit the samples with the configured method."""
    if self.fitting_method == 'mcmc':
      return self.fit_generalized_gaussian_mcmc(errors)
    if self.fitting_method == 'curve_fit':
      return self.fit_generalized_gaussian_curve_fit(errors)
    return self.fit_generalized_gaussian_mle(errors)

  def _samples(self, errors):
    x = np.asarray(errors, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if len(x) < self.min_samples:
      raise ValueError(f"Too few finite samples to fit a generalised Gaussian ({len(x)} < {self.min_samples})")
    if np.ptp(x) == 0:
      raise ValueError("Samples are constant; no generalised Gaussian can be fitted")
    return x

  @staticmethod
  def _initial(x):
    loc = float(np.median(x))
    q25, q75 = np.percentile(x, [25, 75])
    scale = (q75 - q25) / (2 * 0.6745)  # robust estimate of the standard deviation
    if scale <= SCALE_MIN:
      scale = max(float(np.std(x)), 1e-6)
    return loc, float(scale), 2.0

  def _result(self, x, loc, scale, shape, method, **extra):
    hist, bins = np.histogram(x, bins='auto', density=True)
    centres = (bins[:-1] + bins[1:]) / 2
    y_fit = self.gen_gaussian(centres, loc, scale, shape)
    ss_res = float(np.sum((hist - y_fit) ** 2))
    ss_tot = float(np.sum((hist - np.mean(hist)) ** 2))
    return {
      "location": float(loc),
      "scale": float(scale),
      "shape": float(shape),
      "r_squared": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
      "mae_error_dist": float(np.mean(np.abs(hist - y_fit))),
      "n_samples": int(len(x)),
      "method": method,
      **extra,
    }

  @staticmethod
  def _neg_log_likelihood(theta, x):
    loc, log_scale, shape = theta
    scale = np.exp(log_scale)
    z = np.abs(x - loc) / scale
    with np.errstate(over='ignore'):
      return len(x) * (np.log(2.0) + log_scale + special.gammaln(1.0 / shape) - np.log(shape)) + np.sum(z ** shape)

  def fit_generalized_gaussian_mle(self, errors):
    """Maximum-likelihood fit (bounded shape; Nelder-Mead refinement as the likelihood is not smooth in loc)."""
    x = self._samples(errors)
    loc0, scale0, shape0 = self._initial(x)
    # The scale cannot exceed the spread of the data by orders of magnitude
    bounds = [(None, None), (np.log(SCALE_MIN), np.log(1e3 * np.ptp(x))), (SHAPE_MIN, SHAPE_MAX)]
    best = None
    for theta0 in ([loc0, np.log(scale0), shape0], [loc0, np.log(scale0), 1.0]):
      for method in ('L-BFGS-B', 'Nelder-Mead'):
        res = minimize(self._neg_log_likelihood, theta0, args=(x,), method=method, bounds=bounds,
                       options={'maxiter': 5000})
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
          best = res
        theta0 = res.x if np.all(np.isfinite(res.x)) else theta0
    if best is None:
      raise RuntimeError("Maximum-likelihood fit of the generalised Gaussian failed")
    loc, log_scale, shape = best.x
    return self._result(x, loc, np.exp(log_scale), shape, "mle", log_likelihood=float(-best.fun))

  def fit_generalized_gaussian_curve_fit(self, errors):
    """Bounded least-squares fit of the density to a histogram of the samples."""
    x = self._samples(errors)
    loc0, scale0, shape0 = self._initial(x)
    hist, bins = np.histogram(x, bins='auto', density=True)
    centres = (bins[:-1] + bins[1:]) / 2
    last = None
    for method in ('trf', 'dogbox'):
      try:
        params, _ = curve_fit(self.gen_gaussian, centres, hist, p0=[loc0, scale0, shape0],
                              bounds=([-np.inf, SCALE_MIN, SHAPE_MIN], [np.inf, np.inf, SHAPE_MAX]),
                              maxfev=20000, method=method)
        return self._result(x, *params, "curve_fit_" + method)
      except (RuntimeError, ValueError) as e:
        last = e
    raise RuntimeError(f"Least-squares fit of the generalised Gaussian failed: {last}")

  def fit_generalized_gaussian_mcmc(self, errors, nwalkers=32, steps=3000, burn_in=1000):
    """Posterior median of the parameters (flat priors within the bounds), started from the ML fit."""
    try:
      import emcee
    except ImportError as e:
      raise ImportError("The mcmc fitting method needs the emcee package") from e
    x = self._samples(errors)
    start = self.fit_generalized_gaussian_mle(x)

    def log_probability(theta):
      loc, log_scale, shape = theta
      if not (SHAPE_MIN <= shape <= SHAPE_MAX) or log_scale < np.log(SCALE_MIN):
        return -np.inf
      v = -self._neg_log_likelihood(theta, x)
      return v if np.isfinite(v) else -np.inf

    theta0 = np.array([start["location"], np.log(start["scale"]), start["shape"]])
    spread = np.array([0.01 * start["scale"], 0.01, 0.01])
    pos = theta0 + spread * np.random.randn(nwalkers, 3)
    pos[:, 2] = np.clip(pos[:, 2], SHAPE_MIN, SHAPE_MAX)
    sampler = emcee.EnsembleSampler(nwalkers, 3, log_probability)
    sampler.run_mcmc(pos, steps, progress=False)
    chain = sampler.get_chain(discard=burn_in, flat=True)
    chain[:, 1] = np.exp(chain[:, 1])
    loc, scale, shape = np.median(chain, axis=0)
    lo, hi = np.percentile(chain, [16, 84], axis=0)
    try:
      tau = float(np.max(sampler.get_autocorr_time(discard=burn_in, tol=0)))
    except Exception:
      tau = float('nan')
    converged = bool(np.isfinite(tau) and (steps - burn_in) > 50 * tau)
    if not converged:
      print(f"Warning: MCMC chain may not have converged (autocorrelation time {tau:.1f}, "
            f"{steps - burn_in} steps after burn-in)")
    return self._result(x, loc, scale, shape, "mcmc",
                        uncertainties={"location": float(hi[0] - lo[0]) / 2, "scale": float(hi[1] - lo[1]) / 2,
                                       "shape": float(hi[2] - lo[2]) / 2},
                        autocorrelation_time=tau, converged=converged)
