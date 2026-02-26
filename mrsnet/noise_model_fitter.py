# mrsnetnoise_model_fitter.py - Class for fitting noise models to MEGAPRESS spectra
#
# This module defines the NoiseModelFitter class, which fits generalized Gaussian distributions
# to the differences between experimental and simulated MEGAPRESS spectra. It supports two fitting methods:
# - curve_fit: Traditional least-squares fitting using scipy.optimize.curve_fit
# - mcmc: Markov Chain Monte Carlo fitting using emcee, providing more robust parameter estimation
#         and uncertainty quantification
#
# The NoiseModelFitter class:
# - Generates generalized Gaussian distributions
# - Fits distributions to error data using curve fitting or MCMC
# - Provides goodness of fit metrics and parameter uncertainties
#
# SPDX-FileCopyrightText: Copyright (C) 2025 Frank C Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: Copyright (C) 2025 Oktay Karakus
# SPDX-FileCopyrightText: Copyright (C) 2025 Zien Ma
# SPDX-FileCopyrightText: Copyright (C) 2025 S Shermer <lw1660@gmail.com>, Swansea University
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
from scipy import special
from scipy.optimize import curve_fit

# Class to fit noise models to MEGAPRESS spectra
class GGNoiseModelFitter:
    def __init__(self, fitting_method='curve_fit'):
        self.fitting_method = fitting_method

    # Generate a generalized Gaussian distribution
    def gen_gaussian(self, x, loc, scale, shape):
        # Safety checks for parameters
        if scale <= 0:
            scale = 1e-10  # Prevent division by zero

        # Compute z with clipping to avoid numerical issues
        z = np.abs(x - loc) / scale

        # Clip z to avoid numerical issues in power calculation
        z = np.clip(z, 0, 1e10)

        # Compute gamma term safely
        try:
            gamma_term = special.gamma(1/shape)
            if not np.isfinite(gamma_term) or gamma_term <= 0:
                gamma_term = 1e-10  # Fallback for numerical issues
        except:
            gamma_term = 1e-10

        # Compute PDF with numerical safeguards
        norm_const = shape / (2 * scale * gamma_term)

        # Use errstate to suppress warnings during calculation
        with np.errstate(over='ignore', invalid='ignore'):
            # For very large shape values, use a Gaussian approximation
            if shape > 50:  # Arbitrary threshold where numerical issues often occur
                exp_term = np.exp(-(z**2))  # Normal distribution as fallback
            else:
                exp_term = np.exp(-(z**shape))

        # Replace any NaNs or Infinities with zeros
        result = norm_const * np.nan_to_num(exp_term)

        return result

    # Fit a generalized Gaussian distribution using curve fitting
    def fit_generalized_gaussian_curve_fit(self, errors):
        try:
            # Flatten the error array and remove any NaN values
            errors_flat = errors.flatten()
            errors_flat = errors_flat[~np.isnan(errors_flat)]

            if len(errors_flat) == 0:
                print("Warning: No valid error data to fit")
                return None

            # Initial parameter guesses - make more robust
            loc_init = np.median(errors_flat)
            # Use more robust scale estimation using interquartile range
            q25, q75 = np.percentile(errors_flat, [25, 75])
            scale_init = (q75 - q25) / (2 * 0.6745)  # IQR divided by 2*0.6745 is robust estimator for std
            # Ensure it's not too small to avoid numerical issues
            scale_init = max(scale_init, 1e-6)
            shape_init = 2.0  # Start with normal distribution shape

            # Create data points for fitting
            hist, bins = np.histogram(errors_flat, bins='auto', density=True)
            x_data = (bins[:-1] + bins[1:]) / 2
            y_data = hist

            # Try multiple fitting methods in order
            methods = ['trf', 'lm', 'dogbox']
            success = False
            method = methods[0]  # Default method in case none succeed

            for method in methods:
                try:
                    if method == 'lm':  # Levenberg-Marquardt doesn't support bounds
                        params, cov = curve_fit(
                            self.gen_gaussian,
                            x_data,
                            y_data,
                            p0=[loc_init, scale_init, shape_init],
                            maxfev=20000,  # Increased max evaluations
                            method=method
                        )
                    else:
                        params, cov = curve_fit(
                            self.gen_gaussian,
                            x_data,
                            y_data,
                            p0=[loc_init, scale_init, shape_init],
                            bounds=([-np.inf, 1e-10, 0.1], [np.inf, np.inf, 10.0]),
                            maxfev=20000,  # Increased max evaluations
                            method=method
                        )

                    # If we get here, the fit was successful
                    success = True
                    break

                except RuntimeError as e:
                    if method == methods[-1]:  # If this is the last method to try
                        # Fall back to MCMC if available
                        try:
                            return self.fit_generalized_gaussian_mcmc(errors)
                        except Exception as mcmc_e:
                            print(f"All methods, including fallback MCMC failed: {mcmc_e}")
                            print(f"Error data stats: min={np.min(errors_flat):.2e}, max={np.max(errors_flat):.2e}, "
                                  f"mean={np.mean(errors_flat):.2e}, median={np.median(errors_flat):.2e}, "
                                  f"std={np.std(errors_flat):.2e}")
                            print(f"Initial parameter guesses: loc={loc_init:.2e}, scale={scale_init:.2e}, shape={shape_init:.2f}")
                            raise RuntimeError(f"All fitting methods failed. Last error: {e}")
                    continue  # Try next method

            if not success:
                raise RuntimeError("All fitting methods failed")

            # Calculate goodness of fit (R-squared)
            y_fit = self.gen_gaussian(x_data, *params)
            ss_res = np.sum((y_data - y_fit) ** 2)
            ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            # Calculate MAE between fitted distribution and histogram
            mae_dist = np.mean(np.abs(y_data - y_fit))

            return {
                "location": float(params[0]),
                "scale": float(params[1]),
                "shape": float(params[2]),
                "r_squared": float(r_squared),
                "mae_error_dist": float(mae_dist),
                "method": method
            }

        except Exception as e:
            print(f"Error in fit_generalized_gaussian_curve_fit:")
            print(f"Error type: {type(e).__name__}")
            print(f"Error details: {str(e)}")
            raise

    # Fit a generalized Gaussian distribution using MCMC
    def fit_generalized_gaussian_mcmc(self, errors):
        try:
            import emcee

            errors_flat = errors.flatten()
            errors_flat = errors_flat[~np.isnan(errors_flat)]

            loc_init = np.median(errors_flat)
            scale_init = np.abs(np.percentile(errors_flat, 84) - np.percentile(errors_flat, 16)) / 2
            shape_init = 2.0

            def log_probability(theta):
                loc, scale, shape = theta

                if not (0.1 <= shape <= 10.0):
                    return -np.inf
                if scale <= 1e-10:
                    return -np.inf

                try:
                    gamma_term = special.gamma(1/shape)
                    if gamma_term <= 1e-10:
                        return -np.inf

                    z = np.abs(errors_flat - loc) / scale
                    if np.any(z > 1e10):
                        return -np.inf

                    log_norm = np.log(shape) - np.log(2 * scale) - np.log(gamma_term)
                    log_likelihood = np.sum(log_norm - z**shape)

                    if not np.isfinite(log_likelihood):
                        return -np.inf

                    return log_likelihood

                except (RuntimeWarning, FloatingPointError):
                    return -np.inf

            ndim = 3
            nwalkers = 32

            pos = np.array([loc_init, scale_init, shape_init])
            pos = pos + 1e-4 * np.random.randn(nwalkers, ndim)

            sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability)
            sampler.run_mcmc(pos, 1000, progress=False)

            chains = sampler.get_chain()
            flat_chains = chains[500:, :, :].reshape(-1, ndim)

            loc_fit = np.median(flat_chains[:, 0])
            scale_fit = np.median(flat_chains[:, 1])
            shape_fit = np.median(flat_chains[:, 2])

            hist, bins = np.histogram(errors_flat, bins='auto', density=True)
            x_data = (bins[:-1] + bins[1:]) / 2
            y_data = hist

            y_fit = self.gen_gaussian(x_data, loc_fit, scale_fit, shape_fit)

            ss_res = np.sum((y_data - y_fit) ** 2)
            ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
            r_squared = 1 - (ss_res / ss_tot)

            mae_dist = np.mean(np.abs(y_data - y_fit))

            percentiles = np.percentile(flat_chains, [16, 84], axis=0)
            uncertainties = {
                "location": float(percentiles[1, 0] - percentiles[0, 0]) / 2,
                "scale": float(percentiles[1, 1] - percentiles[0, 1]) / 2,
                "shape": float(percentiles[1, 2] - percentiles[0, 2]) / 2
            }

            return {
                "location": float(loc_fit),
                "scale": float(scale_fit),
                "shape": float(shape_fit),
                "r_squared": float(r_squared),
                "mae_error_dist": float(mae_dist),
                "uncertainties": uncertainties,
                "method": "mcmc"
            }

        except ImportError:
            print("Warning: emcee package not found. Falling back to curve_fit method.")
            return self.fit_generalized_gaussian_curve_fit(errors)
        except Exception as e:
            print(f"Error in fit_generalized_gaussian_mcmc:")
            print(f"Error type: {type(e).__name__}")
            print(f"Error details: {str(e)}")
            raise