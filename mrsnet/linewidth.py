import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def lorentzian(x, a, c, d, f0):
    """Lorentzian function."""
    # print(a,c,d,f0)
    # print("x:",x)
    # for v in x:
    #     print(v , a * c ** 2 / (c ** 2 + (v - f0) ** 2) + d)
    # print("v", a * c ** 2 / (c ** 2 + (x - f0) ** 2) + d)

    return a * c ** 2 / (c ** 2 + (x - f0) ** 2) + d


def fit_lorentz(f, FT, folder, omega, color='orange', loc='best'):
    """
    Fit the Lorentzian to the data in the given frequency range.

    Parameters:
    - f: frequency range
    - FT: fourier spectrum
    - f1: left fitting limit
    - f2: right fitting limit
    - color: color choice for the plot
    - loc: legend location

    Returns:
    - popt: optimized parameters for the lorentzian fit
    - error: fitting error
    """

    # Identify the frequency range to fit

    f = f
    FT = FT

    # Initial guess
    max_index = np.argmax(np.abs(FT))
    #print(max_index)
    Max1 = FT[max_index] * np.sign(FT[max_index])
    #print(Max1)
    f0 = f[max_index]
    #print(f0)
    c0 = max(1 / omega, 1e-4)

    #print(c0)
    initial_guess = [Max1, c0, 0, f0]

    # Fit the data
    popt, _ = curve_fit(lorentzian, f, FT, p0=initial_guess)
    #popt = initial_guess
    # Plotting
    plt.plot(f, FT, 'dodgerblue', linewidth=2)
    plt.gca().invert_xaxis()  # Reverse x-axis
    plt.plot(f, lorentzian(f, *popt), color, linewidth=2)
    plt.xlabel('Frequency (ppm), No shift', fontsize=14)
    plt.ylabel('Spectrum (arb. units)', fontsize=14)
    legend_str = f"L-fit ν0={abs(popt[3]):.2f}ppm\na={abs(popt[0]):.2f}, c={abs(popt[1]) *omega:.3f}Hz"
    plt.legend(['Spectrum', legend_str], loc=loc, fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.savefig(folder, dpi=200)
    #plt.show(block=True)
    plt.close()
    # Calculate the fitting error
    error = lorentzian(f, *popt) - FT

    return popt, np.linalg.norm(error)














# Example usage:
# f = np.array([...])  # Your frequency data here
# FT = np.array([...])  # Your Fourier spectrum data here
# fit_results, error = fit_lorentz(f, FT, f1, f2, color='r', loc='upper right')
