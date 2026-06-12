"""graph_template.py -- shared plotting style for the report figures.

every figure in the report imports this so they all look the same:
same fonts, same colours, same way of showing fits and error bars.

our conventions:
  - no titles on plots, the latex caption does that job
  - the fit model and R^2 go in the legend, typeset with r'$...$'
  - error bars on every point that has repeated measurements

run this file directly for a small demo on the water-level data.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def set_style():
    plt.rcParams.update({
        "figure.figsize": (7, 5),
        "figure.dpi": 120,
        "savefig.dpi": 200,  #600 much?
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 13,
        "legend.fontsize": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "lines.markersize": 5,
        "errorbar.capsize": 2,
        "savefig.bbox": "tight",
    })


COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
MARKERS = ["o", "s", "^", "D"]


def plot_series(ax, x, y, yerr=None, xerr=None, i=0, label=""):
    """scatter one set of measured points with error bars."""
    ax.errorbar(x, y, yerr=yerr, xerr=xerr, fmt=MARKERS[i % len(MARKERS)], color=COLORS[i % len(COLORS)], lw=1, label=label, zorder=3)


def plot_fit(ax, xfine, yfine, i=0, label=None):
    """overlay a smooth fitted curve in the matching colour.
    put the fit info (model, parameters, R^2) in the label."""
    ax.plot(xfine, yfine, "-", color=COLORS[i % len(COLORS)], lw=1.4, alpha=0.85, label=label, zorder=2)


def finish(ax, xlabel, ylabel, outfile=None):
    """label the axes, draw the legend, save. note: no title."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=True, edgecolor="0.6", framealpha=0.95, fancybox=False)
    if outfile:
        plt.savefig(outfile)
        print("saved", outfile)


"""def _demo():
    set_style()
    here = os.path.dirname(os.path.abspath(__file__))
    peaks = pd.read_csv(os.path.join(here, "..", "water_level", "per_take_peaks.csv"))

    # average the repeated takes at each volume -> mean and standard error
    grouped = peaks.groupby("water_ml")["f1_hz"].agg(["mean", "std", "count"])
    volume = grouped.index.to_numpy()
    f1 = grouped["mean"].to_numpy()
    f1_sem = (grouped["std"] / np.sqrt(grouped["count"])).to_numpy()

    # the model is linear in 1/f^2, so fit there
    def model(v, a, b, c):
        return a + b * np.exp(c * v)

    y = 1.0 / f1 ** 2 # the thing we are fitting
    y_err = 2 * f1_sem / f1 ** 3
    start = [1 / f1[0] ** 2, 1e-7, 0.01] # a, b, c initial guess for the fit
    p, cov = curve_fit(model, volume, y, p0=start, sigma=y_err, absolute_sigma=True, maxfev=20000)
    p_err = np.sqrt(np.diag(cov))

    residuals = y - model(volume, *p)
    r_squared = 1 - np.sum(residuals ** 2) / np.sum((y - y.mean()) ** 2)

    fig, ax = plt.subplots()
    plot_series(ax, volume, f1, yerr=f1_sem, xerr=0.3, i=0, label="fundamental mode")
    v_fine = np.linspace(volume.min(), volume.max(), 400)
    fit_label = r"fit $1/f^{2}=A+Be^{cV}$, $R^{2}=%.4f$" % r_squared
    plot_fit(ax, v_fine, 1 / np.sqrt(model(v_fine, *p)), i=0, label=fit_label)
    finish(ax, xlabel=r"water volume $V$ (mL)", ylabel=r"resonance frequency $f$ (Hz)", outfile="template_demo.png")

    print("c = (%.2f +/- %.2f) x10^-3 / mL" % (p[2] * 1e3, p_err[2] * 1e3))
    print("R^2 = %.4f" % r_squared)"""


if __name__ == "__main__":
    #_demo()
    print("re-enable demo please")
