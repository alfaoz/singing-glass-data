"""normalised residuals of the experiment 2 weighted linear fit.

this script repeats the fit of fig_french_results.py exactly
(y = (f0/f)^2, vertical bars from the take sem, horizontal bars from
the rho = m/V error model, x-error folded into the effective sigma)
and then plots (y_i - fit_i) / sigma_i against density. it also plots
the same residuals with respect to the parameter-free prediction
calibrated on experiment 1.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import graph_template as gt

gt.set_style()
DATA = os.path.join(HERE, "..") + os.sep
OUT = os.path.join(HERE, "..", "figures") + os.sep
os.makedirs(OUT, exist_ok=True)

water = pd.read_csv(DATA + "water_level/per_take_peaks.csv")
sugar = pd.read_csv(DATA + "sugar_density/per_take_peaks.csv")

# the empty-glass reference, as everywhere else: mean f1 of the two lowest fills of experiment 1 for flat region only
grouped1 = water.dropna(subset=["f1_hz"]).groupby("water_ml")["f1_hz"].mean()
f0 = grouped1.iloc[:2].mean()

# ------------- experiment 1 calibration -> the prediction K_pred -------------
fill = pd.read_csv(DATA + "water_level/fill_heights.csv")
volume = fill["water_ml"].to_numpy(dtype=float)
height = fill["height_mm"].to_numpy(dtype=float)
H = height[-1]

f1_water = grouped1.to_numpy()
y_water = (f0 / f1_water) ** 2 - 1


def effective_height(h, c_coef, h0):
    h_hat = np.clip((h - h0) / (H - h0), 0, None)
    return c_coef * h_hat ** 4


p_q, _ = curve_fit(effective_height, height, y_water, p0=[2.0, 15.0], maxfev=60000)
h200 = height[np.where(volume == 200)[0][0]]
k_pred = p_q[0] * ((h200 - p_q[1]) / (H - p_q[1])) ** 4
print("K_pred = %.3f (must match fig_density_french)" % k_pred)

# ------------- experiment 2 data and error model ------------------------------
grouped2 = sugar.dropna(subset=["f1_hz"]).groupby("density_g_per_mL")["f1_hz"].agg(["mean", "std", "count"])
density = grouped2.index.to_numpy()
f1_sug = grouped2["mean"].to_numpy()
f1_sug_sem = (grouped2["std"] / np.sqrt(grouped2["count"])).to_numpy()

# rho = m/V with dV = 2 dV_c (four cylinder readings) and dm = 0.1 g
DV_CYL = 1.0
DV = 2.0 * DV_CYL
mass_solution = density * 200.0
density_err = density * np.sqrt((0.1 / mass_solution) ** 2 + (DV / 200.0) ** 2)

y = (f0 / f1_sug) ** 2
y_err = 2 * f0 ** 2 / f1_sug ** 3 * f1_sug_sem


def line(x, a, k):
    return a + k * x


# weighted fit with the x-error folded into the effective sigma; the sigma depends on the slope so iterate a few times until it settles
p_lin = (1 - 0.458, 0.715)
for _ in range(4):
    sigma_eff = np.sqrt(y_err ** 2 + (p_lin[1] * density_err) ** 2)
    p_lin, cov_lin = curve_fit(line, density, y, sigma=sigma_eff, absolute_sigma=True)
err_lin = np.sqrt(np.diag(cov_lin))

residuals = (y - line(density, *p_lin)) / sigma_eff
chi2_red = np.sum(residuals ** 2) / (len(y) - 2)
print("fit check: K = %.3f +- %.3f, chi2red = %.2f (must match fig_density_french)" % (p_lin[1], err_lin[1], chi2_red))
print("normalised residuals:", np.round(residuals, 2))

# ------------- figure: residuals of the fitted line ---------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.axhspan(-1, 1, color="0.92", zorder=0)
ax.axhline(0, color="0.25", lw=1.2, ls="--", zorder=1)
label_res = "normalised residuals,\n" + r"$(y_i - \hat{y}_i)/\sigma_i$, $\chi^2_{\rm red}=%.1f$" % chi2_red
gt.plot_series(ax, density, residuals, yerr=np.ones_like(residuals), i=0, label=label_res)
gt.finish(ax, xlabel=r"solution density $\rho$ (g mL$^{-1}$)", ylabel=r"normalised residual", outfile=OUT + "fig_density_residuals.png")

# ------------- figure: residuals of the parameter-free prediction -------------
sigma_pred = np.sqrt(y_err ** 2 + (k_pred * density_err) ** 2)
residuals_pred = (y - (1 + k_pred * density)) / sigma_pred
# no fitted parameters here, so divide by n instead of n - 2
chi2_pred = np.sum(residuals_pred ** 2) / len(y)
print("prediction residuals:", np.round(residuals_pred, 1))
print("prediction chi2red = %.1f" % chi2_pred)

fig2, ax2 = plt.subplots(figsize=(8, 4.5))
ax2.axhspan(-1, 1, color="0.92", zorder=0)
ax2.axhline(0, color="0.25", lw=1.2, ls="--", zorder=1)
label_pred = "normalised residuals w.r.t. prediction\n" + r"$y=1+K_{\rm pred}\,\rho$, $K_{\rm pred}=%.2f$, $\chi^2_{\rm red}=%.0f$" % (k_pred, chi2_pred)
gt.plot_series(ax2, density, residuals_pred, yerr=np.ones_like(residuals_pred), i=0, label=label_pred)
gt.finish(ax2, xlabel=r"solution density $\rho$ (g mL$^{-1}$)", ylabel=r"normalised residual", outfile=OUT + "fig_density_residuals_pred.png")
