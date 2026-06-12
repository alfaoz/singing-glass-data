"""density data with a declared hypothetical: the five highest
concentrations shifted down by one common offset delta.

two panels:
  top:    measured data (same error bars as fig_density_french), the
          shifted points, and the prediction line. the legend only
          carries the two reduced chi^2 values, the explanation lives
          in the latex caption.
  bottom: normalised residuals of the shifted data with respect to
          the prediction.

output: figures/fig_density_shifted.png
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

# empty-glass reference from experiment 1
grouped1 = water.dropna(subset=["f1_hz"]).groupby("water_ml")["f1_hz"].mean()
f0 = grouped1.iloc[:2].mean()

# ------------- experiment 1 calibration -> K_pred -----------------------------
fill = pd.read_csv(DATA + "water_level/fill_heights.csv")
volume = fill["water_ml"].to_numpy(dtype=float)
height = fill["height_mm"].to_numpy(dtype=float)
H = height[-1]
y_water = (f0 / grouped1.to_numpy()) ** 2 - 1


def effective_height(h, c_coef, h0):
    h_hat = np.clip((h - h0) / (H - h0), 0, None)
    return c_coef * h_hat ** 4


p_q, _ = curve_fit(effective_height, height, y_water, p0=[2.0, 15.0], maxfev=60000)
h200 = height[volume == 200][0]
k_pred = p_q[0] * ((h200 - p_q[1]) / (H - p_q[1])) ** 4

# ------------- experiment 2 data, same error model as everywhere else ---------
grouped2 = sugar.dropna(subset=["f1_hz"]).groupby("density_g_per_mL")["f1_hz"].agg(["mean", "std", "count"])
density = grouped2.index.to_numpy()
f1_sug = grouped2["mean"].to_numpy()
f1_sug_sem = (grouped2["std"] / np.sqrt(grouped2["count"])).to_numpy()

mass_solution = density * 200.0
density_err = density * np.sqrt((0.1 / mass_solution) ** 2 + (2.0 / 200.0) ** 2)

y = (f0 / f1_sug) ** 2
y_err = 2 * f0 ** 2 / f1_sug ** 3 * f1_sug_sem

# effective sigma for the chi^2, with the x-error projected through the prediction slope
sigma = np.sqrt(y_err ** 2 + (k_pred * density_err) ** 2)
prediction = 1 + k_pred * density

# ------------- the shift: error-weighted mean offset of the last five ---------
last_five = slice(6, 11)
weights = 1 / sigma[last_five] ** 2
delta = np.sum(weights * (y[last_five] - prediction[last_five])) / np.sum(weights)

y_shifted = y.copy()
y_shifted[last_five] = y[last_five] - delta

# chi^2 before and after. the shifted version loses one degree of freedom because delta was estimated from the data
chi2_before = np.sum(((y - prediction) / sigma) ** 2) / len(y)
chi2_after = np.sum(((y_shifted - prediction) / sigma) ** 2) / (len(y) - 1)
residuals_shifted = (y_shifted - prediction) / sigma
print("delta = %.4f, chi2red %.1f -> %.1f" % (delta, chi2_before, chi2_after))

# ------------- the two-panel figure --------------------------------------------
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})

rho_fine = np.linspace(0.995, 1.151, 200)
label_pred = r"prediction $y = 1 + K_{\rm pred}\,\rho$, $K_{\rm pred}=%.2f$" % k_pred
ax_top.plot(rho_fine, 1 + k_pred * rho_fine, color="0.25", lw=1.4, ls="--", label=label_pred)

# dotted connectors between each measured point and its shifted twin
for i in range(6, 11):
    ax_top.plot([density[i], density[i]], [y[i], y_shifted[i]], ls=":", lw=1.1, color="0.55", zorder=1)

label_meas = r"measured data, $\chi^2_{\rm red} = %.0f$" % chi2_before
gt.plot_series(ax_top, density, y, yerr=y_err, xerr=density_err, i=0, label=label_meas)
label_shift = r"shifted data, $\chi^2_{\rm red} = %.1f$" % chi2_after
gt.plot_series(ax_top, density[last_five], y_shifted[last_five], yerr=y_err[last_five], xerr=density_err[last_five], i=1, label=label_shift)
ax_top.set_ylabel(r"$(f_0/f_1)^2$")
ax_top.legend(frameon=True, edgecolor="0.6", framealpha=0.95, fancybox=False)

ax_bot.axhspan(-1, 1, color="0.92", zorder=0)
ax_bot.axhline(0, color="0.25", lw=1.2, ls="--", zorder=1)
gt.plot_series(ax_bot, density, residuals_shifted, yerr=np.ones_like(density), i=0, label="residuals after shift")
gt.finish(ax_bot, xlabel=r"solution density $\rho$ (g mL$^{-1}$)", ylabel="normalised residual", outfile=OUT + "fig_density_shifted.png")
