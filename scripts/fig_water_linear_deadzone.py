"""linearised effective-height figure with the dead zone made explicit,

in the linearised variable x = h_hat^4 every height h <= h0 maps onto x = 0
output: figures/fig_water_linear_deadzone.png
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

SIG_H = 0.5   # mm, height reading uncertainty

fill = pd.read_csv(DATA + "water_level/fill_heights.csv")
height = fill["height_mm"].to_numpy(dtype=float)
H = height[-1]

# average the takes at each volume
water = pd.read_csv(DATA + "water_level/per_take_peaks.csv")
grouped = water.dropna(subset=["f1_hz"]).groupby("water_ml")["f1_hz"].agg(["mean", "std", "count"])
f1 = grouped["mean"].to_numpy()
f1_sem = (grouped["std"] / np.sqrt(grouped["count"])).to_numpy()

# added-mass ratio with the error from both f1 and the f0 reference
f0 = np.mean(f1[:2])
f0_sem = np.sqrt(np.sum(f1_sem[:2] ** 2)) / 2
y = (f0 / f1) ** 2 - 1
y_err_from_f = 2 * f0 ** 2 / f1 ** 3 * f1_sem
y_err_from_f0 = 2 * f0 / f1 ** 2 * f0_sem
y_err = np.sqrt(y_err_from_f ** 2 + y_err_from_f0 ** 2)


def effective_height(h, c_coef, h0):
    h_hat = np.clip((h - h0) / (H - h0), 0, None)
    return c_coef * h_hat ** 4


p, cov = curve_fit(effective_height, height, y, p0=[2.0, 15.0], maxfev=60000)
p_err = np.sqrt(np.diag(cov))
c_coef, h0 = p
print("quartic: C = %.2f +- %.2f, h0 = %.1f +- %.1f mm" % (c_coef, p_err[0], h0, p_err[1]))

# the linearised variable and its propagated horizontal error
h_hat4 = np.clip((height - h0) / (H - h0), 0, None) ** 4
h_hat4_err = 4 * np.clip(height - h0, 0, None) ** 3 / (H - h0) ** 4 * SIG_H

X_MIN = -0.055 # // was -0.1

fig, ax = plt.subplots(figsize=(7.5, 5.2))
ax.axvspan(X_MIN, 0, color="0.90", zorder=0)
ax.axvline(0, color="0.45", lw=1.2, ls=":")
gt.plot_series(ax, h_hat4, 1 + y, yerr=y_err, xerr=h_hat4_err, i=0, label="fundamental $f_1$")
x_line = np.linspace(0, 1, 10)
label_line = r"line $1+Cx$, $C=%.2f\pm%.2f$" % (c_coef, max(p_err[0], .01))
gt.plot_fit(ax, x_line, 1 + c_coef * x_line, i=1, label=label_line)
gt.finish(ax, xlabel=r"$\hat{h}^4=\left((h-h_0)/(H-h_0)\right)^4$", ylabel=r"$(f_0/f_1)^2$", outfile=OUT + "fig_water_linear_deadzone.png")

ax.set_xlim(X_MIN, 1.03)
ax.text(X_MIN / 2, 1 + 0.45 * np.max(y), "dead zone\n$h \\leq h_0$", ha="center", va="center", rotation=90, fontsize=10, color="0.35")
fig.savefig(OUT + "fig_water_linear_deadzone.png")
print("saved", OUT + "fig_water_linear_deadzone.png")
