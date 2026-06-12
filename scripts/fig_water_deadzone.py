"""height-domain quartic figure with the dead zone made explicit:
the region h < h0 is shaded and the fitted h0 is marked.

same data and same two fits as fig_water_quartic (ideal cylinder and
effective height). output: figures/fig_water_deadzone.png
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

fill = pd.read_csv(DATA + "water_level/fill_heights.csv")
height = fill["height_mm"].to_numpy(dtype=float)
H = height[-1]

# average the takes at each volume
water = pd.read_csv(DATA + "water_level/per_take_peaks.csv")
grouped = water.dropna(subset=["f1_hz"]).groupby("water_ml")["f1_hz"].agg(["mean", "std", "count"])
f1 = grouped["mean"].to_numpy()
f1_sem = (grouped["std"] / np.sqrt(grouped["count"])).to_numpy()

# added-mass ratio, with the two lowest fills as the empty-glass reference
f0 = f1[:2].mean()
y = (f0 / f1) ** 2 - 1
y_err = 2 * f0 ** 2 / f1 ** 3 * f1_sem


def cylinder(h, c_coef):
    return c_coef * (h / H) ** 4


def effective_height(h, c_coef, h0):
    h_hat = np.clip((h - h0) / (H - h0), 0, None)
    return c_coef * h_hat ** 4


p_cyl, _ = curve_fit(cylinder, height, y, p0=[2.0], maxfev=60000)
p_eff, cov_eff = curve_fit(effective_height, height, y, p0=[2.0, 15.0], maxfev=60000)
h0 = p_eff[1]
h0_err = np.sqrt(cov_eff[1, 1])
print("ideal cylinder: C = %.2f" % p_cyl[0])
print("effective height: C = %.2f, h0 = %.1f +- %.1f mm" % (p_eff[0], h0, h0_err))

fig, ax = plt.subplots(figsize=(8, 4.5))

# shade the dead zone and mark its boundary
ax.axvspan(0, h0, color="0.90", zorder=0)
ax.axvline(h0, color="0.45", lw=1.2, ls=":")
ax.text(h0 / 2, 1.55, "dead zone\n$h < h_0$", ha="center", va="center", fontsize=11, color="0.35")

h_fine = np.linspace(0, H, 400)
label_cyl = r"ideal cylinder, $1 + C(h/H)^4$, $R^2 = 0.973$"
ax.plot(h_fine, cylinder(h_fine, *p_cyl), color="0.35", lw=1.3, ls="--", label=label_cyl)
label_eff = r"effective height, $h_0 = %.1f \pm %.1f$ mm, $R^2 = 0.9985$" % (h0, h0_err)
ax.plot(h_fine, effective_height(h_fine, *p_eff), color="C0", lw=1.4, label=label_eff)
gt.plot_series(ax, height, y, yerr=y_err, xerr=np.full_like(height, 0.5), i=0, label="measured data")
gt.finish(ax, xlabel=r"liquid height $h$ (mm)", ylabel=r"added-mass ratio $(f_0/f_1)^2 - 1$", outfile=OUT + "fig_water_deadzone.png")
