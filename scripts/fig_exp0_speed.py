"""calibration experiment: rubbing-speed independence figures.

made from the five continuous-rubbing takes at a fixed 120 mL fill
(calibration/calibration_takes.csv and calibration/cts_spectra.csv):

  fig_exp0_spectra.png : averaged spectra of the five takes around the
                         fundamental, rim-mode doublet visible
  fig_exp0_speed.png   : f1 (low doublet member) against the rubbing rate

the rubbing rates are the rotation rates set during the session; their
uncertainties come from the spread of the cycle intervals in the
smartphone luminance trace.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import graph_template as gt

gt.set_style()
DATA = os.path.join(HERE, "..") + os.sep
OUT = os.path.join(HERE, "..", "figures") + os.sep
os.makedirs(OUT, exist_ok=True)

takes = pd.read_csv(DATA + "calibration/calibration_takes.csv")
spectra = pd.read_csv(DATA + "calibration/cts_spectra.csv")

# ------------- figure 1: the five spectra overlaid ----------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
for _, row in takes.iterrows():
    t = int(row["take"])
    g = spectra[spectra["take"] == t]
    freq = g["freq_hz"].to_numpy()
    mag = g["magnitude_db"].to_numpy()
    band = (freq >= 655) & (freq <= 705)
    label = "take %d, %.2f rev/s" % (t, row["rub_rate_rev_per_s"])
    ax.plot(freq[band], mag[band], lw=1.2, color=plt.cm.tab10((t - 1) / 10), label=label)
ax.set_ylim(-55, 3)
gt.finish(ax, xlabel="frequency (Hz)", ylabel="relative magnitude (dB)", outfile=OUT + "fig_exp0_spectra.png")
# move the legend out of the way of the peaks and save again
ax.legend(loc="upper left", frameon=True, edgecolor="0.6", framealpha=0.95, fancybox=False)
ax.figure.savefig(OUT + "fig_exp0_spectra.png", dpi=200, bbox_inches="tight")

# ------------- figure 2: f1 against the rubbing rate --------------------------
f1 = takes["f1_hz"].to_numpy()
rate = takes["rub_rate_rev_per_s"].to_numpy()
rate_err = takes["rate_err_rev_per_s"].to_numpy()

f1_mean = f1.mean()
f1_spread = f1.std(ddof=1)
print("f1 = %.2f +- %.2f Hz across the takes" % (f1_mean, f1_spread))

fig2, ax2 = plt.subplots(figsize=(8, 4.5))
label_mean = r"mean $f_1 = %.1f \pm %.1f$ Hz" % (f1_mean, f1_spread)
ax2.axhline(f1_mean, color="0.25", lw=1.2, ls="--", zorder=1, label=label_mean)
gt.plot_series(ax2, rate, f1, yerr=np.full_like(f1, 0.8), xerr=rate_err, i=0, label="individual takes")
ax2.set_ylim(f1_mean - 8, f1_mean + 8)
gt.finish(ax2, xlabel="rubbing rate (rev/s)", ylabel=r"fundamental frequency $f_1$ (Hz)", outfile=OUT + "fig_exp0_speed.png")
