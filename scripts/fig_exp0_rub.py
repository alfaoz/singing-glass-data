"""calibration experiment: back-and-forth rubbing versus continuous
rubbing, from calibration/cts_spectra.csv and calibration/rub_spectra.csv.

  fig_exp0_rub_spectra.png : the five back-and-forth takes overlaid
                             around the fundamental (companion to
                             fig_exp0_spectra.png for continuous)
  fig_exp0_harshness.png   : broadband median spectrum per excitation
                             style, showing the raised noise floor
                             between the harmonics for back-and-forth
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

cts = pd.read_csv(DATA + "calibration/cts_spectra.csv")
rub = pd.read_csv(DATA + "calibration/rub_spectra.csv")

# ------------- figure 1: the five back-and-forth takes ------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
for t in range(1, 6):
    g = rub[rub["take"] == t]
    freq = g["freq_hz"].to_numpy()
    mag = g["magnitude_db"].to_numpy()
    band = (freq >= 655) & (freq <= 705)
    ax.plot(freq[band], mag[band], lw=1.2, color=plt.cm.tab10((t - 1) / 10), label="take %d" % t)
ax.set_ylim(-55, 3)
gt.finish(ax, xlabel="frequency (Hz)", ylabel="relative magnitude (dB)", outfile=OUT + "fig_exp0_rub_spectra.png")
# move the legend out of the way of the peaks and save again
ax.legend(loc="upper left", frameon=True, edgecolor="0.6", framealpha=0.95, fancybox=False)
ax.figure.savefig(OUT + "fig_exp0_rub_spectra.png", dpi=200, bbox_inches="tight")


# ------------- figure 2: broadband median spectrum per style ------------------
# the median doesn't care about monotone transforms, so the median of the per-take dB spectra equals the dB of the median linear spectrum
def median_spectrum(df):
    table = df.pivot(index="freq_hz", columns="take", values="magnitude_db")
    return table.index.to_numpy(), table.median(axis=1).to_numpy()


freq, cts_median = median_spectrum(cts)
freq_rub, rub_median = median_spectrum(rub)

fig2, ax2 = plt.subplots(figsize=(8, 4.5))
band = (freq >= 400) & (freq <= 2300)
ax2.plot(freq[band], cts_median[band], lw=1.0, color="C0", label="continuous circular (median of 5 takes)")
ax2.plot(freq[band], rub_median[band], lw=1.0, color="C3", label="back-and-forth (median of 5 takes)")
ax2.set_ylim(-110, 5)
gt.finish(ax2, xlabel="frequency (Hz)", ylabel="relative magnitude (dB)", outfile=OUT + "fig_exp0_harshness.png")

# the numbers quoted in the text: position of f1 and the noise floor between the fundamental and the second harmonic
for name, median in (("cts", cts_median), ("rub", rub_median)):
    f1_band = (freq > 600) & (freq < 760)
    f1 = freq[f1_band][np.argmax(median[f1_band])]
    floor_band = (freq > f1 * 1.15) & (freq < f1 * 1.85)
    floor = np.median(median[floor_band])
    print("%s: f1 = %.1f Hz, median inter-harmonic floor %.0f dB rel. peak" % (name, f1, floor))
