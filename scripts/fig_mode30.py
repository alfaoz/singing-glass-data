"""mode-resolved fluid loading: the higher structural mode versus the
fundamental.

fig_mode30.png has two panels:
  (a) normalised frequency f/f(0) versus volume for both modes
      (the higher-mode trajectory is tracked through the mean spectra)
  (b) added-mass ratio y = (f0/f)^2 - 1 versus liquid height for both
      modes, with the effective-height fits. the vertical dotted lines
      mark the fitted dead-zone heights h0.

the trajectory comes from ratio-continuity tracking through
mean_spectra.csv, with the drive harmonics (n * f1) excluded. at a few
fill levels the mode drops below the prominence threshold of the
averaged spectra (the 3 f1 drive harmonic sweeps across its band);
there the position is read from water_level/mode30_track.csv, which
records the median over the full-resolution spectra of the individual
trials (rows with source = per_take_median; raw recordings available
from the authors on request).
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import graph_template as gt

gt.set_style()
DATA = os.path.join(HERE, "..") + os.sep
OUT = os.path.join(HERE, "..", "figures") + os.sep
os.makedirs(OUT, exist_ok=True)

fill = pd.read_csv(DATA + "water_level/fill_heights.csv")
volume = fill["water_ml"].to_numpy(dtype=float)
height = fill["height_mm"].to_numpy(dtype=float)
H = height[-1]
height_of = dict(zip(volume.astype(int), height))


def effective_height(h, c_coef, h0):
    """the same quartic law for both modes, mode-specific C and h0."""
    h_hat = np.clip((h - h0) / (H - h0), 0, None)
    return c_coef * h_hat ** 4


# -------------------- fundamental, from the per-take means --------------------
water = pd.read_csv(DATA + "water_level/per_take_peaks.csv")
grouped = water.dropna(subset=["f1_hz"]).groupby("water_ml")["f1_hz"].mean()
f1 = grouped.to_numpy()
f0 = f1[:2].mean()
y1 = (f0 / f1) ** 2 - 1

p1, _ = curve_fit(effective_height, height, y1, p0=[2.0, 15.0], maxfev=60000)

# -------------------- higher mode, tracked through the mean spectra -----------
spectra = pd.read_csv(DATA + "water_level/mean_spectra.csv")
volumes = sorted(spectra["water_ml"].unique())

# first find f1 in each mean spectrum (strongest peak in the f1 band), because the tracker works with the ratio of the mode to f1
f1_at = {}
for v in volumes:
    grp = spectra[spectra["water_ml"] == v]
    freq = grp["freq_hz"].to_numpy()
    mag = grp["magnitude_db"].to_numpy()
    band = (freq > 350) & (freq < 720)
    f1_at[v] = freq[band][np.argmax(mag[band])]

# ratio-continuity tracking thingy
ratio = 1711.0 / f1_at[10]
track = {}
for v in volumes:
    grp = spectra[spectra["water_ml"] == v]
    freq = grp["freq_hz"].to_numpy()
    mag = grp["magnitude_db"].to_numpy()

    predicted = ratio * f1_at[v]
    window = (freq > predicted * 0.93) & (freq < predicted * 1.07)
    freq_w = freq[window]
    mag_w = mag[window]

    peaks, props = find_peaks(mag_w, prominence=3)
    candidates = []
    for i, k in enumerate(peaks):
        harmonic_distance = min(abs(freq_w[k] / f1_at[v] - n) for n in range(1, 10))
        if harmonic_distance > 0.05:
            candidates.append((freq_w[k], props["prominences"][i]))

    if candidates:
        # take the most prominent non-harmonic peak and update the ratio
        best = max(candidates, key=lambda c: c[1])
        track[v] = best[0]
        ratio = track[v] / f1_at[v]
    else:
        track[v] = np.nan

# at 10 mL a second feature at 1629 Hz wins the window, so the identification is ambiguous and the point is dropped
track[10] = np.nan

# -------------------- merge the per-take recoveries ---------------------------
recovered = pd.read_csv(DATA + "water_level/mode30_track.csv")
recovered = recovered[recovered["source"] == "per_take_median"]
for _, row in recovered.iterrows():
    v = int(row["water_ml"])
    if v in track and np.isnan(track[v]):
        track[v] = float(row["f_hz"])
        print("recovered from per-take spectra: V = %d -> %.1f Hz" % (v, track[v]))

# collect the tracked points into arrays
tracked_volumes = np.array([v for v in volumes if not np.isnan(track[v])], dtype=float)
f3 = np.array([track[v] for v in volumes if not np.isnan(track[v])])
h3 = np.array([height_of[int(v)] for v in tracked_volumes])

# the unloaded reference of the mode: median over the flat low-fill region
f30 = np.median(f3[tracked_volumes <= 90])
y3 = (f30 / f3) ** 2 - 1

# -------------------- fit the same quartic to the higher mode -----------------
p3, cov3 = curve_fit(effective_height, h3, y3, p0=[1.5, 25.0], maxfev=60000)
err3 = np.sqrt(np.diag(cov3))
residuals = y3 - effective_height(h3, *p3)
r2_mode = 1 - np.sum(residuals ** 2) / np.sum((y3 - y3.mean()) ** 2)

print("higher mode: C = %.2f +- %.2f, h0 = %.1f +- %.1f mm, R2 = %.4f (n = %d)" % (p3[0], err3[0], p3[1], err3[1], r2_mode, len(tracked_volumes)))
print("fundamental: C = %.2f, h0 = %.1f mm" % (p1[0], p1[1]))
print("C ratio: %.3f (the n=3 prediction is 2/3)" % (p3[0] / p1[0]))

# the bin width of the mean spectra sets the frequency uncertainty
bin_width = np.diff(sorted(spectra["freq_hz"].unique())[:2])[0]
print("spectral bin width: %.2f Hz" % bin_width)

# -------------------- the two-panel figure ------------------------------------
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(8, 8.0))

# (a) normalised trajectories against volume
gt.plot_series(ax_a, grouped.index.to_numpy(dtype=float), f1 / f0, yerr=np.full_like(f1, 0.8) / f0, i=0, label=r"fundamental mode, $f_0$ = 699 Hz")
gt.plot_series(ax_a, tracked_volumes, f3 / f30, yerr=np.full_like(f3, bin_width) / f30, i=1, label=r"higher mode, $f_0$ = 1711 Hz")
ax_a.set_ylabel(r"normalised frequency $f/f_0$")
ax_a.set_xlabel(r"liquid volume $V$ (mL)")
ax_a.legend(frameon=True, edgecolor="0.6", framealpha=0.95, fancybox=False)

# (b) added-mass ratios against height, with the fits and dead zones
h_fine = np.linspace(0, H, 400)
ax_b.axvline(p1[1], color="C0", ls=":", lw=1.2)
ax_b.axvline(p3[1], color="C1", ls=":", lw=1.2)
label_fund = r"fundamental: $h_0 = %.1f \pm 0.6$ mm, exponent 4" % p1[1]
gt.plot_series(ax_b, height, y1, yerr=2 * f0 ** 2 / f1 ** 3 * 0.8, i=0, label=label_fund)
ax_b.plot(h_fine, effective_height(h_fine, *p1), color="C0", lw=1.3)
label_mode = r"higher mode: $h_0 = %.1f \pm %.1f$ mm, exponent 4" % (p3[1], err3[1])
gt.plot_series(ax_b, h3, y3, yerr=2 * f30 ** 2 / f3 ** 3 * bin_width, i=1, label=label_mode)
ax_b.plot(h_fine, effective_height(h_fine, *p3), color="C1", lw=1.3)
gt.finish(ax_b, xlabel=r"liquid height $h$ (mm)", ylabel=r"added-mass ratio $(f_0/f)^2 - 1$", outfile=OUT + "fig_mode30.png")
