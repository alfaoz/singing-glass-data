"""the french fit for both experiments s'il vous plait

fig_harmonic_ratios  normalised harmonic ratios f2/(2 f1) and f3/(3 f1)
                         versus (a) water volume and (b) solution density.
                         the ratios are formed per take and then averaged
                         per condition, so the strong correlation between
                         harmonics of one recording is handled correctly.
                         this is what justifies analysing f1 only.

fig_water_exp            exponential added-mass fit in the volume domain.
fig_water_quartic        ideal-cylinder versus effective-height quartic
                         fits in the height domain.
fig_water_linear         effective-height linearisation -> straight line.

fig_density_french       y = (f0/f1)^2 versus solution density, weighted
                         linear fit plus the parameter-free prediction
                         calibrated on experiment 1.

fig_height_volume        the filling curve h(V) with a power-law fit.

alsoDoesNumbers(TM) :)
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

# caliper-measured fill heights for V = 10..330 mL in 10 mL steps
fill = pd.read_csv(DATA + "water_level/fill_heights.csv")
volume = fill["water_ml"].to_numpy(dtype=float)
height = fill["height_mm"].to_numpy(dtype=float)
H = height[-1]  # height at the highest fill, used to normalise

SIG_H = 0.5     # mm, height reading uncertainty
SIG_VFILL = 0.3 # mL, fill increment precision (waterlevelonlyyyy)

water = pd.read_csv(DATA + "water_level/per_take_peaks.csv")
sugar = pd.read_csv(DATA + "sugar_density/per_take_peaks.csv")


def r_squared(y_obs, y_fit):
    ss_res = np.sum((y_obs - y_fit) ** 2)
    ss_tot = np.sum((y_obs - np.mean(y_obs)) ** 2)
    return 1 - ss_res / ss_tot


def fit_unweighted(model, x, y, start):
    """plain least squares. the model error is bigger than the take
    scatter here, so all points are treated equally."""
    p, cov = curve_fit(model, x, y, p0=start, maxfev=60000) #, absolute_sigma=True)
    p_err = np.sqrt(np.diag(cov))
    return p, p_err, r_squared(y, model(x, *p))


def quartic(h, c_coef, h0):
    """effective-height model: y = C * h_hat^4 with h_hat clipped at 0. aka thefrenchfit"""
    h_hat = np.clip((h - h0) / (H - h0), 0, None)
    return c_coef * h_hat ** 4


def cylinder(h, c_coef):
    """ideal-cylinder model: no dead zone, just (h/H)^4."""
    return c_coef * (h / H) ** 4


def exponential(v, a, b, c): #find where this came from @todo
    return a + b * np.exp(c * v)


def line(x, a, k):
    return a + k * x


# ===================================================== harmonic ratios
fig0, (ax_w, ax_s) = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
pairs = [(water, "water_ml", ax_w, r"liquid volume $V$ (mL)"), (sugar, "density_g_per_mL", ax_s, r"solution density $\rho$ (g mL$^{-1}$)")]
for peaks, key, ax, xlab in pairs:
    # ratio per take first, then average per condition
    d = peaks.dropna(subset=["f1_hz", "f2_hz", "f3_hz"]).copy()
    d["r2"] = d.f2_hz / (2 * d.f1_hz)
    d["r3"] = d.f3_hz / (3 * d.f1_hz)
    grouped = d.groupby(key)[["r2", "r3"]].agg(["mean", "sem"])

    x = grouped.index.to_numpy()
    mean_r2 = grouped[("r2", "mean")]
    sem_r2 = grouped[("r2", "sem")]
    mean_r3 = grouped[("r3", "mean")]
    sem_r3 = grouped[("r3", "sem")]

    # overall mean and its standard error, for the legend
    overall_r2 = mean_r2.mean()
    overall_r2_err = mean_r2.std() / np.sqrt(len(mean_r2))
    overall_r3 = mean_r3.mean()
    overall_r3_err = mean_r3.std() / np.sqrt(len(mean_r3))

    label_r2 = r"$f_2/2f_1$:  $%.4f \pm %.4f$" % (overall_r2, overall_r2_err)
    label_r3 = r"$f_3/3f_1$:  $%.4f \pm %.4f$" % (overall_r3, overall_r3_err)
    gt.plot_series(ax, x, mean_r2, yerr=sem_r2, i=1, label=label_r2)
    gt.plot_series(ax, x, mean_r3, yerr=sem_r3, i=2, label=label_r3)
    ax.axhline(1.0, color="0.3", lw=1.0, ls="--", zorder=1) #why is this not showing up in the legend? @todo
    ax.set_xlabel(xlab)
    ax.legend(frameon=True, edgecolor="0.6", framealpha=0.95, fancybox=False, fontsize=9.5)
    print("ratios (%s): r2 = %.5f +- %.5f, r3 = %.5f +- %.5f" % (key, overall_r2, overall_r2_err, overall_r3, overall_r3_err))

ax_w.set_ylabel(r"normalised harmonic ratio $f_n/(n f_1)$")
ax_w.text(0.5, -0.24, "(a) Experiment 1", transform=ax_w.transAxes, ha="center", fontsize=11)
ax_s.text(0.5, -0.24, "(b) Experiment 2", transform=ax_s.transAxes, ha="center", fontsize=11)
plt.tight_layout()
plt.savefig(OUT + "fig_harmonic_ratios.png")
print("saved", OUT + "fig_harmonic_ratios.png")

# ===================================================== experiment 1
# average the takes at each volume
grouped = water.dropna(subset=["f1_hz"]).groupby("water_ml")["f1_hz"].agg(["mean", "std", "count"]) #imightbreak @checkme
f1 = grouped["mean"].to_numpy()
f1_sem = (grouped["std"] / np.sqrt(grouped["count"])).to_numpy()

# the empty-glass reference
f0 = np.mean(f1[:2])
f0_sem = np.sqrt(np.sum(f1_sem[:2] ** 2)) / 2 #doesnt sem already account for the number of points? @checkme

# transform to the added-mass ratio and propagate the errors
y = (f0 / f1) ** 2 - 1
y_err_from_f = 2 * f0 ** 2 / f1 ** 3 * f1_sem
y_err_from_f0 = 2 * f0 / f1 ** 2 * f0_sem
y_err = np.sqrt(y_err_from_f ** 2 + y_err_from_f0 ** 2)

# the three fits of the results section
p_exp, err_exp, r2_exp = fit_unweighted(exponential, volume, y, [0.0, 1e-2, 0.015])
p_cyl, err_cyl, r2_cyl = fit_unweighted(cylinder, height, y, [2.0])
p_q, err_q, r2_q = fit_unweighted(quartic, height, y, [2.0, 15.0])
h_star = H - p_q[1]

print("f0 = %.2f +- %.2f Hz" % (f0, f0_sem))
print("exponential: c = (%.2f +- %.2f)e-3 /mL, R2 = %.4f" % (p_exp[2] * 1e3, err_exp[2] * 1e3, r2_exp))
print("pure h^4:    C = %.3f, R2 = %.4f" % (p_cyl[0], r2_cyl))
print("quartic:     C = %.3f +- %.3f, h0 = %.1f +- %.1f mm (H* = %.1f mm), R2 = %.4f" % (p_q[0], err_q[0], p_q[1], err_q[1], h_star, r2_q))

h_fine = np.linspace(0, H, 400)
v_fine = np.linspace(0, 335, 400)

# --- figure: exponential fit in the volume domain ---
figA, axA = plt.subplots(figsize=(7.5, 5.2))
gt.plot_series(axA, volume, y, yerr=y_err, xerr=SIG_VFILL, i=0, label="fundamental $f_1$") #, xerr=SIG_VFILL
label_exp = "fit $y=A+Be^{cV}$,\n" + r"$c=(%.1f\pm%.1f)\times10^{-3}$ mL$^{-1}$, $R^2=%.4f$" % (p_exp[2] * 1e3, max(err_exp[2] * 1e3, .1), r2_exp)
gt.plot_fit(axA, v_fine, exponential(v_fine, *p_exp), i=1, label=label_exp) # the fit looks good but the parameters are not very interpretable, so maybe not worth showing in the main text. @checkme
gt.finish(axA, xlabel=r"liquid volume $V$ (mL)", ylabel=r"added-mass ratio $\;(f_0/f_1)^2-1$", outfile=OUT + "fig_water_exp.png")

# --- figure: ideal cylinder versus effective height ---
figB, axB = plt.subplots(figsize=(7.5, 5.2))
gt.plot_series(axB, height, y, yerr=y_err, xerr=SIG_H, i=0, label="fundamental $f_1$")
label_cyl = r"ideal cylinder $C(h/H)^4$, $R^2=%.3f$" % r2_cyl
axB.plot(h_fine, cylinder(h_fine, *p_cyl), "--", color="0.45", lw=1.5, label=label_cyl)
label_q = "effective height,\n" + r"$h_0=(%.1f\pm%.1f)$ mm, $R^2=%.4f$" % (p_q[1], err_q[1], r2_q)
gt.plot_fit(axB, h_fine, quartic(h_fine, *p_q), i=1, label=label_q)
gt.finish(axB, xlabel=r"liquid height $h$ (mm)", ylabel=r"added-mass ratio $\;(f_0/f_1)^2-1$", outfile=OUT + "fig_water_quartic.png")

# --- figure: linearised version, y against h_hat^4 ---
figC, axC = plt.subplots(figsize=(7.5, 5.2))
h_hat4 = np.clip((height - p_q[1]) / (H - p_q[1]), 0, None) ** 4
# horizontal error: dx = 4 h_hat^3 / (H - h0) * dh
h_hat4_err = 4 * np.clip(height - p_q[1], 0, None) ** 3 / (H - p_q[1]) ** 4 * SIG_H
gt.plot_series(axC, h_hat4, 1 + y, yerr=y_err, xerr=h_hat4_err, i=0, label="fundamental $f_1$")
x_line = np.linspace(0, 1, 10)
label_line = r"line $1+Cx$, $C=%.2f\pm%.2f$" % (p_q[0], max(err_q[0], .01))
gt.plot_fit(axC, x_line, 1 + p_q[0] * x_line, i=1, label=label_line)
gt.finish(axC, xlabel=r"$\hat{h}^4=\left((h-h_0)/(H-h_0)\right)^4$", ylabel=r"$(f_0/f_1)^2$", outfile=OUT + "fig_water_linear.png")

# slope of f1 against volume at 200 mL, needed for the pour systematic of the density experiment (central difference over the neighbours)
i200 = np.where(volume == 200)[0][0]
df_dv = abs((f1[i200 + 1] - f1[i200 - 1]) / 20.0)
print("df1/dV at 200 mL: %.2f Hz/mL" % df_dv)

# ===================================================== experiment 2
grouped2 = sugar.dropna(subset=["f1_hz"]).groupby("density_g_per_mL")["f1_hz"].agg(["mean", "std", "count"])
density = grouped2.index.to_numpy()
f1_sug = grouped2["mean"].to_numpy()
f1_sug_sem = (grouped2["std"] / np.sqrt(grouped2["count"])).to_numpy()

# the parameter-free prediction: evaluate the experiment-1 quartic at the 200 mL fill height, that slope is K_pred
h200 = height[i200]
k_pred = p_q[0] * ((h200 - p_q[1]) / (H - p_q[1])) ** 4
print("water@200mL f1 = %.2f +- %.2f | sugar rho=1 f1 = %.2f +- %.2f" % (f1[i200], f1_sem[i200], f1_sug[0], f1_sug_sem[0]))

# error model for the density experiment (go check the uncertainty appendix):
#   rho = m/V, with dV = 2 dV_c (2 cylinder readings) and dm = 0.1 g
#   horizontal bars: drho = rho * sqrt((dm/m)^2 + (dV/V)^2)
#   vertical bars:   dy = (2 f0^2 / f^3) * df, with df the take sem
DV_CYL = 1.0                        # mL, one cylinder reading
DV = 2.0 * DV_CYL                   # 6june2026 15:32
mass_solution = density * 200.0     # g of solution in the glass
density_err = density * np.sqrt((0.1 / mass_solution) ** 2 + (DV / 200.0) ** 2)
print("drho range: %.4f to %.4f g/mL" % (density_err.min(), density_err.max()))

y2 = (f0 / f1_sug) ** 2
y2_err = 2 * f0 ** 2 / f1_sug ** 3 * f1_sug_sem

# weighted fit with the x-error folded into the effective sigma. the effective sigma depends on the slope, so iterate a few times
p_lin = (1 - 0.458, 0.715)
for _ in range(4):
    sigma_eff = np.sqrt(y2_err ** 2 + (p_lin[1] * density_err) ** 2)
    p_lin, cov_lin = curve_fit(line, density, y2, sigma=sigma_eff, absolute_sigma=True)
err_lin = np.sqrt(np.diag(cov_lin))
chi2_red = np.sum(((y2 - line(density, *p_lin)) / sigma_eff) ** 2) / (len(y2) - 2)
print("density: K = %.3f +- %.3f, a = %.3f +- %.3f, chi2red = %.2f | K_pred = %.3f" % (p_lin[1], err_lin[1], p_lin[0], err_lin[0], chi2_red, k_pred))

fig2, ax2 = plt.subplots(figsize=(8, 5.5)) #, sharey=True)
gt.plot_series(ax2, density, y2, yerr=y2_err, xerr=density_err, i=0, label="fundamental $f_1$")#, xerr=density_err)
rho_fine = np.linspace(0.995, 1.151, 10)
label_fit = "weighted fit $y=a+K\\rho$,\n" + r"$K=%.2f\pm%.2f$, $\chi^2_{\rm red}=%.1f$" % (p_lin[1], err_lin[1], chi2_red) #
gt.plot_fit(ax2, rho_fine, line(rho_fine, *p_lin), i=1, label=label_fit)
label_pred = "prediction calibrated on Exp. 1:\n" + r"$y=1+K_{\rm pred}\,\rho$, $K_{\rm pred}=%.2f$ (no free parameters)" % k_pred
ax2.plot(rho_fine, 1 + k_pred * rho_fine, "--", color="0.25", lw=1.6, zorder=1, label=label_pred)
gt.finish(ax2, xlabel=r"solution density $\rho$ (g mL$^{-1}$)", ylabel=r"$(f_0/f_1)^2$", outfile=OUT + "fig_density_french.png")


# ===================================================== filling curve
def power_law(v, a, v0, b):
    return a * (v + v0) ** b

p_h, err_h, r2_h = fit_unweighted(power_law, volume, height, [2.0, 20.0, 0.6])
print("h(V): h = (%.2f +- %.2f)(V + %.0f +- %.0f)^(%.3f +- %.3f) mm, R2 = %.4f" % (p_h[0], err_h[0], p_h[1], err_h[1], p_h[2], err_h[2], r2_h))

fig3, ax3 = plt.subplots(figsize=(7, 5))
gt.plot_series(ax3, volume, height, yerr=SIG_H, xerr=SIG_VFILL, i=0, label="measured fill height")
label_h = "fit $h=A\\,(V+V_0)^{\\,b}$,\n" + r"$b=%.2f\pm%.2f$, $V_0=(%.0f\pm%.0f)$ mL, $R^2=%.4f$" % (p_h[2], err_h[2], p_h[1], err_h[1], r2_h)
gt.plot_fit(ax3, v_fine, power_law(v_fine, *p_h), i=1, label=label_h)
gt.finish(ax3, xlabel=r"liquid volume $V$ (mL)", ylabel=r"liquid height $h$ (mm)", outfile=OUT + "fig_height_volume.png")
