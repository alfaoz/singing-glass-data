"""rebuild the dataset csv's from the sarec fıles.

needs the raw recordings,
placed under:
    raw/water_level/<ml>t<take>.sarec       e.g. 120t2.sarec
    raw/sugar_density/<g>t<take>.sarec      e.g. 60t4.sarec
                                            (the 0 g baseline is the water 200t<take>.sarec files)

plus the spectrumanalyzer package; https://github.com/brokenwineglass/sas

outputs per experiment:
   per_take_peaks.csv     one row per (level, take): tracked f1/f2/f3
   per_level_summary.csv  one row per level: n_takes, mean-spectrum f1/f2/f3
   mean_spectra.csv       long format: level, freq_hz, magnitude_db
   metadata.csv           one row per .sarec: acquisition parameters

how the peaks are picked:
   - take only the fft frames inside the file's saved selection
   - average across frames in linear power, convert back to db
   - prominence-filtered local maxima with parabolic refinement
   - f1/f2/f3 are tracked by continuity across levels (a structural
     mode appears between f2 and f3 at high fill, and picking the
     loudest peaks would jump onto it)
   - per-take f1/f2/f3 = the take's peak nearest to the level's
     mean-tracked frequency, within 6% relative tolerance
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from spectrumanalyzer.session import load_sarec
from spectrumanalyzer.analysis import find_spectrum_peaks

HERE = Path(__file__).parent
RAW = HERE / ".." / "raw"
OUT_WATER = HERE / ".." / "water_level"
OUT_SUGAR = HERE / ".." / "sugar_density"

F_MIN_HZ = 200.0
F_MAX_HZ = 5500.0
GRID_N = 4096
GRID = np.linspace(0.0, F_MAX_HZ, GRID_N)
GUIDE_TOL = 0.10 # tracking window, relative // was 0.15 // was 0.20 // was 0.6
TRIAL_TOL = 0.06 # per-take snapping window, relative // was 0.01 // was 0.05 // was 0.08

NAME_RE = re.compile(r"^(\d+)t(\d+)$", re.IGNORECASE) #pleasedonttouchthisregexthankyou


def avg_spectrum(session):
    """mean spectrum of the frames inside the saved selection window,
    averaged in linear power."""
    sr = session["sample_rate"]
    block = max(1, int(session["block_size"]))
    history = session["fft_history_db"]
    sel0 = float(session["selection_start"])
    sel1 = float(session["selection_end"])
    if sel1 > sel0:
        row0 = max(0, int(sel0 * sr / block))
        row1 = min(len(history), int(sel1 * sr / block))
    else:
        row0, row1 = 0, len(history)
    linear = np.power(10.0, history[row0:row1] / 20.0).astype(np.float64) #!!! careful with the precision here, the mean of linear can be very small and cause -inf in db if it underflows; using float64 seems to help a lot, but adding a tiny offset just in case
    db = 20.0 * np.log10(np.mean(linear, axis=0) + 1e-12)
    freqs = np.fft.rfftfreq(session["fft_size"], 1.0 / sr)
    return freqs, db, int(sr), int(session["fft_size"])


def peak_freqs(db, sr, nfft):
    """sorted peak frequencies in the analysis band."""
    peaks = find_spectrum_peaks(db, sr, nfft)
    return np.array(sorted(f for f, _v, _p in peaks if F_MIN_HZ <= f <= F_MAX_HZ)) #lowkey these are the same peaks used for tracking, so maybe we should save them instead of re-finding them? @todo


def nearest(arr, target, rel_tol):
    """closest entry of arr to target, or None if it misses the window."""
    if len(arr) == 0:
        return None
    i = int(np.argmin(np.abs(arr - target))) # peaks are in float32 and the target is float64 be careful lol
    if abs(arr[i] - target) <= rel_tol * target:
        return float(arr[i])
    return None


def collect(files_by_level):
    """load every take of every level and build the per-level mean spectra."""
    out = {}
    for level in sorted(files_by_level):
        takes = []
        reference = None
        for f in files_by_level[level]:
            try:
                session = load_sarec(str(f))
            except Exception as e:
                print("  skip %s: %s" % (f.name, e))
                continue
            freqs, db, sr, nfft = avg_spectrum(session)
            sel0 = float(session["selection_start"])
            sel1 = float(session["selection_end"])
            row = {"file": f, "freqs": freqs, "db": db, "sr": sr, "nf": nfft, "sel_start_s": sel0, "sel_end_s": sel1}
            takes.append(row)
            if reference is None:
                reference = (freqs, sr, nfft)
        if not takes:
            continue

        # average the takes linear pow. for the level mean spect.
        freqs0, sr0, nfft0 = reference
        linear_sum = np.zeros_like(freqs0)
        for row in takes:
            db_interp = np.interp(freqs0, row["freqs"], row["db"])
            linear_sum += np.power(10.0, db_interp / 20.0)
        mean_db = 20.0 * np.log10(linear_sum / len(takes) + 1e-12)

        peak_arrs = [peak_freqs(row["db"], row["sr"], row["nf"]) for row in takes]
        out[level] = {"takes": takes, "mean": (freqs0, mean_db, sr0, nfft0), "peak_arrs": peak_arrs}
        print("  level %s: %d take(s)" % (level, len(takes)))
    return out


def track(levels, data):
    """follow f1, f2, f3 through the level mean spectra by continuity."""
    first = levels[0]
    freqs, db, sr, nfft = data[first]["mean"]
    peaks = find_spectrum_peaks(db, sr, nfft)
    peaks = [p for p in peaks if F_MIN_HZ <= p[0] <= F_MAX_HZ]
    if not peaks:
        raise RuntimeError("no peaks in the mean spectrum at level %s" % first)

    # anchor first peak after 40hz~ ambient hum thing, then do the 2 f1 and 3 f1 tracking
    f1_0 = sorted(peaks, key=lambda p: -p[1])[0][0]
    all_freqs = np.array(sorted(p[0] for p in peaks))
    f2_0 = nearest(all_freqs, 2 * f1_0, 0.06) or 2 * f1_0
    f3_0 = nearest(all_freqs, 3 * f1_0, 0.06) or 3 * f1_0
    traj = {1: [f1_0], 2: [f2_0], 3: [f3_0]}

    # for every next level, predict each mode by extrapolating the last two positions and snap to the nearest peak in the window
    for idx in range(1, len(levels)):
        level = levels[idx]
        freqs, db, sr, nfft = data[level]["mean"]
        all_freqs = peak_freqs(db, sr, nfft)
        for m in (1, 2, 3):
            t = traj[m]
            if len(t) >= 2:
                predicted = 2 * t[-1] - t[-2]
            else:
                predicted = t[-1]
            snapped = nearest(all_freqs, predicted, GUIDE_TOL) #!!!scary
            t.append(snapped if snapped is not None else predicted)
    return traj


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    return "%.*f" % (nd, x)


def write_experiment(name, levels, data, traj, out_dir, level_meta):
    """level_meta(level) returns the condition columns for that level."""
    per_take_rows = []
    summary_rows = []
    metadata_rows = []
    for idx, level in enumerate(levels):
        for ti, row in enumerate(data[level]["takes"]):
            peak_arr = data[level]["peak_arrs"][ti]
            out_row = dict(level_meta(level))
            out_row["take"] = ti + 1
            out_row["filename"] = row["file"].name
            for m in (1, 2, 3):
                snapped = nearest(peak_arr, traj[m][idx], TRIAL_TOL)
                out_row["f%d_hz" % m] = fmt(snapped, 3)
            per_take_rows.append(out_row)

            meta_row = dict(level_meta(level))
            meta_row["take"] = ti + 1
            meta_row["filename"] = row["file"].name
            meta_row["sample_rate_hz"] = row["sr"]
            meta_row["fft_size"] = row["nf"]
            meta_row["selection_start_s"] = fmt(row["sel_start_s"], 6)
            meta_row["selection_end_s"] = fmt(row["sel_end_s"], 6)
            metadata_rows.append(meta_row)

        sum_row = dict(level_meta(level))
        sum_row["n_takes"] = len(data[level]["takes"])
        for m in (1, 2, 3):
            sum_row["f%d_hz" % m] = fmt(traj[m][idx], 3)
        summary_rows.append(sum_row)

    meta_keys = list(level_meta(levels[0]).keys())
    write_csv(out_dir / "per_take_peaks.csv", meta_keys + ["take", "filename", "f1_hz", "f2_hz", "f3_hz"], per_take_rows)
    write_csv(out_dir / "per_level_summary.csv", meta_keys + ["n_takes", "f1_hz", "f2_hz", "f3_hz"], summary_rows)
    write_csv(out_dir / "metadata.csv", meta_keys + ["take", "filename", "sample_rate_hz", "fft_size", "selection_start_s", "selection_end_s"], metadata_rows)

    # mean spectra in long format resampled to a common grid
    spectrum_rows = []
    for level in levels:
        freqs, db, _sr, _nfft = data[level]["mean"]
        db_grid = np.interp(GRID, freqs, db)
        meta = level_meta(level)
        for f_hz, value in zip(GRID, db_grid):
            row = dict(meta)
            row["freq_hz"] = "%.3f" % f_hz
            row["magnitude_db"] = "%.3f" % value
            spectrum_rows.append(row)
    write_csv(out_dir / "mean_spectra.csv", meta_keys + ["freq_hz", "magnitude_db"], spectrum_rows)

    print("  wrote %s: %d take rows, %d levels, %d spectrum rows" % (name, len(per_take_rows), len(summary_rows), len(spectrum_rows))) #tbh the number of spectrum rows is pretty much just a sanity check that the grid resampling worked and we have a row for every level and every grid point; if this number is too low, we probably lost some levels in the process


def scan(folder):
    """group the .sarec files in a folder by their level number."""
    files = defaultdict(list)
    for f in sorted(folder.glob("*.sarec")):
        m = NAME_RE.match(f.stem)
        if m:
            files[int(m.group(1))].append(f)
    return files


def main():
    # -------------------- water-level experiment --------------------
    print("\n[water level] scanning", RAW / "water_level")
    water_files = scan(RAW / "water_level")
    water = collect(water_files)
    water_levels = [L for L in sorted(water_files) if L in water]
    water_traj = track(water_levels, water)
    write_experiment("water_level", water_levels, water, water_traj, OUT_WATER, lambda L: {"water_ml": L})

    # -------------------- sugar-density experiment --------------------
    densities = {}
    with (OUT_SUGAR / "density_table.csv").open() as fh:
        for row in csv.DictReader(fh):
            grams = int(row["sugar_added_g"])
            densities[grams] = (float(row["mass_percent_sugar"]), float(row["density_g_per_mL"]))

    print("\n[sugar density] scanning", RAW / "sugar_density")
    sugar_files = scan(RAW / "sugar_density")
    sugar = collect(sugar_files)
    sugar_levels = [g for g in sorted(sugar_files) if g in sugar and g in densities] # some with density info, some without
    sugar_traj = track(sugar_levels, sugar)

    def sugar_meta(grams):
        percent, rho = densities[grams]
        return {"sugar_added_g": grams, "mass_percent_sugar": fmt(percent, 3), "density_g_per_mL": fmt(rho, 3)}

    write_experiment("sugar_density", sugar_levels, sugar, sugar_traj, OUT_SUGAR, sugar_meta)
    print("\nfinished, csv's written next to the scripts folder")


if __name__ == "__main__":
    main()
