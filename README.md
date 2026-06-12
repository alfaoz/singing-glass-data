## the singing glass dataset

processed measurement data for the report *The Singing Glass: Experimental Analysis of the Effect of Liquid Volume and Density on the Resonance Frequency in a Thin-Shell Resonator*

(Physics Lab: Research Project, WBPH076-05.2025-2026.1, Team 33, University of Groningen)

acoustic spectra were recorded with the [BWM Spectrum Analysis Software](http://github.com/brokenwineglass/sas "BWM Spectrum Analysis Software")

### contents

#### `water_level/` // experiment 1: volumetric fluid loading
| file | description |
|---|---|
| `per_take_peaks.csv` | fundamental `f1_hz` and harmonics `f2_hz`, `f3_hz` per individual trial; 3 trials per volume, 10–330 mL in 10 mL steps |
| `per_level_summary.csv` | per-volume mean and standard deviation of the peak frequencies |
| `mean_spectra.csv` | trial-averaged magnitude spectrum (dB) per volume |
| `fill_heights.csv` | liquid height (mm) per volume |
| `mode30_track.csv` | tracked trajectory of the higher structural mode (~1711 Hz when unloaded); `source` says whether the point comes from the averaged spectra or from the full-resolution spectra of the individual trials |
| `metadata.csv` | per-recording acquisition parameters and analysis window |

#### `sugar_density/` // experiment 2: solute-induced density loading
| file | description |
|---|---|
| `per_take_peaks.csv` | peak frequencies per trial w/ 5 trials per concentration @ 200 mL |
| `per_level_summary.csv` | per-concentration mean and standard deviation |
| `mean_spectra.csv` | trial-averaged magnitude spectrum (dB) per concentration |
| `density_table.csv` | sugar mass, water mass, mass percent and computed solution density |
| `metadata.csv` | per-recording acquisition parameters and analysis window |

#### `calibration/` // preliminary calibration experiment
| file | description |
|---|---|
| `calibration_takes.csv` | 5 continuous-rubbing takes at a fixed 120 mL fill: rubbing rate (rev/s) w/ uncertainty, fundamental frequency, and the high member of the split rim-mode doublet |
| `cts_spectra.csv` | averaged spectrum (dB) per continuous-rubbing take, 300--2400 Hz |
| `rub_spectra.csv` | same for the five back-and-forth takes |

#### `scripts/` // analysis code

every figure and fitted number in the report regenerates from the csv's above by running the scripts in [`scripts/`](scripts/) -- see the script // figure map in [`scripts/README.md`](scripts/README.md). plain numpy / pandas / scipy / matplotlib.

### notes

- frequencies are the positions of local maxima in the trial spectra; `f1` is
  the fundamental (lower member of the rim-mode doublet where resolved), and
  `f2`, `f3` are the harmonics of the stick–slip drive.
- solution densities are computed from the measured sugar mass and the fixed
  200 mL solution volume (`density_table.csv`).
- raw audio recordings are available from the authors on request.
