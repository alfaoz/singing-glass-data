# The Singing Glass — dataset

Processed measurement data for the report *The Singing Glass: Experimental
Analysis of the Effect of Liquid Volume and Density on the Resonance Frequency
in a Thin-Shell Resonator* (Physics Lab: Research Project,
WBPH076-05.2025-2026.1, Team 33, University of Groningen).

Acoustic spectra were recorded with the FFT Spectrum Analysis Software
(sampling rate 44.1 kHz, FFT size 32768, frequency resolution ~1.35 Hz) from a
stemmed wine glass excited by continuous circular rubbing of the rim.

## Contents

### `water_level/` — Experiment 1: volumetric fluid loading
| file | description |
|---|---|
| `per_take_peaks.csv` | fundamental `f1_hz` and harmonics `f2_hz`, `f3_hz` per individual trial; 3 trials per volume, 10–330 mL in 10 mL steps |
| `per_level_summary.csv` | per-volume mean and standard deviation of the peak frequencies |
| `mean_spectra.csv` | trial-averaged magnitude spectrum (dB) per volume, 0–5500 Hz |
| `fill_heights.csv` | caliper-measured liquid height (mm) per volume |
| `metadata.csv` | per-recording acquisition parameters and analysis window |

### `sugar_density/` — Experiment 2: solute-induced density loading
| file | description |
|---|---|
| `per_take_peaks.csv` | peak frequencies per trial; 5 trials per concentration, 0–100 g added sugar at fixed 200 mL |
| `per_level_summary.csv` | per-concentration mean and standard deviation |
| `mean_spectra.csv` | trial-averaged magnitude spectrum (dB) per concentration |
| `density_table.csv` | sugar mass, water mass, mass percent and computed solution density |
| `metadata.csv` | per-recording acquisition parameters and analysis window |

### `calibration/` — preliminary calibration experiment
| file | description |
|---|---|
| `calibration_takes.csv` | five continuous-rubbing takes at a fixed 120 mL fill: rubbing rate (rev/s), fundamental frequency, and the high member of the split rim-mode doublet |

## Notes

- Frequencies are the positions of local maxima in the trial spectra; `f1` is
  the fundamental (lower member of the rim-mode doublet where resolved), and
  `f2`, `f3` are the harmonics of the stick–slip drive.
- Solution densities are computed from the measured sugar mass and the fixed
  200 mL solution volume (`density_table.csv`).
- Raw audio recordings are available from the authors on request.
