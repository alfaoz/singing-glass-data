## analysis scripts

every figure and every fitted number in the report comes from these scripts, run directly on the csv's in this repo. clone, run, compare.

```sh
pip install numpy pandas scipy matplotlib
python3 fig_french_results.py  # or any other fig_*.py
```

figures land in `../figures/`

### script // figure map

| script                         | produces                                                                                                                                                                        | report section   |
|--------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------|
| `graph_template.py`            | shared styling                                                                                                                                                                  | --               |
| `fig_french_results.py`        | `fig_harmonic_ratios`, `fig_water_exp`, `fig_water_quartic`, `fig_water_linear`, `fig_density_french`, `fig_height_volume` + every fitted constant (c, C, h0, K, K_pred, chi^2) | results 6.1--6.3 |
| `fig_water_deadzone.py`        | `fig_water_deadzone` (height-domain fits w/ shaded dead zone)                                                                                                                   | results 6.2      |
| `fig_water_linear_deadzone.py` | `fig_water_linear_deadzone` (linearised fit w/ dead-zone boundary)                                                                                                              | results 6.2      |
| `fig_mode30.py`                | `fig_mode30` (higher structural mode: tracking + quartic fits)                                                                                                                  | results 6.2      |
| `fig_density_residuals.py`     | `fig_density_residuals`, `fig_density_residuals_pred`                                                                                                                           | results 6.3      |
| `fig_density_shifted.py`       | `fig_density_shifted` (declared-offset hypothesis, two panels)                                                                                                                  | results 6.3      |
| `fig_exp0_speed.py`            | `fig_exp0_spectra`, `fig_exp0_speed`                                                                                                                                            | calibration 4    |
| `fig_exp0_rub.py`              | `fig_exp0_rub_spectra`, `fig_exp0_harshness`                                                                                                                                    | calibration 4    |
| `build_dataset.py`             | rebuilds the csv's from the raw `.sarec` recordings which needs the raw audio + the [sas](https://github.com/brokenwineglass/sas) package                                       | --               |

### notes

- scripts read data via relative paths (`../water_level/...`), so run them from anywhere but keep the repo layout.
- `fig_mode30.py` tracks the higher mode through `mean_spectra.csv` itself; the four fill levels where the mode drops below the averaged-spectrum noise floor are read from `water_level/mode30_track.csv` (median over the full-resolution spectra of the individual trials).
- raw `.sarec` recordings are available from the authors on request.
