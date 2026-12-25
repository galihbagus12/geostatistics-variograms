# Geostatistics & Variograms

![Project banner](assets/banner.svg)

Geostatistics: variograms, geothermal Monte Carlo, and gridder practice.

**Project status:** PARTIAL

## How to run

```bash
# from this repository root
jupyter notebook
```

## Special dependencies

Use `requirements.txt` in the repository root.

## Data

| File | Status |
|---|---|
| `geophysics_dataset.csv` | PRESENT |
| `bivariate_analysis.png` | PRESENT |
| `correlation_matrix.png` | PRESENT |
| `geophysical_parameter_maps.png` | PRESENT |
| `geophysics_dataset (1).csv` | PRESENT |
| `geophysics_dataset.csv` | PRESENT |
| `geothermal_power_analysis.png` | PRESENT |
| `ngunguru_dyke_anom.csv` | PRESENT |
| `ngunguru_dyke_anom.csv` | PRESENT |
| `data elevasi.xlsx` | PRESENT |
| `dataset_grav.xlsx` | PRESENT |

See `DATA_MANIFEST.md` for original paths and next actions.

## Notebooks

| Notebook | Status | Notes |
|---|---|---|
| `geophysics_dataset_analysis.ipynb` | RUNNABLE |  |
| `geostatistics_bivariate_correlation.ipynb` | RUNNABLE |  |
| `geostatistics_week6_dataset.ipynb` | RUNNABLE |  |
| `rainfall_curve_exercise.ipynb` | RUNNABLE |  |
| `rainfall_normal_distribution_exercise.ipynb` | RUNNABLE |  |
| `geothermal_monte_carlo_simulation.ipynb` | RUNNABLE |  |
| `geothermal_monte_carlo_variant.ipynb` | RUNNABLE |  |
| `empty_notebook_placeholder.ipynb` | EXCLUDE FROM PUSH |  |
| `magnetic_anomaly_tmi_correction.ipynb` | RUNNABLE |  |
| `python_gridder_dyke_anomaly.ipynb` | RUNNABLE |  |
| `variogram_dataset_grav.ipynb` | RUNNABLE |  |
| `variogram_elevation_dataset.ipynb` | RUNNABLE |  |

## Generated figures

![High-resolution PDF and CDF reproduced from the notebook formula (seed 42, N=50,000).](assets/figures/geothermal_monte_carlo.png)

*High-resolution PDF and CDF reproduced from the notebook formula (seed 42, N=50,000). Source: `geothermal_monte_carlo_simulation.ipynb`.*

![SYNTHETIC gravity grid for variogram notebooks.](assets/figures/synthetic_gravity_grid.png)

*SYNTHETIC gravity grid for variogram notebooks. Source: `synthetic demo data (tools/make_synthetic_data.py)`.*


## Notes

- Notebook outputs were cleared to keep the repository small; rerun a notebook to regenerate plots.

- **SYNTHETIC demo data:** some datasets here are generated synthetically (fixed seed 2026) 
  for teaching and reproducibility; they are not real field measurements.
