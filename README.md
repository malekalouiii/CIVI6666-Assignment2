# ENGR 6666 – Assignment 2: Bias-correcting, evaluating and applying future temperature projections

Location: Yellowknife, NT (ECCC station 2204100, Yellowknife A). Baseline 1961–1990, future 2061–2090.
Variable: daily mean air temperature (°C).

## Requirements

Python 3.9+ with:

```
pip3 install pandas numpy scipy matplotlib xarray netCDF4 requests
```

## Run order

All scripts are run from the repository folder; outputs go to `output_a2/`.

**Input from Assignment 1.** `output/all_daily_1961-1990.csv` (daily Tmax, Tmin, Tmean for the ECCC station, NCEP–NCAR R1 and historical CanESM5, 1961–1990) is included in this repository, so Steps 2–4 run without the Assignment 1 code. It was produced by the Assignment 1 scripts (repository: (https://github.com/malekalouiii/CIVI6666-A1-Yellowknife)).

| Step | Script | What it does | Main output |
|---|---|---|---|
| 1 | `a2_step1b_download_tas_aws.py` | Downloads CanESM5 daily tas for SSP1-2.6, SSP2-4.5, SSP3-7.0 and SSP5-8.5 (2061–2090) for the Yellowknife cell from the NEX-GDDP-CMIP6 AWS mirror; K → °C. Historical tas (1961–1990) is also downloaded, but used only to check that it equals the Assignment 1 Tmean (calibration uses the Assignment 1 series). | `output_a2/canesm5_tas_daily.csv` |
| 2 | `a2_step2_bias_correction_p1_p2.py` | Five monthly bias-correction methods (SH, BC, DEL, CF, QM) × two references (station, NCEP); 40 future series; P2 metrics | `output_a2/bc_series.csv`, P1 and P2 tables, Figure 1 |
| 3 | `a2_step3_p3_p4.py` | P3 monthly/seasonal/annual means and warming; P4 Sen's slope and Mann–Kendall | P3 and P4 tables, Figures 2–3 |
| 4 | `a2_step4_p5_p6.py` | P5 warming thresholds and public graphic; P6 annual maxima, GEV fits, return levels, design temperature | P5 and P6 tables, Figures 4–6 |

```
python3 a2_step1b_download_tas_aws.py      # ~30-60 min, ~1 GB temporary disk; re-run to resume
python3 a2_step2_bias_correction_p1_p2.py
python3 a2_step3_p3_p4.py
python3 a2_step4_p5_p6.py
```

`a2_step1_download_tas.py` is an alternative to Step 1 using NASA NCCS THREDDS/OPeNDAP (same data, nearest-cell subset only). It was not used because the THREDDS service was unavailable during retrieval; Step 1b gives the same output file.

**Not included (size limits; recreated by the scripts):** `output_a2/bc_series.csv` (33 MB, all corrected daily series; written by Step 2) and `output_a2/_tmp_nc/` (temporary download cache of Step 1).

## Data inventory

| Dataset | Source | Variables, conversion | Location | Calendar | Period, days |
|---|---|---|---|---|---|
| ECCC station 2204100 (Yellowknife A) | ECCC historical climate archive (MSC GeoMet API) | Tmax, Tmin (°C); Tmean = (Tmax+Tmin)/2 | 62.46°N, 114.44°W | Gregorian | 1961–1990, 10,957 (0 missing) |
| NCEP–NCAR Reanalysis 1 (T62) | NOAA PSL THREDDS (OPeNDAP) | tmax.2m, tmin.2m (K − 273.15); Tmean = (Tmax+Tmin)/2 | 61.90°N, 114.38°W (62 km) | Gregorian (UTC days) | 1961–1990, 10,957 (0 missing) |
| CanESM5 historical, NEX-GDDP-CMIP6 v2.0, r1i1p1f1 (0.25°) | NASA NCCS THREDDS (Assignment 1) | tasmax, tasmin (K − 273.15); Tmean = (Tmax+Tmin)/2 | 62.375°N, 114.375°W (10 km) | 365-day | 1961–1990, 10,950 (0 missing) |
| CanESM5 SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP5-8.5, NEX-GDDP-CMIP6 v2.0, r1i1p1f1 (0.25°) | AWS Open Data mirror, `s3://nex-gddp-cmip6` | tas (K − 273.15) | same cell | 365-day | 2061–2090, 4 × 10,950 (0 missing) |

Check: downloaded historical tas equals (tasmax+tasmin)/2 from Assignment 1 (max. difference < 0.0001 °C; `output_a2/check_tas_vs_tmaxtmin.csv`).

## Outputs used in the report (`output_a2/`)

| Report item | File |
|---|---|
| Table 2 – monthly calibration parameters | `P1_calibration_parameters.csv` |
| Table 3 – effect of each calibration on future series | `P1_table2_adjustment.csv` |
| Table 4 – annual means of the 40 series | printed by Step 2 (from `bc_series.csv`) |
| Figure 1 – calibration | `P1_fig_calibration.png` |
| Tables 5–6 – P2 metrics | `P2_daily_metrics.csv`, `P2_annual_errors.csv` |
| Tables 7–8, Figure 2 – P3 | `P3_longterm_means.csv`, `P3_warming.csv`, `P3_ensemble_summary.csv`, `P3_fig_cycle_warming.png` |
| Table 9, Figure 3 – P4 | `P4_trends.csv`, `P4_fig_trends.png` |
| Table 10, Figure 4 – P5 | `P5_threshold_fractions.csv`, `P5_fig_public.png` |
| Tables 11–12, Figures 5–6 – P6 | `P6_amt.csv`, `P6_gev_return_levels.csv`, `P6_fig_amt_distributions.png`, `P6_fig_municipal.png` |

## Method notes

- All corrections are calibrated separately for each calendar month over 1961–1990 (Lecture 10; Hawkins et al., 2013; Bennett et al., 2014). DEL and CF are built on the observed series re-dated by +100 years.
- Annual means: P2 uses the average of daily values; P3–P5 use the average of the 12 monthly means.
- Mann–Kendall: two-sided, with tie and continuity corrections. Sen's slope reported in °C/decade.
- GEV: maximum likelihood (`scipy.stats.genextreme`, shape c = −ξ). Design temperature D = max(largest RL10, 2nd largest RL50, 11th largest RL100), rounded up to 0.1 °C.
