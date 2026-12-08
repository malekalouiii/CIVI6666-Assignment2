"""
ENGR 6666 - Assignment 2 - Step 1: CanESM5 daily tas (NEX-GDDP-CMIP6)
Yellowknife A (ECCC 2204100), same 0.25 deg grid cell as Assignment 1
(62.375 N, 245.625 E = -114.375; indices lat 489, lon 982)

Downloads (nearest-cell OPeNDAP subset only, no global files):
  historical  1961-1990   (calibration period, same as Assignment 1)
  ssp126, ssp245, ssp370, ssp585  2061-2090
Converts K -> degC.  CanESM5 uses a 365-day calendar (no Feb 29).

Run from the ENGR6666_A1 folder (or any folder; outputs go to ./output_a2/):
  pip3 install xarray netCDF4 cftime pandas numpy requests
  python3 a2_step1_download_tas.py
Output: output_a2/canesm5_tas_daily.csv  (columns: date, experiment, tas)
If interrupted, run again: finished experiments are cached.
"""

import os
import re
import requests
import numpy as np
import pandas as pd
import xarray as xr

STN_LAT, STN_LON360 = 62.46, -114.44 % 360
OUT = "output_a2"
os.makedirs(OUT, exist_ok=True)

EXPERIMENTS = {
    "historical": range(1961, 1991),
    "ssp126": range(2061, 2091),
    "ssp245": range(2061, 2091),
    "ssp370": range(2061, 2091),
    "ssp585": range(2061, 2091),
}
ROOT = "AMES/NEX/GDDP-CMIP6/CanESM5/{exp}/r1i1p1f1/tas"
CATALOG = "https://ds.nccs.nasa.gov/thredds/catalog/" + ROOT + "/catalog.xml"
DAP = "https://ds.nccs.nasa.gov/thredds/dodsC/" + ROOT + "/{fname}"
_files = {}


def candidates(exp, year):
    """File names to try: from the THREDDS catalog if it lists them, else known versions."""
    base = f"tas_day_CanESM5_{exp}_r1i1p1f1_gn_{year}"
    if exp not in _files:
        try:
            xml = requests.get(CATALOG.format(exp=exp), timeout=120).text
            _files[exp] = re.findall(r'([\w.]+\.nc)', xml)
        except Exception:
            _files[exp] = []
    listed = sorted({f for f in _files[exp] if f.startswith(base)}, key=lambda f: (len(f), f), reverse=True)
    return listed + [f for f in (base + "_v2.0.nc", base + "_v1.1.nc", base + ".nc") if f not in listed]


def one_year(exp, year):
    errors = []
    for fname in candidates(exp, year):
        url = DAP.format(exp=exp, fname=fname)
        for attempt in range(2):
            try:
                with xr.open_dataset(url) as ds:
                    p = ds["tas"].sel(lat=STN_LAT, lon=STN_LON360, method="nearest").load()
                    dates = [f"{t.year:04d}-{t.month:02d}-{t.day:02d}" for t in p["time"].values]
                    if year == 1961 or year == 2061:
                        print(f"  using {fname}")
                    return pd.Series(p.values.astype(float) - 273.15, index=dates), \
                        float(p["lat"]), float(p["lon"])
            except Exception as e:
                errors.append(f"{fname}: {str(e)[:150]}")
    raise RuntimeError(f"Failed {exp} {year}. Tried:\n  " + "\n  ".join(errors))


parts = []
for exp, years in EXPERIMENTS.items():
    cache = os.path.join(OUT, f"_cache_tas_{exp}.csv")
    if os.path.exists(cache):
        s = pd.read_csv(cache, index_col=0).iloc[:, 0]
        print(f"{exp}: cached ({len(s)} days)")
    else:
        pieces = []
        for y in years:
            s_y, glat, glon = one_year(exp, y)
            pieces.append(s_y)
            print(f"  {exp} {y}: {len(s_y)} days  (cell {glat:.3f}N, {glon:.3f}E)")
        s = pd.concat(pieces)
        s.to_frame("tas").to_csv(cache)
    df = s.rename("tas").to_frame()
    df.index.name = "date"
    df["experiment"] = exp
    parts.append(df.reset_index())

allx = pd.concat(parts)[["date", "experiment", "tas"]]
allx.to_csv(os.path.join(OUT, "canesm5_tas_daily.csv"), index=False)

print("\nSummary (degC):")
print(allx.groupby("experiment").tas.agg(["count", "mean", "min", "max"]).round(2))
print(f"Missing values: {allx.tas.isna().sum()}")
print("Expected 10,950 days per experiment (30 years x 365, no Feb 29).")
