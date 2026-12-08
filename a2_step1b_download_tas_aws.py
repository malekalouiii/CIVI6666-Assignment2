"""
ENGR 6666 - Assignment 2 - Step 1 (backup route): CanESM5 daily tas from the
NEX-GDDP-CMIP6 mirror on AWS Open Data (s3://nex-gddp-cmip6, public, no account).
Use this when NASA NCCS THREDDS/OPeNDAP is unavailable.

For each yearly file: download it, extract the Yellowknife cell
(62.375 N, 245.625 E; indices lat 489, lon 982 - same as Assignment 1), delete the file.
historical 1961-1990; ssp126, ssp245, ssp370, ssp585 2061-2090. K -> degC.
Same output as a2_step1_download_tas.py, so Step 2 is unchanged.

Run:  pip3 install pandas numpy requests xarray netCDF4
      python3 a2_step1b_download_tas_aws.py
Needs ~1 GB free disk (files are deleted after extraction). Re-run to resume.
Output: output_a2/canesm5_tas_daily.csv
"""

import os
import time
import requests
import pandas as pd
import xarray as xr
from concurrent.futures import ThreadPoolExecutor, as_completed

LAT, LON = 62.375, 245.625
OUT = "output_a2"
TMP = os.path.join(OUT, "_tmp_nc")
os.makedirs(TMP, exist_ok=True)
EXPERIMENTS = {"historical": range(1961, 1991), "ssp126": range(2061, 2091),
               "ssp245": range(2061, 2091), "ssp370": range(2061, 2091), "ssp585": range(2061, 2091)}
BASE = ("https://nex-gddp-cmip6.s3.us-west-2.amazonaws.com/NEX-GDDP-CMIP6/CanESM5/{exp}/r1i1p1f1/tas/"
        "tas_day_CanESM5_{exp}_r1i1p1f1_gn_{year}{ver}.nc")
WORKERS = 6
import threading
READ_LOCK = threading.Lock()   # netCDF/HDF5 is not thread-safe: read one file at a time


def year_cache(exp, year):
    return os.path.join(TMP, f"tas_{exp}_{year}.csv")


def one_year(exp, year):
    out_csv = year_cache(exp, year)
    if os.path.exists(out_csv):
        return exp, year, "cached"
    errors = []
    for ver in ("_v2.0", "_v1.1", ""):
        url = BASE.format(exp=exp, year=year, ver=ver)
        nc = os.path.join(TMP, f"{exp}_{year}{ver}.nc")
        for attempt in range(3):
            try:
                with requests.get(url, stream=True, timeout=300) as r:
                    if r.status_code in (403, 404):
                        errors.append(f"{ver or 'none'}: HTTP {r.status_code}")
                        break
                    r.raise_for_status()
                    with open(nc, "wb") as f:
                        for chunk in r.iter_content(1 << 22):
                            f.write(chunk)
                with READ_LOCK, xr.open_dataset(nc) as ds:
                    p = ds["tas"].sel(lat=LAT, lon=LON, method="nearest").load()
                    glat, glon = float(p["lat"]), float(p["lon"])
                    if abs(glat - LAT) > 0.01 or abs(glon - LON) > 0.01:
                        raise ValueError(f"wrong cell {glat}, {glon}")
                    dates = [f"{t.year:04d}-{t.month:02d}-{t.day:02d}" for t in p["time"].values]
                    pd.Series(p.values.astype(float) - 273.15, index=dates, name="tas").to_csv(out_csv)
                os.remove(nc)
                return exp, year, f"ok ({ver or 'no suffix'}, cell {glat}N {glon}E, {len(dates)} days)"
            except Exception as e:
                if os.path.exists(nc):
                    os.remove(nc)
                if attempt == 2:
                    errors.append(f"{ver or 'none'}: {str(e)[:150]}")
                else:
                    time.sleep(5)
        else:
            continue
    raise RuntimeError(f"{exp} {year} failed:\n  " + "\n  ".join(errors))


jobs = [(e, y) for e, ys in EXPERIMENTS.items() for y in ys]
done = 0
with ThreadPoolExecutor(WORKERS) as pool:
    futures = [pool.submit(one_year, e, y) for e, y in jobs]
    for fut in as_completed(futures):
        exp, year, msg = fut.result()
        done += 1
        print(f"[{done}/{len(jobs)}] {exp} {year}: {msg}", flush=True)

parts = []
for exp, years in EXPERIMENTS.items():
    s = pd.concat([pd.read_csv(year_cache(exp, y), index_col=0).iloc[:, 0] for y in years])
    s.to_frame("tas").to_csv(os.path.join(OUT, f"_cache_tas_{exp}.csv"))
    df = s.rename("tas").to_frame()
    df.index.name = "date"
    df["experiment"] = exp
    parts.append(df.reset_index())
allx = pd.concat(parts)[["date", "experiment", "tas"]]
allx.to_csv(os.path.join(OUT, "canesm5_tas_daily.csv"), index=False)
print("\nSummary (degC):")
print(allx.groupby("experiment").tas.agg(["count", "mean", "min", "max"]).round(2))
print(f"Missing values: {allx.tas.isna().sum()}  (expected 10,950 days per experiment)")
