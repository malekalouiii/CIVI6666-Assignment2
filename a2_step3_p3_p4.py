"""
ENGR 6666 - Assignment 2 - Step 3 (P3 + P4)
Inputs : output_a2/bc_series.csv (Step 2); for the tas check only: output_a2/canesm5_tas_daily.csv (Step 1)
         and output/all_daily_1961-1990.csv (Assignment 1)

P3  For each of the 40 future series (4 SSP x 5 methods x 2 references) and the
    10 corresponding historical series: monthly mean-temperature time series
    (12 months x 30 years) -> 12 monthly, 4 seasonal (JFM, AMJ, JAS, OND) and annual
    long-term means (seasonal/annual = mean of the corresponding monthly means).
    Warming = future - historical, same method and reference.
    Ensemble summary: median, min, max, 10th-90th percentile across the 40.
P4  Annual mean series (mean of 12 monthly means) for each series; Sen's slope
    (degC/decade) and two-sided Mann-Kendall test; future vs historical.

Outputs (output_a2/): P3_longterm_means.csv, P3_warming.csv, P3_ensemble_summary.csv,
  P3_fig_cycle_warming.png, P4_trends.csv, P4_fig_trends.png,
  check_tas_vs_tmaxtmin.csv
Run:  python3 a2_step3_p3_p4.py
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = "output_a2"
SSPS = ["ssp126", "ssp245", "ssp370", "ssp585"]
SSP_LAB = {"ssp126": "SSP1-2.6", "ssp245": "SSP2-4.5", "ssp370": "SSP3-7.0", "ssp585": "SSP5-8.5"}
SSP_COL = {"ssp126": "#1a9850", "ssp245": "#4575b4", "ssp370": "#fdae61", "ssp585": "#d73027"}
METHODS = ["SH", "BC", "DEL", "CF", "QM"]
REFS = ["Station", "NCEP"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEAS = {"JFM": [1, 2, 3], "AMJ": [4, 5, 6], "JAS": [7, 8, 9], "OND": [10, 11, 12]}
PERIODS = MONTHS + list(SEAS) + ["Annual"]

bc = pd.read_csv(os.path.join(OUT, "bc_series.csv"), parse_dates=["date"])
bc = bc[bc.method != "RAW"]
bc["year"], bc["month"] = bc.date.dt.year, bc.date.dt.month

# ---------------------------------------------------------- monthly series
mon = (bc.groupby(["period", "scenario", "method", "reference", "year", "month"])
       .tas.mean().rename("tmon").reset_index())


def longterm(g):
    clim = g.groupby("month").tmon.mean()               # 12 long-term monthly means
    out = {MONTHS[m - 1]: clim[m] for m in range(1, 13)}
    for s, ms in SEAS.items():
        out[s] = clim[ms].mean()
    out["Annual"] = clim.mean()
    return pd.Series(out)


lt = mon.groupby(["period", "scenario", "method", "reference"]).apply(longterm).reset_index()
lt.round(3).to_csv(os.path.join(OUT, "P3_longterm_means.csv"), index=False)

hist = lt[lt.period == "historical"].set_index(["method", "reference"])[PERIODS]
fut = lt[lt.period == "future"].set_index(["scenario", "method", "reference"])[PERIODS]
warm = fut.sub(hist.reindex(fut.index.droplevel("scenario")).values)
warm.round(3).to_csv(os.path.join(OUT, "P3_warming.csv"))
assert len(fut) == 40, f"expected 40 future series, found {len(fut)}"


def summary(df):
    return pd.DataFrame({"median": df.median(), "min": df.min(), "p10": df.quantile(0.1),
                         "p90": df.quantile(0.9), "max": df.max(), "spread(max-min)": df.max() - df.min()})


rows = []
for name, d in [("future T (all 40)", fut), ("warming (all 40)", warm)] + \
               [(f"warming {SSP_LAB[s]} (n=10)", warm.xs(s, level="scenario")) for s in SSPS]:
    sm = summary(d)
    sm.insert(0, "group", name)
    rows.append(sm.reset_index().rename(columns={"index": "period"}))
ens = pd.concat(rows)
ens.round(2).to_csv(os.path.join(OUT, "P3_ensemble_summary.csv"), index=False)

# ------------------------------------------------------------- P3 figure
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
x = np.arange(12)
h_st = hist.xs("Station", level="reference")[MONTHS].median()
ax[0].plot(x, h_st, "k-o", ms=3, label="Historical 1961-1990, station reference")
h_nc = hist.xs("NCEP", level="reference")[MONTHS].median()
ax[0].plot(x, h_nc, "--", color="0.45", lw=1.5, label="Historical 1961-1990, NCEP reference")
for s in SSPS:
    f = fut.xs(s, level="scenario")[MONTHS]
    ax[0].plot(x, f.median(), "-o", ms=3, color=SSP_COL[s], label=f"{SSP_LAB[s]} 2061-2090 median")
    ax[0].fill_between(x, f.min(), f.max(), color=SSP_COL[s], alpha=0.15)
    w = warm.xs(s, level="scenario")[MONTHS]
    ax[1].plot(x, w.median(), "-o", ms=3, color=SSP_COL[s], label=SSP_LAB[s])
    ax[1].fill_between(x, w.min(), w.max(), color=SSP_COL[s], alpha=0.15)
for a in ax[:2]:
    a.set_xticks(x, MONTHS, rotation=45)
    a.grid(alpha=0.3)
ax[0].set_ylabel("Monthly mean temperature (°C)")
ax[0].set_title("(a) Monthly climatology (bands: min-max of 10 per SSP)", fontsize=10)
ax[0].legend(fontsize=7, loc="lower center")
ax[1].set_ylabel("Warming, future − historical (°C)")
ax[1].set_title("(b) Monthly warming (bands: min-max of 10 per SSP)", fontsize=10)
ax[1].legend(fontsize=8)
ws = warm["Annual"].reset_index()
mk = {"Station": "o", "NCEP": "s"}
for i, s in enumerate(SSPS):
    for j, m in enumerate(METHODS):
        for r in REFS:
            v = ws[(ws.scenario == s) & (ws.method == m) & (ws.reference == r)].Annual.iloc[0]
            ax[2].plot(i + (j - 2) * 0.13 + (0.04 if r == "NCEP" else -0.04), v, mk[r],
                       color=SSP_COL[s], ms=5, mfc="white" if r == "NCEP" else SSP_COL[s])
ax[2].set_xticks(range(4), [SSP_LAB[s] for s in SSPS])
ax[2].set_ylabel("Annual warming (°C)")
ax[2].set_title("(c) Annual warming, 40 projections\n(left→right in each SSP: SH, BC, DEL, CF, QM; ● station, □ NCEP)",
                fontsize=9)
ax[2].grid(alpha=0.3)
fig.suptitle("Yellowknife: bias-corrected CanESM5 daily mean temperature, 2061-2090 vs 1961-1990", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "P3_fig_cycle_warming.png"), dpi=200)


# --------------------------------------------------------------------- P4
def mann_kendall(x):
    n = len(x)
    s = sum(np.sign(x[i + 1:] - x[i]).sum() for i in range(n - 1))
    _, c = np.unique(x, return_counts=True)
    t = c[c > 1]
    var = (n * (n - 1) * (2 * n + 5) - (t * (t - 1) * (2 * t + 5)).sum()) / 18
    z = 0.0 if s == 0 else (s - np.sign(s)) / math.sqrt(var)
    return s, 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))


def sen(t, x):
    return float(np.median([(x[j] - x[i]) / (t[j] - t[i])
                            for i in range(len(x) - 1) for j in range(i + 1, len(x))]))


ann = mon.groupby(["period", "scenario", "method", "reference", "year"]).tmon.mean().reset_index()
tr = []
for (p, sc, m, r), g in ann.groupby(["period", "scenario", "method", "reference"]):
    g = g.sort_values("year")
    t, v = g.year.values.astype(float), g.tmon.values
    S, pval = mann_kendall(v)
    tr.append({"period": p, "scenario": sc, "method": m, "reference": r,
               "sen_degC_per_decade": sen(t, v) * 10, "MK_p": pval,
               "direction": "increasing" if S > 0 else "decreasing",
               "sig_0.05": pval < 0.05, "sig_0.10": pval < 0.10})
tr = pd.DataFrame(tr)
h_tr = tr[tr.period == "historical"].set_index(["method", "reference"])
tr["hist_sen"] = tr.apply(lambda r: h_tr.loc[(r.method, r.reference), "sen_degC_per_decade"], axis=1)
tr["hist_p"] = tr.apply(lambda r: h_tr.loc[(r.method, r.reference), "MK_p"], axis=1)
tr["future_minus_hist_sen"] = tr.sen_degC_per_decade - tr.hist_sen
tr.round(4).to_csv(os.path.join(OUT, "P4_trends.csv"), index=False)

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
for k, r in enumerate(REFS):
    a = ax[k]
    for i, s in enumerate(SSPS):
        for j, m in enumerate(METHODS):
            row = tr[(tr.scenario == s) & (tr.method == m) & (tr.reference == r)].iloc[0]
            xx = j + (i - 1.5) * 0.18
            a.bar(xx, row.sen_degC_per_decade, width=0.17, color=SSP_COL[s],
                  label=SSP_LAB[s] if j == 0 else None)
            if row.MK_p < 0.05:
                a.text(xx, row.sen_degC_per_decade + 0.03, "*", ha="center", fontsize=9)
    for j, m in enumerate(METHODS):
        hv = h_tr.loc[(m, r), "sen_degC_per_decade"]
        a.plot([j - 0.42, j + 0.42], [hv, hv], "k--", lw=1.5,
               label="historical 1961-1990" if j == 0 else None)
    a.axhline(0, color="grey", lw=0.7)
    a.set_xticks(range(5), METHODS)
    a.set_title(f"Reference: {'ECCC station' if r == 'Station' else 'NCEP-NCAR R1'}", fontsize=10)
    a.grid(alpha=0.3, axis="y")
ax[0].set_ylabel("Sen's slope of annual mean T (°C/decade)")
ax[0].legend(fontsize=8)
fig.suptitle("Trends in annual mean temperature, 2061-2090 (bars, * MK p < 0.05) vs 1961-1990 (dashed)",
             fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "P4_fig_trends.png"), dpi=200)

# ------------------------------------- check: CanESM5 tas vs (tasmax+tasmin)/2
a1 = pd.read_csv("output/all_daily_1961-1990.csv", parse_dates=["date"])
a1c = a1[a1.dataset == "CanESM5"].set_index("date").tmean
raw = pd.read_csv(os.path.join(OUT, "canesm5_tas_daily.csv"), parse_dates=["date"])   # downloaded tas
raw = raw[raw.experiment == "historical"].set_index("date").tas
j = pd.concat([raw.rename("tas"), a1c.rename("tmaxtmin")], axis=1, join="inner")
d = j.tas - j.tmaxtmin
chk = pd.DataFrame({"n_days": [len(j)], "mean_diff_tas_minus_tmaxtmin": [d.mean()],
                    "sd_diff": [d.std()], "max_abs_diff": [d.abs().max()], "corr": [j.corr().iloc[0, 1]]})
chk.round(6).to_csv(os.path.join(OUT, "check_tas_vs_tmaxtmin.csv"), index=False)

# ---------------------------------------------------------------- terminal
pd.set_option("display.width", 220)
print("Check, historical CanESM5: tas vs (tasmax+tasmin)/2 from Assignment 1")
print(chk.round(6).to_string(index=False))
print("\nP3 - warming (degC), ensemble summary, seasons and annual:")
e = ens[ens.period.isin(list(SEAS) + ["Annual"])]
print(e.round(2).to_string(index=False))
print("\nP3 - monthly warming, median across all 40:")
print(warm[MONTHS].median().round(2).to_string())
print("\nP3 - annual warming by SSP x method x reference:")
print(warm["Annual"].unstack(["reference", "method"]).round(2).to_string())
print("\nP4 - Sen's slope (degC/decade) and MK p, future 2061-2090:")
f4 = tr[tr.period == "future"]
print(f4.pivot_table(index="scenario", columns=["reference", "method"],
                     values="sen_degC_per_decade").round(2).to_string())
print(f4.pivot_table(index="scenario", columns=["reference", "method"], values="MK_p").round(3).to_string())
print("\nP4 - historical 1961-1990 slopes (degC/decade) and p:")
print(h_tr[["sen_degC_per_decade", "MK_p"]].round(3).to_string())
print(f"\nSignificant future trends at 0.05: {int(f4['sig_0.05'].sum())}/40, at 0.10: {int(f4['sig_0.10'].sum())}/40")
print("\nSaved P3/P4 tables and figures in ./output_a2/")
