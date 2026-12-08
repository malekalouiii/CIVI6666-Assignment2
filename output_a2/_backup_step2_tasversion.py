"""
ENGR 6666 - Assignment 2 - Step 2 (P1 + P2)
Five bias-correction methods (Lecture 10; Hawkins et al., 2013), applied MONTHLY,
calibrated on 1961-1990 against two references (ECCC station, NCEP-NCAR R1),
applied to CanESM5 tas historical (for P2) and 2061-2090 under 4 SSPs (P1).

  SH  : T = T_raw + (mean O_ref - mean T_ref)
  BC  : T = mean O_ref + (sd O_ref / sd T_ref) * (T_raw - mean T_ref)
  DEL : T = O_ref(t) + (mean T_raw - mean T_ref)
  CF  : T = mean T_raw + (sd T_raw / sd T_ref) * (O_ref(t) - mean T_ref)
  QM  : T = T_raw + [F_obs^-1(p) - F_hist^-1(p)],  p = F_target(T_raw)   (additive, Bennett et al. 2014)
All means / SDs / CDFs are computed separately for each calendar month k = 1..12.
O_ref = reference daily Tmean ((Tmax+Tmin)/2, Assignment 1), T_ref = CanESM5 historical tas,
T_raw = CanESM5 tas being corrected (historical for P2, SSP for P1).
DEL and CF are built on the observed sequence: their historical series equals O_ref,
and their future series is O_ref re-dated to 2061-2090 (+100 years).

Inputs : output/all_daily_1961-1990.csv           (Assignment 1, Step 3)
         output_a2/canesm5_tas_daily.csv          (Assignment 2, Step 1)
Outputs: output_a2/bc_series.csv                   all corrected daily series (hist + 40 future)
         output_a2/P2_daily_metrics.csv           RMSE, MB, R2 (daily)
         output_a2/P2_annual_errors.csv           errors in annual mean, SD, range, Sen slope
Run:     python3 a2_step2_bias_correction_p1_p2.py
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

OUT = "output_a2"
REFS = ["Station", "NCEP"]
METHODS = ["SH", "BC", "DEL", "CF", "QM"]
SSPS = ["ssp126", "ssp245", "ssp370", "ssp585"]

# ------------------------------------------------------------------ load data
a1 = pd.read_csv("output/all_daily_1961-1990.csv", parse_dates=["date"])
ref = {r: a1[a1.dataset == r].set_index("date").tmean.sort_index() for r in REFS}

tas = pd.read_csv(os.path.join(OUT, "canesm5_tas_daily.csv"))
tas["date"] = pd.to_datetime(tas.date)
mod = {e: g.set_index("date").tas.sort_index() for e, g in tas.groupby("experiment")}
hist = mod["historical"]

for r in REFS:
    assert len(ref[r]) == 10957 and ref[r].isna().sum() == 0, f"{r} reference incomplete"
for e, s in mod.items():
    assert s.isna().sum() == 0, f"missing values in CanESM5 {e}"


# ------------------------------------------------------------- the five methods
def monthly(s):
    return s.groupby(s.index.month)


def correct(method, O, Th, Tf, shift_years):
    """Return corrected series for target model series Tf (historical or future)."""
    mO, sO = monthly(O).mean(), monthly(O).std(ddof=1)
    mTh, sTh = monthly(Th).mean(), monthly(Th).std(ddof=1)
    mTf, sTf = monthly(Tf).mean(), monthly(Tf).std(ddof=1)

    if method in ("SH", "BC", "QM"):                     # model-based
        k = Tf.index.month
        if method == "SH":
            return Tf + (mO - mTh).reindex(k).values
        if method == "BC":
            return mO.reindex(k).values + (sO / sTh).reindex(k).values * (Tf - mTh.reindex(k).values)
        out = Tf.copy()                                  # QM, additive, per month
        for m in range(1, 13):
            idx = Tf.index.month == m
            x = Tf[idx].values
            p = (stats.rankdata(x) - 0.5) / len(x)       # empirical non-exceedance probability
            q_obs = np.quantile(O[O.index.month == m].values, p)
            q_his = np.quantile(Th[Th.index.month == m].values, p)
            out[idx] = x + (q_obs - q_his)
        return out

    # observation-based: DEL, CF (output keeps the observed day sequence)
    k = O.index.month
    if method == "DEL":
        vals = O + (mTf - mTh).reindex(k).values
    else:                                                # CF, formula as in Lecture 10, slide 16
        vals = mTf.reindex(k).values + (sTf / sTh).reindex(k).values * (O - mTh.reindex(k).values)
    vals.index = vals.index + pd.DateOffset(years=shift_years)
    return vals


rows = []
for r in REFS:
    for m in METHODS:
        h = correct(m, ref[r], hist, hist, 0)
        rows.append(pd.DataFrame({"date": h.index, "period": "historical", "scenario": "historical",
                                  "method": m, "reference": r, "tas": h.values}))
        for ssp in SSPS:
            f = correct(m, ref[r], hist, mod[ssp], 100)
            rows.append(pd.DataFrame({"date": f.index, "period": "future", "scenario": ssp,
                                      "method": m, "reference": r, "tas": f.values}))
for e in ["historical"] + SSPS:                         # uncorrected model, for comparison
    s = mod[e]
    rows.append(pd.DataFrame({"date": s.index, "period": "historical" if e == "historical" else "future",
                              "scenario": e, "method": "RAW", "reference": "none", "tas": s.values}))
bc = pd.concat(rows, ignore_index=True)
bc.to_csv(os.path.join(OUT, "bc_series.csv"), index=False)
n_fut = bc[(bc.period == "future") & (bc.method != "RAW")].groupby(["scenario", "method", "reference"]).ngroups
print(f"Corrected future series: {n_fut} (expected 40)")


# -------------------------------------------------------------------- P2 metrics
def daily_metrics(sim, obs):
    j = pd.concat([sim.rename("sim"), obs.rename("obs")], axis=1, join="inner").dropna()
    e = j.sim - j.obs
    sse, sst = (e ** 2).sum(), ((j.obs - j.obs.mean()) ** 2).sum()
    return {"n_days": len(j), "RMSE": np.sqrt((e ** 2).mean()), "MB": e.mean(), "R2": 1 - sse / sst}


def annual_chars(s):
    a = s.groupby(s.index.year).mean()
    slope = stats.theilslopes(a.values, a.index.values.astype(float))[0] * 10
    return {"mean": a.mean(), "sd": a.std(ddof=1), "range": a.max() - a.min(), "sen": slope}


hb = bc[bc.period == "historical"]
dm, ae = [], []
for r in REFS:
    obs = ref[r]
    oc = annual_chars(obs)
    combos = [("RAW (uncorrected)", hb[hb.method == "RAW"])] + \
             [(m, hb[(hb.method == m) & (hb.reference == r)]) for m in METHODS]
    for name, g in combos:
        s = g.set_index("date").tas
        dm.append({"reference": r, "method": name, **daily_metrics(s, obs)})
        c = annual_chars(s)
        ae.append({"reference": r, "method": name,
                   "err_mean (degC)": c["mean"] - oc["mean"],
                   "err_sd (degC)": c["sd"] - oc["sd"],
                   "err_range (degC)": c["range"] - oc["range"],
                   "err_sen (degC/decade)": c["sen"] - oc["sen"],
                   "sim_sen (degC/decade)": c["sen"], "ref_sen (degC/decade)": oc["sen"],
                   "ref_mean": oc["mean"], "ref_sd": oc["sd"], "ref_range": oc["range"]})
dm, ae = pd.DataFrame(dm).round(3), pd.DataFrame(ae).round(3)
dm.to_csv(os.path.join(OUT, "P2_daily_metrics.csv"), index=False)
ae.to_csv(os.path.join(OUT, "P2_annual_errors.csv"), index=False)

pd.set_option("display.width", 200)
print("\nP2 - daily metrics vs reference (1961-1990):")
print(dm.to_string(index=False))
print("\nP2 - signed errors in annual-mean-temperature characteristics (corrected minus reference):")
print(ae.iloc[:, :6].to_string(index=False))
print("\nReference annual characteristics:")
print(ae.groupby("reference")[["ref_mean", "ref_sd", "ref_range", "ref_sen (degC/decade)"]].first())
print("\nQuick look - future annual mean (degC) by scenario, method, reference:")
fb = bc[bc.period == "future"]
print(fb.groupby(["scenario", "reference", "method"]).tas.mean().unstack("method").round(2))
