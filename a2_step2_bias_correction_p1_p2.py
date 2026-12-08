"""
ENGR 6666 - Assignment 2 - Step 2 (P1 + P2)
Five bias-correction methods (Lecture 10; Hawkins et al., 2013), applied MONTHLY,
calibrated on 1961-1990 against two references (ECCC station, NCEP-NCAR R1),
applied to historical CanESM5 from Assignment 1 (for P2) and 2061-2090 under 4 SSPs (P1).

  SH  : T = T_raw + (mean O_ref - mean T_ref)
  BC  : T = mean O_ref + (sd O_ref / sd T_ref) * (T_raw - mean T_ref)
  DEL : T = O_ref(t) + (mean T_raw - mean T_ref)
  CF  : T = mean T_raw + (sd T_raw / sd T_ref) * (O_ref(t) - mean T_ref)
  QM  : T = T_raw + [F_obs^-1(p) - F_hist^-1(p)],  p = F_target(T_raw)   (additive, Bennett et al. 2014)
All means / SDs / CDFs are computed separately for each calendar month k = 1..12.
O_ref = reference daily Tmean ((Tmax+Tmin)/2, Assignment 1), T_ref = CanESM5 historical Tmean from Assignment 1 ((tasmax+tasmin)/2),
T_raw = CanESM5 series being corrected (A1 historical for P2, SSP tas for P1).
DEL and CF are built on the observed sequence: their historical series equals O_ref,
and their future series is O_ref re-dated to 2061-2090 (+100 years).

Inputs : output/all_daily_1961-1990.csv           (Assignment 1, Step 3)
         output_a2/canesm5_tas_daily.csv          (Assignment 2, Step 1)
Outputs (output_a2/):
  bc_series.csv                       all corrected daily series (10 historical + 40 future + uncorrected)
  P1_calibration_parameters.csv       monthly mean bias and SD ratio, per reference   (report Table 2)
  P1_fig_calibration.png              calibration of each method vs each reference    (report Figure 1)
  P1_table2_adjustment.csv            effect of each calibration on the future series (report Table 3)
  P1_table2_adjustment_by_ssp.csv     same, per SSP
  P1_calibration_check.csv            max monthly mean / SD error after calibration
  P1_QM_corrections.csv, P1_table2_parameters_by_method.csv, P1_table2a_station.csv,
  P1_table2b_ncep.csv, P1_table2c_model_change.csv   supplementary: monthly parameters of each method
  P2_daily_metrics.csv                RMSE, MB, R2 = 1 - SSE/SST (daily)                (report Table 5)
  P2_annual_errors.csv                errors in annual mean, SD, range, Sen slope       (report Table 6)
  Future annual means of the 40 series are printed at the end of P2                     (report Table 4)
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
# Historical CanESM5 = dataset (3) of the brief: the Assignment 1 series, Tmean = (tasmax + tasmin)/2.
# (The downloaded historical tas is identical to it, max |diff| < 1e-4 degC; kept only as a check in Step 3.)
mod["historical"] = a1[a1.dataset == "CanESM5"].set_index("date").tmean.sort_index()
hist = mod["historical"]
assert len(hist) == 10950, "Assignment 1 CanESM5 series should have 10,950 days (365-day calendar)"

# ---------------------------- P1 (report Table 2): monthly calibration parameters
# mean bias (mean O_ref - mean T_ref) = SH correction; SD ratio (sd O_ref / sd T_ref) = BC scaling factor
cal = []
for r in REFS:
    o, t = ref[r], hist
    for k in range(1, 13):
        ok, tk = o[o.index.month == k], t[t.index.month == k]
        cal.append({"reference": r, "month": k, "bias_O_minus_T": ok.mean() - tk.mean(),
                    "sd_ratio_O_over_T": ok.std() / tk.std()})
pd.DataFrame(cal).round(3).to_csv(os.path.join(OUT, "P1_calibration_parameters.csv"), index=False)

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


# ------------------------------------------- P1: calibration of EACH method, by reference
# Figure: historical (1961-1990) monthly mean and SD of each corrected series vs its reference,
# and the QM correction (obs minus model quantile) as a function of percentile.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"RAW": "0.55", "SH": "tab:blue", "BC": "tab:orange", "DEL": "tab:green", "CF": "tab:red", "QM": "tab:purple"}
MK = {"SH": "o", "BC": "s", "DEL": "^", "CF": "v", "QM": "D"}
mon = np.arange(1, 13)
chk, qmrows = [], []
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for i, r in enumerate(REFS):
    o = ref[r]
    ax[i, 0].plot(mon, monthly(o).mean(), "k-", lw=2.5, label=f"{r} (reference)")
    ax[i, 1].plot(mon, monthly(o).std(ddof=1), "k-", lw=2.5, label=f"{r} (reference)")
    ax[i, 0].plot(mon, monthly(hist).mean(), "--", color=COL["RAW"], lw=2, label="CanESM5 uncorrected")
    ax[i, 1].plot(mon, monthly(hist).std(ddof=1), "--", color=COL["RAW"], lw=2, label="CanESM5 uncorrected")
    for m in METHODS:
        s = hb[(hb.method == m) & (hb.reference == r)].set_index("date").tas
        mm, ss = monthly(s).mean(), monthly(s).std(ddof=1)
        ax[i, 0].plot(mon, mm, MK[m], color=COL[m], ms=5, mfc="none", label=m)
        ax[i, 1].plot(mon, ss, MK[m], color=COL[m], ms=5, mfc="none", label=m)
        chk.append({"reference": r, "method": m,
                    "max_abs_monthly_mean_diff": (mm - monthly(o).mean()).abs().max(),
                    "max_abs_monthly_sd_diff": (ss - monthly(o).std(ddof=1)).abs().max()})
    chk.append({"reference": r, "method": "RAW (uncorrected)",
                "max_abs_monthly_mean_diff": (monthly(hist).mean() - monthly(o).mean()).abs().max(),
                "max_abs_monthly_sd_diff": (monthly(hist).std(ddof=1) - monthly(o).std(ddof=1)).abs().max()})
    p = np.linspace(0.01, 0.99, 99)
    for k, c in zip([1, 4, 7, 10], ["tab:blue", "tab:green", "tab:red", "tab:brown"]):
        d = np.quantile(o[o.index.month == k], p) - np.quantile(hist[hist.index.month == k], p)
        ax[i, 2].plot(p * 100, d, color=c, label=pd.Timestamp(2000, k, 1).strftime("%b"))
        for pp in (0.1, 0.5, 0.9):
            qmrows.append({"reference": r, "month": k, "percentile": int(pp * 100),
                           "QM_correction_degC": np.quantile(o[o.index.month == k], pp)
                           - np.quantile(hist[hist.index.month == k], pp)})
    ax[i, 2].axhline(0, color="k", lw=0.6)
    ax[i, 0].set_ylabel(f"{r} reference\nmonthly mean Tmean (°C)")
    ax[i, 1].set_ylabel("SD of daily Tmean (°C)")
    ax[i, 2].set_ylabel("QM correction (°C)")
for j, t in enumerate(["(a) Monthly mean, 1961-1990", "(b) Daily variability by month, 1961-1990",
                       "(c) QM correction = obs - model quantile"]):
    ax[0, j].set_title(t, fontsize=10)
for a_ in ax[:, :2].ravel():
    a_.set_xticks(mon); a_.set_xticklabels(list("JFMAMJJASOND"))
for a_ in ax[:, 2]:
    a_.set_xlabel("Percentile of daily Tmean in month (%)")
ax[0, 0].legend(fontsize=7, ncol=2); ax[0, 2].legend(fontsize=8)
fig.suptitle("Calibration of the five methods against each reference (historical CanESM5, 1961-1990; "
             "DEL and CF reproduce the reference exactly)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "P1_fig_calibration.png"), dpi=200)

chk = pd.DataFrame(chk).round(3)
chk.to_csv(os.path.join(OUT, "P1_calibration_check.csv"), index=False)
pd.DataFrame(qmrows).round(2).to_csv(os.path.join(OUT, "P1_QM_corrections.csv"), index=False)
print("\nP1 - calibration check, historical corrected vs reference (max over 12 months, degC):")
print(chk.to_string(index=False))
print("\nP1 - QM corrections (obs - model quantile, degC), Jan/Apr/Jul/Oct at 10/50/90th percentiles:")
print(pd.DataFrame(qmrows).pivot_table(index=["reference", "month"], columns="percentile",
                                       values="QM_correction_degC").round(2))


# ------------- P1 supplementary: calibrated parameters of EACH method, all 12 months
mh, sh_ = monthly(hist).mean(), monthly(hist).std(ddof=1)
t2 = {}
for r in REFS:
    o = ref[r]
    t2[f"SH, BC: mean shift (O-T), {r}"] = monthly(o).mean() - mh
for r in REFS:
    t2[f"BC: SD ratio sO/sT, {r}"] = monthly(o := ref[r]).std(ddof=1) / sh_
for ssp in SSPS:
    t2[f"DEL, CF: model change Traw-Tref, {ssp}"] = monthly(mod[ssp]).mean() - mh
for ssp in SSPS:
    t2[f"CF: SD ratio sTraw/sTref, {ssp}"] = monthly(mod[ssp]).std(ddof=1) / sh_
for r in REFS:
    o = ref[r]
    for pp in (0.1, 0.5, 0.9):
        t2[f"QM: correction at p={int(pp*100)}%, {r}"] = pd.Series(
            {k: np.quantile(o[o.index.month == k], pp) - np.quantile(hist[hist.index.month == k], pp)
             for k in range(1, 13)})
t2 = pd.DataFrame(t2).T
t2.columns = list("JFMAMJJASOND")
t2.round(2).to_csv(os.path.join(OUT, "P1_table2_parameters_by_method.csv"))
print("\nP1 - supplementary: calibrated parameters by method, all months:")
print(t2.round(2).to_string())
# split Table 2 by reference (a: Station, b: NCEP) and the reference-independent model change (c)
for r, tag in [("Station", "a_station"), ("NCEP", "b_ncep")]:
    t2[[i.endswith(r) for i in t2.index]].round(2).to_csv(os.path.join(OUT, f"P1_table2{tag}.csv"))
t2[[i.startswith(("DEL", "CF")) for i in t2.index]].round(2).to_csv(os.path.join(OUT, "P1_table2c_model_change.csv"))


# ---- P1 (report Table 3): what each of the 10 calibrations does to the future series
# seasonal mean adjustment (corrected - uncorrected, degC) and daily-variability ratio (corrected / uncorrected),
# averaged over the 4 SSPs (range over SSPs also saved)
fs = bc[bc.period == "future"].copy()
fs["date"] = pd.to_datetime(fs.date)
fs["month"] = fs.date.dt.month
ms = fs.groupby(["scenario", "method", "reference", "month"]).tas.agg(["mean", "std"]).reset_index()
ms["season"] = pd.cut(ms.month, [0, 3, 6, 9, 12], labels=["JFM", "AMJ", "JAS", "OND"])
ss = ms.groupby(["scenario", "method", "reference", "season"], observed=True)[["mean", "std"]].mean().reset_index()
rw = ss[ss.method == "RAW"].drop(columns=["method", "reference"]).rename(columns={"mean": "rm", "std": "rs"})
ad = ss[ss.method != "RAW"].merge(rw, on=["scenario", "season"])
ad["mean_adjustment_degC"] = ad["mean"] - ad.rm
ad["sd_ratio_corrected_over_raw"] = ad["std"] / ad.rs
ad.round(3).to_csv(os.path.join(OUT, "P1_table2_adjustment_by_ssp.csv"), index=False)
t2b = ad.groupby(["reference", "method", "season"], observed=True)[
    ["mean_adjustment_degC", "sd_ratio_corrected_over_raw"]].mean().unstack("season")
t2b.round(2).to_csv(os.path.join(OUT, "P1_table2_adjustment.csv"))
print("\nP1 - Table 3: adjustment applied to the future series, mean over 4 SSPs:")
print(t2b.round(2).to_string())
