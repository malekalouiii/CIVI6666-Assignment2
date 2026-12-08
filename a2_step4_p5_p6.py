"""
ENGR 6666 - Assignment 2 - Step 4 (P5 + P6)
Inputs: output_a2/P3_warming.csv, output_a2/P3_longterm_means.csv, output_a2/bc_series.csv

P5  Warming (2061-2090 minus 1961-1990 long-term annual mean, same method and reference)
    for the 40 projections; fraction reaching >= 1.5, 2, 3, 4.5, 6 degC for the full
    ensemble, each SSP, each method and each reference. Public graphic from the 20
    station-corrected projections.
P6  Annual maximum temperature (AMT) = highest DAILY MEAN temperature in each calendar year,
    for the 20 station-corrected future series (2061-2090). GEV fitted by maximum
    likelihood (scipy genextreme; scipy shape c = -xi) to the 30 AMTs of each member;
    10-, 50-, 100-year return levels x_T = F^-1(1 - 1/T).
    Design temperature D = smallest value with
      #(RL10 > D) = 0, #(RL50 > D) <= 1, #(RL100 > D) <= 10   (of 20 members)
    -> with each set sorted descending (r(1) >= r(2) >= ...):
      D = max( RL10_(1), RL50_(2), RL100_(11) ).

Outputs (output_a2/): P5_threshold_fractions.csv, P5_fig_public.png,
  P6_amt.csv, P6_gev_return_levels.csv, P6_fig_amt_distributions.png, P6_fig_municipal.png
Run:  python3 a2_step4_p5_p6.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

OUT = "output_a2"
SSPS = ["ssp126", "ssp245", "ssp370", "ssp585"]
SSP_LAB = {"ssp126": "SSP1-2.6", "ssp245": "SSP2-4.5", "ssp370": "SSP3-7.0", "ssp585": "SSP5-8.5"}
SSP_PLAIN = {"ssp126": "Low emissions\n(SSP1-2.6)", "ssp245": "Moderate\n(SSP2-4.5)",
             "ssp370": "High\n(SSP3-7.0)", "ssp585": "Very high\n(SSP5-8.5)"}
SSP_COL = {"ssp126": "#1a9850", "ssp245": "#4575b4", "ssp370": "#fdae61", "ssp585": "#d73027"}
METHODS = ["SH", "BC", "DEL", "CF", "QM"]
THR = [1.5, 2, 3, 4.5, 6]
RP = [10, 50, 100]

# ------------------------------------------------------------------- P5
w = pd.read_csv(os.path.join(OUT, "P3_warming.csv"))[["scenario", "method", "reference", "Annual"]]
w = w.rename(columns={"Annual": "warming"})


def fractions(d):
    return pd.Series({f">= {t} degC": (d.warming >= t).mean() for t in THR} | {"n": len(d)})


rows = [fractions(w).rename("All 40")]
rows += [fractions(w[w.scenario == s]).rename(SSP_LAB[s]) for s in SSPS]
rows += [fractions(w[w.method == m]).rename(f"method {m}") for m in METHODS]
rows += [fractions(w[w.reference == r]).rename(f"reference {r}") for r in ["Station", "NCEP"]]
fr = pd.DataFrame(rows)
fr.index.name = "group"
fr.to_csv(os.path.join(OUT, "P5_threshold_fractions.csv"))

ws = w[w.reference == "Station"]
lt = pd.read_csv(os.path.join(OUT, "P3_longterm_means.csv"))
h_st = lt[(lt.period == "historical") & (lt.reference == "Station")].Annual.mean()
# public graphic: average yearly temperature now vs 2061-2090 (station-corrected, 20 projections)
fig, ax = plt.subplots(figsize=(8, 5))
for i, s in enumerate(SSPS):
    v = ws[ws.scenario == s].warming
    fut = h_st + v.median()
    ax.bar(i, v.median(), bottom=h_st, color=SSP_COL[s], alpha=0.9, width=0.6)
    ax.text(i, max(fut, 0) + 0.3, f"+{v.median():.1f} °C warmer\naverage year: {fut:+.1f} °C",
            ha="center", fontsize=9.5, fontweight="bold")
ax.axhline(h_st, color="black", lw=1.5)
ax.text(-0.78, h_st + 0.15, f"1961-1990\naverage:\n{h_st:.1f} °C", ha="left", va="bottom", fontsize=8.5)
ax.axhline(0, color="#2171b5", ls="--", lw=1.2)
ax.text(-0.78, 0.12, "0 °C\n(freezing)", color="#2171b5", fontsize=8.5, va="bottom")
ax.set_xticks(range(4), [SSP_PLAIN[s] for s in SSPS])
ax.set_xlim(-0.8, 3.55)
ax.set_ylim(h_st - 0.8, h_st + ws.warming.max() + 2.2)
ax.set_ylabel("Average yearly temperature in Yellowknife (°C)")
ax.set_xlabel("Future greenhouse-gas emissions (2061-2090)")
ax.set_title("Yellowknife's average year will be much warmer by 2061-2090\n"
             "(20 bias-corrected CanESM5 projections; the 5 correction methods agree within 0.1 °C)",
             fontsize=10)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "P5_fig_public.png"), dpi=200)

# ------------------------------------------------------------------- P6
bc = pd.read_csv(os.path.join(OUT, "bc_series.csv"), parse_dates=["date"])
bc = bc[(bc.period == "future") & (bc.reference == "Station") & (bc.method != "RAW")]
amt = (bc.groupby(["scenario", "method", bc.date.dt.year.rename("year")]).tas.max()
       .rename("AMT").reset_index())
amt.round(3).to_csv(os.path.join(OUT, "P6_amt.csv"), index=False)
assert amt.groupby(["scenario", "method"]).size().eq(30).all() and \
       amt.groupby(["scenario", "method"]).ngroups == 20

gev = []
for (s, m), g in amt.groupby(["scenario", "method"]):
    x = g.AMT.values
    c, loc, scale = stats.genextreme.fit(x)                  # MLE
    ks = stats.kstest(x, "genextreme", args=(c, loc, scale)).pvalue
    r = {"scenario": s, "method": m, "AMT_mean": x.mean(), "AMT_sd": x.std(ddof=1),
         "AMT_min": x.min(), "AMT_max": x.max(),
         "xi (shape, = -c)": -c, "mu (location)": loc, "sigma (scale)": scale, "KS_p": ks}
    for T in RP:
        r[f"RL{T}"] = stats.genextreme.ppf(1 - 1 / T, c, loc, scale)
    gev.append(r)
gev = pd.DataFrame(gev)
gev.round(3).to_csv(os.path.join(OUT, "P6_gev_return_levels.csv"), index=False)

r10 = np.sort(gev.RL10.values)[::-1]
r50 = np.sort(gev.RL50.values)[::-1]
r100 = np.sort(gev.RL100.values)[::-1]
cands = {"(i) all 20 RL10 <= D -> largest RL10": r10[0],
         "(ii) <= 1 of 20 RL50 > D -> 2nd largest RL50": r50[1],
         "(iii) <= 10 of 20 RL100 > D -> 11th largest RL100": r100[10]}
D = max(cands.values())
D_round = np.ceil(D * 10) / 10
exc = {T: int((gev[f"RL{T}"] > D).sum()) for T in RP}

# historical comparison for context: observed AMT 1961-1990
a1 = pd.read_csv("output/all_daily_1961-1990.csv", parse_dates=["date"])
obs_amt = a1[a1.dataset == "Station"].groupby(a1.date.dt.year).tmean.max()

# P6 figures
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
pos, labels = [], []
for i, s in enumerate(SSPS):
    for j, m in enumerate(METHODS):
        p = i * 6 + j
        bp = ax[0].boxplot(amt[(amt.scenario == s) & (amt.method == m)].AMT, positions=[p],
                           widths=0.7, patch_artist=True)
        bp["boxes"][0].set_facecolor(SSP_COL[s])
        pos.append(p)
        labels.append(m)
ax[0].set_xticks(pos, labels, fontsize=7)
for i, s in enumerate(SSPS):
    ax[0].text(i * 6 + 2, ax[0].get_ylim()[1], SSP_LAB[s], ha="center", va="bottom", fontsize=9)
ax[0].axhline(obs_amt.mean(), color="k", ls="--", lw=1.2,
              label=f"Observed 1961-1990 (station): mean AMT {obs_amt.mean():.1f} °C")
ax[0].axhline(obs_amt.max(), color="k", ls=":", lw=1.2,
              label=f"Observed 1961-1990 (station): highest AMT {obs_amt.max():.1f} °C")
ax[0].legend(fontsize=7, loc="lower right")
ax[0].set_ylabel("Annual maximum of daily mean temperature (°C)")
ax[0].set_title("(a) AMT 2061-2090, 20 station-corrected series", fontsize=10, pad=18)
ax[0].grid(alpha=0.3, axis="y")
for k, T in enumerate(RP):
    vals = gev[f"RL{T}"].values
    ax[1].scatter(np.full(20, k) + np.random.default_rng(k).uniform(-0.12, 0.12, 20), vals,
                  c=[SSP_COL[s] for s in gev.scenario], s=25, edgecolor="k", lw=0.3)
ax[1].axhline(D_round, color="black", lw=2)
ax[1].set_xticks(range(3), [f"{T}-year" for T in RP])
ax[1].set_ylabel("GEV return level (°C)")
ax[1].set_title("(b) Return levels of 20 members and design value", fontsize=10)
from matplotlib.lines import Line2D
hd = [Line2D([], [], color="black", lw=2, label=f"Design temperature {D_round:.1f} °C")] + \
     [Line2D([], [], marker="o", ls="", color=SSP_COL[s], mec="k", mew=0.3, label=SSP_LAB[s]) for s in SSPS]
ax[1].legend(handles=hd, fontsize=7, loc="upper left", framealpha=0.95)
ax[1].grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "P6_fig_amt_distributions.png"), dpi=200)

fig, ax = plt.subplots(figsize=(8, 4.8))
allowed = {10: "allowed above: 0", 50: "allowed above: 1", 100: "allowed above: 10"}
for k, T in enumerate(RP):
    vals = np.sort(gev[f"RL{T}"].values)
    ax.scatter(np.full(20, k), vals, s=35, color="#4575b4", edgecolor="k", lw=0.3,
               label="Future hottest-day estimate (20 projections)" if k == 0 else None)
    ax.text(k + 0.12, vals.min(), f"{exc[T]} of 20 above\n({allowed[T]})", fontsize=8, va="bottom")
ax.axhline(D_round, color="#d73027", lw=2.5, label=f"Proposed design temperature: {D_round:.1f} °C")
ax.axhline(obs_amt.max(), color="black", ls=":", lw=1.5,
           label=f"Hottest day observed 1961-1990: {obs_amt.max():.1f} °C")
ax.set_xticks(range(3), ["1-in-10-year\nhottest day", "1-in-50-year\nhottest day", "1-in-100-year\nhottest day"])
ax.set_xlim(-0.4, 2.6)
ax.set_ylim(obs_amt.max() - 0.8, gev.RL100.max() + 0.6)
ax.set_ylabel("Daily mean temperature (24-h average, °C)")
ax.set_title("Yellowknife, 2061-2090: how hot the hottest days could get,\n"
             "and the proposed design temperature (station-corrected CanESM5, 4 scenarios x 5 methods)",
             fontsize=10)
ax.legend(fontsize=8, loc="upper left", framealpha=0.95)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "P6_fig_municipal.png"), dpi=200)


# --------------------------------------------------------------- terminal
pd.set_option("display.width", 220)
print("P5 - fraction of projections with warming >= threshold:")
print(fr.round(2).to_string())
print("\nP5 - station-corrected warming (degC) by SSP (n=5 each):")
print(ws.groupby("scenario").warming.describe()[["min", "50%", "max"]].round(2).to_string())
print(f"Station-corrected historical annual mean (1961-1990): {h_st:.2f} degC")
print("\nP6 - AMT summary and GEV fits (station-corrected, 2061-2090):")
print(gev.round(2).to_string(index=False))
print(f"\nObserved AMT 1961-1990 (station): mean {obs_amt.mean():.1f}, max {obs_amt.max():.1f} degC")
print("\nP6 - design temperature:")
for k, v in cands.items():
    print(f"  {k}: {v:.2f} degC")
print(f"  D = max(...) = {D:.2f} degC  -> rounded up: {D_round:.1f} degC")
print(f"  exceedances at D: RL10 {exc[10]}/20, RL50 {exc[50]}/20, RL100 {exc[100]}/20")
print("\nSaved P5/P6 tables and figures in ./output_a2/")
