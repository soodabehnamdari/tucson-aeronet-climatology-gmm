# -*- coding: utf-8 -*-
# =========================================================
# Figure 3. Fine and coarse AOD and fine-mode fraction at 550 nm by year
# Tucson seasons: DJF, MAM, June, July–September and October–November.
# Highlighted years: 2020–2022.
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "seasonal"
RESULTS.mkdir(parents=True, exist_ok=True)


# ---------------- USER SETTINGS ----------------
FILE = DATA / "19930101_20251231_Tucsonall_fixed_datetime_with_FMF440.xlsx"
OUT = RESULTS / "Fig3_FineCoarse_FMF_yearly_timeseries_by_season.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

KEEP_ONLY_L2 = True
BAD = {-999, -9999, -999.0, -9999.0}

AOD_MAX = 0.50
FILTER_TOTAL_AOD = False   # Optional upper limit for high-AOD days

MIN_DAYS_ALL    = 20
MIN_DAYS_SEASON = 8

HIGHLIGHT_YEARS = [2020, 2021, 2022]

SEASONS = {
    "ALL": None,
    "Winter (DJF)": [12, 1, 2],
    "Spring (MAM)": [3, 4, 5],
    "Dry Summer (Jun)": [6],
    "Monsoon Summer (Jul–Sep)": [7, 8, 9],
    "Fall (Oct–Nov)": [10, 11],
}

AODT = lambda wl: f"AOD_Extinction-Total[{wl}nm]"
AODF = lambda wl: f"AOD_Extinction-Fine[{wl}nm]"
AODC = lambda wl: f"AOD_Extinction-Coarse[{wl}nm]"

# ---------------- STYLE ----------------
FS = 16
plt.rcParams.update({
    "font.size": FS,
    "axes.titlesize": FS + 1,
    "axes.labelsize": FS + 1,
    "xtick.labelsize": FS - 3,
    "ytick.labelsize": FS - 2,
    "legend.fontsize": FS - 2,
    "figure.titlesize": FS + 3,
    "axes.linewidth": 1.8,
    "axes.spines.top": False,
})

# ---------------- HELPERS ----------------
def _find_header(path):
    preview = pd.read_excel(path, header=None, nrows=250)
    for i in range(len(preview)):
        row = preview.iloc[i].astype(str).tolist()
        if "Site" in row and ("Day_of_Year" in row or any("Date(" in v for v in row)):
            return i
    raise RuntimeError("Header row not found.")

def _read_any(path):
    hdr = _find_header(path)
    df = pd.read_excel(path, header=hdr)
    df.columns = df.columns.astype(str).str.strip()
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="ignore")
        if hasattr(s, "isin"):
            s = s.mask(s.isin(BAD))
        df[c] = s
    return df

def _datetime(df):
    if {"Date(dd:mm:yyyy)", "Time(hh:mm:ss)"} <= set(df.columns):
        dt = pd.to_datetime(
            df["Date(dd:mm:yyyy)"].astype(str) + " " + df["Time(hh:mm:ss)"].astype(str),
            format="%d:%m:%Y %H:%M:%S", errors="coerce"
        )
    else:
        dt = pd.to_datetime(df.get("Datetime", pd.NaT), errors="coerce")
    df["Datetime"] = dt
    df = df.dropna(subset=["Datetime"]).sort_values("Datetime").copy()
    return df

def get_season(month):
    for season, months in SEASONS.items():
        if months is not None and month in months:
            return season
    return np.nan

def annual_median(data, season_name, value_col, min_days):
    if season_name == "ALL":
        sub = data.copy()
    else:
        sub = data[data["Season"] == season_name].copy()

    counts = sub.groupby("Year").size().rename("N_days").reset_index()
    valid_years = counts.loc[counts["N_days"] >= min_days, "Year"].tolist()
    sub = sub[sub["Year"].isin(valid_years)].copy()

    stats = (
        sub.groupby("Year")[value_col]
        .median()
        .reset_index(name="median")
        .sort_values("Year")
    )
    return stats

def add_highlight(ax, df_stats, color):
    sub = df_stats[df_stats["Year"].isin(HIGHLIGHT_YEARS)].copy()
    if len(sub) == 0:
        return
    ax.scatter(sub["Year"], sub["median"], s=62, color=color, edgecolor="black", linewidth=0.8, zorder=5)

# ---------------- LOAD ----------------
df = _read_any(FILE)
df = _datetime(df)

if KEEP_ONLY_L2:
    if "If_AOD_is_L2" in df.columns:
        df = df[df["If_AOD_is_L2"] == 1]
    inv_flag = "If_Retrieval_is_L2(without_L2_0.4_AOD_440_threshold)"
    if inv_flag in df.columns:
        df = df[df[inv_flag] == 1]

need_cols = [
    AODT(440), AODT(675),
    AODF(440), AODF(675),
    AODC(440), AODC(675)
]
for c in need_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df[["Datetime"] + need_cols].dropna().copy()

# ---------------- COMPUTE 550 nm ----------------
alpha_tot = -np.log(df[AODT(675)] / df[AODT(440)]) / np.log(675 / 440)
alpha_f   = -np.log(df[AODF(675)] / df[AODF(440)]) / np.log(675 / 440)
alpha_c   = -np.log(df[AODC(675)] / df[AODC(440)]) / np.log(675 / 440)

df["AOD_550"]        = df[AODT(440)] * (550 / 440) ** (-alpha_tot)
df["AOD_Fine_550"]   = df[AODF(440)] * (550 / 440) ** (-alpha_f)
df["AOD_Coarse_550"] = df[AODC(440)] * (550 / 440) ** (-alpha_c)
df["FMF_550"]        = df["AOD_Fine_550"] / (df["AOD_Fine_550"] + df["AOD_Coarse_550"])

df = df.replace([np.inf, -np.inf], np.nan).dropna().copy()

if FILTER_TOTAL_AOD:
    df = df[df["AOD_550"] <= AOD_MAX].copy()

# Take the daily median before grouping by year and season.
data = (
    df.set_index("Datetime")[["AOD_Fine_550", "AOD_Coarse_550", "FMF_550"]]
      .resample("D")
      .median()
      .dropna()
      .reset_index()
)

data["Year"]  = data["Datetime"].dt.year
data["Month"] = data["Datetime"].dt.month
data["Season"] = data["Month"].apply(get_season)

# ---------------- PLOT ----------------
fig, axes = plt.subplots(3, 2, figsize=(20, 18), sharex=False)
axes = axes.ravel()
season_order = list(SEASONS.keys())

for i, season_name in enumerate(season_order):
    ax = axes[i]
    min_days = MIN_DAYS_ALL if season_name == "ALL" else MIN_DAYS_SEASON

    fine_stats   = annual_median(data, season_name, "AOD_Fine_550", min_days)
    coarse_stats = annual_median(data, season_name, "AOD_Coarse_550", min_days)
    fmf_stats    = annual_median(data, season_name, "FMF_550", min_days)

    if fine_stats.empty and coarse_stats.empty and fmf_stats.empty:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(season_name)
        continue

    if not fine_stats.empty:
        ax.plot(fine_stats["Year"], fine_stats["median"], "-o", lw=2.2, ms=5, color="#1f77b4", label="Fine AOD (550)")
        add_highlight(ax, fine_stats, "#1f77b4")
    if not coarse_stats.empty:
        ax.plot(coarse_stats["Year"], coarse_stats["median"], "-o", lw=2.2, ms=5, color="#8c564b", label="Coarse AOD (550)")
        add_highlight(ax, coarse_stats, "#8c564b")

    ax.set_ylabel("AOD (550 nm)")
    ax.set_title(season_name)
    ax.grid(True, alpha=0.28)

    ax2 = ax.twinx()
    if not fmf_stats.empty:
        ax2.plot(fmf_stats["Year"], fmf_stats["median"], "-s", lw=2.0, ms=4.8, color="#2ca02c", label="FMF (550)")
        add_highlight(ax2, fmf_stats, "#2ca02c")
    ax2.set_ylabel("FMF (550 nm)")
    ax2.set_ylim(0, 1)

    # merged legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    if i == 0:
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

    years = sorted(set(fine_stats["Year"].tolist() + coarse_stats["Year"].tolist() + fmf_stats["Year"].tolist()))
    if len(years) > 0:
        tick_years = years[::2] if len(years) > 12 else years
        ax.set_xticks(tick_years)
        ax.set_xticklabels(tick_years, rotation=45, ha="right")

for ax in axes[-2:]:
    ax.set_xlabel("Year")

fig.suptitle("Yearly seasonal medians of fine AOD, coarse AOD, and FMF", y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.992])
fig.savefig(OUT, bbox_inches="tight", dpi=300)
plt.show()

print("Saved:", OUT)
