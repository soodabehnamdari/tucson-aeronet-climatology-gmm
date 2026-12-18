# -*- coding: utf-8 -*-
# =========================================================
# Figure 1. AOD at 550 nm and the 440–870 nm Ångström exponent by year and season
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
FILE = DATA / "Tucson_1993_2025_merged_FINAL.xlsx"
OUT = RESULTS / "Fig1_AOD550_AE_yearly_timeseries_by_season.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

AE_COL  = "440-870_Angstrom_Exponent"
AOD440  = "AOD_440nm"

AOD_MIN = 0.02
AOD_MAX = 0.50

MIN_DAYS_ALL    = 20
MIN_DAYS_SEASON = 10

HIGHLIGHT_YEARS = [2020, 2021, 2022]

SEASONS = {
    "ALL": None,
    "Winter (DJF)": [12, 1, 2],
    "Spring (MAM)": [3, 4, 5],
    "Dry Summer (Jun)": [6],
    "Monsoon Summer (Jul–Sep)": [7, 8, 9],
    "Fall (Oct–Nov)": [10, 11],
}

# ---------------- STYLE ----------------
FS = 18
plt.rcParams.update({
    "font.size": FS,
    "axes.titlesize": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS - 4,
    "ytick.labelsize": FS - 2,
    "legend.fontsize": FS - 3,
    "figure.titlesize": FS + 2,
    "axes.linewidth": 1.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---------------- HELPERS ----------------
def get_season(month):
    for season, months in SEASONS.items():
        if months is not None and month in months:
            return season
    return np.nan

def add_highlight_points(ax, stats_df, ycol, color):
    sub = stats_df[stats_df["Year"].isin(HIGHLIGHT_YEARS)].copy()
    if len(sub) == 0:
        return
    ax.scatter(
        sub["Year"], sub[ycol],
        s=65, color=color, edgecolor="black", linewidth=0.8, zorder=5
    )

def plot_timeseries_panel(ax, stats_df, ycol, q25, q75, ylabel, title, color):
    if stats_df.empty:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return

    ax.fill_between(
        stats_df["Year"].values,
        stats_df[q25].values,
        stats_df[q75].values,
        color=color,
        alpha=0.18,
        linewidth=0
    )
    ax.plot(
        stats_df["Year"].values,
        stats_df[ycol].values,
        "-o", lw=2.2, ms=5.5, color=color
    )
    add_highlight_points(ax, stats_df, ycol, color)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.28)

    years = stats_df["Year"].tolist()
    if len(years) > 0:
        tick_years = years[::2] if len(years) > 12 else years
        ax.set_xticks(tick_years)
        ax.set_xticklabels(tick_years, rotation=45, ha="right")

def seasonal_stats(data, season_name, value_col, min_days):
    if season_name == "ALL":
        sub = data.copy()
    else:
        sub = data[data["Season"] == season_name].copy()

    counts = sub.groupby("Year").size().rename("N_days").reset_index()
    valid_years = counts.loc[counts["N_days"] >= min_days, "Year"].tolist()
    sub = sub[sub["Year"].isin(valid_years)].copy()

    stats = (
        sub.groupby("Year")[value_col]
        .agg(
            median="median",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75)
        )
        .reset_index()
        .sort_values("Year")
    )
    return stats

# ---------------- LOAD ----------------
df = pd.read_excel(FILE)
df.columns = df.columns.str.strip()
df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
df = df.dropna(subset=["Datetime"]).sort_values("Datetime").copy()

for col in [AE_COL, AOD440]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

data = df[["Datetime", AE_COL, AOD440]].dropna().copy()
data = data[(data[AOD440] >= AOD_MIN) & (data[AOD440] <= AOD_MAX)].copy()

# AOD(550) from AOD(440) and AE(440-870)
data["AOD_550nm"] = data[AOD440] * (550 / 440) ** (-data[AE_COL])

# Take the daily median before grouping by year and season.
data = (
    data.set_index("Datetime")
        [[AE_COL, "AOD_550nm"]]
        .resample("D")
        .median()
        .dropna()
        .reset_index()
)

data["Year"]  = data["Datetime"].dt.year
data["Month"] = data["Datetime"].dt.month
data["Season"] = data["Month"].apply(get_season)

# ---------------- PLOT ----------------
season_order = list(SEASONS.keys())
fig, axes = plt.subplots(6, 2, figsize=(22, 28), sharex=False)

for i, season_name in enumerate(season_order):
    min_days = MIN_DAYS_ALL if season_name == "ALL" else MIN_DAYS_SEASON

    s_aod = seasonal_stats(data, season_name, "AOD_550nm", min_days)
    s_ae  = seasonal_stats(data, season_name, AE_COL, min_days)

    plot_timeseries_panel(
        axes[i, 0], s_aod,
        "median", "q25", "q75",
        "AOD (550 nm)",
        f"{season_name}",
        color="#1f77b4"
    )
    plot_timeseries_panel(
        axes[i, 1], s_ae,
        "median", "q25", "q75",
        "AE (440–870 nm)",
        f"{season_name}",
        color="#d62728"
    )

for ax in axes[-1, :]:
    ax.set_xlabel("Year")

fig.suptitle("Yearly seasonal medians of AOD (550 nm) and AE", y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.992])
fig.savefig(OUT, bbox_inches="tight", dpi=300)
plt.show()

print("Saved:", OUT)
