# -*- coding: utf-8 -*-
# =========================================================
# Figure 2. Yearly boxplots of AOD and the Ångström exponent by season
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
OUT = RESULTS / "Fig2_AOD550_AE_boxplots_by_season.png"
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
FS = 16
plt.rcParams.update({
    "font.size": FS,
    "axes.titlesize": FS + 1,
    "axes.labelsize": FS + 1,
    "xtick.labelsize": FS - 3,
    "ytick.labelsize": FS - 1,
    "figure.titlesize": FS + 3,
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

def prepare_data_lists(data, season_name, value_col, min_days):
    if season_name == "ALL":
        sub = data.copy()
    else:
        sub = data[data["Season"] == season_name].copy()

    counts = sub.groupby("Year").size().rename("N_days").reset_index()
    valid_years = sorted(counts.loc[counts["N_days"] >= min_days, "Year"].tolist())

    data_lists, labels = [], []
    for year in valid_years:
        vals = sub.loc[sub["Year"] == year, value_col].dropna().values
        if len(vals) > 0:
            data_lists.append(vals)
            labels.append(str(year))

    return data_lists, labels

def make_boxplot(ax, data_lists, labels, ylabel, title):
    if len(data_lists) == 0:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return

    bp = ax.boxplot(
        data_lists,
        patch_artist=True,
        showfliers=False,
        widths=0.72,
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(color="0.35", linewidth=1.2),
        capprops=dict(color="0.35", linewidth=1.2),
        boxprops=dict(linewidth=1.2),
    )

    default_face = "#9ecae1"
    default_edge = "#3182bd"
    highlight_face = "#fdd0a2"
    highlight_edge = "#e6550d"

    for patch, lab in zip(bp["boxes"], labels):
        if int(lab) in HIGHLIGHT_YEARS:
            patch.set_facecolor(highlight_face)
            patch.set_edgecolor(highlight_edge)
            patch.set_linewidth(1.8)
        else:
            patch.set_facecolor(default_face)
            patch.set_edgecolor(default_edge)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.28)

    positions = np.arange(1, len(labels) + 1)
    ax.set_xticks(positions)

    if len(labels) > 12:
        shown = [lab if i % 2 == 0 else "" for i, lab in enumerate(labels)]
    else:
        shown = labels

    ax.set_xticklabels(shown, rotation=45, ha="right")

# ---------------- LOAD ----------------
df = pd.read_excel(FILE)
df.columns = df.columns.str.strip()
df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
df = df.dropna(subset=["Datetime"]).sort_values("Datetime").copy()

for col in [AE_COL, AOD440]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

data = df[["Datetime", AE_COL, AOD440]].dropna().copy()
data = data[(data[AOD440] >= AOD_MIN) & (data[AOD440] <= AOD_MAX)].copy()
data["AOD_550nm"] = data[AOD440] * (550 / 440) ** (-data[AE_COL])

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

    aod_lists, aod_labels = prepare_data_lists(data, season_name, "AOD_550nm", min_days)
    ae_lists, ae_labels   = prepare_data_lists(data, season_name, AE_COL, min_days)

    make_boxplot(
        axes[i, 0], aod_lists, aod_labels,
        ylabel="AOD (550 nm)",
        title=season_name
    )
    make_boxplot(
        axes[i, 1], ae_lists, ae_labels,
        ylabel="AE (440–870 nm)",
        title=season_name
    )

for ax in axes[-1, :]:
    ax.set_xlabel("Year")

fig.suptitle("Yearly seasonal boxplots of AOD (550 nm) and AE", y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.992])
fig.savefig(OUT, bbox_inches="tight", dpi=300)
plt.show()

print("Saved:", OUT)
