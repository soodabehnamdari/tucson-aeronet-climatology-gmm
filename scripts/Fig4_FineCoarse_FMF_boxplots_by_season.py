# -*- coding: utf-8 -*-
# =========================================================
# Figure 4. Yearly boxplots of fine and coarse AOD and fine-mode fraction at 550 nm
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
OUT = RESULTS / "Fig4_FineCoarse_FMF_boxplots_by_season.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

KEEP_ONLY_L2 = True
BAD = {-999, -9999, -999.0, -9999.0}

AOD_MAX = 0.50
FILTER_TOTAL_AOD = False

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
FS = 15
plt.rcParams.update({
    "font.size": FS,
    "axes.titlesize": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS - 3,
    "ytick.labelsize": FS - 2,
    "figure.titlesize": FS + 3,
    "axes.linewidth": 1.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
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
    return df.dropna(subset=["Datetime"]).sort_values("Datetime").copy()

def get_season(month):
    for season, months in SEASONS.items():
        if months is not None and month in months:
            return season
    return np.nan

def prepare_lists(data, season_name, value_col, min_days):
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

def draw_box(ax, data_lists, labels, ylabel, title):
    if len(data_lists) == 0:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return

    bp = ax.boxplot(
        data_lists,
        patch_artist=True,
        showfliers=False,
        widths=0.70,
        medianprops=dict(color="black", linewidth=1.4),
        whiskerprops=dict(color="0.35", linewidth=1.1),
        capprops=dict(color="0.35", linewidth=1.1),
        boxprops=dict(linewidth=1.1),
    )

    default_face = "#c7dcef"
    default_edge = "#4c78a8"
    highlight_face = "#ffd9b5"
    highlight_edge = "#e67e22"

    for patch, lab in zip(bp["boxes"], labels):
        if int(lab) in HIGHLIGHT_YEARS:
            patch.set_facecolor(highlight_face)
            patch.set_edgecolor(highlight_edge)
            patch.set_linewidth(1.6)
        else:
            patch.set_facecolor(default_face)
            patch.set_edgecolor(default_edge)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.28)

    pos = np.arange(1, len(labels) + 1)
    ax.set_xticks(pos)
    shown = [lab if (i % 2 == 0 or len(labels) <= 12) else "" for i, lab in enumerate(labels)]
    ax.set_xticklabels(shown, rotation=45, ha="right")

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
season_order = list(SEASONS.keys())
fig, axes = plt.subplots(6, 3, figsize=(30, 28), sharex=False)
col_info = [
    ("AOD_Fine_550",   "Fine AOD (550 nm)"),
    ("AOD_Coarse_550", "Coarse AOD (550 nm)"),
    ("FMF_550",        "FMF (550 nm)"),
]

for i, season_name in enumerate(season_order):
    min_days = MIN_DAYS_ALL if season_name == "ALL" else MIN_DAYS_SEASON

    for j, (col, ylabel) in enumerate(col_info):
        data_lists, labels = prepare_lists(data, season_name, col, min_days)
        draw_box(axes[i, j], data_lists, labels, ylabel, season_name)

for ax in axes[-1, :]:
    ax.set_xlabel("Year")

fig.suptitle("Yearly seasonal boxplots of fine AOD, coarse AOD, and FMF", y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.992])
fig.savefig(OUT, bbox_inches="tight", dpi=300)
plt.show()

print("Saved:", OUT)
