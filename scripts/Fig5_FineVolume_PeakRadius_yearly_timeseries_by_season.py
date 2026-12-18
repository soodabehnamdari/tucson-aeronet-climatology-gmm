# -*- coding: utf-8 -*-
# =========================================================
# FIGURE 5
# FINE-MODE SIZE METRICS YEARLY TIME SERIES BY SEASON
# Integrated fine volume + fine peak radius
# Same season groups as current workflow
# Highlights 2020, 2021, 2022
# =========================================================

import re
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
OUT = RESULTS / "Fig5_FineVolume_PeakRadius_yearly_timeseries_by_season.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

KEEP_ONLY_L2 = True
BAD = {-999, -9999, -999.0, -9999.0}

MIN_VALID_BINS = 10
MIN_FINE_BINS_PER_SAMPLE = 5
FINE_MAX_RADIUS = 0.439  # µm

MIN_SAMPLES_ALL    = 20
MIN_SAMPLES_SEASON = 8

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
    "ytick.labelsize": FS - 2,
    "legend.fontsize": FS - 2,
    "figure.titlesize": FS + 3,
    "axes.linewidth": 1.8,
    "axes.spines.top": False,
})

# ---------------- HELPERS ----------------
def _find_header_in_preview(prev_df):
    tokens_any = (
        "Date(dd:mm:yyyy)", "Time(hh:mm:ss)",
        "Day_of_Year", "Day_of_Year(Fraction)",
        "Site", "AERONET_Site"
    )
    for i in range(len(prev_df)):
        row = prev_df.iloc[i].astype(str).tolist()
        if any(tok in row for tok in tokens_any):
            return i
    return None

def _read_any(path):
    pre = pd.read_excel(path, sheet_name=None, header=None, nrows=250)
    target_sheet, hdr = None, None
    for name, prev in pre.items():
        r = _find_header_in_preview(prev)
        if r is not None:
            target_sheet, hdr = name, r
            break
    if target_sheet is None:
        raise RuntimeError("No sheet with recognizable AERONET header found.")
    df = pd.read_excel(path, sheet_name=target_sheet, header=hdr)
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="ignore")
        if hasattr(s, "isin"):
            s = s.mask(s.isin(BAD))
        df[c] = s
    return df

def _maybe_filter_L2(df):
    if not KEEP_ONLY_L2:
        return df
    out = df.copy()
    if "If_AOD_is_L2" in out.columns:
        out = out[out["If_AOD_is_L2"] == 1]
    if "If_Retrieval_is_L2(without_L2_0.4_AOD_440_threshold)" in out.columns:
        out = out[out["If_Retrieval_is_L2(without_L2_0.4_AOD_440_threshold)"] == 1]
    if "Data_Quality_Level" in out.columns:
        out = out[np.isclose(pd.to_numeric(out["Data_Quality_Level"], errors="coerce"), 2.0)]
    for lvl_col in ["Level", "Level(1.5/2.0)"]:
        if lvl_col in out.columns:
            s = pd.to_numeric(out[lvl_col], errors="coerce")
            out = out[np.isclose(s, 2.0)]
    return out

def _datetime(df, filename=""):
    cols = set(df.columns)
    if {"Date(dd:mm:yyyy)", "Time(hh:mm:ss)"} <= cols:
        return pd.to_datetime(
            df["Date(dd:mm:yyyy)"].astype(str) + " " + df["Time(hh:mm:ss)"].astype(str),
            format="%d:%m:%Y %H:%M:%S", errors="coerce"
        )

    doy = pd.to_numeric(df.get("Day_of_Year"), errors="coerce")
    doyf = pd.to_numeric(df.get("Day_of_Year(Fraction)"), errors="coerce")
    if doy is None and doyf is None:
        return pd.Series(pd.NaT, index=df.index)

    frac = doyf.where(pd.notna(doyf), doy)
    start_year = 2000
    m = re.search(r"(\d{4})0101_\d{8}", str(filename))
    if m:
        start_year = int(m.group(1))

    years, yr, prev = [], start_year, None
    for v in doy:
        if pd.notna(v):
            if prev is not None and v < prev:
                yr += 1
            prev = v
        years.append(yr)

    base = pd.to_datetime(pd.Series(years, dtype=int).astype(str) + "-01-01", errors="coerce")
    return base + pd.to_timedelta(pd.Series(frac).fillna(1) - 1, unit="D")

def _detect_radius_columns(df):
    radii = []
    for c in df.columns:
        try:
            val = float(str(c).strip())
            if 0.03 <= val <= 30:
                radii.append(val)
        except Exception:
            pass
    if len(radii) < 10:
        raise RuntimeError(f"Too few radius-bin columns detected ({len(radii)}).")
    radii = np.array(sorted(set(radii)))
    colmap = {}
    for c in df.columns:
        try:
            val = float(str(c).strip())
            if val in radii:
                colmap[val] = c
        except Exception:
            continue
    r_vals = np.array(sorted(colmap.keys()))
    r_cols = [colmap[v] for v in r_vals]
    return r_vals, r_cols

def _get_season(month):
    for s, months in SEASONS.items():
        if months is not None and month in months:
            return s
    return np.nan

def _integrate_fine_volume(row_vals, lnr):
    vals = np.asarray(row_vals, dtype=float)
    m = np.isfinite(vals)
    if m.sum() < MIN_FINE_BINS_PER_SAMPLE:
        return np.nan
    return np.trapz(vals[m], x=lnr[m])

def _peak_radius(row_vals, radii):
    vals = np.asarray(row_vals, dtype=float)
    m = np.isfinite(vals)
    if m.sum() < MIN_FINE_BINS_PER_SAMPLE:
        return np.nan
    idx = np.nanargmax(vals)
    return radii[idx]

def annual_stats(data, season_name, value_col, min_n):
    if season_name == "ALL":
        sub = data.copy()
    else:
        sub = data[data["Season"] == season_name].copy()

    counts = sub.groupby("Year").size().rename("N_samples").reset_index()
    valid_years = counts.loc[counts["N_samples"] >= min_n, "Year"].tolist()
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

def add_highlight(ax, stats_df, color):
    sub = stats_df[stats_df["Year"].isin(HIGHLIGHT_YEARS)].copy()
    if len(sub) == 0:
        return
    ax.scatter(sub["Year"], sub["median"], s=62, color=color, edgecolor="black", linewidth=0.8, zorder=5)

# ---------------- LOAD + PREP ----------------
df = _read_any(FILE)
df = _maybe_filter_L2(df)
df["Datetime"] = _datetime(df, filename=str(FILE))
df = df.dropna(subset=["Datetime"]).sort_values("Datetime").reset_index(drop=True)

r_vals, r_cols = _detect_radius_columns(df)
X = df[r_cols].apply(pd.to_numeric, errors="coerce")
good = X.notna().sum(axis=1) >= MIN_VALID_BINS
X = X[good].copy()
dt = df.loc[good, "Datetime"].reset_index(drop=True)

fine_mask = np.asarray(r_vals, dtype=float) <= FINE_MAX_RADIUS
fine_r = np.asarray(r_vals, dtype=float)[fine_mask]
fine_cols = [c for c, keep in zip(r_cols, fine_mask) if keep]
Xf = X[fine_cols].copy()
lnr_fine = np.log(fine_r)

meta = pd.DataFrame({
    "Datetime": dt,
    "Year": dt.dt.year.values,
    "Month": dt.dt.month.values,
})
meta["Season"] = meta["Month"].apply(_get_season)
meta["FineVol_int"] = [_integrate_fine_volume(row, lnr_fine) for row in Xf.to_numpy()]
meta["FinePeakRadius"] = [_peak_radius(row, fine_r) for row in Xf.to_numpy()]

sample_df = meta.replace([np.inf, -np.inf], np.nan).dropna().copy()

# ---------------- PLOT ----------------
fig, axes = plt.subplots(3, 2, figsize=(20, 18), sharex=False)
axes = axes.ravel()
season_order = list(SEASONS.keys())

for i, season_name in enumerate(season_order):
    ax = axes[i]
    min_n = MIN_SAMPLES_ALL if season_name == "ALL" else MIN_SAMPLES_SEASON

    vol_stats  = annual_stats(sample_df, season_name, "FineVol_int", min_n)
    peak_stats = annual_stats(sample_df, season_name, "FinePeakRadius", min_n)

    if vol_stats.empty and peak_stats.empty:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(season_name)
        continue

    if not vol_stats.empty:
        ax.fill_between(vol_stats["Year"], vol_stats["q25"], vol_stats["q75"], color="#1f77b4", alpha=0.18)
        ax.plot(vol_stats["Year"], vol_stats["median"], "-o", lw=2.2, ms=5, color="#1f77b4", label="Fine integrated volume")
        add_highlight(ax, vol_stats, "#1f77b4")
    ax.set_ylabel(r"Integrated fine volume, $\int dV/dlnr \, dlnr$")
    ax.set_title(season_name)
    ax.grid(True, alpha=0.28)

    ax2 = ax.twinx()
    if not peak_stats.empty:
        ax2.fill_between(peak_stats["Year"], peak_stats["q25"], peak_stats["q75"], color="#d62728", alpha=0.16)
        ax2.plot(peak_stats["Year"], peak_stats["median"], "-s", lw=2.0, ms=4.6, color="#d62728", label="Fine peak radius")
        add_highlight(ax2, peak_stats, "#d62728")
    ax2.set_ylabel("Fine peak radius (µm)")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    if i == 0:
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

    years = sorted(set(vol_stats["Year"].tolist() + peak_stats["Year"].tolist()))
    if len(years) > 0:
        tick_years = years[::2] if len(years) > 12 else years
        ax.set_xticks(tick_years)
        ax.set_xticklabels(tick_years, rotation=45, ha="right")

for ax in axes[-2:]:
    ax.set_xlabel("Year")

fig.suptitle("Yearly seasonal medians of fine-mode size metrics", y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.992])
fig.savefig(OUT, bbox_inches="tight", dpi=300)
plt.show()

print("Saved:", OUT)
