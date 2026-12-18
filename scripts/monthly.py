# ==============================================================
# Tucson monthly boxplots (ERA5 + MODIS) + AERONET PWV + PERSIANN TOTAL rain
# Panels: Wind speed (from U/V) + Low cloud cover (ERA5), MODIS cloud fraction,
#         T, RH, MSLP, PBLH, PWV, and PERSIANN total monthly precipitation.
# Axis caps: MODIS CF 0–80%, Low Cloud 0–20%, RH 0–100%, PWV 0–5 cm, Rain 0–90 mm.
# Fonts: enlarged globally.
# ==============================================================

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "monthly"
RESULTS.mkdir(parents=True, exist_ok=True)

import re, sys, io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from zipfile import ZipFile
from scipy.stats import linregress, ttest_ind

# ------------------ USER INPUT ------------------
ERA5_CSV = DATA / "ERA5_Tucson_monthly_surface_vars.csv"
MODIS_CSV = DATA / "Tucson_MODIS_monthly_cloud_fraction_table_0to1.csv"  # values in 0–1
PERSIANN_CSV = DATA / "Tucson_PERSIANNCDR_MonthlyMeanHourly_mmhr_2000_02_to_2024_09_30.csv"
AERONET_DIR = DATA / "direct_sun"
INCLUDE_LEV15 = False


PW_MIN, PW_MAX = 0.0, 8.0
BIN_MIN       = 10
OUT_PNG = RESULTS / "Tucson_monthly_boxplots_WS_LowCloud_MODIScaps.png"
OUT_TREND_PNG = RESULTS / "Tucson_annual_wind_dryness_trends.png"
OUT_TREND_CSV = RESULTS / "Tucson_annual_wind_dryness_values.csv"
START_YEAR    = None  # e.g., 2005 to restrict all analyses

# Annual-trend settings
MIN_MONTHS_PER_YEAR = 12   # excludes incomplete years; use 10 only if necessary
RECENT_WINDOW_YEARS = 10   # recent decade versus the preceding decade
# ------------------------------------------------

# ---------- helpers (MODIS + AERONET) ----------
def _pick_time_col(df):
    for c in ["date","Date","time","Time","timestamp","Timestamp","system:time_start","system:index"]:
        if c in df.columns: return c
    for c in df.columns:
        if pd.to_datetime(df[c], errors="coerce", utc=True).notna().sum() > len(df)*0.5: return c
    raise RuntimeError("No suitable time/date column in MODIS CSV.")

def _pick_cloud_col(df):
    hits = [c for c in df.columns if ("cloud" in c.lower() and "fraction" in c.lower())]
    hits += [c for c in df.columns if c.lower() in ("cloud_fraction","cloud_fraction_mean","cloud_fraction_nadir")]
    for c in hits:
        if pd.to_numeric(df[c], errors="coerce").notna().any(): return c
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        tmp = df.apply(pd.to_numeric, errors="ignore")
        numeric_cols = [c for c in tmp.columns if pd.api.types.is_numeric_dtype(tmp[c])]
    if not numeric_cols: raise RuntimeError("No numeric columns for MODIS cloud fraction.")
    best, score = None, -np.inf
    for c in numeric_cols:
        x = pd.to_numeric(df[c], errors="coerce")
        med = x.median(skipna=True); rng = x.max(skipna=True) - x.min(skipna=True); valid = x.notna().sum()
        if pd.notna(med) and 0 <= med <= 1 and valid >= 24:
            s = valid + (1.0 - abs(med-0.5))*100 + rng*10
            if s > score: score, best = s, c
    return best if best is not None else numeric_cols[-1]

def _list_files(root: Path, exts):
    if root.is_file(): return [root] if root.suffix.lower() in exts else []
    return sorted(set(p for ext in exts for p in root.rglob(f"*{ext}")))

def _utc_index_from_col(df: pd.DataFrame, time_col: str):
    t = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    out = df.drop(columns=[time_col], errors="ignore").copy()
    out.index = t
    return out.sort_index()

def _unify_aeronet_datetime(df: pd.DataFrame) -> pd.DataFrame:
    import re
    comb = next((c for c in df.columns if isinstance(c,str) and re.search(r"Date.*Time|Datetime|UTC.*Time", c, re.I)), None)
    if comb: return _utc_index_from_col(df, comb)
    date_col = next((c for c in df.columns if isinstance(c,str) and c.startswith("Date(")), None)
    time_col = next((c for c in df.columns if isinstance(c,str) and c.startswith("Time(")), None)
    if date_col and time_col:
        s = df[date_col].astype(str).str.strip() + " " + df[time_col].astype(str).str.strip()
        dt = pd.to_datetime(s, format="%d:%m:%Y %H:%M:%S", utc=True, errors="coerce")
        tmp = df.copy(); tmp.insert(0, "__DT__", dt)
        return _utc_index_from_col(tmp, "__DT__")
    if "Date" in df.columns and "Time" in df.columns:
        s = df["Date"].astype(str).str.strip() + " " + df["Time"].astype(str).str.strip()
        dt = pd.to_datetime(s, format="%d:%m:%Y %H:%M:%S", utc=True, errors="coerce")
        tmp = df.copy(); tmp.insert(0, "__DT__", dt)
        return _utc_index_from_col(tmp, "__DT__")
    raise KeyError(f"AERONET date/time columns not found. Columns: {list(df.columns)}")

def _read_single_aeronet_text(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    hdr = next((i for i, ln in enumerate(lines) if ln.startswith("Date(")), None)
    if hdr is None:
        hdr = next((i for i, ln in enumerate(lines) if "Date" in ln and "Time" in ln), 0)
    return pd.read_csv(io.StringIO("\n".join(lines[hdr:])), low_memory=False)

def read_aeronet_pwv_minutely(aeronet_dir: Path, include_lev15=False, bin_min=10, pw_min=0.0, pw_max=8.0):
    exts = {".lev20", ".zip"} | ({".lev15"} if include_lev15 else set())
    files = _list_files(aeronet_dir, exts)
    if not files: return pd.DataFrame(columns=["PW_cm"])
    frames = []
    for p in files:
        try:
            if p.suffix.lower() == ".zip":
                with ZipFile(p) as zf:
                    for name in zf.namelist():
                        if name.lower().endswith((".lev20", ".lev15") if include_lev15 else (".lev20",)):
                            with zf.open(name) as fh:
                                text = fh.read().decode("utf-8", errors="ignore")
                                frames.append(_read_single_aeronet_text(text))
            else:
                frames.append(_read_single_aeronet_text(p.read_text(encoding="utf-8", errors="ignore")))
        except Exception as e:
            print(f"[AERONET skip] {p}: {e}", file=sys.stderr)
    if not frames: return pd.DataFrame(columns=["PW_cm"])
    df = pd.concat(frames, axis=0, ignore_index=True)
    df = _unify_aeronet_datetime(df)
    pw_col = next((c for c in df.columns if re.search(r"Precipitable[_\s]*Water", str(c), re.I)), None)
    if pw_col is None: return pd.DataFrame(columns=["PW_cm"])
    pw = pd.to_numeric(df[pw_col], errors="coerce")
    out = pd.DataFrame({"PW_cm": pw}, index=df.index)
    out = out[(out["PW_cm"] > pw_min) & (out["PW_cm"] < pw_max)]
    out = out.resample(f"{bin_min}T").mean().dropna(how="all")
    return out

# ---------- Load ERA5 ----------
# Adjust 'lcc' value below if your low-cloud column has a different name.
COLS = {
    "t2m":"T2M_C",          # °C
    "rh2m":"RH2M_pct",      # %
    "u10":"U10M_ms",        # m/s
    "v10":"V10M_ms",        # m/s
    "mslp":"MSLP_Pa",       # Pa
    "pblh":"BLH_m",         # m
    "lcc":"LCC_frac",       # expected low cloud cover (0–1). Auto-detects if missing.
    "time":"date"
}

df = pd.read_csv(ERA5_CSV)
df[COLS["time"]] = pd.to_datetime(df[COLS["time"]], errors="coerce")
df = df.dropna(subset=[COLS["time"]]).copy()
if START_YEAR is not None:
    df = df[df[COLS["time"]].dt.year >= int(START_YEAR)]
df["month"] = df[COLS["time"]].dt.month
df["year"] = df[COLS["time"]].dt.year
df["days_in_month"] = df[COLS["time"]].dt.days_in_month

# Low cloud cover column fallback detection if COLS["lcc"] not present
if COLS["lcc"] not in df.columns:
    cand = [c for c in df.columns if re.search(r"(low.*cloud|lcc|low_cld|lowcloud|lcld)", c, re.I)]
    if cand: COLS["lcc"] = cand[0]
    else: COLS["lcc"] = None

# Compute wind speed & prepare tidy table
tidy = pd.DataFrame({"month": df["month"]})
if COLS["t2m"] in df:
    tidy["T (°C)"] = pd.to_numeric(df[COLS["t2m"]], errors="coerce")
if COLS["rh2m"] in df:
    tidy["RH (%)"] = pd.to_numeric(df[COLS["rh2m"]], errors="coerce").clip(0, 100)

# Wind speed from U and V components
if (COLS["u10"] in df.columns) and (COLS["v10"] in df.columns):
    u = pd.to_numeric(df[COLS["u10"]], errors="coerce")
    v = pd.to_numeric(df[COLS["v10"]], errors="coerce")
    tidy["Wind speed (m s⁻¹)"] = np.hypot(u, v)

# Separate table used for annual wind/dryness trend analysis.
# Because ERA5 values are monthly means, annual means are weighted by days per month.
era_trend = pd.DataFrame({
    "date": df[COLS["time"]],
    "year": df["year"],
    "month": df["month"],
    "days_in_month": df["days_in_month"],
})
if "Wind speed (m s⁻¹)" in tidy.columns:
    era_trend["Wind speed (m s⁻¹)"] = tidy["Wind speed (m s⁻¹)"].to_numpy()
if "RH (%)" in tidy.columns:
    era_trend["RH (%)"] = tidy["RH (%)"].to_numpy()

if COLS["mslp"] in df: tidy["MSLP (hPa)"] = pd.to_numeric(df[COLS["mslp"]], errors="coerce")/100.0
if COLS["pblh"] in df: tidy["PBLH (km)"]  = pd.to_numeric(df[COLS["pblh"]], errors="coerce")/1000.0

# Low cloud cover (%)
if COLS["lcc"] is not None and COLS["lcc"] in df.columns:
    lcc = pd.to_numeric(df[COLS["lcc"]], errors="coerce")
    tidy["Low cloud cover (%)"] = (lcc * 100.0).clip(0,100)

# ---------- MODIS (Terra + Aqua aggregated) ----------
mod = pd.read_csv(MODIS_CSV)
tcol = _pick_time_col(mod); vcol = _pick_cloud_col(mod)
used = (pd.DataFrame({"time": pd.to_datetime(mod[tcol], errors="coerce"),
                      "cloud": pd.to_numeric(mod[vcol], errors="coerce")})
          .dropna())
used = used[(used["cloud"]>=0) & (used["cloud"]<=1)]
if START_YEAR is not None: used = used[used["time"].dt.year >= int(START_YEAR)]
used["month"] = used["time"].dt.month
used["cloud_pct"] = used["cloud"] * 100.0

# ---------- PERSIANN (TOTAL monthly rain) ----------
per = pd.read_csv(PERSIANN_CSV)
per["year"] = per["year"].astype(int); per["month"] = per["month"].astype(int)
if START_YEAR is not None: per = per[per["year"] >= int(START_YEAR)]
per_dt = pd.to_datetime(dict(year=per["year"], month=per["month"], day=1))
per["total_mm"] = per["mean"] * 24.0 * per_dt.dt.days_in_month
pers_tot_clim = per.groupby("month", as_index=False)["total_mm"].mean().sort_values("month")

# ---------- AERONET PWV (cm, 10-min) ----------
pwv = read_aeronet_pwv_minutely(AERONET_DIR, include_lev15=INCLUDE_LEV15,
                                bin_min=BIN_MIN, pw_min=PW_MIN, pw_max=PW_MAX)
if not pwv.empty and START_YEAR is not None:
    pwv = pwv[pwv.index.year >= int(START_YEAR)]
pwv_arrays = [pwv.loc[pwv.index.month==m, "PW_cm"].values for m in range(1,13)] if not pwv.empty else None

# ---------- Plot ----------
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    # bigger fonts everywhere
    "font.size": 14,
    "axes.labelsize": 15,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "lines.linewidth": 1.2,
})

fig, axes = plt.subplots(3, 3, figsize=(13.5, 10), sharex=True); axes = axes.ravel()
month_labels = ["J","F","M","A","M","J","J","A","S","O","N","D"]

# y-axis labels (no titles)
YLAB = {
    "T (°C)": "T (°C)",
    "RH (%)": "RH (%)",
    "Wind speed (m s⁻¹)": "Wind speed (m s⁻¹)",
    "Low cloud cover (%)": "Low cloud cover (%)",
    "MSLP (hPa)": "MSLP (hPa)",
    "PBLH (km)": "PBLH (km)",
    "__MODIS__": "Cloud Fraction (%)",
    "__PWV__": "PWV (cm)",
    "__PERS_BAR__": "Precipitation (mm month$^{-1}$)"
}

# Panels: WS & Low Cloud included; U/V removed
panels = [
    ("T (°C)",                 "T (°C)"),
    ("RH (%)",                 "RH (%)"),
    ("Wind speed (m s⁻¹)",     "Wind speed (m s⁻¹)"),
    ("Low cloud cover (%)",    "Low cloud cover (%)"),
    ("__MODIS__",              "__MODIS__"),
    ("MSLP (hPa)",             "MSLP (hPa)"),
    ("PBLH (km)",              "PBLH (km)"),
    ("__PWV__",                "__PWV__"),
    ("__PERS_BAR__",           "__PERS_BAR__"),
]

for ax, (_, var) in zip(axes, panels):
    if var == "__MODIS__":
        data = [used.loc[used["month"]==m, "cloud_pct"].dropna().values for m in range(1,13)]
        if not any(len(v) for v in data):
            ax.set_axis_off(); continue
        bp = ax.boxplot(data, whis=(10,90), showfliers=True, patch_artist=False, widths=0.6)
        for fl in bp["fliers"]:
            fl.set_marker("+"); fl.set_markersize(4); fl.set_markeredgecolor("red")
        ax.set_ylim(0, 80)  # cap to 80%

    elif var == "__PWV__":
        if (pwv_arrays is None) or (not any(len(v) for v in pwv_arrays)):
            ax.set_axis_off(); continue
        bp = ax.boxplot(pwv_arrays, positions=np.arange(1,13), whis=(10,90),
                        showfliers=True, widths=0.6, patch_artist=False)
        for fl in bp["fliers"]:
            fl.set_marker("+"); fl.set_markersize(4); fl.set_markeredgecolor("red")
        ax.set_ylim(0, 5)  # PWV axis 0–5 cm

    elif var == "__PERS_BAR__":
        x = np.arange(1,13)
        y = pers_tot_clim['total_mm'].to_numpy()
        ax.bar(x, y, edgecolor='black')
        ax.set_ylim(0, 90)  # total rain 0–90 mm
        ax.grid(axis="y", alpha=0.3)

    else:
        if var not in tidy.columns:
            ax.set_axis_off(); continue
        data = [tidy.loc[tidy["month"]==m, var].dropna().values for m in range(1,13)]
        if not any(len(v) for v in data):
            ax.set_axis_off(); continue
        bp = ax.boxplot(data, whis=(10,90), showfliers=True, patch_artist=False, widths=0.6)
        for fl in bp["fliers"]:
            fl.set_marker("+"); fl.set_markersize(4); fl.set_markeredgecolor("red")
        if var == "RH (%)":
            ax.set_ylim(0, 100)
        elif var == "Low cloud cover (%)":
            ax.set_ylim(0, 20)  # cap to 20%

    # shared cosmetics
    ax.set_xticks(range(1,13))
    ax.set_xticklabels(month_labels)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylabel(YLAB[var])  # only y-axis labels (no titles)

# x-axis label on bottom row
for ax in axes[-3:]:
    if ax.has_data(): ax.set_xlabel("Month")

fig.tight_layout()
fig.savefig(OUT_PNG, bbox_inches="tight")
print("Saved figure to:", OUT_PNG)


# ==============================================================
# Annual wind and dryness analysis
# Answers: "Are recent years windier and/or drier?"
#
# Metrics:
#   1) ERA5 annual mean 10-m wind speed
#   2) ERA5 annual mean 2-m relative humidity
#   3) PERSIANN annual precipitation total
#
# Only complete years are retained by default. The code reports:
#   - full-record linear trend per decade and p value
#   - recent-decade linear trend per decade and p value
#   - recent-decade mean minus preceding-decade mean and Welch-test p value
# ==============================================================

def annual_day_weighted_mean(frame, value_col, min_months=12):
    """Calculate day-weighted annual means from monthly mean data."""
    required = ["year", "month", "days_in_month", value_col]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        return pd.Series(dtype=float, name=value_col)

    work = frame[required].copy()
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=["year", "month", "days_in_month", value_col])

    rows = []
    for year, group in work.groupby("year"):
        n_months = group["month"].nunique()
        if n_months < min_months:
            continue
        value = np.average(group[value_col], weights=group["days_in_month"])
        rows.append((int(year), float(value)))

    if not rows:
        return pd.Series(dtype=float, name=value_col)
    return pd.Series(dict(rows), name=value_col).sort_index()


def complete_annual_precipitation(frame, min_months=12):
    """Sum monthly precipitation only for years with enough valid months."""
    work = frame[["year", "month", "total_mm"]].copy()
    work["total_mm"] = pd.to_numeric(work["total_mm"], errors="coerce")
    work = work.dropna(subset=["year", "month", "total_mm"])

    summary = work.groupby("year").agg(
        annual_precip_mm=("total_mm", "sum"),
        n_months=("month", "nunique"),
    )
    summary = summary[summary["n_months"] >= min_months]
    s = summary["annual_precip_mm"].copy()
    s.index = s.index.astype(int)
    s.name = "Annual precipitation (mm yr⁻¹)"
    return s.sort_index()


def trend_statistics(series, recent_window=10):
    """Return full-period, recent-period, and decade-comparison statistics."""
    s = pd.Series(series).dropna().sort_index()
    result = {
        "n_years": len(s),
        "start_year": np.nan,
        "end_year": np.nan,
        "full_slope_per_decade": np.nan,
        "full_p": np.nan,
        "recent_start_year": np.nan,
        "recent_slope_per_decade": np.nan,
        "recent_p": np.nan,
        "previous_mean": np.nan,
        "recent_mean": np.nan,
        "recent_minus_previous": np.nan,
        "comparison_p": np.nan,
        "n_previous": 0,
        "n_recent": 0,
    }
    if len(s) < 3:
        return result

    years = s.index.to_numpy(dtype=float)
    values = s.to_numpy(dtype=float)
    full_fit = linregress(years, values)

    result.update({
        "start_year": int(years.min()),
        "end_year": int(years.max()),
        "full_slope_per_decade": full_fit.slope * 10.0,
        "full_p": full_fit.pvalue,
    })

    end_year = int(years.max())
    recent_start = end_year - recent_window + 1
    previous_start = recent_start - recent_window

    recent = s[(s.index >= recent_start) & (s.index <= end_year)]
    previous = s[(s.index >= previous_start) & (s.index < recent_start)]

    result.update({
        "recent_start_year": recent_start,
        "n_previous": len(previous),
        "n_recent": len(recent),
    })

    if len(recent) >= 3:
        recent_fit = linregress(
            recent.index.to_numpy(dtype=float),
            recent.to_numpy(dtype=float),
        )
        result["recent_slope_per_decade"] = recent_fit.slope * 10.0
        result["recent_p"] = recent_fit.pvalue

    if len(previous) >= 3 and len(recent) >= 3:
        result["previous_mean"] = previous.mean()
        result["recent_mean"] = recent.mean()
        result["recent_minus_previous"] = recent.mean() - previous.mean()
        result["comparison_p"] = ttest_ind(
            recent.to_numpy(dtype=float),
            previous.to_numpy(dtype=float),
            equal_var=False,
            nan_policy="omit",
        ).pvalue

    return result


def p_text(p):
    if not np.isfinite(p):
        return "p = NA"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def plot_annual_trend(ax, series, ylabel, recent_window=10):
    """Plot annual values, full-record trend, and recent-period shading."""
    s = pd.Series(series).dropna().sort_index()
    if len(s) < 3:
        ax.set_axis_off()
        return

    years = s.index.to_numpy(dtype=float)
    values = s.to_numpy(dtype=float)
    fit = linregress(years, values)
    fitted = fit.intercept + fit.slope * years

    ax.plot(years, values, marker="o", markersize=4, linewidth=1.2,
            label="Annual value")
    ax.plot(years, fitted, linestyle="--", linewidth=1.5,
            label="Full-period trend")

    recent_start = int(years.max()) - recent_window + 1
    ax.axvspan(recent_start - 0.5, years.max() + 0.5, alpha=0.10,
               label=f"Recent {recent_window} years")

    ax.text(
        0.03, 0.96,
        f"Trend = {fit.slope * 10:+.3f} decade$^{{-1}}$\n{p_text(fit.pvalue)}",
        transform=ax.transAxes,
        ha="left", va="top",
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
    )
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Year")
    ax.grid(axis="y", alpha=0.3)


# Build annual series.
annual_wind = annual_day_weighted_mean(
    era_trend, "Wind speed (m s⁻¹)", MIN_MONTHS_PER_YEAR
)
annual_rh = annual_day_weighted_mean(
    era_trend, "RH (%)", MIN_MONTHS_PER_YEAR
)
annual_precip = complete_annual_precipitation(per, MIN_MONTHS_PER_YEAR)

# Save annual values in one table.
annual_values = pd.concat([annual_wind, annual_rh, annual_precip], axis=1)
annual_values.index.name = "year"
annual_values.to_csv(OUT_TREND_CSV, float_format="%.4f")
print("Saved annual values to:", OUT_TREND_CSV)

# Plot annual trends.
fig2, axes2 = plt.subplots(3, 1, figsize=(10.5, 11), sharex=False)
plot_annual_trend(
    axes2[0], annual_wind,
    "Annual mean wind speed (m s⁻¹)", RECENT_WINDOW_YEARS
)
plot_annual_trend(
    axes2[1], annual_rh,
    "Annual mean RH (%)", RECENT_WINDOW_YEARS
)
plot_annual_trend(
    axes2[2], annual_precip,
    "Annual precipitation (mm yr⁻¹)", RECENT_WINDOW_YEARS
)

# One shared legend, using handles from the first active panel.
for ax in axes2:
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig2.legend(handles, labels, loc="upper center", ncol=3,
                    frameon=False, bbox_to_anchor=(0.5, 1.01))
        break

fig2.tight_layout(rect=(0, 0, 1, 0.97))
fig2.savefig(OUT_TREND_PNG, bbox_inches="tight")
print("Saved annual trend figure to:", OUT_TREND_PNG)

# Print numerical answer to the comment.
metrics = {
    "Wind speed (m s⁻¹)": annual_wind,
    "Relative humidity (%)": annual_rh,
    "Annual precipitation (mm yr⁻¹)": annual_precip,
}

stats_rows = []
print("\n" + "=" * 78)
print("ANNUAL WIND / DRYNESS TREND RESULTS")
print("=" * 78)
for metric_name, series in metrics.items():
    stats = trend_statistics(series, RECENT_WINDOW_YEARS)
    stats_rows.append({"metric": metric_name, **stats})

    print(f"\n{metric_name}")
    if stats["n_years"] < 3:
        print("  Not enough complete annual values for trend analysis.")
        continue

    print(
        f"  Full record ({stats['start_year']}-{stats['end_year']}): "
        f"{stats['full_slope_per_decade']:+.4f} per decade, "
        f"{p_text(stats['full_p'])}"
    )
    print(
        f"  Recent period ({int(stats['recent_start_year'])}-{stats['end_year']}): "
        f"{stats['recent_slope_per_decade']:+.4f} per decade, "
        f"{p_text(stats['recent_p'])}"
    )

    if np.isfinite(stats["recent_minus_previous"]):
        print(
            f"  Recent {stats['n_recent']} years minus preceding "
            f"{stats['n_previous']} years: "
            f"{stats['recent_minus_previous']:+.4f}, "
            f"{p_text(stats['comparison_p'])}"
        )
    else:
        print("  Not enough years for the two-decade mean comparison.")

stats_table = pd.DataFrame(stats_rows)
stats_csv = OUT_TREND_CSV.with_name("Tucson_annual_wind_dryness_statistics.csv")
stats_table.to_csv(stats_csv, index=False, float_format="%.6g")
print("\nSaved trend statistics to:", stats_csv)

print("\nInterpretation rules:")
print("  Windier: wind-speed trend > 0 and preferably p < 0.05.")
print("  Drier atmosphere: RH trend < 0 and preferably p < 0.05.")
print("  Drier hydroclimate: precipitation trend < 0 and preferably p < 0.05.")
print("  Do not describe a change as significant when p >= 0.05.")
