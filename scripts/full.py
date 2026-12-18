# -*- coding: utf-8 -*-
"""
Merged pipeline – 5+ figures in one go (no cluster text inside plots)
+ Figure 8b: Median VSD before vs after 12:00 (Tucson local time, UTC−7, no DST)

Includes:
- VSD GMM+BIC clustering (Figure 6)
- MERRA-2 species stacked fractions by cluster (Figure 7a)
- Seasonal occurrence fraction (Figure 7b)
- Cluster-wise boxplots for key factors (Figure 7c)
- Time-of-day fraction (before/after 12, Figure 8)
- Median VSD before vs after 12 (Figure 8b)
- AOD_550 + FMF_550 computation from AERONET AOD
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "full"
RESULTS.mkdir(parents=True, exist_ok=True)

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import FormatStrFormatter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
 
# ---------- USER SETTINGS ----------
FILE = DATA / "merged_aeronet_merra2_GENIE.xlsx"
OUT_DIR = RESULTS
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FIG6      = OUT_DIR / "Figure6_GMM_VSD_median_curves.png"
OUT_FIG6_CSV  = OUT_DIR / "Figure6_GMM_VSD_median_curves.csv"
OUT_FIG7A     = OUT_DIR / "Figure7a_stacked_merra2_by_cluster.png"
OUT_FIG7A_CSV = OUT_DIR / "Figure7a_stacked_merra2_by_cluster.csv"
OUT_FIG8      = OUT_DIR / "Figure8_cluster_time_of_day_fraction.png"
OUT_FIG8_CSV  = OUT_DIR / "Figure8_cluster_time_of_day_fraction.csv"
OUT_FIG7B     = OUT_DIR / "Figure7b_cluster_season_fraction.png"
OUT_FIG7B_CSV = OUT_DIR / "Figure7b_cluster_season_fraction.csv"
OUT_BOX       = OUT_DIR / "Figure7c_cluster_boxplots.png"
OUT_BOX_CSV   = OUT_DIR / "Figure7c_cluster_boxplots_stats.csv"
OUT_FIG8B     = OUT_DIR / "Figure8b_VSD_Before_After12_local.png"
OUT_FIG8B_CSV = OUT_DIR / "Figure8b_VSD_Before_After12_local.csv"

KEEP_ONLY_L2   = True
MIN_VSD_BINS   = 18
NORMALIZE_BY_TOTAL = True
USE_SCALER     = True
USE_PCA        = True
PCA_VARIANCE   = 0.99   # keep 99% variance

AUTO_SELECT_K  = True
K_OVERRIDE     = 4
K_MIN, K_MAX   = 2, 4
COVARIANCE_TYPE= "full"
REG_COV        = 1e-6
RANDOM_STATE   = 0
N_INIT_GMM     = 3
MAX_ITER_GMM   = 500

F6_LINEWIDTH   = 3.5
F6_MARKER_SIZE = 6

BAR_ORDER = ["Sulfate", "OC", "Sea Salt", "Dust", "BC"]
COLORS_COMP = {
    "Sulfate":        "#2c7fb8",
    "OC": "#ff8c33",
    "Sea Salt":       "#f1c40f",
    "Dust":           "#6a3d9a",
    "BC":   "#53a653",
}
BAR_WIDTH = 0.62

# Local time configuration for Tucson (UTC−7, no DST)
TARGET_TZ   = "America/Phoenix"
CUTOFF_HOUR = 12
COLOR_BEFORE = "#1f77b4"
COLOR_AFTER  = "#d62728"

SEASON_LABELS = ["Winter (DJF)", "Spring (MAM)", "Dry Summer (Jun)", "Monsoon (Jul–Sep)", "Fall (Oct–Nov)"]
SEASON_COLORS = {
    "Winter (DJF)"     : "#1f77b4",
    "Spring (MAM)"     : "#d62728",
    "Dry Summer (Jun)" : "#ff7f0e",
    "Monsoon (Jul–Sep)": "#2ca02c",
    "Fall (Oct–Nov)"   : "#9467bd",
}

AOD_MAX = 0.270
FILTER_AOD_STRICT = False

NOTCH = True
BOX_FACE   = "white"
EDGE_CLR   = "black"
MEDIAN_CLR = "#f0a500"
FLIER_CLR  = "red"  # updated to use black points for outliers
FLIER_SZ   = 4.0
YFMT_BOX   = "%.2f"

# *** UPDATED: use AOD(550) and FMF(550) as metric names ***
PER_METRIC_TRIM = {
    "AOD(550)": 0.05,
    "SSA(440)": 0.05,
    "FMF(550)": 0.05,
    "EAE(440–870)": 0.05,
}
TRIM_OUTLIERS = True

# Set global font sizes to 28 (except VSD bin x‑axis tick labels adjusted in plots)
plt.rcParams.update({
    "font.size": 28, "axes.labelsize": 28,
    "xtick.labelsize": 28, "ytick.labelsize": 28,
    "legend.fontsize": 28, "figure.dpi": 140, "savefig.dpi": 300,
})

BAD = {-999, -9999, -999.0, -9999.0}

# ---------- BASIC HELPERS ----------
def _find_header(path: Path) -> int:
    prev = pd.read_excel(path, header=None, nrows=200)
    for i in range(len(prev)):
        row = prev.iloc[i].astype(str).tolist()
        if "Site" in row and ("Day_of_Year" in row or any("Date(" in v for v in row)):
            return i
    return 0

def _read_any(path: Path) -> pd.DataFrame:
    hdr = _find_header(path)
    df = pd.read_excel(path, header=hdr)
    df.columns = df.columns.astype(str).str.strip()
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="ignore")
        if hasattr(s, "isin"):
            df.loc[s.isin(BAD), c] = np.nan
    if {"Date(dd:mm:yyyy)", "Time(hh:mm:ss)"} <= set(df.columns):
        dt = pd.to_datetime(
            df["Date(dd:mm:yyyy)"].astype(str) + " " + df["Time(hh:mm:ss)"].astype(str),
            format="%d:%m:%Y %H:%M:%S", errors="coerce"
        )
        df["Datetime"] = pd.to_datetime(dt, utc=True)
    elif "Datetime" in df.columns:
        dtx = pd.to_datetime(df["Datetime"], errors="coerce")
        if getattr(dtx.dt, "tz", None) is None:
            dtx = dtx.dt.tz_localize("UTC")
        df["Datetime"] = dtx
    return df

def _ensure_numeric(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

def _detect_vsd_cols(df: pd.DataFrame):
    radii, num_cols = [], []
    for c in df.columns:
        try:
            v = float(str(c).strip())
            if 0.03 <= v <= 30:
                radii.append(v)
                num_cols.append(c)
        except Exception:
            pass
    if len(radii) >= 10:
        order = np.argsort(radii)
        return np.array(radii)[order], [num_cols[i] for i in order]
    raise RuntimeError("Could not detect enough VSD radius-bin columns (need ≥10).")

def _prepare_vsd_matrix(df, r_cols):
    X = df[r_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    good = np.isfinite(X).sum(axis=1) >= MIN_VSD_BINS
    X = X[good]
    if X.size == 0:
        raise RuntimeError("No rows with enough VSD bins.")
    col_med = np.nanmedian(X, axis=0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(col_med, inds[1])
    if NORMALIZE_BY_TOTAL:
        sums = X.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        X = X / sums
    return X, good

# ---------- AOD_550 & FMF_550 ----------
def compute_aod_fmf_550(df: pd.DataFrame) -> None:
    """
    Compute:
        AOD_550        (total)
        AOD_Fine_550
        AOD_Coarse_550
        FMF_550 = AOD_Fine_550 / (AOD_Fine_550 + AOD_Coarse_550)
    """
    AOD440   = "AOD_Extinction-Total[440nm]"
    AOD675   = "AOD_Extinction-Total[675nm]"
    FAOD440  = "AOD_Extinction-Fine[440nm]"
    FAOD675  = "AOD_Extinction-Fine[675nm]"
    CAOD440  = "AOD_Extinction-Coarse[440nm]"
    CAOD675  = "AOD_Extinction-Coarse[675nm]"

    needed = {AOD440, AOD675, FAOD440, FAOD675, CAOD440, CAOD675}
    if not needed.issubset(df.columns):
        warnings.warn("Some AOD columns missing – cannot compute AOD_550 / FMF_550.")
        return

    _ensure_numeric(df, [AOD440, AOD675, FAOD440, FAOD675, CAOD440, CAOD675])

    with np.errstate(divide="ignore", invalid="ignore"):
        alpha_tot = -np.log(df[AOD675] / df[AOD440]) / np.log(675/440)
        alpha_f   = -np.log(df[FAOD675] / df[FAOD440]) / np.log(675/440)
        alpha_c   = -np.log(df[CAOD675] / df[CAOD440]) / np.log(675/440)

        df["AOD_550"]        = df[AOD440]  * (np.power(550/440, -alpha_tot))
        df["AOD_Fine_550"]   = df[FAOD440] * (np.power(550/440, -alpha_f))
        df["AOD_Coarse_550"] = df[CAOD440] * (np.power(550/440, -alpha_c))

        denom = df["AOD_Fine_550"] + df["AOD_Coarse_550"]
        df["FMF_550"] = df["AOD_Fine_550"] / denom
        df.loc[denom <= 0, "FMF_550"] = np.nan

# ---------- VSD CLUSTERING (Figure 6) ----------
def _transform_features(X: np.ndarray):
    Z = X.copy()
    if USE_SCALER:
        Z = StandardScaler().fit_transform(Z)
    if USE_PCA:
        pca = PCA(n_components=PCA_VARIANCE, random_state=RANDOM_STATE)
        Z = pca.fit_transform(Z)
    return Z

def _run_gmm(Z: np.ndarray, k: int):
    gm = GaussianMixture(
        n_components=k,
        covariance_type=COVARIANCE_TYPE,
        reg_covar=REG_COV,
        max_iter=MAX_ITER_GMM,
        random_state=RANDOM_STATE,
        n_init=N_INIT_GMM
    )
    labels = gm.fit_predict(Z)
    bic = gm.bic(Z)
    return labels, bic

def _auto_select_k(Z: np.ndarray):
    best = {"bic": np.inf, "k": None, "labels": None}
    bic_map = {}
    for k in range(K_MIN, K_MAX+1):
        labels, bic = _run_gmm(Z, k)
        bic_map[k] = bic
        if bic < best["bic"]:
            best["bic"] = bic
            best["k"] = k
            best["labels"] = labels
    return best, bic_map

def plot_fig6(df: pd.DataFrame, r_vals, r_cols, out_png: Path, out_csv: Path):
    """
    Cluster VSD matrix using GMM+BIC and plot median curves per cluster.
    Returns:
        labels_full (array len df, NaN where no VSD)
        K_used
    """
    X, good = _prepare_vsd_matrix(df, r_cols)
    Z = _transform_features(X)

    if AUTO_SELECT_K:
        best, bic_map = _auto_select_k(Z)
        labels = best["labels"]
        K = best["k"]
        print("[FIG6] Auto-selected K =", K)
        print("[FIG6] BIC:", bic_map)
    else:
        labels, bic = _run_gmm(Z, K_OVERRIDE)
        K = K_OVERRIDE
        print("[FIG6] Using fixed K =", K, "| BIC =", bic)

    # Median curves per cluster
    curves = []
    counts = []
    for k in range(labels.max()+1):
        m = labels == k
        counts.append(m.sum())
        curves.append(np.nanmedian(X[m], axis=0))
    curves = np.array(curves)

    # Sort clusters by peak height (just for nicer ordering)
    peak_heights = [c[np.argmax(c)] for c in curves]
    order = np.argsort(peak_heights)[::-1]  # highest first

    curves = curves[order]
    counts = [counts[i] for i in order]

    # Plot
    fig, ax = plt.subplots(figsize=(16, 7))
    colors = ["#E69F00", "#0072B2", "#4CAF50", "#CC79A7", "#D55E00", "#56B4E9"]

    # Use two decimal places for all radius-bin labels
    xticklabels = [f"{v:.2f}" for v in r_vals]

    for i, y in enumerate(curves):
        col = colors[i % len(colors)]
        ax.plot(
            r_vals,
            y,
            marker="o",
            ms=F6_MARKER_SIZE,
            lw=F6_LINEWIDTH,
            mfc="white",
            mec=col,
            color=col,
            label=f"C{i+1}",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Radius (µm)")
    ax.set_ylabel(r"$\mathrm{dV(r)\,d\ln r^{-1}}\ (\mathrm{µm^{3}\ µm^{-2}})$")
    ax.set_ylim(bottom=0)

    # x-axis = bin centers only
    ax.set_xticks(r_vals)
    ax.set_xticklabels(xticklabels, rotation=45, ha="right")
    ax.grid(which="major", axis="both", linestyle="--", alpha=0.5)
    ax.grid(which="minor", axis="x", linestyle=":", alpha=0.3)
    # Reduce font size for VSD bin tick labels
    ax.tick_params(axis='x', labelsize=23)
    ax.minorticks_off()
    # LEGEND OUTSIDE: center left
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.subplots_adjust(right=0.78)

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    # Save numeric curves
    df_out = pd.DataFrame({"radius_um": r_vals})
    for i, y in enumerate(curves, 1):
        df_out[f"cluster_{i}"] = y
    df_out.to_csv(out_csv, index=False)

    # Map labels back to full df (NaN where VSD invalid)
    labels_reordered = np.array([order[l] for l in labels]) + 1  # 1-based
    lab_full = np.full(len(df), np.nan)
    idx_valid = np.where(good)[0]
    lab_full[idx_valid] = labels_reordered

    return lab_full, K

# ---------- Figure 7a: MERRA-2 composition by cluster ----------
def plot_fig7a_stacked(df: pd.DataFrame, out_png: Path, out_csv: Path):
    """
    Stacked bar for MERRA-2 species fraction per cluster.
    Uses: BCEXTTAU, DUEXTTAU, OCEXTTAU, SUEXTTAU, SSEXTTAU
    """
    species_map = {
        "Sulfate":        "SUEXTTAU",
        "OC": "OCEXTTAU",
        "Sea Salt":       "SSEXTTAU",
        "Dust":           "DUEXTTAU",
        "BC":   "BCEXTTAU",
    }
    cols_exist = {k: v for k, v in species_map.items() if v in df.columns}
    if len(cols_exist) == 0:
        warnings.warn("No MERRA-2 species columns found – skipping Figure 7a.")
        return

    clusters = sorted(df["ClusterPlot"].dropna().unique())
    frac_table = []

    for cl in clusters:
        sub = df[df["ClusterPlot"] == cl]
        means = sub[list(cols_exist.values())].mean()
        total = means.sum()
        if total <= 0 or np.isnan(total):
            frac = means * np.nan
        else:
            frac = means / total
        frac.name = f"Cluster{int(cl)}"
        frac_table.append(frac)

    frac_df = pd.DataFrame(frac_table)
    frac_df.index.name = "Cluster"
    frac_df.columns = [k for k, v in cols_exist.items()]  # friendly names
    frac_df.to_csv(out_csv)

    # Plot stacked
    x = np.arange(len(clusters))
    fig, ax = plt.subplots(figsize=(6.2, 6))
    bottom = np.zeros(len(clusters))

    for comp in BAR_ORDER:
        if comp not in frac_df.columns:
            continue
        vals = frac_df[comp].values
        ax.bar(
            x, vals, bottom=bottom,
            label=comp,
            color=COLORS_COMP.get(comp, None),
            width=BAR_WIDTH
        )
        bottom += np.nan_to_num(vals, nan=0.0)

    ax.set_xticks(x)
    ax.set_xticklabels([f"C{int(c)}" for c in clusters])
    ax.set_ylabel("AOD Fraction (550 nm)")
    ax.set_ylim(0, 1)
    ax.set_title("MERRA-2 Fraction ")
    ax.grid(axis="y", alpha=0.3)

    # LEGEND OUTSIDE: center left
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.subplots_adjust(right=0.78)

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("✔ Saved Figure 7a:", out_png)
    print("✔ Saved CSV:", out_csv)

# ---------- Figure 8: Time-of-day fraction by cluster ----------
def plot_fig8_time_of_day(df: pd.DataFrame, out_png: Path, out_csv: Path):
    """
    Plot time-of-day occurrence fraction by cluster and save a CSV that includes:
      - fraction before/after 12:00 local time for each cluster
      - counts before/after 12:00 local time for each cluster
      - one total row for all clustered observations
    """
    if "Datetime" not in df.columns:
        warnings.warn("Datetime column missing – skipping Figure 8.")
        return

    dt = pd.to_datetime(df["Datetime"], errors="coerce")
    if getattr(dt.dt, "tz", None) is None:
        dt = dt.dt.tz_localize("UTC")

    local = dt.dt.tz_convert(TARGET_TZ)
    hours = local.dt.hour

    valid = df["ClusterPlot"].notna() & hours.notna()
    clus = df.loc[valid, "ClusterPlot"].astype(int)
    hrs = hours[valid]

    cond_before = hrs < CUTOFF_HOUR
    cond_after = ~cond_before

    clusters = sorted(clus.unique())
    rows = []

    for c in clusters:
        mask_c = clus == c
        n_tot = int(mask_c.sum())
        n_before = int((mask_c & cond_before).sum())
        n_after = int((mask_c & cond_after).sum())

        rows.append({
            "Cluster": f"C{c}",
            "Before 12 Fraction": n_before / n_tot if n_tot > 0 else np.nan,
            "After 12 Fraction": n_after / n_tot if n_tot > 0 else np.nan,
            "Total N": n_tot,
            "Before 12 N": n_before,
            "After 12 N": n_after
        })

    # Total fraction across all clustered observations
    n_all = int(len(clus))
    total_before = int(cond_before.sum())
    total_after = int(cond_after.sum())

    rows.append({
        "Cluster": "All clustered rows",
        "Before 12 Fraction": total_before / n_all if n_all > 0 else np.nan,
        "After 12 Fraction": total_after / n_all if n_all > 0 else np.nan,
        "Total N": n_all,
        "Before 12 N": total_before,
        "After 12 N": total_after
    })

    frac_df = pd.DataFrame(rows)
    frac_df.to_csv(out_csv, index=False)

    print("\\nTime-of-day occurrence fractions:")
    print(frac_df.to_string(index=False))

    # Plot only clusters, not the total row
    plot_df = frac_df[frac_df["Cluster"] != "All clustered rows"].copy()

    x = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(4.8, 7.2))

    ax.bar(
        x,
        plot_df["Before 12 Fraction"].values,
        color=COLOR_BEFORE,
        width=BAR_WIDTH,
        label="Before 12"
    )
    ax.bar(
        x,
        plot_df["After 12 Fraction"].values,
        bottom=plot_df["Before 12 Fraction"].values,
        color=COLOR_AFTER,
        width=BAR_WIDTH,
        label="After 12"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["Cluster"].tolist())
    ax.set_ylabel("Time-of-Day Occurrence Fraction")
    ax.set_ylim(0, 1)
    ax.set_title("Time-of-Day Fraction")
    ax.grid(axis="y", alpha=0.3)

    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.subplots_adjust(right=0.78)

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    print("✔ Saved Figure 8:", out_png)
    print("✔ Saved CSV:", out_csv)


# ---------- Figure 7b: Seasonal composition ----------
def _month_to_season(m: int) -> str:
    if m in (12, 1, 2):
        return "Winter (DJF)"
    if m in (3, 4, 5):
        return "Spring (MAM)"
    if m == 6:
        return "Dry Summer (Jun)"
    if m in (7, 8, 9):
        return "Monsoon (Jul–Sep)"
    if m in (10, 11):
        return "Fall (Oct–Nov)"
    return "Unknown"

def plot_seasonal_composition(df: pd.DataFrame, out_png: Path, out_csv: Path):
    if "Datetime" not in df.columns:
        warnings.warn("Datetime column missing – skipping Figure 7b.")
        return

    dt = pd.to_datetime(df["Datetime"], errors="coerce")
    seasons = dt.dt.month.map(_month_to_season)
    df = df.copy()
    df["Season"] = seasons
    df = df[df["Season"] != "Unknown"]
    df = df[df["ClusterPlot"].notna()]
    df["ClusterPlot"] = df["ClusterPlot"].astype(int)

    clusters = sorted(df["ClusterPlot"].unique())
    season_list = [s for s in SEASON_LABELS if s in df["Season"].unique()]
    rows = []
    for s in season_list:
        sub = df[df["Season"] == s]
        n_tot = len(sub)
        if n_tot == 0:
            continue
        for c in clusters:
            n_c = (sub["ClusterPlot"] == c).sum()
            frac = n_c / n_tot
            rows.append({"Season": s, "Cluster": c, "Fraction": frac})
    if not rows:
        warnings.warn("No seasonal data – skipping Figure 7b.")
        return

    frac_df = pd.DataFrame(rows)
    frac_df_pivot = frac_df.pivot(index="Season", columns="Cluster", values="Fraction").fillna(0.0)
    frac_df_pivot.to_csv(out_csv)

    fig, ax = plt.subplots(figsize=(5.6, 7.2))
    x = np.arange(len(season_list))
    bottom = np.zeros(len(season_list))
    colors = [
    "#E69F00",  # C1
    "#0072B2",  # C2
    "#4CAF50",  # C3 (lighter green)
    "#CC79A7",  # C4
    "#D55E00",  # C5 (if present)
    "#56B4E9",  # C6 (if present)
]


    for i, c in enumerate(clusters):
        vals = frac_df_pivot[c].reindex(season_list).values
        ax.bar(x, vals, bottom=bottom, color=colors[i], width=BAR_WIDTH, label=f"C{int(c)}")
        bottom += vals

    ax.set_xticks(x)
    season_abbrev = {
    "Winter (DJF)"     : "DJF",
    "Spring (MAM)"     : "MAM",
    "Dry Summer (Jun)" : "Jun",
    "Monsoon (Jul–Sep)": "JAS",
    "Fall (Oct–Nov)"   : "ON",
}

    ax.set_xticklabels([season_abbrev[s] for s in season_list],
                   rotation=20, ha="right")

    ax.set_ylabel("Seasonal Occurrence Fraction")
    ax.set_ylim(0, 1)
    ax.set_title("")
    ax.grid(axis="y", alpha=0.3)

    # LEGEND OUTSIDE: center left
    ax.legend(title="Cluster", loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.subplots_adjust(right=0.78)

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("✔ Saved Figure 7b:", out_png)
    print("✔ Saved CSV:", out_csv)

# ---------- Boxplots (Figure 7c) ----------
def resolve_factors(df: pd.DataFrame):
    """
    Map friendly metric names to actual column names if they exist.
    Uses:
      - AOD(550) -> total AOD_550
      - SSA(440) -> Single_Scattering_Albedo[440nm]
      - FMF(550) -> FMF_550
      - EAE(440–870) -> Extinction_Angstrom_Exponent_440-870nm-Total
    """
    mapping = {
        "AOD(550)":     "AOD_550",
        "SSA(440)":     "Single_Scattering_Albedo[440nm]",
        "FMF(550)":     "FMF_550",
        "EAE(440–870)": "Extinction_Angstrom_Exponent_440-870nm-Total",
    }
    resolved = {}
    for k, col in mapping.items():
        if col in df.columns:
            resolved[k] = col
    return resolved

def _trim_series(s: pd.Series, metric_name: str) -> pd.Series:
    if not TRIM_OUTLIERS:
        return s
    q = PER_METRIC_TRIM.get(metric_name, 0.0)
    if q <= 0:
        return s
    low, high = s.quantile(q), s.quantile(1-q)
    return s[(s >= low) & (s <= high)]

def plot_cluster_boxplots(
    df: pd.DataFrame,
    factor_map: dict,
    out_png: Path,
    yfmt: str = YFMT_BOX
):
    """
    df: must contain 'ClusterPlot' and factor columns
    factor_map: {metric_name: column_name}
    """
    metrics = list(factor_map.keys())
    if not metrics:
        warnings.warn("No factors resolved – skipping Figure 7c.")
        return

    clusters = sorted(df["ClusterPlot"].dropna().unique())
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(6.5*n_metrics, 7), sharey=False)

    if n_metrics == 1:
        axes = [axes]

    for ax, metric_name in zip(axes, metrics):
        col = factor_map[metric_name]
        data = []
        for c in clusters:
            s = df.loc[df["ClusterPlot"] == c, col].dropna()
            s = _trim_series(s, metric_name)
            data.append(s.values)

        bp = ax.boxplot(
            data,
            notch=NOTCH,
            patch_artist=True,
            widths=0.6,
            whis=(10, 90),
            showfliers=True
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(BOX_FACE)
            patch.set_edgecolor(EDGE_CLR)
        for med in bp["medians"]:
            med.set_color(MEDIAN_CLR)
            med.set_linewidth(2.0)
        for fl in bp["fliers"]:
            fl.set_marker("o")
            fl.set_markersize(FLIER_SZ)
            fl.set_markerfacecolor("red")
            fl.set_markeredgecolor("red")

        ax.set_xticks(np.arange(1, len(clusters)+1))
        ax.set_xticklabels([f"C{int(c)}" for c in clusters])
        ax.set_title(metric_name)
        ax.grid(axis="y", alpha=0.3)
        ax.yaxis.set_major_formatter(FormatStrFormatter(yfmt))

    axes[0].set_ylabel("Value")
    fig.suptitle("Cluster-wise Distribution of Key Factors", fontsize=28)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("✔ Saved Figure 7c:", out_png)

def save_cluster_stats(df: pd.DataFrame, factor_map: dict, out_csv: Path):
    metrics = list(factor_map.keys())
    if not metrics:
        return
    clusters = sorted(df["ClusterPlot"].dropna().unique())
    rows = []
    for metric_name, col in factor_map.items():
        for c in clusters:
            s = df.loc[df["ClusterPlot"] == c, col].dropna()
            if s.empty:
                rows.append({
                    "Metric": metric_name,
                    "Cluster": c,
                    "N": 0,
                    "Mean": np.nan,
                    "Median": np.nan,
                    "P10": np.nan,
                    "P90": np.nan
                })
            else:
                rows.append({
                    "Metric": metric_name,
                    "Cluster": c,
                    "N": int(s.size),
                    "Mean": float(s.mean()),
                    "Median": float(s.median()),
                    "P10": float(s.quantile(0.10)),
                    "P90": float(s.quantile(0.90)),
                })
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("✔ Saved boxplot stats CSV:", out_csv)

# ---------- Figure 8b: Median VSD before vs after 12 ----------
def plot_vsd_before_after(df_with_clusters: pd.DataFrame, r_vals, r_cols, out_png: Path, out_csv: Path):
    """Median VSD before vs after local 12:00 (Tucson local time)."""
    if "Datetime" not in df_with_clusters.columns:
        warnings.warn("Datetime column not found — skipping Figure 8b.")
        return

    dt = pd.to_datetime(df_with_clusters["Datetime"], errors="coerce")
    if getattr(dt.dt, "tz", None) is None:
        dt = dt.dt.tz_localize("UTC")  # AERONET timestamps = UTC
    local = dt.dt.tz_convert(TARGET_TZ)
    hours = local.dt.hour

    # Prepare valid samples
    mask_good = df_with_clusters[r_cols].notna().sum(axis=1) >= 10
    X = df_with_clusters.loc[mask_good, r_cols].apply(pd.to_numeric, errors="coerce")

    grp = np.where(hours[mask_good] < CUTOFF_HOUR, "Before 12 (local)", "After 12 (local)")
    med = X.groupby(grp).median()
    med.to_csv(out_csv)

    # x-axis tick labels = all bins (two decimal places)
    xticklabels = [f"{v:.2f}" for v in r_vals]

    # Update rcParams for this figure: font sizes = 20 except xtick.labelsize remains smaller
    plt.rcParams.update({
        "figure.dpi": 140, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .35,
        "font.size": 28, "axes.labelsize": 28,
        "xtick.labelsize": 16, "ytick.labelsize": 28,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    colors = {"Before 12 (local)": COLOR_BEFORE, "After 12 (local)": COLOR_AFTER}

    for ax, label in zip(axes, med.index):
        y = med.loc[label].to_numpy(dtype=float)
        ax.plot(r_vals, y, color=colors[label], linewidth=2.5)
        ax.set_xscale("log")
        ax.set_xlabel("Radius (µm)")
        ax.set_title(label)
        ax.grid(True, alpha=0.35)

        ax.set_xticks(r_vals)
        ax.set_xticklabels(xticklabels, rotation=45, ha="right")
        # Keep xtick labels smaller for VSD bins
        ax.tick_params(axis='x', labelsize=23)

    axes[0].set_ylabel(r"$\mathrm{dV(r)\,d\ln r^{-1}}\ (\mu m^{3}\ \mu m^{-2})$")
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    fig.suptitle("Median VSD — Before vs After 12:00 ", fontsize=28)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    print("✔ Saved Figure 8b:", out_png)
    print("✔ Saved CSV:", out_csv)

# ---------- MAIN ----------
def main():
    df = _read_any(FILE)

    if KEEP_ONLY_L2:
        if "If_AOD_is_L2" in df.columns:
            df = df[df["If_AOD_is_L2"] == 1]
        inv_flag = "If_Retrieval_is_L2(without_L2_0.4_AOD_440_threshold)"
        if inv_flag in df.columns:
            df = df[df[inv_flag] == 1]

    # Optional strict filter for very high AOD
    if FILTER_AOD_STRICT and "AOD_Extinction-Total[440nm]" in df.columns:
        col = "AOD_Extinction-Total[440nm]"
        df.loc[df[col] > AOD_MAX, col] = np.nan

    # Compute AOD_550 & FMF_550
    compute_aod_fmf_550(df)

    # Detect VSD bins
    r_vals, r_cols = _detect_vsd_cols(df)

    # Use existing clusters if present, otherwise compute GMM+BIC
    if "ClusterPlot" in df.columns or "Cluster" in df.columns:
        df_out = df.copy()
        if "ClusterPlot" in df_out.columns:
            df_out["ClusterPlot"] = pd.to_numeric(df_out["ClusterPlot"], errors="coerce").astype("Int64")
        else:
            df_out["ClusterPlot"] = (pd.to_numeric(df_out["Cluster"], errors="coerce") + 1).astype("Int64")
    else:
        print("[INFO] No Cluster/ClusterPlot found; performing GMM+BIC clustering from VSD …")
        labels_full, K_used = plot_fig6(
            df, r_vals, r_cols,
            OUT_FIG6,
            OUT_FIG6_CSV
        )
        df_out = df.copy()
        # Labels are positional. Quality filtering can leave gaps in the index.
        df_out["ClusterPlot"] = pd.Series(labels_full, index=df_out.index).astype("float").round().astype("Int64")

    # Figures 7a–7c, 8, 8b
    plot_fig7a_stacked(df_out, out_png=OUT_FIG7A, out_csv=OUT_FIG7A_CSV)
    plot_fig8_time_of_day(df_out, out_png=OUT_FIG8, out_csv=OUT_FIG8_CSV)
    plot_seasonal_composition(df_out, out_png=OUT_FIG7B, out_csv=OUT_FIG7B_CSV)

    present = resolve_factors(df_out)
    if present:
        df_bp = df_out.dropna(subset=["ClusterPlot"]).copy()
        df_bp["ClusterPlot"] = df_bp["ClusterPlot"].astype(int)
        plot_cluster_boxplots(df_bp, present, OUT_BOX, yfmt=YFMT_BOX)
        save_cluster_stats(df_bp, present, OUT_BOX_CSV)

    plot_vsd_before_after(df_out, r_vals, r_cols, OUT_FIG8B, OUT_FIG8B_CSV)
    print("\nNumber of points in each cluster:")
    print(df_out["ClusterPlot"].value_counts().sort_index())

    print("Done.")
    return df_out

if __name__ == "__main__":
    df_out = main()
