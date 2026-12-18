# -*- coding: utf-8 -*-
"""
AERONET VSD clustering and optical-property analysis (clean rewritten script)

Functionality:
- Read merged AERONET–MERRA-2 file (Excel)
- Detect VSD radius bins automatically
- Define fine mode (r < 0.439 µm) and coarse mode (r ≥ 0.439 µm)
- For each mode:
    * Cluster VSD shapes (Gaussian Mixture Model)
    * Plot median VSD curves (Figure 6) on the mode-only radius grid
      with REAL bin positions on the x-axis (log scale), no minor ticks,
      non-italic ylabel, legend C1.., Cluster 3 lighter green,
      and 2-decimal x/y formatting
    * Plot stacked MERRA-2 AOD(550) composition (Figure 7a)
    * Plot per-cluster MERRA-2 species FRACTIONS (Figure 7a-Fraction)
    * Plot Seasonal occurrence fraction (Figure 7b) with seasons on x-axis:
        Within each season, fraction of observations in each cluster
    * Plot time-of-day composition (Figure 8)
    * Boxplots of AOD(550), SSA(440), EAE(440–870), FMF(550) (Figure 7c)
- Derive AOD(550) and FMF(550):
    * Use AOD(440) and AOD(675) to compute total AOD(550) (Ångström exponent)
    * Use VSD to get fine/coarse fractions of extinction and partition AOD(550)
    * FMF(550) = AOD_fine_550 / AOD_total_550
- Save merged dataframe with cluster labels and optical properties to Excel
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "split"
RESULTS.mkdir(parents=True, exist_ok=True)

import re
import math
import warnings
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from scipy.signal import argrelextrema

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

# ---------------- USER PATHS ----------------
FILE = DATA / "merged_aeronet_merra2_GENIE.xlsx"
OUT_DIR = RESULTS
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FIG6  = OUT_DIR / "Figure6_GMM_VSD_median_curves.png"
OUT_FIG7A = OUT_DIR / "Figure7a_stacked_merra2_by_cluster.png"
OUT_FIG8  = OUT_DIR / "Figure8_cluster_time_of_day_fraction.png"
OUT_FIGS  = OUT_DIR / "Figure7b_cluster_season_fraction.png"
OUT_BOX   = OUT_DIR / "Figure7c_cluster_boxplots.png"

KEEP_ONLY_L2   = True  # keep only AOD L2 (& inversion L2 if available)

# ---------------- CLUSTERING SETTINGS ----------------
MIN_VSD_BINS_FINE   = 5   # required VSD bins for a fine-mode row
MIN_VSD_BINS_COARSE = 10  # required VSD bins for a coarse-mode row

NORMALIZE_BY_TOTAL  = True   # normalize each VSD row by its total volume
USE_SCALER          = True
USE_PCA             = True
PCA_VARIANCE        = 0.99

AUTO_SELECT_K       = True   # if False, use K_OVERRIDE
K_OVERRIDE          = 4
K_MIN, K_MAX        = 2, 4

COVARIANCE_TYPE     = "full"
REG_COV             = 1e-6
RANDOM_STATE        = 0
N_INIT_GMM          = 3
MAX_ITER_GMM        = 500

# ---------------- PLOTTING STYLE ----------------
# Figure 6:
F6_LINEWIDTH   = 2.5
F6_MARKERSIZE  = 6
F6_YFMT        = "%.2f"

# Figure 7a:
AGG            = "median"
BAR_ORDER      = ["Sulfate", "Organic Carbon", "Sea Salt", "Dust", "Black Carbon"]
COLORS_COMP    = {
    "Sulfate":        "#2c7fb8",
    "Organic Carbon": "#ff8c33",
    "Sea Salt":       "#f1c40f",
    "Dust":           "#6a3d9a",
    "Black Carbon":   "#53a653",
}
BAR_WIDTH      = 0.62
LEFT_GAP       = 0.35
RIGHT_GAP      = 0.35

# Figure 8 (time-of-day):
TARGET_TZ      = "America/Phoenix"
CUTOFF_HOUR    = 12
COLOR_BEFORE   = "#1f77b4"
COLOR_AFTER    = "#d62728"

# Seasonal composition:
SEASON_LABELS  = ["Winter (DJF)", "Spring (MAM)", "Dry Summer (Jun)",
                  "Monsoon (Jul–Sep)", "Fall (Oct–Nov)"]
SEASON_COLORS  = {
    "Winter (DJF)"    : "#1f77b4",
    "Spring (MAM)"    : "#d62728",
    "Dry Summer (Jun)": "#ff7f0e",
    "Monsoon (Jul–Sep)": "#2ca02c",
    "Fall (Oct–Nov)"  : "#9467bd",
}

# Boxplots (AOD, SSA, EAE, FMF):
AOD_MAX        = 0.27
NOTCH          = True
BOX_WIDTH_REQ  = 0.45
POS_GAP        = 0.85
WSPACE, HSPACE = 0.12, 0.32
COL_GUTTER_RATIO = 0.35
XTICK_ROT      = 0
YFMT_BOX       = "%.2f"

BOX_FACE       = "white"
EDGE_CLR       = "black"
MEDIAN_CLR     = "#f0a500"
FLIER_CLR      = "red"
FLIER_SZ       = 4.0

# Visualization-only upper trimming (for boxplots range TRIMMING, NOT stats)
PER_METRIC_TRIM = {
    "AOD(550)":       0.05,
    "SSA(440)":       0.05,
    "EAE(440–870)":   0.05,
    "FMF(550)":       0.05,
}
DEFAULT_TRIM_Q  = 0.00
TRIM_OUTLIERS   = True

# ---------------- GLOBAL FONT SIZES (REQUESTED) ----------------
# All font sizes = 22, except VSD x-axis tick labels (handled inside plot_fig6).
plt.rcParams.update({
    "font.size": 22,
    "axes.labelsize": 22,
    "xtick.labelsize": 22,
    "ytick.labelsize": 22,
    "legend.fontsize": 22,
    "figure.dpi": 140,
    "savefig.dpi": 300,
})
COLOR_CYCLE = [
    "#E69F00",  # C1
    "#0072B2",  # C2
    "#4CAF50",  # C3 (lighter green, requested)
    "#CC79A7",  # C4
    "#D55E00",  # C5
    "#56B4E9",  # C6
]
BAD = {-999, -9999, -999.0, -9999.0}

# ---------------- BASIC HELPERS ----------------
def _find_header(path: Path) -> int:
    """Find header row by scanning for 'Site' & date/time fields."""
    prev = pd.read_excel(path, header=None, nrows=200)
    for i in range(len(prev)):
        row = prev.iloc[i].astype(str).tolist()
        if "Site" in row and ("Day_of_Year" in row or any("Date(" in v for v in row)):
            return i
    return 0

def _read_any(path: Path) -> pd.DataFrame:
    """Read Excel and create a Datetime column in UTC if possible."""
    hdr = _find_header(path)
    df = pd.read_excel(path, header=hdr)
    df.columns = df.columns.astype(str).str.strip()

    for c in df.columns:
        s = pd.to_numeric(df[c], errors="ignore")
        if hasattr(s, "isin"):
            df.loc[s.isin(BAD), c] = np.nan

    if {"Date(dd:mm:yyyy)", "Time(hh:mm:ss)"} <= set(df.columns):
        dt = pd.to_datetime(
            df["Date(dd:mm:yyyy)"].astype(str) + " " +
            df["Time(hh:mm:ss)"].astype(str),
            format="%d:%m:%Y %H:%M:%S",
            errors="coerce",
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

# ---------------- VSD HANDLING ----------------
def _detect_vsd_cols(df: pd.DataFrame):
    """
    Detect VSD radius-bin columns.
    1) Try columns that are pure floats in [0.03, 30] µm.
    2) Otherwise, parse radius from column name like '0.44 µm'.
    """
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

    def _radius_from_name(name: str) -> Optional[float]:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(um|µm|micron|micrometers?)",
                      str(name), flags=re.I)
        if m:
            val = float(m.group(1))
            if 0.03 <= val <= 30:
                return val
        return None

    pairs = []
    for c in df.columns:
        v = _radius_from_name(c)
        if v is not None:
            pairs.append((v, c))

    if len(pairs) < 10:
        raise RuntimeError("Could not detect enough VSD radius-bin columns (need ≥ 10).")

    pairs.sort(key=lambda x: x[0])
    r_vals = np.array([v for v, _ in pairs])
    r_cols = [c for _, c in pairs]
    return r_vals, r_cols

def _prepare_vsd_matrix(df: pd.DataFrame, r_cols, required_bins: int):
    """
    Return VSD matrix X and a boolean mask of which rows were used.
    - Rows must have at least `required_bins` finite values across r_cols.
    - Missing entries are filled with column medians.
    - If NORMALIZE_BY_TOTAL = True, each row is normalized by its sum.
    """
    X = df[r_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    good = np.isfinite(X).sum(axis=1) >= required_bins
    X = X[good]
    if X.size == 0:
        return X, good

    col_med = np.nanmedian(X, axis=0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(col_med, inds[1])

    if NORMALIZE_BY_TOTAL:
        sums = X.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        X = X / sums

    return X, good

# ---------------- FEATURES & GMM ----------------
def _prep_features(X: np.ndarray):
    """Optionally scale and apply PCA to X."""
    Z = X.copy()
    info = {}
    if USE_SCALER:
        Z = StandardScaler(with_mean=True, with_std=True).fit_transform(Z)
    if USE_PCA:
        pca = PCA(
            n_components=PCA_VARIANCE,
            svd_solver="full",
            random_state=RANDOM_STATE,
        )
        Z = pca.fit_transform(Z)
        info["pca_n"] = Z.shape[1]
    return Z, info

def _gmm_fit(Z: np.ndarray, k: int):
    gm = GaussianMixture(
        n_components=k,
        covariance_type=COVARIANCE_TYPE,
        reg_covar=REG_COV,
        random_state=RANDOM_STATE,
        max_iter=MAX_ITER_GMM,
        n_init=N_INIT_GMM,
        init_params="kmeans",
    )
    labels = gm.fit_predict(Z)
    bic    = gm.bic(Z)
    return labels, bic

def _auto_select_k_bic(Z: np.ndarray):
    best = {"k": None, "bic": np.inf, "labels": None}
    bic_map = {}
    for k in range(K_MIN, K_MAX + 1):
        try:
            labels, bic = _gmm_fit(Z, k)
            bic_map[k] = float(bic)
            if bic < best["bic"]:
                best.update({"k": k, "bic": bic, "labels": labels})
        except Exception:
            continue

    if best["labels"] is None:
        labels, bic = _gmm_fit(Z, K_OVERRIDE)
        bic_map[K_OVERRIDE] = float(bic)
        best.update({"k": K_OVERRIDE, "bic": bic, "labels": labels})

    return best, bic_map

def _peak_indices(y: np.ndarray, order: int = 1):
    """
    Return up to two dominant peak indices for a curve y.
    """
    idx = argrelextrema(y, np.greater_equal, order=order)[0]
    if len(idx) < 2:
        main = int(np.nanargmax(y))
        y2 = y.copy()
        win = max(1, len(y)//12)
        y2[max(0, main - win):min(len(y), main + win + 1)] = -np.inf
        if np.all(~np.isfinite(y2)):
            return [main]
        second = int(np.nanargmax(y2))
        if second == main:
            return [main]
        idx = np.array(sorted({main, second}))
    top2 = idx[np.argsort(y[idx])[-2:]]
    return sorted(top2.tolist())

# ---------------- FIGURE 6 (clustered VSD, mode-only radius bins) ----------------
def plot_fig6(
    df: pd.DataFrame,
    r_vals_subset: np.ndarray,
    r_cols_subset: list,
    out_png: Path,
    out_csv: Path,
    required_bins: int,
):
    """
    Cluster VSD using only the subset of VSD bins (fine or coarse),
    and plot on ONLY that subset grid (no padding to full bins).

    Requested updates:
    - No minor ticks on x-axis
    - x-axis and y-axis show 2 decimals
    - y-axis label non-italic (upright math)
    - Cluster 3 color lighter green (#4CAF50)
    - Legend labels C1, C2, ...
    - Font sizes all 20, EXCEPT VSD x-tick labels (kept smaller inside)
    """

    # 1) VSD matrix for this mode
    X, good_mask = _prepare_vsd_matrix(df, r_cols_subset, required_bins)
    if X.size == 0:
        raise RuntimeError(f"No valid VSD rows for {out_png.name}")

    Z, _ = _prep_features(X)

    # 2) GMM
    if AUTO_SELECT_K:
        best, bic_map = _auto_select_k_bic(Z)
        labels = best["labels"]
        K_used = best["k"]
        print(f"[F6] Selected K={K_used} (BIC={best['bic']:.1f})")
        print("BIC map:", {k: round(v, 1) for k, v in bic_map.items()})
    else:
        labels, bic = _gmm_fit(Z, K_OVERRIDE)
        K_used = K_OVERRIDE
        print(f"[F6] Using fixed K={K_used} (BIC={bic:.1f})")

    # 3) median curves in subset domain
    curves_subset = []
    counts = []
    for k in range(labels.max() + 1):
        sel = labels == k
        counts.append(int(sel.sum()))
        curves_subset.append(np.nanmedian(X[sel], axis=0))
    curves_subset = np.array(curves_subset)

    # 4) sort clusters by main peak height (subset domain)
    sort_key = []
    for c in curves_subset:
        pks = _peak_indices(c, order=1)
        main = pks[0] if len(pks) else int(np.argmax(c))
        sort_key.append(c[main])
    order = np.argsort(sort_key)
    curves_subset = curves_subset[order]
    counts = [counts[i] for i in order]

    # 5) plot (subset only)
    fig, ax = plt.subplots(figsize=(7.6, 5.8))

    # Cluster 3 color updated (only that entry changed)
    color_cycle = ["#E69F00", "#0072B2", "#4CAF50",
                   "#CC79A7", "#D55E00", "#56B4E9"]

    for i, y in enumerate(curves_subset):
        col = color_cycle[i % len(color_cycle)]
        ax.plot(
            r_vals_subset,
            y,
            lw=F6_LINEWIDTH,
            marker="o",
            ms=F6_MARKERSIZE,
            mfc="white",
            mec=col,
            color=col,
            label=f"C{i+1}",
        )

        # mark peaks only on subset
        if len(y) > 3:
            pks = _peak_indices(y, order=1)
            for p in pks:
                ax.plot(
                    r_vals_subset[p],
                    y[p],
                    "o",
                    ms=F6_MARKERSIZE+1,
                    mec=col,
                    mfc="white",
                    mew=1.3,
                )

    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax.set_xscale("log")
    ax.set_xlim(float(np.nanmin(r_vals_subset)), float(np.nanmax(r_vals_subset)))
    ax.set_xlabel("Radius (µm)")

# Non-italic (upright) y-label requested
    ax.set_ylabel(r"$\mathrm{dV(r)\,d\ln r^{-1}}\ (\mathrm{µm^{3}\ µm^{-2}})$")
    ax.set_ylim(bottom=0)

# Real bin ticks (subset only) + 2 decimals
    ax.set_xticks(r_vals_subset)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

# Remove minor ticks (explicitly requested)
    ax.minorticks_off()

# Ensure grid is drawn BELOW data (critical)
    ax.set_axisbelow(True)

# Major grid only (visible on log-scale)
    ax.grid(which="major", axis="both", linestyle="--", linewidth=0.8, alpha=0.6)

# Exception: VSD x-axis tick labels font size
    for t in ax.get_xticklabels():
        t.set_fontsize(19)
    ax.tick_params(axis="x", rotation=45)

    # legend outside
    leg = ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        title="Clusters",
        frameon=True,
    )
    leg.get_frame().set_alpha(0.9)
    fig.subplots_adjust(right=0.78)

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("✔ Saved Figure 6:", out_png)

    # 6) CSV of median curves (subset radius grid)
    df_out = pd.DataFrame({"radius_um": r_vals_subset})
    for i, y in enumerate(curves_subset, start=1):
        df_out[f"C{i}"] = y
    df_out.to_csv(out_csv, index=False)
    print("✔ Saved Figure 6 medians CSV:", out_csv)

    # 7) re-map labels to sorted order and expand to full dataframe
    labels_sorted = np.array([order[l] for l in labels]) + 1
    labels_full = np.full(len(df), np.nan)
    good_idx = np.where(good_mask)[0]
    labels_full[good_idx] = labels_sorted

    return labels_full, int(K_used)

# ---------------- FIGURE 7a: stacked MERRA-2 AOD(550) ----------------
def plot_fig7a_stacked(df_with_clusters: pd.DataFrame, out_png: Path, out_csv: Path):
    """
    Stacked bar of component AOD(550) by cluster.
    """
    col_map = {
        "Sulfate":        "SUEXTTAU",
        "Organic Carbon": "OCEXTTAU",
        "Sea Salt":       "SSEXTTAU",
        "Dust":           "DUEXTTAU",
        "Black Carbon":   "BCEXTTAU",
    }
    missing = [lab for lab, col in col_map.items() if col not in df_with_clusters.columns]
    if missing:
        raise RuntimeError(f"Missing MERRA-2 component columns: {missing}")

    _ensure_numeric(df_with_clusters, col_map.values())

    mask = df_with_clusters["ClusterPlot"].notna()
    clusters = np.sort(df_with_clusters.loc[mask, "ClusterPlot"].astype(int).unique())
    aggfunc = np.nanmedian if AGG.lower() == "median" else np.nanmean

    data = {lab: [] for lab in BAR_ORDER}
    counts = {}
    for k in clusters:
        m = mask & (df_with_clusters["ClusterPlot"] == k)
        counts[k] = int(m.sum())
        for lab in BAR_ORDER:
            col = col_map[lab]
            data[lab].append(float(aggfunc(df_with_clusters.loc[m, col])))

    x = np.arange(1, len(clusters) + 1, dtype=float)
    fig, ax = plt.subplots(figsize=(8.6, 5.8))

    bottoms = np.zeros_like(x, dtype=float)
    for lab in BAR_ORDER:
        vals = np.array(data[lab], dtype=float)
        ax.bar(
            x,
            vals,
            width=BAR_WIDTH,
            bottom=bottoms,
            color=COLORS_COMP[lab],
            label=lab,
            edgecolor="white",
        )
        bottoms += vals

    ax.set_xlabel("Cluster Number")
    ax.set_ylabel("AOD (550 nm)")
    ax.set_xticks(x, [str(int(k)) for k in clusters])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlim(x[0] - LEFT_GAP, x[-1] + RIGHT_GAP)
    ax.grid(axis="y", alpha=0.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    leg = ax.legend(frameon=True, loc="center left", bbox_to_anchor=(1.02, 0.5))
    leg.get_frame().set_alpha(0.9)

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("✔ Saved Figure 7a:", out_png)

    df_stack = pd.DataFrame({"Cluster": clusters})
    for lab in BAR_ORDER:
        df_stack[lab] = data[lab]
    df_stack.to_csv(out_csv, index=False)
    print("✔ Saved Figure 7a CSV:", out_csv)

    txt = out_png.with_suffix(".txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write("Figure 7a – cluster counts\n")
        for k in clusters:
            f.write(f"Cluster {int(k)}: n={counts[k]}\n")
    print("✔ Wrote Figure 7a cluster info:", txt)

# ==============================================================
# NEW: FIGURE 7a-FRACTION (per-cluster species fractions)
# ==============================================================

def plot_fig7a_fraction(df_with_clusters: pd.DataFrame, out_png: Path, out_csv: Path):
    """
    For each cluster, compute the FRACTION of total MERRA-2 aerosol AOD that
    comes from each species:
        Dust  (DUEXTTAU)
        Sea Salt (SSEXTTAU)
        Sulfate (SUEXTTAU)
        OC (OCEXTTAU)
        BC (BCEXTTAU)

    Fraction_i = mean_i / sum(mean_all species)

    Then plot stacked bar of these FRACTIONS (0–1).
    """
    species_cols = {
        "Dust":    "DUEXTTAU",
        "Sea Salt": "SSEXTTAU",
        "Sulfate": "SUEXTTAU",
        "OC":      "OCEXTTAU",
        "BC":      "BCEXTTAU",
    }

    missing_cols = [c for c in species_cols.values() if c not in df_with_clusters.columns]
    if missing_cols:
        raise RuntimeError(f"Missing MERRA-2 species columns for fraction plot: {missing_cols}")

    _ensure_numeric(df_with_clusters, species_cols.values())

    mask = df_with_clusters["ClusterPlot"].notna()
    df2 = df_with_clusters.loc[mask].copy()
    df2["ClusterPlot"] = df2["ClusterPlot"].astype(int)

    clusters = np.sort(df2["ClusterPlot"].unique())

    frac_data = {sp: [] for sp in species_cols.keys()}
    nrows = []

    for k in clusters:
        sub = df2[df2["ClusterPlot"] == k]
        nrows.append(len(sub))

        mean_vals = {sp: np.nanmean(sub[col]) for sp, col in species_cols.items()}
        total = np.nansum(list(mean_vals.values()))

        if total <= 0 or not np.isfinite(total):
            for sp in species_cols:
                frac_data[sp].append(np.nan)
        else:
            for sp in species_cols:
                frac_data[sp].append(mean_vals[sp] / total)

    # plotting
    x = np.arange(len(clusters), dtype=float)
    width = 0.75

    fig, ax = plt.subplots(figsize=(7, 5.8))

    bottom = np.zeros(len(clusters))

    colors_frac = {
        "Sulfate": "#2c7fb8",
        "OC":      "#ff8c33",
        "Sea Salt": "#f1c40f",
        "Dust":    "#6a3d9a",
        "BC":      "#53a653",
    }

    for sp in ["Sulfate", "OC", "Sea Salt", "Dust", "BC"]:
        vals = np.array(frac_data[sp], dtype=float)
        ax.bar(
            x,
            vals,
            width=width,
            bottom=bottom,
            label=sp,
            color=colors_frac[sp],
            edgecolor="white",
        )
        bottom += vals

    ax.set_xticks(x, [str(k) for k in clusters])
    ax.set_xlabel("Cluster Number")
    ax.set_ylabel("AOD Fraction (550 nm)")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    for tick in ax.get_xticklabels():
        tick.set_fontsize(22)
    ax.grid(which="major", axis="both", linestyle="--", alpha=0.5)
    ax.grid(axis="y", alpha=0.2)

    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("✔ Saved Fraction Figure 7a-Fraction:", out_png)

    df_out = pd.DataFrame({"Cluster": clusters})
    for sp in species_cols:
        df_out[sp] = frac_data[sp]
    df_out["n_rows"] = nrows
    df_out.to_csv(out_csv, index=False)
    print("✔ Saved Fraction CSV:", out_csv)

# ---------------- FIGURE 8: time-of-day composition ----------------
def plot_fig8_time_of_day(df_with_clusters: pd.DataFrame, out_png: Path, out_csv: Path):
    """
    Plot before/after-12:00 occurrence fractions for the exact rows used in a clustering run.

    Updates:
    - Uses Tucson local time: America/Phoenix.
    - Plot shows only cluster bars; no "All clustered rows" bar.
    - Y-axis is fraction from 0 to 1, not percent.
    - No fraction labels are printed on the bars.
    - CSV includes cluster fractions, counts, and one total row for all clustered observations.
    """
    if "Datetime" not in df_with_clusters.columns:
        raise RuntimeError("Datetime column not found for Figure 8.")

    dt = pd.to_datetime(df_with_clusters["Datetime"], errors="coerce")
    if getattr(dt.dt, "tz", None) is None:
        dt = dt.dt.tz_localize("UTC")

    local = dt.dt.tz_convert(TARGET_TZ)
    hours = local.dt.hour

    mask = df_with_clusters["ClusterPlot"].notna() & hours.notna()
    if mask.sum() == 0:
        raise RuntimeError("No valid clustered rows available for Figure 8.")

    tmp = pd.DataFrame({
        "Cluster": df_with_clusters.loc[mask, "ClusterPlot"].astype(int).values,
        "HourLocal": hours.loc[mask].values,
    })

    tmp["TimeOfDay"] = np.where(
        tmp["HourLocal"] < CUTOFF_HOUR,
        "Before 12",
        "After 12",
    )

    clusters = sorted(tmp["Cluster"].unique())
    rows = []

    for c in clusters:
        sub = tmp[tmp["Cluster"] == c]
        n_total = int(len(sub))
        n_before = int((sub["TimeOfDay"] == "Before 12").sum())
        n_after = int((sub["TimeOfDay"] == "After 12").sum())

        rows.append({
            "Cluster": f"C{c}",
            "Before 12 Fraction": n_before / n_total if n_total > 0 else np.nan,
            "After 12 Fraction": n_after / n_total if n_total > 0 else np.nan,
            "Total N": n_total,
            "Before 12 N": n_before,
            "After 12 N": n_after
        })

    # Total fraction across all clustered observations
    n_all = int(len(tmp))
    total_before = int((tmp["TimeOfDay"] == "Before 12").sum())
    total_after = int((tmp["TimeOfDay"] == "After 12").sum())

    rows.append({
        "Cluster": "All clustered rows",
        "Before 12 Fraction": total_before / n_all if n_all > 0 else np.nan,
        "After 12 Fraction": total_after / n_all if n_all > 0 else np.nan,
        "Total N": n_all,
        "Before 12 N": total_before,
        "After 12 N": total_after
    })

    out_table = pd.DataFrame(rows)
    out_table.to_csv(out_csv, index=False)

    print("\nTime-of-day occurrence fractions:")
    print(out_table.to_string(index=False))
    print("✔ Saved Figure 8 CSV with cluster fractions and total row:", out_csv)

    # Plot clusters only. Do NOT show the total row on the figure.
    plot_df = out_table[out_table["Cluster"] != "All clustered rows"].copy()

    x = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(8, 5.8))

    before_vals = plot_df["Before 12 Fraction"].to_numpy(dtype=float)
    after_vals = plot_df["After 12 Fraction"].to_numpy(dtype=float)

    ax.bar(
        x,
        before_vals,
        color=COLOR_BEFORE,
        edgecolor="none",
        label="Before 12",
    )
    ax.bar(
        x,
        after_vals,
        bottom=before_vals,
        color=COLOR_AFTER,
        edgecolor="none",
        label="After 12",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["Cluster"].tolist())
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=15)
    ax.tick_params(axis="x", labelsize=18)

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Time-of-Day Occurrence Fraction")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # Reserve space for the local-time legend outside the bars.
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("✔ Saved corrected Figure 8:", out_png)

    side_txt = out_png.with_suffix(".txt")
    with open(side_txt, "w", encoding="utf-8") as f:
        f.write("Figure 8 – time-of-day occurrence fraction\n")
        f.write("Plot contains cluster bars only; total row is saved in the CSV.\n")
        f.write(f"Overall Before 12 fraction = {total_before / n_all:.4f}\n")
        f.write(f"Overall After 12 fraction = {total_after / n_all:.4f}\n")
        f.write(f"Timezone = {TARGET_TZ}\n")
        f.write(f"Cutoff hour = {CUTOFF_HOUR}:00\n")
        for c in clusters:
            f.write(f"Cluster {c}\n")
    print("✔ Wrote Figure 8 cluster list:", side_txt)


# ---------------- Figure 7b: Seasonal occurrence fraction (UPDATED) ----------------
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

def plot_cluster_fraction_by_season(df_with_clusters: pd.DataFrame, out_png: Path, out_csv: Path):
    """
    Figure 7b:
    Seasonal occurrence fraction of each VSD cluster.
    Values are row-normalized within each season and range from 0 to 1.

    - X-axis: Seasons (Winter, Spring, Dry Summer, Monsoon, Fall)
    - Stacks: Clusters C1..CK
    - Each point assigned to exactly one season by month using _month_to_season()
    """
    if "Datetime" not in df_with_clusters.columns:
        raise RuntimeError("Datetime column not found for Figure 7b.")

    if "ClusterPlot" not in df_with_clusters.columns:
        raise RuntimeError("ClusterPlot column not found for Figure 7b.")

    # --- Datetime handling ---
    dt = pd.to_datetime(df_with_clusters["Datetime"], errors="coerce")
    if getattr(dt.dt, "tz", None) is None:
        dt = dt.dt.tz_localize("UTC")

    # --- Season assignment using Tucson local date ---
    local = dt.dt.tz_convert(TARGET_TZ)
    seasons = local.dt.month.map(_month_to_season)
    df_with_clusters = df_with_clusters.copy()
    df_with_clusters["Season"] = seasons

    # --- Valid rows only ---
    mask = (
        df_with_clusters["ClusterPlot"].notna()
        & df_with_clusters["Season"].isin(SEASON_LABELS)
    )
    df2 = df_with_clusters.loc[mask, ["Season", "ClusterPlot"]].copy()
    df2["ClusterPlot"] = df2["ClusterPlot"].astype(int)

    # --- Crosstab: rows = Season, cols = Cluster ---
    ct = pd.crosstab(df2["Season"], df2["ClusterPlot"])
    ct = ct.reindex(SEASON_LABELS, fill_value=0)
    cluster_counts = ct.sum(axis=0)

    print("\nNumber of points per cluster:")
    for k, n in cluster_counts.items():
        print(f"C{k}: {int(n)}")

    # --- Row-normalize: within each season, occurrence fraction per cluster (0–1) ---
    frac = ct.div(ct.sum(axis=1), axis=0).fillna(0)

    # --- Ensure columns 1..K exist ---
    K = int(df2["ClusterPlot"].max()) if len(df2) else 0
    cluster_ids = list(range(1, K + 1))
    for k in cluster_ids:
        if k not in frac.columns:
            frac[k] = 0.0
    frac = frac.reindex(columns=cluster_ids)

    # --- Plot ---
    x = np.arange(len(SEASON_LABELS), dtype=float)

    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    bottom = np.zeros(len(SEASON_LABELS), dtype=float)

    for idx, k in enumerate(frac.columns):
        vals = frac[k].to_numpy(dtype=float)
        col = COLOR_CYCLE[(k - 1) % len(COLOR_CYCLE)]
        ax.bar(
            x,
            vals,
            bottom=bottom,
            color=col,
            edgecolor="none",
            label=f"C{k}",
        )
        bottom += vals

    # --- Axes & formatting ---
    ax.set_xticks(x)
    SEASON_LABELS_ABBR = ["DJF", "MAM", "Jun", "JAS", "ON"]
    ax.set_xticklabels(
    SEASON_LABELS_ABBR,
    rotation=35,
    ha="right",
    rotation_mode="anchor",
)
    ax.set_xlabel("")
    ax.set_ylabel("Seasonal occurrence fraction")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.2)

    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))

    # --- Save ---
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    frac.to_csv(out_csv)
    print("✔ Saved Figure 7b (seasonal occurrence fraction):", out_png)


    # Save CSV in a clear format: seasons x clusters (C1..CK)
    out = frac.copy()
    out.columns = [f"C{int(c)}" for c in out.columns]
    out.index.name = "Season"
    out.to_csv(out_csv)
    print("✔ Saved Figure 7b occurrence-fraction CSV:", out_csv)

# ---------------- Boxplots helpers (Figure 7c) ----------------
def _find_col(df: pd.DataFrame, candidates) -> Optional[str]:
    """Try to find a column in df matching any candidate name."""
    for c in candidates:
        if c in df.columns:
            return c

    def _norm(s: str) -> str:
        return re.sub(r"[\s_\-\(\)\[\]]+", "", s).lower()

    norm_cols = {_norm(c): c for c in df.columns}
    for c in candidates:
        k = _norm(c)
        if k in norm_cols:
            return norm_cols[k]

    for col in df.columns:
        for cand in candidates:
            pat = re.sub(r"[\s_\-]+", ".*", str(cand))
            if re.search(pat, str(col), flags=re.I):
                return col
    return None

def _trim_series(s: pd.Series, q: float, mode: str = "upper") -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if not TRIM_OUTLIERS or len(s) == 0 or q <= 0:
        return s
    q = min(max(q, 0.0), 0.9)
    if mode == "upper":
        hi = s.quantile(1.0 - q)
        return s[s <= hi]
    return s

def _trim_q_for_metric(metric_title: str) -> float:
    return PER_METRIC_TRIM.get(metric_title, DEFAULT_TRIM_Q)

def resolve_factors(df: pd.DataFrame) -> Dict[str, str]:
    """
    Return columns for optical properties used in cluster-wise boxplots:
      - AOD(550)
      - SSA(440)
      - EAE(440–870)
      - FMF(550)
    """
    AOD550 = _find_col(df, ["AOD(550)", "AOD_550", "AOD_550nm"])
    SSA440 = _find_col(df, [
        "SSA(440)", "SSA_440", "SSA_440nm",
        "Single_Scattering_Albedo_440nm",
        "SSA at 440 nm"
    ])
    EAE = _find_col(df, [
        "EAE(440–870)", "EAE(440-870)", "EAE_440_870",
        "Extinction_Angstrom_Exponent_440-870nm-Total",
        "Extinction_Angstrom_Exponent_440_870",
        "Angstrom_Exponent_Extinction_440_870"
    ])
    FMF550 = _find_col(df, ["FMF(550)", "FMF_550", "FMF_550nm", "FMF 550"])

    cols = {
        "AOD(550)":     AOD550,
        "SSA(440)":     SSA440,
        "EAE(440–870)": EAE,
        "FMF(550)":     FMF550,
    }
    present = {k: v for k, v in cols.items() if v is not None}
    missing = [k for k, v in cols.items() if v is None]
    if missing:
        warnings.warn("Missing columns for boxplots (skipped): " + ", ".join(missing))
    _ensure_numeric(df, present.values())
    return present

def compute_dynamic_ylim(df_bp: pd.DataFrame, present: Dict[str, str]) -> Dict[str, Tuple[float, float]]:
    """
    Compute per-metric y-limits based on the min and max of the data
    actually used in the boxplots.
    """
    per_ylim: Dict[str, Tuple[float, float]] = {}
    for title, col in present.items():
        s = pd.to_numeric(df_bp[col], errors="coerce").dropna()
        if len(s) == 0:
            continue
        vmin = float(s.min())
        vmax = float(s.max())
        if title == "FMF(550)":
            vmin = max(0.0, vmin)
            vmax = min(1.05, max(vmax, 0.1))
        elif title == "AOD(550)":
            vmin = max(0.0, vmin)
            vmax = max(vmax, 0.05)
        span = vmax - vmin
        if span <= 0:
            pad = 0.05 * max(abs(vmax), 1.0)
            vmin -= pad
            vmax += pad
        else:
            pad = 0.05 * span
            vmin -= pad
            vmax += pad
        per_ylim[title] = (vmin, vmax)
    return per_ylim

def plot_cluster_boxplots(
    df_cl: pd.DataFrame,
    present: Dict[str, str],
    out_path: Path,
    *,
    pos_gap: float = POS_GAP,
    box_width_req: float = BOX_WIDTH_REQ,
    wspace: float = WSPACE,
    hspace: float = HSPACE,
    col_gutter_ratio: float = COL_GUTTER_RATIO,
    xtick_rot: int = XTICK_ROT,
    yfmt: str = YFMT_BOX,
    per_panel_ylim: Dict[str, Tuple[float, float]] = None,
    left_gap_frac: float = 1.00,
    right_gap_frac: float = 0.70,
):
    metrics = list(present.items())
    if len(metrics) == 0:
        raise RuntimeError("No factors found to plot in boxplots.")

    n = len(metrics)
    ncols = 2 if n == 4 else min(3, n)
    nrows = math.ceil(n / ncols)

    fig = plt.figure(figsize=(5.8 * ncols, 5.4 * nrows))
    total_cols = ncols + max(0, ncols - 1)
    wr = []
    for ci in range(ncols):
        wr.append(1.0)
        if ci < ncols - 1:
            wr.append(col_gutter_ratio)
    gs = fig.add_gridspec(nrows=nrows, ncols=total_cols, width_ratios=wr,
                          wspace=wspace, hspace=hspace)

    axes = []
    for r in range(nrows):
        row_axes = []
        for ci in range(ncols):
            col_idx = 2 * ci
            ax = fig.add_subplot(gs[r, col_idx])
            row_axes.append(ax)
        axes.append(row_axes)

    clusters = np.sort(df_cl["ClusterPlot"].unique())
    K = len(clusters)

    flierprops   = dict(
        marker="o",
        markersize=FLIER_SZ,
        markerfacecolor=FLIER_CLR,
        markeredgecolor=FLIER_CLR,
        alpha=0.75,
    )
    medianprops  = dict(color=MEDIAN_CLR, linewidth=2.0)
    whiskerprops = dict(color=EDGE_CLR, linewidth=1.4)
    capprops     = dict(color=EDGE_CLR, linewidth=1.4)
    boxprops     = dict(facecolor=BOX_FACE, edgecolor=EDGE_CLR, linewidth=1.4)

    raw_pos   = np.arange(1, K + 1, dtype=float)
    positions = (raw_pos - 1) * pos_gap + 1.0
    dx        = (positions[1] - positions[0]) if K > 1 else 1.0
    safe_w    = 0.8 * dx
    box_width = min(box_width_req, safe_w)

    for idx, (title, col) in enumerate(metrics):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        s_all = pd.to_numeric(df_cl[col], errors="coerce")

        grouped = []
        for k in clusters:
            s = s_all[df_cl["ClusterPlot"] == k]
            q_vis = _trim_q_for_metric(title)
            s_trim = _trim_series(s, q=q_vis, mode="upper")
            grouped.append(s_trim.values)

        if all(len(g) == 0 for g in grouped):
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.set_axis_off()
            continue

        ax.boxplot(
            grouped,
            labels=None,
            positions=positions,
            showfliers=True,
            notch=NOTCH,
            widths=box_width,
            patch_artist=True,
            flierprops=flierprops,
            medianprops=medianprops,
            whiskerprops=whiskerprops,
            capprops=capprops,
            boxprops=boxprops,
        )

        ax.grid(False)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.set_xlabel("Cluster")
        ax.set_ylabel(title)
        ax.set_xticks(positions, [str(k) for k in clusters], rotation=xtick_rot)
        ax.yaxis.set_major_formatter(FormatStrFormatter(yfmt))

        left_pad  = left_gap_frac * dx
        right_pad = right_gap_frac * dx
        ax.set_xlim(positions[0] - left_pad, positions[-1] + right_pad)

        if title.startswith("AOD"):
            ax.set_ylim(0, 0.25)
        elif per_panel_ylim and title in per_panel_ylim:
            ax.set_ylim(*per_panel_ylim[title])

    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r][c].set_visible(False)

    # GridSpec sets the panel spacing. tight_layout conflicts with spacer columns.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

def save_cluster_stats(df_cl: pd.DataFrame, present: Dict[str, str], out_csv: Path):
    clusters = np.sort(df_cl["ClusterPlot"].unique())
    rows = []
    for k in clusters:
        row = {"Cluster": int(k)}
        mask_k = df_cl["ClusterPlot"] == k
        for title, col in present.items():
            s = pd.to_numeric(df_cl.loc[mask_k, col], errors="coerce")
            row[f"{title} (median)"] = float(np.nanmedian(s)) if s.notna().any() else np.nan
            row[f"{title} n_used"]   = int(s.notna().sum())
        row["n_cluster_rows"] = int(mask_k.sum())
        rows.append(row)
    stats = pd.DataFrame(rows).set_index("Cluster")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out_csv)

# ---------------- AOD(550) + FMF(550) from VSD + spectral AOD ----------------
def compute_AOD550_and_FMF550(df: pd.DataFrame, r_vals: np.ndarray, r_cols: list):
    """
    Compute AOD(550) and FMF(550) using:
      1) AOD(440), AOD(675) → total AOD(550) via Ångström exponent.
      2) VSD → fine & coarse extinction contributions (Sf, Sc).
      3) Partition AOD(550) into fine & coarse:
            AOD_fine_550   = (Sf / (Sf + Sc)) * AOD_total_550
            AOD_coarse_550 = (Sc / (Sf + Sc)) * AOD_total_550
         FMF(550)         = AOD_fine_550 / AOD_total_550

    Adds columns:
      AOD_fine_550, AOD_coarse_550, AOD(550), FMF(550)
    """
    AOD440_col = _find_col(df, [
        "AOD(440)", "AOD_440", "AOD_440nm",
        "AOD_Extinction-Total[440nm]",
        "AOD_Extinction-Total[440 nm]"
    ])
    AOD675_col = _find_col(df, [
        "AOD(675)", "AOD_675", "AOD_675nm",
        "AOD_Extinction-Total[675nm]",
        "AOD_Extinction-Total[675 nm]"
    ])

    if AOD440_col and AOD675_col:
        _ensure_numeric(df, [AOD440_col, AOD675_col])
        lam1, lam2, lam0 = 440.0, 675.0, 550.0
        a1 = df[AOD440_col].astype(float)
        a2 = df[AOD675_col].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = -np.log(a2 / a1) / np.log(lam2 / lam1)
        AOD550_spec = a1 * (lam0 / lam1) ** (-alpha)
    else:
        warnings.warn("Missing AOD(440) or AOD(675); cannot compute AOD(550).")
        AOD550_spec = pd.Series(np.nan, index=df.index, dtype=float)

    vsd = df[r_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    n_rows, n_bins = vsd.shape
    r_vals = np.asarray(r_vals, dtype=float)
    ln_r   = np.log(r_vals)

    dln = np.empty(n_bins, dtype=float)
    for j in range(n_bins):
        if j == 0:
            dln[j] = ln_r[1] - ln_r[0]
        elif j == n_bins - 1:
            dln[j] = ln_r[-1] - ln_r[-2]
        else:
            dln[j] = 0.5 * (ln_r[j + 1] - ln_r[j - 1])
    dln[~np.isfinite(dln)] = 0.0
    dln[dln < 0] = 0.0

    fine_mask   = r_vals < 0.439
    coarse_mask = ~fine_mask

    S_f = np.full(n_rows, np.nan, dtype=float)
    S_c = np.full(n_rows, np.nan, dtype=float)

    for i in range(n_rows):
        row = vsd[i, :]
        if not np.isfinite(row).any():
            continue
        row = np.where(np.isfinite(row), row, 0.0)
        contrib = row * (1.0 / r_vals) * dln
        Sf = np.nansum(contrib[fine_mask])
        Sc = np.nansum(contrib[coarse_mask])
        if (Sf > 0) or (Sc > 0):
            S_f[i] = Sf
            S_c[i] = Sc

    S_tot = S_f + S_c

    AOD550_spec_vals = AOD550_spec.to_numpy(dtype=float)
    AOD550_f = np.full(n_rows, np.nan, dtype=float)
    AOD550_c = np.full(n_rows, np.nan, dtype=float)
    FMF550   = np.full(n_rows, np.nan, dtype=float)

    for i in range(n_rows):
        Sf = S_f[i]
        Sc = S_c[i]
        St = S_tot[i]
        At = AOD550_spec_vals[i]

        if np.isfinite(St) and (St > 0):
            frac_f = Sf / St if Sf >= 0 else 0.0
            frac_c = Sc / St if Sc >= 0 else 0.0
            if np.isfinite(At) and (At > 0):
                AOD550_f[i] = frac_f * At
                AOD550_c[i] = frac_c * At
                FMF550[i]   = frac_f
            else:
                FMF550[i] = frac_f

    AOD550_total = np.where(
        np.isfinite(AOD550_f + AOD550_c),
        AOD550_f + AOD550_c,
        AOD550_spec_vals,
    )

    df["AOD_fine_550"]   = AOD550_f
    df["AOD_coarse_550"] = AOD550_c
    df["AOD(550)"]       = AOD550_total
    df["FMF(550)"]       = FMF550


# ---------------- Time-of-day baseline by season ----------------
def plot_time_of_day_baseline_by_season(df: pd.DataFrame, out_png: Path, out_csv: Path):
    """
    Optional diagnostic plot/table: percentage of valid observations before and after
    12:00 for each season, using Tucson local time.

    This gives the sampling baseline that can be compared with cluster-level
    time-of-day fractions.
    """
    if "Datetime" not in df.columns:
        raise RuntimeError("Datetime column not found for time-of-day baseline.")

    dt = pd.to_datetime(df["Datetime"], errors="coerce")
    if getattr(dt.dt, "tz", None) is None:
        dt = dt.dt.tz_localize("UTC")

    local = dt.dt.tz_convert(TARGET_TZ)
    tmp = pd.DataFrame({
        "HourLocal": local.dt.hour,
        "Season": local.dt.month.map(_month_to_season),
    })
    tmp = tmp[tmp["Season"].isin(SEASON_LABELS)].dropna(subset=["HourLocal"])
    tmp["TimeOfDay"] = np.where(tmp["HourLocal"] < CUTOFF_HOUR, "Before 12", "After 12")

    ct = pd.crosstab(tmp["Season"], tmp["TimeOfDay"])
    ct = ct.reindex(index=SEASON_LABELS, columns=["Before 12", "After 12"], fill_value=0)
    pct = ct.div(ct.sum(axis=1), axis=0).fillna(0) * 100

    out = pd.DataFrame({
        "N_before": ct["Before 12"],
        "N_after": ct["After 12"],
        "Total": ct["Before 12"] + ct["After 12"],
        "Pct_before": pct["Before 12"],
        "Pct_after": pct["After 12"],
    })
    out.to_csv(out_csv)
    print("✔ Saved time-of-day seasonal baseline CSV:", out_csv)

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    x = np.arange(len(SEASON_LABELS))
    before_vals = pct["Before 12"].to_numpy()
    after_vals = pct["After 12"].to_numpy()

    ax.bar(x, before_vals, color=COLOR_BEFORE, edgecolor="none", label="Before 12")
    ax.bar(x, after_vals, bottom=before_vals, color=COLOR_AFTER, edgecolor="none", label="After 12")

    ax.set_xticks(x)
    ax.set_xticklabels(["DJF", "MAM", "Jun", "JAS", "ON"], rotation=35, ha="right")
    ax.set_ylabel("Percentage of observations (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, 100)

    for i, (b, a) in enumerate(zip(before_vals, after_vals)):
        ax.text(i, b / 2, f"{b:.1f}%", ha="center", va="center", fontsize=14)
        ax.text(i, b + a / 2, f"{a:.1f}%", ha="center", va="center", fontsize=14)

    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # No legend for this panel to save space; colors are defined in the caption/text.

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("✔ Saved time-of-day seasonal baseline figure:", out_png)

# ---------------- Excel tz helper ----------------
def strip_tz_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    tz_cols = df.select_dtypes(include=["datetimetz"]).columns
    for c in tz_cols:
        df[c] = df[c].dt.tz_localize(None)
    return df

# ---------------- Full pipeline for one mode ----------------
def run_full_pipeline(
    df: pd.DataFrame,
    label: str,
    r_vals_full: np.ndarray,
    r_cols_subset: list,
    mode_mask: np.ndarray,
):
    print("\n==============================")
    print(f" RUNNING {label.upper()}-MODE CLUSTERING")
    print("==============================\n")

    out6  = OUT_DIR / f"{OUT_FIG6.stem}_{label}.png"
    out7a = OUT_DIR / f"{OUT_FIG7A.stem}_{label}.png"
    out8  = OUT_DIR / f"{OUT_FIG8.stem}_{label}.png"
    outs  = OUT_DIR / f"{OUT_FIGS.stem}_{label}.png"
    outb  = OUT_DIR / f"{OUT_BOX.stem}_{label}.png"

    n_bins = len(r_cols_subset)
    if label == "fine":
        required_bins = min(max(MIN_VSD_BINS_FINE, 3), n_bins)
    else:
        required_bins = min(max(MIN_VSD_BINS_COARSE, 3), n_bins)

    # IMPORTANT: Figure 6 uses only subset radius bins (requested)
    labels_full, K_used = plot_fig6(
        df,
        r_vals_subset=r_vals_full[mode_mask],
        r_cols_subset=r_cols_subset,
        out_png=out6,
        out_csv=out6.with_suffix(".csv"),
        required_bins=required_bins,
    )

    col_label = f"ClusterPlot_{label}"
    df[col_label] = pd.Series(labels_full).astype("float").round().astype("Int64")

    df_tmp = df.copy()
    df_tmp["ClusterPlot"] = df_tmp[col_label]

    # Figure 7a – stacked AOD(550)
    plot_fig7a_stacked(df_tmp, out_png=out7a, out_csv=out7a.with_suffix(".csv"))

    # Figure 7a-Fraction – species fractions per cluster
    out7a_frac = out7a.with_name(out7a.stem + "_fraction.png")
    plot_fig7a_fraction(df_tmp, out_png=out7a_frac, out_csv=out7a_frac.with_suffix(".csv"))

    # Figure 8 – Time-of-day composition
    plot_fig8_time_of_day(df_tmp, out_png=out8, out_csv=out8.with_suffix(".csv"))

    # Figure 7b (UPDATED) – Seasonal occurrence fraction
    plot_cluster_fraction_by_season(df_tmp, out_png=outs, out_csv=outs.with_suffix(".csv"))

    # Figure 7c – Boxplots
    present = resolve_factors(df_tmp)
    if not present:
        warnings.warn(f"[{label}] Boxplots skipped: no optical factor columns found.")
    else:
        df_bp = df_tmp.dropna(subset=["ClusterPlot"]).copy()
        df_bp["ClusterPlot"] = df_bp["ClusterPlot"].astype(int)

        per_ylim = compute_dynamic_ylim(df_bp, present)

        plot_cluster_boxplots(
            df_bp,
            present,
            outb,
            pos_gap=POS_GAP,
            box_width_req=BOX_WIDTH_REQ,
            wspace=WSPACE,
            hspace=HSPACE,
            col_gutter_ratio=COL_GUTTER_RATIO,
            xtick_rot=XTICK_ROT,
            yfmt=YFMT_BOX,
            per_panel_ylim=per_ylim,
            left_gap_frac=1.00,
            right_gap_frac=0.70,
        )
        outb_csv = outb.with_suffix(".csv")
        save_cluster_stats(df_bp, present, outb_csv)
        print(f"✔ Saved Figure 7c ({label}):", outb)
        print(f"✔ Saved Figure 7c stats CSV ({label}):", outb_csv)

        txt = outb.with_suffix(".txt")
        with open(txt, "w", encoding="utf-8") as f:
            f.write(f"Figure 7c ({label}) – clusters present:\n")
            for k in sorted(df_bp["ClusterPlot"].unique()):
                f.write(f"Cluster {int(k)}\n")
            f.write(
                "\nNote: Visualization-only trimming applied (upper-only 5%) for "
                "AOD(550), SSA(440), EAE(440–870), FMF(550). "
                "All statistics in the CSV are UNTRIMMED.\n"
            )
        print(f"✔ Wrote Figure 7c cluster list & trim note ({label}):", txt)

    print(f"✔ Finished {label}-mode pipeline.\n")

# ---------------- Master figure ----------------
def build_master_figure(label: str):
    import matplotlib.image as mpimg

    f6   = OUT_DIR / f"{OUT_FIG6.stem}_{label}.png"
    f7c  = OUT_DIR / f"{OUT_BOX.stem}_{label}.png"
    f7b  = OUT_DIR / f"{OUT_FIGS.stem}_{label}.png"
    f8   = OUT_DIR / f"{OUT_FIG8.stem}_{label}.png"

    img6  = mpimg.imread(f6)
    img7c = mpimg.imread(f7c)
    img7b = mpimg.imread(f7b)
    img8  = mpimg.imread(f8)

    fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(10, 18),
                             constrained_layout=True)
    ax6, ax7c, ax7b, ax8 = axes

    ax6.imshow(img6);   ax6.set_title("Figure 6: VSD Clusters", fontsize=22); ax6.axis("off")
    ax7c.imshow(img7c); ax7c.set_title("Figure 7c: AOD(550), SSA(440), EAE, FMF(550)", fontsize=22); ax7c.axis("off")
    ax7b.imshow(img7b); ax7b.set_title("Figure 7b: Seasonal occurrence fraction", fontsize=22); ax7b.axis("off")
    ax8.imshow(img8);   ax8.set_title("Figure 8: Time-of-Day Composition", fontsize=22); ax8.axis("off")

    out_master = OUT_DIR / f"Master_{label}.png"
    fig.savefig(out_master, dpi=200)
    plt.close(fig)
    print(f"✔ Saved Master figure for {label}: {out_master}")

# ---------------- MAIN ----------------
def main():
    df = _read_any(FILE)

    # filter to Level 2 if flags present
    if KEEP_ONLY_L2:
        if "If_AOD_is_L2" in df.columns:
            df = df[df["If_AOD_is_L2"] == 1]
        inv_flag = "If_Retrieval_is_L2(without_L2_0.4_AOD_440_threshold)"
        if inv_flag in df.columns:
            df = df[df[inv_flag] == 1]

    # detect VSD bins
    r_vals, r_cols = _detect_vsd_cols(df)
    boundary = 0.439
    fine_mask   = r_vals < boundary
    coarse_mask = r_vals >= boundary

    r_cols_fine   = [c for c, m in zip(r_cols, fine_mask) if m]
    r_cols_coarse = [c for c, m in zip(r_cols, coarse_mask) if m]

    if len(r_cols_fine) == 0:
        raise RuntimeError("No VSD bins found with r < 0.439 µm (fine mode).")
    if len(r_cols_coarse) == 0:
        raise RuntimeError("No VSD bins found with r ≥ 0.439 µm (coarse mode).")

    # compute AOD(550) and FMF(550)
    compute_AOD550_and_FMF550(df, r_vals, r_cols)

    # optional diagnostic baseline for reviewer/supplement: before/after 12 by season
    plot_time_of_day_baseline_by_season(
        df,
        out_png=OUT_DIR / "FigureS_time_of_day_baseline_by_season.png",
        out_csv=OUT_DIR / "FigureS_time_of_day_baseline_by_season.csv",
    )

    # run fine & coarse pipelines
    run_full_pipeline(df, "fine",   r_vals, r_cols_fine,   fine_mask)
    run_full_pipeline(df, "coarse", r_vals, r_cols_coarse, coarse_mask)

    # save merged dataframe with clusters
    df_out = strip_tz_for_excel(df.copy())
    out_xlsx = OUT_DIR / "merged_with_clusters_fine_coarse.xlsx"
    df_out.to_excel(out_xlsx, index=False)
    print("✔ Saved merged dataframe with clusters:", out_xlsx)

    # master figures
    build_master_figure("fine")
    build_master_figure("coarse")
    print("All done.")

if __name__ == "__main__":
    main()
