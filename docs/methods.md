# Inputs and methods

The source set comprises standalone Python scripts from April–July 2026. Notebook experiments and older variants are excluded.

## Comparison with the paper

[Namdari et al. (2026)](https://doi.org/10.1016/j.atmosenv.2026.122524) describe full, fine and coarse VSD fits using PCA with 99% retained variance. The scripts follow this design and separate the modes at 0.439 µm, close to the paper's rounded 0.44 µm. The 0.439173 µm bin is in the coarse subset in the code.

The study reports complete 22-bin observations. All rows in the locally checked merged workbook had 22 finite positive values. The scripts also accept some incomplete rows and impute missing bins, so check completeness on replacement inputs.

The paper compared 2–10 components using BIC and curvature and chose four for comparability. These scripts minimize BIC over 2–4. The local fits also selected four, but they do not reproduce the wider diagnostic in Table S2 and Figure S2. Matching component counts alone cannot verify assignments. The repository excludes trajectory calculations, cutoff sensitivity experiments and upstream merges. Script figure numbers are internal labels.

## Seasonal analysis

Put the following prepared workbooks directly in `data/`. Preserve sheet order, header text, quality flags, timestamps and missing values. Dates in filenames do not establish usable coverage.

* **Figures 1 and 2** use `Tucson_1993_2025_merged_FINAL.xlsx`. The scripts use AOD at 440 nm and the 440–870 nm Ångström exponent. They constrain AOD at 440 nm to 0.02–0.50 and estimate AOD at 550 nm using the power law AOD440 × (550/440)^(−AE). The minimum day counts are 20 for a year and 10 for a season.
* **Figures 3–5** use `19930101_20251231_Tucsonall_fixed_datetime_with_FMF440.xlsx`. Figures 3 and 4 use spectral fine and coarse AOD to estimate each at 550 nm and compute fine AOD divided by the sum of fine and coarse AOD. Minimum counts are 20 and 8 days. Figure 5 uses radius-bin values, integrates fine volume over log radius by the trapezoidal rule and tracks fine peak radius. Its 20 and 8 thresholds count samples. Retain the original retrieval and AOD quality columns.

Figures 1 and 3 show medians, Figures 2 and 4 show distributions, and Figure 5 shows size statistics. The seasonal panels distinguish December–February, March–May, June, July–September and October–November. Preserve each script's year assignment and quality filters.

## Gaussian mixtures

Both May 6 workflows read `data/merged_aeronet_merra2_GENIE.xlsx`. Supply the original AERONET inversion radius bins, timestamps, quality flags, optical properties and matched MERRA-2 aerosol species AOD. Keep numeric radius headings intact. The code detects headers and bins. Review the columns detected before comparing results.

| Script | Original filename | Inclusion rule |
| --- | --- | --- |
| full.py | full_vsd_clustering_with_total_timeofday (1).py | At least 18 finite bins |
| split.py | fine_coarse_vsd_clustering_with_total_timeofday.py | At least 5 below 0.439 µm or 10 at and above it, evaluated independently |

The newer full script corrects a malformed print string. Both models enable Level 2 filtering. After row selection they impute missing bins by column median, normalize by the row sum, standardize features and apply PCA with a 0.99 variance target. They minimize BIC over 2–4 full-covariance Gaussian components with regularization 1e-6, seed 0, three initializations and 500 maximum iterations. Compare seasonal occurrence within seasons and time-of-day composition within clusters. Cluster numbers are local to each fit. The split workflow has its own optical partition calculation. Do not substitute the seasonal FMF series for that calculation.

## Monthly climatology

`monthly.py` comes from `Tucson_monthly_climatology_and_wind_dryness_trends.py`. Put Tucson AERONET direct-sun Level 2 files (.lev20 or ZIP containing those files) in `data/direct_sun/` without duplicate copies. Put these three files in `data/`.

* `ERA5_Tucson_monthly_surface_vars.csv` supplies monthly surface meteorology.
* `Tucson_MODIS_monthly_cloud_fraction_table_0to1.csv` supplies cloud fraction on a 0–1 scale.
* `Tucson_PERSIANNCDR_MonthlyMeanHourly_mmhr_2000_02_to_2024_09_30.csv` supplies monthly mean hourly precipitation rates.

The workflow uses 10-minute water vapor bins with a 0–8 cm range, requires 12 months for annual trend inputs, and uses linear regression and Welch's two-sample test for the decade comparison. Check completeness before interpreting any trend.

## Reproducibility limits

The full workflow reuses ClusterPlot or Cluster when supplied. Check the console for the GMM+BIC fitting message if a fresh fit is intended. For newly fitted labels, the port explicitly uses the filtered row index to avoid pandas realigning positional labels. This is equivalent on the checked workbook, where both quality flags are 1 throughout. On other workbooks that drop rows it can correct previously misaligned assignments. Review any such comparison independently.

On 18 December 2026 all eight scripts completed with the local prepared inputs and the Agg plotting backend. Validation redirected file paths and reused copies of identical Excel reads. All seven climatology images and 21 GMM images were reviewed in thumbnail sheets. The split boxplots now use a two-by-two layout with explicit spacing. Figure 8b uses a wider canvas and three decimal places on the vertical axis. The split time-of-day bars include a legend.

All 19 GMM CSV exports matched the initial run byte for byte after the index and plotting changes. The seasonal scripts issue a display warning when calling show() on Agg after saving their files. This comparison checks repeatability on these inputs, not agreement with independent reference results or a manuscript.

The prepared inputs are private dependencies. The scripts alone do not establish download versions, merge tolerances or the upstream processing history. Record those details, attribution requirements and reference output versions with the release. No numerical findings are supplied here.
