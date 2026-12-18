# Inputs and methods

The eight scripts are from April–July 2026. Each reads its own inputs. For example, the GMM analysis starts with the merged AERONET and MERRA-2 workbook, so there is no need to run the seasonal figures first.

## Comparison with the paper

[Namdari et al. (2026)](https://doi.org/10.1016/j.atmosenv.2026.122524) describe full, fine and coarse VSD fits using PCA with 99% retained variance. The scripts separate the modes at 0.439 µm, close to the paper's rounded 0.44 µm. The 0.439173 µm bin is in the coarse subset in the code.

For the paper, we used observations with all 22 size bins available. All rows in the locally checked merged workbook had 22 finite positive values. The scripts also accept some incomplete rows and impute missing bins, so check completeness on replacement inputs.

We compared 2–10 components using BIC and the curvature of the BIC curve. We used four components so we could compare the three fits at the same resolution. These scripts minimize BIC over 2–4. The local fits also selected four, but they do not reproduce the wider diagnostic in Table S2 and Figure S2. Matching component counts alone cannot verify assignments. The repository excludes trajectory calculations, cutoff sensitivity experiments and upstream merges. Script figure numbers are internal labels.

## Seasonal analysis

Save the two Tucson workbooks in `data/`. Preserve sheet order, header text, quality flags, timestamps and missing values. Check the dates again after filtering. A year in the filename may have too few observations for a seasonal estimate.

* **Figures 1 and 2** use `Tucson_1993_2025_merged_FINAL.xlsx`. The scripts use AOD at 440 nm and the 440–870 nm Ångström exponent. They constrain AOD at 440 nm to 0.02–0.50 and estimate AOD at 550 nm using the power law AOD440 × (550/440)^(−AE). The minimum day counts are 20 for a year and 10 for a season.
* **Figures 3–5** use `19930101_20251231_Tucsonall_fixed_datetime_with_FMF440.xlsx`. Figures 3 and 4 use spectral fine and coarse AOD to estimate each at 550 nm and compute fine AOD divided by the sum of fine and coarse AOD. Minimum counts are 20 and 8 days. Figure 5 uses radius-bin values, integrates fine volume over log radius by the trapezoidal rule and tracks fine peak radius. Its 20 and 8 thresholds count samples. Retain the original retrieval and AOD quality columns.

Figures 1 and 3 show medians, Figures 2 and 4 show distributions, and Figure 5 shows size statistics. The seasonal panels show December–February, March–May, June, July–September and October–November. Preserve each script's year assignment and quality filters.

## Gaussian mixtures

Both May 6 workflows read `data/merged_aeronet_merra2_GENIE.xlsx`. Supply the original AERONET inversion radius bins, timestamps, quality flags, optical properties and matched MERRA-2 aerosol species AOD. Keep the radius headings numeric so the scripts can identify the bins. Review the columns detected before comparing results.

| Script | Original filename | Inclusion rule |
| --- | --- | --- |
| full.py | full_vsd_clustering_with_total_timeofday (1).py | At least 18 finite bins |
| split.py | fine_coarse_vsd_clustering_with_total_timeofday.py | At least 5 below 0.439 µm or 10 at and above it, evaluated independently |

Both models enable Level 2 filtering. After row selection they impute missing bins by column median, normalize by the row sum, standardize features and apply PCA with a 0.99 variance target. They minimize BIC over 2–4 full-covariance Gaussian components with regularization 1e-6, seed 0, three initializations and 500 maximum iterations. Compare seasonal occurrence within seasons and time-of-day composition within clusters. Cluster numbers are local to each fit. The split workflow has its own optical partition calculation. Do not substitute the seasonal FMF series for that calculation.

## Monthly climatology

`monthly.py` comes from `Tucson_monthly_climatology_and_wind_dryness_trends.py`. Put Tucson AERONET direct-sun Level 2 files (.lev20 or ZIP containing those files) in `data/direct_sun/` without duplicate copies. Put these three files in `data/`.

* `ERA5_Tucson_monthly_surface_vars.csv` supplies monthly surface meteorology.
* `Tucson_MODIS_monthly_cloud_fraction_table_0to1.csv` supplies cloud fraction on a 0–1 scale.
* `Tucson_PERSIANNCDR_MonthlyMeanHourly_mmhr_2000_02_to_2024_09_30.csv` supplies monthly mean hourly precipitation rates.

The workflow uses 10-minute water vapor bins with a 0–8 cm range, requires 12 months for annual trend inputs, and uses linear regression and Welch's two-sample test for the decade comparison. Check completeness before interpreting any trend.

## Checks on the Tucson data

For the December 2026 check, all eight scripts ran with the prepared Tucson files. The runs used local input paths, reused identical Excel reads and saved figures with Matplotlib’s Agg backend. The visual check covered thumbnails of seven climatology figures and 21 GMM figures.

The 19 GMM CSV files were identical before and after the plot adjustments and the row-index correction in `full.py`. Both Level 2 flags were 1 throughout that workbook. With other files, filtering can leave gaps in the row index, so the script keeps the filtered index when it adds the cluster labels.

### Reading the cluster numbers

In `full.py`, an existing `ClusterPlot` or `Cluster` column takes precedence over a new fit. Check the console output to see whether the script fitted a GMM.

In both scripts, Figure 6 sorts the median curves by peak height. The sorting array gives the original cluster at each plotted position. Assigning a plotted position to an observation requires the inverse mapping. Both scripts currently use the sorting array directly for that step. When the two mappings differ, a label such as C1 can refer to different groups in the plot and the exported table.

The CSV comparison checks repeatability. It does not resolve whether this ordering affected the Tucson fits. Before linking a plotted curve to a cluster’s optical properties or seasonal frequency, compare its profile with the median normalized VSD for the corresponding rows.

### Comparing runs

Keep the input file hashes, download versions, merge settings, terminal output, `git rev-parse HEAD` and `& $python -m pip freeze` with the run. Start by checking the years and sample counts after filtering. Then compare the BIC values, number of components and median curves. The prepared files are needed to repeat these checks. The repository alone cannot establish agreement with every published figure.
