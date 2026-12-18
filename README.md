# Aerosol climatology and size distributions in Tucson, Arizona

How do aerosol loading and particle size vary from the dry summer to the monsoon in Tucson? Our study used AERONET observations from 1993–2025 to examine seasonal and year-to-year changes in aerosol properties.

I’ve included the Python scripts for the seasonal figures, monthly meteorology and Gaussian mixture model (GMM) analysis. For the clustering, we looked at the full aerosol volume size distribution (VSD) and then considered the fine and coarse modes separately.

June is a separate season in these scripts. This lets us compare the dry period just before the monsoon with July–September without averaging the two periods together.

## Paper

Namdari, S., Roychoudhury, C., Arellano, A. W., Robinson, E. S., Arellano, A. F., & Sorooshian, A. (2026). [Long-term remotely sensed aerosol climatology and volume size distribution regime classification in Tucson, Arizona](https://doi.org/10.1016/j.atmosenv.2026.122524). *Atmospheric Environment*, 122524. DOI `10.1016/j.atmosenv.2026.122524`.

Please cite the paper if you use this analysis. To identify the version of the scripts you ran, include the [repository link](https://github.com/soodabehnamdari/tucson-aeronet-climatology-gmm) and the commit from `git rev-parse HEAD`.

## Which script should I use?

| Question | Script | Output folder |
| --- | --- | --- |
| How do aerosol optical depth (AOD) and the Ångström exponent vary by year and season? | Fig1 and Fig2 | `results/seasonal/` |
| How much of the AOD at 550 nm comes from the fine and coarse modes? | Fig3 and Fig4 | `results/seasonal/` |
| How do fine-mode volume and peak radius change over time? | Fig5 | `results/seasonal/` |
| How do meteorological conditions vary by month and year? | [monthly.py](scripts/monthly.py) | `results/monthly/` |
| Which VSD shapes occur in Tucson? | [full.py](scripts/full.py) | `results/full/` |
| How do the patterns differ between the fine and coarse modes? | [split.py](scripts/split.py) | `results/split/` |

**A note on reproducing the paper.** We evaluated 2–10 components in the study and used four for all three VSD analyses. The scripts here select among 2–4 using the Bayesian information criterion (BIC). They cover selected analyses and omit the wider model comparison, trajectory calculations and preparation of the merged files. See [methods and limitations](docs/methods.md#comparison-with-the-paper).

## Running the scripts

The scripts read prepared files from `data/`. The [input list](docs/methods.md) gives the filenames and columns for each analysis. The observations and generated figures are excluded from this repository.

The scripts were tested with Python 3.11.5 on Windows. Open PowerShell in the repository folder and run the following commands.

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
$env:MPLBACKEND = "Agg"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $python -m unittest discover -s tests -v
New-Item -ItemType Directory -Force data/direct_sun
```

If `py` is unavailable, use the path to Python 3.11 in place of `py -3.11`. The tests use synthetic data, so you can run them before adding any observations.

Once the input files are in place, run the lines you need in the same PowerShell session. Each script runs independently.

```powershell
# Seasonal figures
Get-ChildItem scripts/Fig*.py | Sort-Object Name | ForEach-Object { & $python $_.FullName }

# Monthly climatology and annual trends
& $python scripts/monthly.py

# Full VSD, followed by separate fine and coarse fits
& $python scripts/full.py
& $python scripts/split.py
```

The large Excel files can take several minutes to load. With the Agg backend, figures are saved to disk even if Matplotlib warns that it cannot display them. Save a copy of any earlier results you want to keep before rerunning a script.

For details on comparing runs, see [analysis checks](docs/methods.md#checks-on-the-tucson-data). The [Git notes](docs/git.md) explain how to track changes. No software license has been selected.
