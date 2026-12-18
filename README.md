# Tucson aerosol climatology and Gaussian mixture models

This repository contains eight independent Python scripts for seasonal aerosol statistics, monthly meteorology and clustering of AERONET volume size distributions (VSDs). It starts from prepared files. It does not reconstruct the underlying data merges or include research records, figures or findings.

## Related publication

Namdari, S., Roychoudhury, C., Arellano, A. W., Robinson, E. S., Arellano, A. F., & Sorooshian, A. (2026). [Long-term remotely sensed aerosol climatology and volume size distribution regime classification in Tucson, Arizona](https://doi.org/10.1016/j.atmosenv.2026.122524). *Atmospheric Environment*, 122524. DOI `10.1016/j.atmosenv.2026.122524`.

Please cite the paper when referring to the study. For a run of this code, also record the repository URL and commit.

**Scope.** These scripts cover selected climatology and clustering analyses. The paper evaluated 2–10 components and adopted four across the three models. The scripts automatically select among 2–4. They omit the wider model comparison, trajectory analysis and upstream data preparation. See [differences from the paper](docs/methods.md#comparison-with-the-paper) before reproducing figures.

## Set up on Windows

Open PowerShell in the repository. Use Python 3.11 (the local test interpreter was 3.11.5). These commands use the virtual environment directly, so no activation is required.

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

If the Python launcher is absent, substitute the full path to a Python 3.11 executable for `py -3.11`. The dependency pins cover direct scientific libraries and Excel/time-zone support. They are not a complete platform lock.

## Reproduce a workflow

Place authorized copies of the inputs in [the documented layout](docs/methods.md). Run only the commands for the inputs you have. Each workflow creates its own folder under `results/`. Repeated runs can replace files, so archive previous outputs privately first.

| Analysis | PowerShell command | Outputs under results |
| --- | --- | --- |
| Five annual seasonal figures | `Get-ChildItem scripts/Fig*.py \| Sort-Object Name \| ForEach-Object { & $python $_.FullName }` | seasonal, PNG figures |
| Monthly climatology and annual trends | `& $python scripts/monthly.py` | monthly, PNG and CSV |
| Full VSD model | `& $python scripts/full.py` | full, plots and tables |
| Separate fine and coarse models | `& $python scripts/split.py` | split, plots, tables and labeled Excel workbook |

Large Excel files can take several minutes and substantial memory. Keep the terminal output, input SHA-256 hashes, `git rev-parse HEAD` and `& $python -m pip freeze` with each private run. Compare included years, counts, BIC by candidate, selected component count and median curves with archived reference outputs. Match components by their profiles before interpreting label differences.

## Validation and release

The tests parse the scripts and run both model implementations on synthetic observations. They do not establish agreement with a published figure. See [methods and provenance](docs/methods.md) and [Git maintenance and release review](docs/git.md). No redistribution license has been selected.
