# Does temperature give an earlier warning? Past-only monitoring of the KAIST run-to-failure bearing

Code, pre-specified research proposal and results for the paper

> H. Garoyan and S. Kumar, "Vibration–Temperature Fusion for Early Warning of Ball-Bearing Degradation: A Time-Ordered Evaluation on the KAIST Run-to-Failure Dataset," American University of Armenia, 2026.

The study re-tests the claim of Abdulhameed et al. (2026, *J. Eng. Appl. Sci.* 73, art. 399, doi:10.1186/s44147-026-01260-8) that bearing temperature changes 15–25 h before vibration. It reproduces their stage classifiers with stratified and time-blocked cross-validation (Steps 1–2) and then monitors the bearing hour by hour with novelty detectors fitted only on past data (Step 3).

## Contents

| Folder | What it holds |
|---|---|
| `proposal/` | The research proposal that fixed the Step 3 settings (baseline length N, persistence k, detectors, feature sets) and the decision rule before the real data were analysed. |
| `notebook/` | The analysis notebook (`…_vibration_temperature.ipynb`, outputs cleared) and an executed copy with all outputs (`…_executed.ipynb`). |
| `results/` | Feature tables, every result table and the notebook figures (see below). |
| `scripts/make_figures.py` | Draws the paper's figures from `results/`. |

### Results files and where they appear in the paper

| File | Paper |
|---|---|
| `step1_step2_cv_metrics.csv` | Table III (fold accuracy, pooled accuracy, macro-F1, per-fold ROC-AUC) |
| `step1_step2_per_fold.csv` | Per-fold accuracy and ROC-AUC quoted in Section III.A |
| `step3_all_settings.csv` | One row per detector × N × k × feature set (135 rows): warning hour, false-alarm hours, monitored healthy hours (38 − N) and false-alarm rate; Tables IV–V, Figs. 4–5 |
| `step3_false_alarm_rates.csv` | False-alarm rate per feature set and N (Table IV) |
| `step3_comparison.csv` | Paired comparison of V+T with V in each setting (decision rule) |
| `exploratory_startup_sensitivity.csv` | Exploratory baseline-start check, added after the main results (Table VI) |
| `features_hourly.csv`, `features_windows.csv.gz` | Hourly (129 rows) and one-second window (10,062 rows) features |
| `summary.txt` | Text summary of all results |

## Data

The KAIST dataset is not included. Download it from Mendeley Data:

Jung, W., Yun, S., Kim, J. and Park, Y.-H., 2024. *Ball bearing vibration, and temperature run-to-failure dataset*, version 6. doi:[10.17632/5hcdd3tdvb.6](https://doi.org/10.17632/5hcdd3tdvb.6) (CC BY 4.0).

## How to run

Install the packages in `requirements.txt`, set `DATA_PATH` in the configuration cell to the dataset zip (or a folder with the 129 CSV files) and run all cells. Results are written to `results/`.

**Without the raw data.** If `features_hourly.csv` and `features_windows.csv.gz` are already in `results/`, feature extraction is skipped and all steps run from the cached features in about 3 minutes.

All random seeds are fixed at 42. The executed notebook was produced with Python 3, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1 and matplotlib 3.11.2, and reproduced the earlier run exactly.

To redraw the paper's figures:

```
python scripts/make_figures.py results paper_figures
```
