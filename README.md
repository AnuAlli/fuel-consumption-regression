# Vehicle fuel consumption regression

This project analyzes vehicle specifications and estimates city fuel consumption in L/100 km. It compares a compact numeric regression with a richer model that also uses vehicle make, class, fuel, and transmission information. The goal is to understand which available specifications help explain fuel consumption and to measure prediction quality on held-out data.

## Dataset

The dataset is the public [Fuel Consumption 2000–2022 CSV](https://daxg39y63pxwu.cloudfront.net/hands-on-labs/3270/fuel-consumption-prediction-machine-learning-project/datasets/Fuel_Consumption_2000-2022.csv), used in the ProjectPro fuel-consumption prediction hands-on project. It contains model year, make, model, vehicle class, engine size, cylinders, transmission code, fuel type, city fuel consumption, highway and combined consumption, combined mpg, and emissions. The analysis found 22,556 rows, zero missing cells, and one duplicate row. `MODEL` is excluded from predictors because of its high cardinality.

```mermaid
flowchart LR
    A[Public raw CSV] --> B[Quality checks and EDA]
    B --> C[Transmission parsing and missing value handling]
    C --> D[OLS Model A: numeric features]
    C --> E[OLS Model B: numeric plus one-hot categories]
    C --> F[Scikit-learn train/test pipeline]
    D --> G[Compare metrics and report findings]
    E --> G
    F --> G
```

## Methodology

`TRANSMISSION` is parsed with a regex into alphabetic `Transmission type` and numeric `Transmission gears` (for example, `AV7` becomes `AV` and 7). Invalid or missing codes produce missing parsed values. Numeric feature gaps are filled with the median; categorical gaps are labeled `Unknown` for OLS, while the scikit-learn pipeline imputes numeric values with the median and categories with the most frequent value.

The target is `FUEL CONSUMPTION`. Model A uses `YEAR`, `ENGINE SIZE`, and `CYLINDERS`. Model B adds `Transmission gears` and one-hot encoded `MAKE`, `VEHICLE CLASS`, `FUEL`, and `Transmission type`. Highway consumption (`HWY (L/100 km)`), combined consumption (`COMB (L/100 km)` and `COMB (mpg)`), and `EMISSIONS` are excluded because these are outcome-related leakage columns. Scikit-learn uses the richer feature set with a reproducible random train/test split and reports held-out MAE, RMSE, and R².

## Results

These are the actual values recorded in [`reports/metrics.json`](reports/metrics.json):

| Model / evaluation | R² | Adjusted R² | MAE | RMSE |
|---|---:|---:|---:|---:|
| OLS Model A: numeric only | 0.6882 | 0.6881 | — | — |
| OLS Model B: numeric + categories | 0.8780 | 0.8773 | — | — |
| Scikit-learn held-out test | 0.8719 | — | 0.9291 | 1.2445 |

EDA found that Honda had the largest share below 8.0 L/100 km (31.4%) among makes with at least 100 vehicles. Engine size and fuel consumption had a Pearson correlation of 0.822. Reports and figures are in `reports/`.

Model B's OLS design is rank-deficient and collinear, so individual coefficients are not uniquely determined and should not be interpreted as independent effects. The random split may also place related vehicles or years in both training and test sets, making held-out performance optimistic for new years or vehicle families.

## Project structure

```text
data/raw/                 Public source CSV
src/fuel_consumption/     Feature preparation and model fitting
scripts/download_data.py  Download source CSV if it is absent
scripts/run_analysis.py   Run analysis and regenerate reports
tests/                    Fast synthetic-data tests
reports/                  Metrics, comparison, summary, and figures
```

## Reproduce

The raw CSV is already present in `data/raw/`. With the repository's `.venv` available, run:

```bash
.venv/bin/python scripts/run_analysis.py
.venv/bin/pytest -q
```

To fetch the source CSV in a fresh checkout, run `.venv/bin/python scripts/download_data.py`; it skips downloading when the destination already exists. No package installation is required beyond the project's existing environment. In VS Code, open the folder and select `.venv/bin/python`; `.vscode/settings.json` points at it and provides **Run full fuel consumption analysis** and **Run pytest** tasks.

## Limitations and next steps

The data are observational, the duplicate row remains in the source analysis, and correlated specifications make individual regression effects difficult to separate. Random splitting can mix years and related vehicle models. Useful next steps include a year-based or grouped vehicle holdout, regularized regression, and evaluating whether additional vehicle attributes improve predictions on genuinely new model years.
