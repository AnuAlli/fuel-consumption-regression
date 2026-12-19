import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fuel_consumption.modeling import fit_models, parse_transmission, prepare_data


def fixture():
    n = 24
    return pd.DataFrame({
        "YEAR": [2018 + i % 5 for i in range(n)],
        "MAKE": ["A", "B", "C"] * 8,
        "MODEL": [f"model-{i % 4}" for i in range(n)],
        "VEHICLE CLASS": ["Car", "SUV"] * 12,
        "ENGINE SIZE": [1.2 + (i % 6) * .3 for i in range(n)],
        "CYLINDERS": [4, 4, 6] * 8,
        "TRANSMISSION": ["A6", "M5", "AV7", "AM8"] * 6,
        "FUEL": ["X", "Y"] * 12,
        "FUEL CONSUMPTION": [5 + (i % 8) * .7 for i in range(n)],
        "HWY (L/100 km)": [1] * n,
        "COMB (L/100 km)": [1] * n,
        "COMB (mpg)": [1] * n,
        "EMISSIONS": [1] * n,
    })


def test_transmission_regex_parsing_and_invalid_inputs():
    assert parse_transmission(" av7 ") == ("AV", 7)
    assert parse_transmission("AM 8") == ("AM", 8)
    assert parse_transmission("m5") == ("M", 5)
    assert all(pd.isna(x) for x in parse_transmission("automatic"))
    assert all(pd.isna(x) for x in parse_transmission(None))
    assert all(pd.isna(x) for x in parse_transmission(np.nan))


def test_leakage_columns_excluded_from_ols_and_sklearn_predictors():
    result = fit_models(fixture())
    forbidden = ("HWY", "COMB", "EMISSIONS")
    ols_names = list(result["A"].model.exog_names) + list(result["B"].model.exog_names)
    sklearn_names = list(result["sklearn"].feature_names_in_)
    assert not any(token in name for token in forbidden for name in ols_names + sklearn_names)
    prepared = prepare_data(fixture())
    assert not any(token in name for token in forbidden for name in prepared.columns if name in sklearn_names)


def test_missing_numeric_and_categorical_values_are_handled():
    data = fixture()
    data.loc[0, "ENGINE SIZE"] = np.nan
    data.loc[1, "CYLINDERS"] = np.nan
    data.loc[2, "MAKE"] = None
    data.loc[3, "FUEL"] = np.nan
    data.loc[4, "TRANSMISSION"] = None
    result = fit_models(data)
    assert result["n"] == len(data)
    assert np.isfinite(result["A"].params).all()
    assert np.isfinite(result["B"].params).all()


def test_models_and_held_out_metrics_are_finite():
    result = fit_models(fixture())
    assert np.isfinite(result["A"].rsquared)
    assert np.isfinite(result["B"].rsquared)
    assert set(result["test"]) == {"MAE", "RMSE", "R2"}
    assert all(np.isfinite(v) for v in result["test"].values())
    assert result["test"]["MAE"] >= 0
    assert result["test"]["RMSE"] >= 0
