from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from humandev_forecast.config import DataConfig
from humandev_forecast.pipeline import feature_columns


@dataclass
class ForecastResult:
    model_name: str
    model: Any
    feature_columns: list[str]
    target_column: str
    metrics: dict[str, Any]
    feature_importance: pd.DataFrame
    country_errors: pd.DataFrame
    test_start_year: int


@dataclass
class MetricsReport:
    metrics: dict[str, Any]
    country_errors: pd.DataFrame


class PersistenceForecaster:
    """Baseline that predicts future HDI as current HDI."""

    def fit(self, x: pd.DataFrame, y: pd.Series) -> PersistenceForecaster:
        if "hdi" not in x.columns:
            raise ValueError("Persistence baseline requires current-year hdi")
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return x["hdi"].to_numpy(dtype=float)


def train_forecaster(
    dataset: pd.DataFrame,
    config: DataConfig | None = None,
    target: str = "target_hdi_t_plus_3",
) -> ForecastResult:
    """Train baseline models and return the best temporal holdout model."""

    config = config or DataConfig()
    train, test, test_start_year = temporal_train_test_split(dataset, config.test_years)
    features = feature_columns(dataset)
    if not features:
        raise ValueError("No numeric feature columns available for modeling")

    candidates: dict[str, Any] = {
        "persistence": PersistenceForecaster(),
        "ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=250,
                        min_samples_leaf=3,
                        random_state=config.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    x_train = train[features]
    y_train = train[target]
    x_test = test[features]
    y_test = test[target]

    scored: dict[str, tuple[Any, dict[str, Any]]] = {}
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        scored[name] = (model, regression_metrics(y_test, predictions, test))

    best_name = min(scored, key=lambda name: scored[name][1]["rmse"])
    best_model, best_metrics = scored[best_name]
    best_predictions = best_model.predict(x_test)
    country_errors = country_error_report(test, y_test, best_predictions)
    importance = feature_importance_report(
        best_model, x_test, y_test, features, config.random_state
    )

    result = ForecastResult(
        model_name=best_name,
        model=best_model,
        feature_columns=features,
        target_column=target,
        metrics={
            "selected_model": best_name,
            "test_start_year": int(test_start_year),
            "candidate_metrics": {name: metrics for name, (_, metrics) in scored.items()},
            **best_metrics,
        },
        feature_importance=importance,
        country_errors=country_errors,
        test_start_year=int(test_start_year),
    )
    config.ensure_dirs()
    joblib.dump(result, config.model_path)
    write_reports(result, config)
    return result


def evaluate_forecaster(
    model: ForecastResult,
    test_data: pd.DataFrame,
    target: str | None = None,
) -> MetricsReport:
    target = target or model.target_column
    x = test_data[model.feature_columns]
    y = test_data[target]
    predictions = model.model.predict(x)
    metrics = regression_metrics(y, predictions, test_data)
    country_errors = country_error_report(test_data, y, predictions)
    return MetricsReport(metrics=metrics, country_errors=country_errors)


def load_forecast_result(config: DataConfig) -> ForecastResult:
    return joblib.load(config.model_path)


def temporal_train_test_split(
    dataset: pd.DataFrame, test_years: int
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    if "year" not in dataset:
        raise ValueError("Dataset must include a year column for temporal splitting")
    max_year = int(dataset["year"].max())
    test_start_year = max_year - test_years + 1
    train = dataset[dataset["year"] < test_start_year].copy()
    test = dataset[dataset["year"] >= test_start_year].copy()
    if train.empty or test.empty:
        raise ValueError("Temporal split produced an empty train or test set")
    return train, test, test_start_year


def regression_metrics(
    y_true: pd.Series, y_pred: np.ndarray, frame: pd.DataFrame
) -> dict[str, Any]:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else float("nan")
    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "n_obs": int(len(y_true)),
        "n_countries": int(frame["iso3"].nunique()) if "iso3" in frame else None,
        "year_min": int(frame["year"].min()) if "year" in frame and not frame.empty else None,
        "year_max": int(frame["year"].max()) if "year" in frame and not frame.empty else None,
    }


def country_error_report(
    frame: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray
) -> pd.DataFrame:
    errors = frame[["iso3", "country"]].copy()
    errors["actual"] = y_true.to_numpy(dtype=float)
    errors["predicted"] = y_pred
    errors["absolute_error"] = np.abs(errors["actual"] - errors["predicted"])
    return (
        errors.groupby(["iso3", "country"], as_index=False)["absolute_error"]
        .mean()
        .sort_values("absolute_error", ascending=False)
        .reset_index(drop=True)
    )


def feature_importance_report(
    model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    features: list[str],
    random_state: int,
) -> pd.DataFrame:
    if isinstance(model, PersistenceForecaster):
        return pd.DataFrame({"feature": ["hdi"], "importance_mean": [1.0], "importance_std": [0.0]})
    result = permutation_importance(
        model,
        x_test,
        y_test,
        n_repeats=8,
        random_state=random_state,
        scoring="neg_root_mean_squared_error",
    )
    return (
        pd.DataFrame(
            {
                "feature": features,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def write_reports(result: ForecastResult, config: DataConfig) -> None:
    import json

    config.reports_dir.mkdir(parents=True, exist_ok=True)
    config.metrics_path.write_text(
        json.dumps(result.metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    result.feature_importance.to_csv(config.feature_importance_path, index=False)
    result.country_errors.to_csv(config.reports_dir / "country_errors.csv", index=False)
