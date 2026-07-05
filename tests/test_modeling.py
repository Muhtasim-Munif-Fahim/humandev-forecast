from __future__ import annotations

import pandas as pd

from humandev_forecast.config import DataConfig
from humandev_forecast.modeling import (
    evaluate_forecaster,
    temporal_train_test_split,
    train_forecaster,
)
from humandev_forecast.pipeline import feature_columns, make_supervised_panel


def test_train_forecaster_selects_model_and_writes_reports(tmp_path) -> None:
    panel = _sample_panel()
    dataset = make_supervised_panel(panel, horizon=2)
    config = DataConfig(project_dir=tmp_path, horizon=2, test_years=2, random_state=7)

    result = train_forecaster(dataset, config=config, target="target_hdi_t_plus_2")

    assert result.model_name in {"persistence", "ridge", "random_forest"}
    assert result.metrics["n_obs"] > 0
    assert config.model_path.exists()
    assert config.metrics_path.exists()
    assert config.feature_importance_path.exists()
    assert not result.feature_importance.empty
    assert not any(column.startswith("target_") for column in result.feature_columns)


def test_evaluate_forecaster_uses_saved_feature_columns(tmp_path) -> None:
    panel = _sample_panel()
    dataset = make_supervised_panel(panel, horizon=2)
    config = DataConfig(project_dir=tmp_path, horizon=2, test_years=2, random_state=7)
    result = train_forecaster(dataset, config=config, target="target_hdi_t_plus_2")
    _, test, _ = temporal_train_test_split(dataset, test_years=2)

    report = evaluate_forecaster(result, test)

    assert report.metrics["n_obs"] == len(test)
    assert {"iso3", "country", "absolute_error"}.issubset(report.country_errors.columns)
    assert "target_hdi_t_plus_2" not in feature_columns(dataset)


def _sample_panel() -> pd.DataFrame:
    rows = []
    for country_index, iso3 in enumerate(["AAA", "BBB", "CCC", "DDD"]):
        for year_index, year in enumerate(range(2000, 2013)):
            rows.append(
                {
                    "iso3": iso3,
                    "country": f"Country {iso3}",
                    "region": "X",
                    "hdicode": "High",
                    "year": year,
                    "hdi": 0.45 + country_index * 0.04 + year_index * 0.012,
                    "le": 60 + country_index + year_index * 0.3,
                    "eys": 8 + country_index * 0.2 + year_index * 0.1,
                    "gnipc": 1500 + country_index * 400 + year_index * 120,
                    "gdp_per_capita_constant_usd": 1400 + country_index * 300 + year_index * 100,
                }
            )
    return pd.DataFrame(rows)
