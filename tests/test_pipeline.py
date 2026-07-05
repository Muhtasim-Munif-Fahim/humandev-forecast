from __future__ import annotations

import pandas as pd
import pytest

from humandev_forecast.config import DataConfig
from humandev_forecast.pipeline import (
    RawDataBundle,
    build_panel,
    feature_columns,
    make_supervised_panel,
)


def test_build_panel_merges_sources_and_keeps_unique_country_years(tmp_path) -> None:
    raw = RawDataBundle(
        world_bank=pd.DataFrame(
            [
                {
                    "iso3": "BGD",
                    "country": "Bangladesh",
                    "year": 2020,
                    "indicator": "gdp_per_capita",
                    "value": 1961.6,
                    "source": "world_bank",
                }
            ]
        ),
        who=pd.DataFrame(
            [
                {
                    "iso3": "BGD",
                    "country": "BGD",
                    "year": 2020,
                    "indicator": "life_expectancy_who",
                    "value": 72.9,
                    "source": "who_gho",
                }
            ]
        ),
        undp=pd.DataFrame(
            [
                {
                    "iso3": "BGD",
                    "country": "Bangladesh",
                    "hdicode": "Medium",
                    "region": "SA",
                    "year": 2020,
                    "hdi": 0.655,
                    "le": 72.9,
                }
            ]
        ),
    )
    config = DataConfig(project_dir=tmp_path, start_year=2020, end_year=2020)

    panel = build_panel(raw, config)

    assert len(panel) == 1
    assert panel[["iso3", "year"]].duplicated().sum() == 0
    assert panel.loc[0, "gdp_per_capita"] == 1961.6
    assert panel.loc[0, "life_expectancy_who"] == 72.9
    assert config.panel_path.exists()


def test_make_supervised_panel_creates_future_target_without_feature_leakage() -> None:
    panel = pd.DataFrame(
        [
            {
                "iso3": "AAA",
                "country": "Alpha",
                "year": year,
                "hdi": 0.50 + index * 0.01,
                "gdp_per_capita": 1000 + index * 50,
            }
            for index, year in enumerate(range(2000, 2006))
        ]
    )

    supervised = make_supervised_panel(panel, horizon=2)
    features = feature_columns(supervised)

    assert supervised.loc[supervised["year"].eq(2000), "target_hdi_t_plus_2"].item() == 0.52
    assert supervised.loc[
        supervised["year"].eq(2000), "target_delta_hdi_2y"
    ].item() == pytest.approx(0.02)
    assert "target_hdi_t_plus_2" not in features
    assert "target_delta_hdi_2y" not in features
    assert "gdp_per_capita_lag1" in supervised.columns
    assert "gdp_per_capita_trend3" in supervised.columns
