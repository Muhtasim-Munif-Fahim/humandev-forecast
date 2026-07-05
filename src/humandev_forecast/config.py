from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_UNDP_URL = (
    "https://hdr.undp.org/sites/default/files/2025_HDR/"
    "HDR25_Composite_indices_complete_time_series.csv"
)


def _default_world_bank_indicators() -> dict[str, str]:
    return {
        "gdp_per_capita_constant_usd": "NY.GDP.PCAP.KD",
        "population_total_wb": "SP.POP.TOTL",
        "urban_population_pct": "SP.URB.TOTL.IN.ZS",
        "internet_users_pct": "IT.NET.USER.ZS",
        "electricity_access_pct": "EG.ELC.ACCS.ZS",
        "education_expenditure_pct_gdp": "SE.XPD.TOTL.GD.ZS",
        "health_expenditure_pct_gdp": "SH.XPD.CHEX.GD.ZS",
    }


def _default_who_indicators() -> dict[str, str]:
    return {
        "life_expectancy_who": "WHOSIS_000001",
    }


@dataclass(frozen=True)
class DataConfig:
    """Configuration for source ingestion, panel building, and reports."""

    project_dir: str | Path = Path(".")
    start_year: int = 1990
    end_year: int = 2023
    horizon: int = 3
    test_years: int = 5
    random_state: int = 42
    undp_url: str = DEFAULT_UNDP_URL
    world_bank_indicators: Mapping[str, str] = field(default_factory=_default_world_bank_indicators)
    who_indicators: Mapping[str, str] = field(default_factory=_default_who_indicators)

    @property
    def root(self) -> Path:
        return Path(self.project_dir)

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def panel_path(self) -> Path:
        return self.processed_dir / "panel.parquet"

    @property
    def modeling_dataset_path(self) -> Path:
        return self.processed_dir / "modeling_dataset.parquet"

    @property
    def model_path(self) -> Path:
        return self.models_dir / "hdi_forecaster.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.reports_dir / "metrics.json"

    @property
    def feature_importance_path(self) -> Path:
        return self.reports_dir / "feature_importance.csv"

    def ensure_dirs(self) -> None:
        for path in (self.raw_dir, self.processed_dir, self.models_dir, self.reports_dir):
            path.mkdir(parents=True, exist_ok=True)

    def with_project_dir(self, project_dir: str | Path) -> DataConfig:
        return DataConfig(
            project_dir=project_dir,
            start_year=self.start_year,
            end_year=self.end_year,
            horizon=self.horizon,
            test_years=self.test_years,
            random_state=self.random_state,
            undp_url=self.undp_url,
            world_bank_indicators=self.world_bank_indicators,
            who_indicators=self.who_indicators,
        )
