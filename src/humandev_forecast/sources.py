from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from humandev_forecast.config import DataConfig


class SourceError(RuntimeError):
    """Raised when a public source response cannot be parsed."""


@dataclass
class WorldBankAdapter:
    config: DataConfig
    session: Any | None = None

    base_url: str = "https://api.worldbank.org/v2/country/all/indicator/{indicator}"

    def fetch(self) -> pd.DataFrame:
        session = self.session or requests.Session()
        frames: list[pd.DataFrame] = []

        for name, code in self.config.world_bank_indicators.items():
            response = session.get(
                self.base_url.format(indicator=code),
                params={
                    "format": "json",
                    "per_page": 20000,
                    "date": f"{self.config.start_year}:{self.config.end_year}",
                },
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list) or len(payload) < 2:
                raise SourceError(f"Unexpected World Bank response for {code}")
            records = payload[1] or []
            if records:
                frame = pd.json_normalize(records)
                frame["indicator"] = name
                frames.append(frame)

        if not frames:
            return _empty_indicator_frame()

        raw = pd.concat(frames, ignore_index=True)
        normalized = pd.DataFrame(
            {
                "iso3": raw.get("countryiso3code"),
                "country": raw.get("country.value"),
                "year": pd.to_numeric(raw.get("date"), errors="coerce"),
                "indicator": raw["indicator"],
                "value": pd.to_numeric(raw.get("value"), errors="coerce"),
                "source": "world_bank",
            }
        )
        normalized = normalized[normalized["iso3"].astype(str).str.len().eq(3)]
        return normalized.dropna(subset=["iso3", "year", "indicator"]).reset_index(drop=True)


@dataclass
class WhoGhoAdapter:
    config: DataConfig
    session: Any | None = None

    base_url: str = "https://ghoapi.azureedge.net/api/{indicator}"

    def fetch(self) -> pd.DataFrame:
        session = self.session or requests.Session()
        frames: list[pd.DataFrame] = []

        for name, code in self.config.who_indicators.items():
            response = session.get(self.base_url.format(indicator=code), timeout=60)
            response.raise_for_status()
            payload = response.json()
            records = payload.get("value", []) if isinstance(payload, dict) else []
            if records:
                frame = pd.DataFrame(records)
                frame["indicator"] = name
                frames.append(frame)

        if not frames:
            return _empty_indicator_frame()

        raw = pd.concat(frames, ignore_index=True)
        normalized = pd.DataFrame(
            {
                "iso3": raw.get("SpatialDim"),
                "country": raw.get("SpatialDim"),
                "year": pd.to_numeric(raw.get("TimeDim"), errors="coerce"),
                "indicator": raw["indicator"],
                "value": pd.to_numeric(raw.get("NumericValue"), errors="coerce"),
                "source": "who_gho",
            }
        )
        normalized = normalized[normalized["iso3"].astype(str).str.len().eq(3)]
        return normalized.dropna(subset=["iso3", "year", "indicator"]).reset_index(drop=True)


@dataclass
class UndpHdrAdapter:
    config: DataConfig

    def fetch(self) -> pd.DataFrame:
        raw = pd.read_csv(self.config.undp_url)
        id_columns = [
            column for column in ["iso3", "country", "hdicode", "region"] if column in raw
        ]
        metric_columns: list[str] = []
        for column in raw.columns:
            parts = column.rsplit("_", 1)
            if len(parts) == 2 and parts[1].isdigit():
                metric_columns.append(column)

        if not {"iso3", "country"}.issubset(raw.columns) or not metric_columns:
            raise SourceError(
                "UNDP HDR data does not contain expected country and metric-year columns"
            )

        long = raw[id_columns + metric_columns].melt(
            id_vars=id_columns,
            value_vars=metric_columns,
            var_name="metric_year",
            value_name="value",
        )
        metric_year = long["metric_year"].str.extract(r"^(?P<metric>.+)_(?P<year>\d{4})$")
        long["metric"] = metric_year["metric"]
        long["year"] = pd.to_numeric(metric_year["year"], errors="coerce")
        long["value"] = pd.to_numeric(long["value"], errors="coerce")

        panel = (
            long.dropna(subset=["iso3", "metric", "year"])
            .pivot_table(
                index=id_columns + ["year"],
                columns="metric",
                values="value",
                aggfunc="first",
            )
            .reset_index()
        )
        panel.columns.name = None
        panel["year"] = panel["year"].astype(int)
        panel = panel[panel["iso3"].astype(str).str.len().eq(3)]
        return panel.sort_values(["iso3", "year"]).reset_index(drop=True)


def save_source_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def load_source_frame(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def _empty_indicator_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=["iso3", "country", "year", "indicator", "value", "source"])
