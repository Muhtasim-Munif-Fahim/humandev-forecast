from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from humandev_forecast.config import DataConfig
from humandev_forecast.sources import (
    UndpHdrAdapter,
    WhoGhoAdapter,
    WorldBankAdapter,
    load_source_frame,
    save_source_frame,
)

SourceName = Literal["worldbank", "who", "undp", "all"]


@dataclass
class RawDataBundle:
    """Normalized frames from the source adapters."""

    world_bank: pd.DataFrame
    who: pd.DataFrame
    undp: pd.DataFrame


def fetch_sources(config: DataConfig, source: SourceName = "all") -> RawDataBundle:
    """Fetch configured public data sources and cache normalized raw frames."""

    config.ensure_dirs()
    world_bank_path = config.raw_dir / "world_bank.parquet"
    who_path = config.raw_dir / "who_gho.parquet"
    undp_path = config.raw_dir / "undp_hdr.parquet"

    world_bank = _fetch_or_load(
        enabled=source in {"worldbank", "all"},
        path=world_bank_path,
        fetcher=lambda: WorldBankAdapter(config).fetch(),
    )
    who = _fetch_or_load(
        enabled=source in {"who", "all"},
        path=who_path,
        fetcher=lambda: WhoGhoAdapter(config).fetch(),
    )
    undp = _fetch_or_load(
        enabled=source in {"undp", "all"},
        path=undp_path,
        fetcher=lambda: UndpHdrAdapter(config).fetch(),
    )
    return RawDataBundle(world_bank=world_bank, who=who, undp=undp)


def load_cached_sources(config: DataConfig) -> RawDataBundle:
    return RawDataBundle(
        world_bank=load_source_frame(config.raw_dir / "world_bank.parquet"),
        who=load_source_frame(config.raw_dir / "who_gho.parquet"),
        undp=load_source_frame(config.raw_dir / "undp_hdr.parquet"),
    )


def build_panel(raw_data: RawDataBundle, config: DataConfig, write: bool = True) -> pd.DataFrame:
    """Build a country-year panel from normalized source frames."""

    if raw_data.undp.empty:
        raise ValueError("UNDP HDR data is required because it provides the HDI target")

    panel = raw_data.undp.copy()
    panel = panel[(panel["year"] >= config.start_year) & (panel["year"] <= config.end_year)]

    world_bank = _indicator_long_to_wide(raw_data.world_bank)
    who = _indicator_long_to_wide(raw_data.who)

    if not world_bank.empty:
        panel = panel.merge(world_bank, on=["iso3", "year"], how="left")
    if not who.empty:
        panel = panel.merge(who, on=["iso3", "year"], how="left")

    panel = panel.sort_values(["iso3", "year"]).reset_index(drop=True)
    panel = panel.drop_duplicates(subset=["iso3", "year"], keep="first")
    if write:
        config.ensure_dirs()
        panel.to_parquet(config.panel_path, index=False)
    return panel


def make_supervised_panel(
    panel: pd.DataFrame, horizon: int = 3, write_path: str | Path | None = None
) -> pd.DataFrame:
    """Create leakage-aware supervised rows for future HDI prediction."""

    required = {"iso3", "country", "year", "hdi"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"Panel is missing required columns: {sorted(missing)}")

    data = panel.sort_values(["iso3", "year"]).copy()
    grouped = data.groupby("iso3", group_keys=False)
    target_column = f"target_hdi_t_plus_{horizon}"
    delta_column = f"target_delta_hdi_{horizon}y"
    data[target_column] = grouped["hdi"].shift(-horizon)
    data[delta_column] = data[target_column] - data["hdi"]

    numeric_cols = [
        column
        for column in data.select_dtypes(include="number").columns
        if column not in {target_column, delta_column}
    ]
    for column in numeric_cols:
        if column == "year":
            continue
        data[f"{column}_lag1"] = grouped[column].shift(1)
        data[f"{column}_trend3"] = grouped[column].diff(3)

    supervised = data.dropna(subset=["hdi", target_column]).reset_index(drop=True)
    if write_path is not None:
        path = Path(write_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        supervised.to_parquet(path, index=False)
    return supervised


def feature_columns(dataset: pd.DataFrame) -> list[str]:
    """Return model feature columns while excluding identifiers and future targets."""

    excluded = {
        "iso3",
        "country",
        "hdicode",
        "region",
    }
    return [
        column
        for column in dataset.select_dtypes(include="number").columns
        if column not in excluded and not column.startswith("target_")
    ]


def _fetch_or_load(enabled: bool, path: Path, fetcher) -> pd.DataFrame:
    if enabled:
        frame = fetcher()
        save_source_frame(frame, path)
        return frame
    if path.exists():
        return load_source_frame(path)
    return pd.DataFrame()


def _indicator_long_to_wide(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["iso3", "year"])
    wide = (
        frame.pivot_table(
            index=["iso3", "year"], columns="indicator", values="value", aggfunc="mean"
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    wide["year"] = wide["year"].astype(int)
    return wide
