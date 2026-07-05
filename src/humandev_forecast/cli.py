from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from humandev_forecast.config import DataConfig
from humandev_forecast.modeling import (
    evaluate_forecaster,
    load_forecast_result,
    temporal_train_test_split,
    train_forecaster,
    write_reports,
)
from humandev_forecast.pipeline import (
    build_panel as build_panel_api,
)
from humandev_forecast.pipeline import (
    fetch_sources,
    load_cached_sources,
    make_supervised_panel,
)

app = typer.Typer(help="Build global human-development panels and forecast HDI trajectories.")


class SourceOption(str, Enum):
    worldbank = "worldbank"
    who = "who"
    undp = "undp"
    all = "all"


def _config(
    project_dir: Path, start_year: int = 1990, end_year: int = 2023, horizon: int = 3
) -> DataConfig:
    return DataConfig(
        project_dir=project_dir, start_year=start_year, end_year=end_year, horizon=horizon
    )


@app.command()
def fetch(
    source: Annotated[SourceOption, typer.Option(help="Source to fetch.")] = SourceOption.all,
    project_dir: Annotated[Path, typer.Option(help="Project root for data artifacts.")] = Path("."),
) -> None:
    """Fetch and cache normalized raw source data."""

    config = _config(project_dir)
    bundle = fetch_sources(config, source=source.value)
    typer.echo(
        "Fetched rows: "
        f"world_bank={len(bundle.world_bank)}, who={len(bundle.who)}, undp={len(bundle.undp)}"
    )


@app.command("build-panel")
def build_panel(
    start_year: Annotated[int, typer.Option(help="First panel year.")] = 1990,
    end_year: Annotated[int, typer.Option(help="Last panel year.")] = 2023,
    project_dir: Annotated[Path, typer.Option(help="Project root for data artifacts.")] = Path("."),
) -> None:
    """Build the merged country-year panel."""

    config = _config(project_dir, start_year=start_year, end_year=end_year)
    raw = load_cached_sources(config)
    panel = build_panel_api(raw, config, write=True)
    typer.echo(f"Wrote {len(panel)} panel rows to {config.panel_path}")


@app.command()
def train(
    horizon: Annotated[int, typer.Option(help="Forecast horizon in years.")] = 3,
    target: Annotated[
        str, typer.Option(help="Target family; only hdi is supported in v1.")
    ] = "hdi",
    project_dir: Annotated[Path, typer.Option(help="Project root for data artifacts.")] = Path("."),
) -> None:
    """Create the supervised table and train candidate forecasters."""

    if target != "hdi":
        raise typer.BadParameter("Only target='hdi' is supported in v1.")
    config = _config(project_dir, horizon=horizon)
    panel = pd.read_parquet(config.panel_path)
    dataset = make_supervised_panel(panel, horizon=horizon, write_path=config.modeling_dataset_path)
    result = train_forecaster(dataset, config=config, target=f"target_hdi_t_plus_{horizon}")
    typer.echo(
        f"Selected {result.model_name}; RMSE={result.metrics['rmse']:.4f}; "
        f"wrote model to {config.model_path}"
    )


@app.command()
def evaluate(
    project_dir: Annotated[Path, typer.Option(help="Project root for data artifacts.")] = Path("."),
) -> None:
    """Evaluate the saved model on the temporal holdout split."""

    config = _config(project_dir)
    result = load_forecast_result(config)
    dataset = pd.read_parquet(config.modeling_dataset_path)
    _, test, _ = temporal_train_test_split(dataset, config.test_years)
    report = evaluate_forecaster(result, test)
    result.metrics.update({"recomputed_holdout": report.metrics})
    result.country_errors = report.country_errors
    write_reports(result, config)
    typer.echo(f"Wrote evaluation reports to {config.reports_dir}")


@app.command()
def explain(
    project_dir: Annotated[Path, typer.Option(help="Project root for data artifacts.")] = Path("."),
) -> None:
    """Show the top feature-importance rows from the latest training run."""

    config = _config(project_dir)
    result = load_forecast_result(config)
    result.feature_importance.to_csv(config.feature_importance_path, index=False)
    typer.echo(result.feature_importance.head(12).to_string(index=False))
