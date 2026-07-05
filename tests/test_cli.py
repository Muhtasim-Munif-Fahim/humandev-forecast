from __future__ import annotations

from typer.testing import CliRunner

from humandev_forecast.cli import app


def test_cli_help_renders() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "forecast HDI trajectories" in result.output
