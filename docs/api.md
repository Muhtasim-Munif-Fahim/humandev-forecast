# API

The main public API is intentionally small:

```python
from humandev_forecast import (
    DataConfig,
    RawDataBundle,
    build_panel,
    fetch_sources,
    make_supervised_panel,
)
from humandev_forecast.modeling import evaluate_forecaster, train_forecaster
```

## Core Objects

- `DataConfig`: paths, year range, data-source URLs, and default indicator maps.
- `RawDataBundle`: normalized source frames from World Bank, WHO, and UNDP.
- `ForecastResult`: trained model, selected feature columns, temporal holdout metrics, and report tables.

## CLI

The package installs a `humandev` command with `fetch`, `build-panel`, `train`, `evaluate`, and `explain` subcommands.
