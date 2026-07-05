# Quickstart

Install the project in editable mode:

```bash
python -m pip install -e ".[dev,docs,notebooks]"
```

Run the full local pipeline:

```bash
humandev fetch --source all
humandev build-panel --start-year 1990 --end-year 2023
humandev train --horizon 3 --target hdi
humandev evaluate
humandev explain
```

The pipeline writes raw source caches under `data/raw/`, processed panels under `data/processed/`, models under `models/`, and reports under `reports/`.
