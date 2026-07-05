# humandev-forecast

`humandev-forecast` builds a multi-source country-year panel and forecasts 3-year Human Development Index trajectories.

The package is designed to show a complete applied data-science workflow:

- source-specific ingestion from official public endpoints
- reproducible panel construction
- leakage-aware supervised learning tables
- baseline and machine-learning model comparison
- explainability reports and country-level error analysis

The default target is `target_hdi_t_plus_3`, with `target_delta_hdi_3y` available for interpretation.
