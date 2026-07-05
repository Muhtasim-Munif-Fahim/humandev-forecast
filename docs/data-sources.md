# Data Sources

## World Bank

The World Bank adapter calls the V2 Indicators API for a curated set of country-year development indicators. The default indicators cover income, demographics, urbanization, electricity access, internet adoption, education expenditure, and health expenditure.

## WHO Global Health Observatory

The WHO adapter reads OData JSON from the Global Health Observatory API. The default indicator is WHO life expectancy at birth.

## UNDP Human Development Reports

The UNDP adapter reads the public HDR composite-indices time-series CSV. This is the default HDI target source because it avoids API-key requirements while preserving reproducibility.

Raw downloads are not committed to Git. Re-run `humandev fetch` to refresh local data.
