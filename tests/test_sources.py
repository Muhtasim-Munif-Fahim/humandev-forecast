from __future__ import annotations

from humandev_forecast.config import DataConfig
from humandev_forecast.sources import UndpHdrAdapter, WhoGhoAdapter, WorldBankAdapter


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, payload):
        self.payload = payload

    def get(self, *args, **kwargs):
        return FakeResponse(self.payload)


def test_world_bank_adapter_normalizes_indicator_records() -> None:
    payload = [
        {"pages": 1},
        [
            {
                "countryiso3code": "BGD",
                "country": {"value": "Bangladesh"},
                "date": "2020",
                "value": 1961.6,
            }
        ],
    ]
    config = DataConfig(world_bank_indicators={"gdp_per_capita": "NY.GDP.PCAP.KD"})

    frame = WorldBankAdapter(config, session=FakeSession(payload)).fetch()

    assert frame.to_dict("records") == [
        {
            "iso3": "BGD",
            "country": "Bangladesh",
            "year": 2020,
            "indicator": "gdp_per_capita",
            "value": 1961.6,
            "source": "world_bank",
        }
    ]


def test_who_adapter_normalizes_gho_records() -> None:
    payload = {
        "value": [
            {
                "SpatialDim": "BGD",
                "TimeDim": 2020,
                "NumericValue": 72.9,
            }
        ]
    }
    config = DataConfig(who_indicators={"life_expectancy_who": "WHOSIS_000001"})

    frame = WhoGhoAdapter(config, session=FakeSession(payload)).fetch()

    assert frame.to_dict("records") == [
        {
            "iso3": "BGD",
            "country": "BGD",
            "year": 2020,
            "indicator": "life_expectancy_who",
            "value": 72.9,
            "source": "who_gho",
        }
    ]


def test_undp_adapter_unpivots_metric_year_columns(tmp_path) -> None:
    csv_path = tmp_path / "undp.csv"
    csv_path.write_text(
        "\n".join(
            [
                "iso3,country,hdicode,region,hdi_2020,hdi_2021,le_2020,le_2021",
                "BGD,Bangladesh,Medium,SA,0.655,0.661,72.9,73.0",
            ]
        ),
        encoding="utf-8",
    )
    config = DataConfig(undp_url=str(csv_path))

    frame = UndpHdrAdapter(config).fetch()

    assert list(frame["year"]) == [2020, 2021]
    assert frame.loc[frame["year"].eq(2021), "hdi"].item() == 0.661
    assert frame.loc[frame["year"].eq(2020), "le"].item() == 72.9
