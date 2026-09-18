from datetime import date, datetime, timezone
from types import SimpleNamespace

from sn1per.adapters.mt5 import Mt5Adapter
from sn1per.market.historical import acquire_historical_sessions, discover_historical_coverage
from sn1per.market.recorder import TickRecorder
from tests.unit.test_mt5_adapter import FakeMt5


class FakeHistoricalMt5(FakeMt5):
    COPY_TICKS_ALL = 1

    def copy_ticks_range(self, symbol, start, end, flags):
        assert flags == self.COPY_TICKS_ALL
        if symbol != "WIN-A" or start.date() != date(2026, 1, 2):
            return []
        return [
            SimpleNamespace(
                time_msc=1767355202000,
                bid=102,
                ask=107,
                last=104,
                volume=2,
                flags=1,
            ),
            SimpleNamespace(
                time_msc=1767355201000,
                bid=101,
                ask=106,
                last=103,
                volume=1,
                flags=0,
            ),
        ]


def test_adapter_reads_and_orders_historical_ticks_at_boundary() -> None:
    adapter = Mt5Adapter(FakeHistoricalMt5())
    adapter.connect()
    ticks = adapter.read_historical_ticks(
        "WIN-A",
        datetime(2026, 1, 2, tzinfo=timezone.utc),
        datetime(2026, 1, 3, tzinfo=timezone.utc),
    )
    adapter.close()

    assert [tick.timestamp_utc.second for tick in ticks] == [1, 2]
    assert [tick.flags for tick in ticks] == [0, 1]


def test_historical_discovery_and_acquisition_handle_empty_days_and_existing_sessions(
    tmp_path,
) -> None:
    adapter = Mt5Adapter(FakeHistoricalMt5())
    adapter.connect()
    coverage = discover_historical_coverage(
        adapter, ("WIN-A",), date(2026, 1, 2), date(2026, 1, 3)
    )
    recorder = TickRecorder(tmp_path)
    first = acquire_historical_sessions(
        adapter, ("WIN-A",), date(2026, 1, 2), date(2026, 1, 3), recorder
    )
    second = acquire_historical_sessions(
        adapter, ("WIN-A",), date(2026, 1, 2), date(2026, 1, 3), recorder
    )
    adapter.close()

    assert [item.tick_count for item in coverage] == [2, 0]
    assert [item.status for item in first] == ["ACQUIRED", "EMPTY"]
    assert [item.status for item in second] == ["EXISTS", "EMPTY"]
    assert len(list(tmp_path.glob("raw/ticks/**/*.parquet"))) == 1
