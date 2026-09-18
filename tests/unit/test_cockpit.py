import json
from datetime import datetime, timezone

from sn1per.cockpit.read_model import (
    load_replay_snapshot,
    load_snapshot,
    market_intelligence_view_model,
)
from sn1per.domain import MarketEvent
from sn1per.market.recorder import TickRecorder


def test_cockpit_read_model_is_offline_safe_and_bounded(tmp_path) -> None:
    status = tmp_path / "status.json"
    data = tmp_path / "data" / "experience"
    data.mkdir(parents=True)
    status.write_text(
        json.dumps(
            {
                "status_schema_version": "status-v1",
                "runtime_status": "OFFLINE",
                "heartbeat_epoch": 1,
                "position": {"state": "FLAT"},
                "session": {"observed_events": 4},
                "today": {"trades": 0, "wins": 99, "losses": 88, "points": -42},
            }
        ),
        encoding="utf-8",
    )
    (data / "labels.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "origin": "REAL",
                    "outcome": outcome,
                    "entry_price": 100,
                    "target_price": 103,
                    "stop_price": 98,
                }
            )
            for outcome in ("TP", "SL", "UNRESOLVED")
        ),
        encoding="utf-8",
    )
    config = tmp_path / "sn1per.yaml"
    config_text = (
        f"storage:\n  status_file: {status.as_posix()}\n"
        f"  data_dir: {(tmp_path / 'data').as_posix()}\n"
    )
    config.write_text(config_text, encoding="utf-8")

    snapshot = load_snapshot(config, limit=2)

    assert snapshot["liveness"] == "OFFLINE"
    assert snapshot["status"]["position"]["state"] == "FLAT"
    assert len(snapshot["experience"]["real_labels_recent"]) == 2
    assert snapshot["diagnostics"]["mt5_connected"] is None
    assert snapshot["today"]["wins"] == 0
    assert snapshot["today"]["losses"] == 0
    assert snapshot["today"]["points"] == 0
    assert snapshot["experience"]["counterfactual"]["points"] == -2


def test_market_intelligence_view_model_has_structured_fallbacks_and_prediction() -> None:
    records = [
        {
            "timestamp_utc": "2026-09-03T12:00:00+00:00",
            "bid": 100,
            "ask": 101,
            "last": 100,
            "volume": 10,
            "source_sequence": 0,
            "symbol": "WINV26",
            "session_id_context": "session-1",
        },
        {
            "timestamp_utc": "2026-09-03T12:00:06+00:00",
            "bid": 110,
            "ask": 111,
            "last": 110,
            "volume": 10,
            "source_sequence": 1,
            "symbol": "WINV26",
            "session_id_context": "session-1",
        },
    ]
    view = market_intelligence_view_model(
        records,
        [{"model_id": "model-v1", "p_long": 0.7, "p_short": 0.2, "confidence": 0.5}],
    )

    assert view["available"] is True
    assert view["summary"]
    assert view["state"]["concepts"]["direction"] == "UP"
    assert view["state"]["concepts"]["structure"] in {"TRENDING", "BALANCED"}
    assert view["scales"][0]["timeframe"] == "tick/current"
    assert view["scales"][0]["direction"] == "UP"
    assert view["experience"]["status"] == "INSUFFICIENT_HISTORY"
    assert view["prediction"]["model_id"] == "model-v1"


def test_market_intelligence_view_model_is_explicit_when_empty() -> None:
    view = market_intelligence_view_model([])

    assert view["available"] is False
    assert view["summary"] == "MARKET_STATE_UNAVAILABLE"
    assert view["experience"]["status"] == "INSUFFICIENT_HISTORY"


def test_market_intelligence_uses_latest_session_when_history_is_not_global_chronological() -> None:
    records = [
        {
            "timestamp_utc": "2026-09-03T12:00:01+00:00",
            "bid": 100,
            "ask": 101,
            "last": 100,
            "session_id": "older-session",
        },
        {
            "timestamp_utc": "2026-09-03T12:00:02+00:00",
            "bid": 101,
            "ask": 102,
            "last": 101,
            "session_id": "older-session",
        },
        {
            "timestamp_utc": "2026-09-03T11:00:00+00:00",
            "bid": 110,
            "ask": 111,
            "last": 110,
            "session_id": "latest-session",
        },
    ]

    view = market_intelligence_view_model(records)

    assert view["available"] is True
    assert view["state"]["features"]["micro_5s_body"] == 0.0
    assert view["timestamp_utc"] == "2026-09-03T11:00:00+00:00"


def test_replay_snapshot_uses_bounded_market_intelligence(tmp_path) -> None:
    path = (
        TickRecorder(tmp_path)
        .record(
            [
                MarketEvent(
                    datetime(2026, 9, 3, 12, tzinfo=timezone.utc),
                    100,
                    101,
                    100,
                    source_sequence=0,
                    symbol_context="WINV26",
                ),
                MarketEvent(
                    datetime(2026, 9, 3, 12, 0, 6, tzinfo=timezone.utc),
                    101,
                    102,
                    101,
                    source_sequence=1,
                    symbol_context="WINV26",
                ),
            ],
            symbol="WINV26",
        )
        .path
    )

    view = load_replay_snapshot(path, limit=2)
    initial = load_replay_snapshot(path, limit=1)

    assert view["diagnostics"]["replay"] is True
    assert view["market_intelligence"]["state"]["concepts"]["direction"] == "UP"
    assert initial["market_intelligence"]["state"]["concepts"]["direction"] == "BALANCED"
    assert view["experience"]["counterfactual"]["points"] == 0.0


def test_operations_never_join_shifted_prediction_streams_by_position() -> None:
    from sn1per.cockpit.read_model import _operation_rows

    records = [{"status": "ACCEPTED", "prediction_id": "origin", "p_long": .7,
                "p_short": .2, "side": "LONG", "submission_attempted": True}]
    unrelated = [{"prediction_id": "newer", "p_long": .1, "p_short": .9}]
    rows = _operation_rows(records, [], unrelated)
    assert rows[0]["p_long"] == .7
    assert rows[0]["p_short"] == .2
    legacy = _operation_rows([{"status": "ACCEPTED"}], [], unrelated)
    assert legacy[0]["p_long"] is None
