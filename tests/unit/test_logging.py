import json
import logging

from sn1per.logging import JsonFormatter


def test_formatter_emits_searchable_json() -> None:
    record = logging.LogRecord("sn1per", logging.INFO, __file__, 1, "started", (), None)
    record.event = "bootstrap_started"

    payload = json.loads(JsonFormatter().format(record))

    assert payload["event"] == "bootstrap_started"
    assert payload["level"] == "INFO"
    assert payload["message"] == "started"
    assert payload["timestamp"].endswith("+00:00")
