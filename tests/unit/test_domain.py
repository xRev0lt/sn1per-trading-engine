from datetime import datetime, timezone

from sn1per.domain import Decision, DecisionSide, MarketEvent


def test_domain_contracts_are_pure_and_constructible() -> None:
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    event = MarketEvent(timestamp, bid=100.0, ask=101.0, last=100.5)
    decision = Decision(timestamp, DecisionSide.NONE, confidence=0.0)

    assert event.timestamp_utc == timestamp
    assert event.flags == frozenset()
    assert decision.side is DecisionSide.NONE
