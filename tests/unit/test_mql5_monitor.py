from pathlib import Path


def test_mql5_monitor_is_read_only_and_does_not_duplicate_runtime_logic() -> None:
    source = Path("mql5/Sn1perMonitor.mq5").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "file_read" in lowered
    assert "file_common" in lowered
    assert "terminal_commondata_path" in lowered
    assert 'jsonraw(document,"heartbeat_epoch")' in lowered
    assert "timegmt" in lowered
    assert "timecurrent" not in lowered
    assert "last read heartbeat" in lowered
    assert "currentdisplay" in lowered
    assert 'g_last_status == "offline"' in lowered
    assert 'return "n/a"' in lowered
    assert "file_write" not in lowered
    assert "ordersend" not in lowered
    assert "order_modify" not in lowered
    assert "orderclose" not in lowered
    assert "ctrade" not in lowered
    assert "featureengine" not in lowered
    assert "xgboost" not in lowered
    assert "strategy" not in lowered
