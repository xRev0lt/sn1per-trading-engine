from pathlib import Path


def test_mql5_bridge_queries_all_native_sessions_and_exports_provenance() -> None:
    source = (Path(__file__).parents[2] / "mql5" / "Sn1perSessionContext.mq5").read_text(
        encoding="utf-8"
    )

    assert "SymbolInfoSessionTrade" in source
    assert "for(int index=0; index<64; index++)" in source
    assert "TimeTradeServer()" in source
    assert "TimeGMT()" in source
    assert "MT5_MQL5_SYMBOL_INFO_SESSION_TRADE" in source
    assert "session_index" in source
    assert "server_utc_offset_seconds" in source
    assert "string IsoServer" in source
    assert "symbol_info().session_open" not in source
    assert "session_open/session_close" not in source
