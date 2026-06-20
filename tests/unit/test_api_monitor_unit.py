"""``src.api_clients.api_monitor.APIMonitor``."""

from __future__ import annotations

import pytest

from src.api_clients.api_monitor import APIMonitor
from src.api_clients.exceptions import RateLimitError


def test_monitor_raises_when_window_full() -> None:
    mon = APIMonitor(2, proactive_fraction=1.0)
    mon.record_request()
    mon.record_request()
    with pytest.raises(RateLimitError, match="Proactive rate limit"):
        mon.record_request()


def test_monitor_invalid_rpm_raises() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        APIMonitor(0)


def test_window_count_prunes(monkeypatch: pytest.MonkeyPatch) -> None:
    mon = APIMonitor(100, proactive_fraction=1.0)
    calls = {"t": 0.0}

    def fake_mono() -> float:
        calls["t"] += 1.0
        return calls["t"]

    monkeypatch.setattr("src.api_clients.api_monitor.time.monotonic", fake_mono)
    mon.record_request()
    assert mon.window_count() >= 1
