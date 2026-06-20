"""Sliding-window RPM tracking with proactive rate limiting."""

from __future__ import annotations

import math
import threading
import time
from collections import deque

from src.api_clients.exceptions import RateLimitError

WINDOW_SECONDS = 60.0
DEFAULT_PROACTIVE_FRACTION = 0.95


class APIMonitor:
    """
    Tracks request timestamps in a 60s sliding window and raises :class:`RateLimitError`
    before the next HTTP call when usage reaches ``ceil(max_rpm * proactive_fraction)``.
    """

    def __init__(
        self,
        max_requests_per_minute: int,
        *,
        proactive_fraction: float | None = None,
    ) -> None:
        if max_requests_per_minute < 1:
            msg = "max_requests_per_minute must be >= 1"
            raise ValueError(msg)
        frac = proactive_fraction if proactive_fraction is not None else DEFAULT_PROACTIVE_FRACTION
        frac = min(max(frac, 0.01), 1.0)
        self.max_rpm = max_requests_per_minute
        self.proactive_threshold = max(1, int(math.ceil(max_requests_per_minute * frac)))
        self._times: deque[float] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        cutoff = now - WINDOW_SECONDS
        while self._times and self._times[0] < cutoff:
            self._times.popleft()

    def record_request(self) -> None:
        """
        Register one outbound request in the sliding window, or raise proactively
        if the window is at the proactive cap.
        """
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            if len(self._times) >= self.proactive_threshold:
                msg = (
                    f"Proactive rate limit: {len(self._times)}/{self.max_rpm} requests "
                    f"in the last {int(WINDOW_SECONDS)}s (threshold={self.proactive_threshold})."
                )
                raise RateLimitError(msg)
            self._times.append(now)

    def window_count(self) -> int:
        """Current number of recorded requests in the sliding window (for tests / metrics)."""
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            return len(self._times)
