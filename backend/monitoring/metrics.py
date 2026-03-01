"""
AI Travel Concierge – Performance Metrics
In-memory metrics collection for monitoring agent performance.
"""

import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock


@dataclass
class MetricsStore:
    """Thread-safe in-memory metrics store."""

    _lock: Lock = field(default_factory=Lock)
    _request_count: int = 0
    _total_latency: float = 0.0
    _error_count: int = 0
    _tool_calls: dict = field(default_factory=lambda: defaultdict(lambda: {"success": 0, "failure": 0}))
    _token_usage: dict = field(default_factory=lambda: {"input": 0, "output": 0})
    _response_times: list = field(default_factory=list)
    _start_time: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def record_request(self, latency: float, success: bool = True):
        """Record a chat request with latency."""
        with self._lock:
            self._request_count += 1
            self._total_latency += latency
            self._response_times.append(latency)
            # Keep only last 100 response times
            if len(self._response_times) > 100:
                self._response_times = self._response_times[-100:]
            if not success:
                self._error_count += 1

    def record_tool_call(self, tool_name: str, success: bool = True):
        """Record a tool invocation."""
        with self._lock:
            key = "success" if success else "failure"
            self._tool_calls[tool_name][key] += 1

    def record_tokens(self, input_tokens: int = 0, output_tokens: int = 0):
        """Record token usage."""
        with self._lock:
            self._token_usage["input"] += input_tokens
            self._token_usage["output"] += output_tokens

    def get_metrics(self) -> dict:
        """Get a snapshot of all metrics."""
        with self._lock:
            avg_latency = (
                self._total_latency / self._request_count
                if self._request_count > 0
                else 0
            )
            p95_latency = 0
            if self._response_times:
                sorted_times = sorted(self._response_times)
                p95_idx = int(len(sorted_times) * 0.95)
                p95_latency = sorted_times[min(p95_idx, len(sorted_times) - 1)]

            return {
                "uptime_since": self._start_time,
                "requests": {
                    "total": self._request_count,
                    "errors": self._error_count,
                    "success_rate": (
                        f"{((self._request_count - self._error_count) / self._request_count * 100):.1f}%"
                        if self._request_count > 0
                        else "N/A"
                    ),
                },
                "latency": {
                    "average_ms": round(avg_latency * 1000, 2),
                    "p95_ms": round(p95_latency * 1000, 2),
                },
                "tool_calls": dict(self._tool_calls),
                "token_usage": dict(self._token_usage),
            }


# ─── Singleton ───

_metrics: MetricsStore | None = None


def get_metrics_store() -> MetricsStore:
    """Get the global metrics store."""
    global _metrics
    if _metrics is None:
        _metrics = MetricsStore()
    return _metrics
