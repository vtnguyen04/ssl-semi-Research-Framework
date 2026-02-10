"""Profiling hooks for training performance analysis."""

from __future__ import annotations

import contextlib
import time
from collections import defaultdict
from collections.abc import Generator


class SimpleProfiler:
    """Lightweight profiler for training loop sections.

    Usage:
        profiler = SimpleProfiler()
        with profiler.profile("forward"):
            output = model(input)
        with profiler.profile("backward"):
            loss.backward()
        profiler.summary()
    """

    def __init__(self) -> None:
        self._durations: dict[str, list[float]] = defaultdict(list)

    @contextlib.contextmanager
    def profile(self, name: str) -> Generator[None, None, None]:
        """Context manager to time a code section.

        Args:
            name: Label for this section.
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            self._durations[name].append(time.perf_counter() - start)

    def summary(self) -> dict[str, dict[str, float]]:
        """Get timing summary for all profiled sections.

        Returns:
            Dict mapping section name → {mean_ms, total_ms, count, pct}.
        """
        total_all = sum(sum(times) for times in self._durations.values())
        result: dict[str, dict[str, float]] = {}
        for name, times in self._durations.items():
            total = sum(times)
            result[name] = {
                "mean_ms": (total / len(times)) * 1000,
                "total_ms": total * 1000,
                "count": float(len(times)),
                "pct": (total / total_all * 100) if total_all > 0 else 0.0,
            }
        return result

    def reset(self) -> None:
        self._durations.clear()
