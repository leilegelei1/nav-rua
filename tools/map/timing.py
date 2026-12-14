"""Lightweight timing helpers for explore/path_follow profiling."""

from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class TimingStats:
    counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    totals_s: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    max_s: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    last_s: dict[str, float] = field(default_factory=dict)

    def add(self, name: str, elapsed_s: float) -> None:
        self.counts[name] += 1
        self.totals_s[name] += elapsed_s
        self.last_s[name] = elapsed_s
        if elapsed_s > self.max_s[name]:
            self.max_s[name] = elapsed_s

    def mean_s(self, name: str) -> float:
        n = self.counts.get(name, 0)
        if n <= 0:
            return 0.0
        return self.totals_s[name] / n

    def summary_lines(self, *, prefix: str = "") -> list[str]:
        names = sorted(self.counts.keys())
        lines: list[str] = []
        for name in names:
            n = self.counts[name]
            total = self.totals_s[name]
            mean = total / max(1, n)
            mx = self.max_s[name]
            last = self.last_s.get(name, 0.0)
            lines.append(
                f"{prefix}{name}: n={n} total={total:.3f}s "
                f"mean={mean*1000:.1f}ms max={mx*1000:.1f}ms last={last*1000:.1f}ms"
            )
        return lines

    def summary(self, *, prefix: str = "") -> str:
        return "\n".join(self.summary_lines(prefix=prefix))


@contextmanager
def timed(stats: TimingStats | None, name: str) -> Iterator[None]:
    if stats is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        stats.add(name, time.perf_counter() - t0)
