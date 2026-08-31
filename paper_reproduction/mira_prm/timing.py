from __future__ import annotations

"""Authoritative dual-clock timing helpers for the  experiment contract."""

from dataclasses import dataclass
import time
from typing import Any, Callable


@dataclass(frozen=True)
class TimingSample:
    wall_seconds: float
    cpu_seconds: float


def timed_call(fn: Callable[..., Any], *args, **kwargs) -> tuple[Any, TimingSample]:
    """Call ``fn`` and measure process wall and CPU time with nanosecond clocks.

    CPU time is process CPU time.  It can exceed wall time when numerical
    libraries use multiple worker threads, so callers must not treat it as a
    utilization percentage without additional instrumentation.
    """

    wall_start = time.perf_counter_ns()
    cpu_start = time.process_time_ns()
    value = fn(*args, **kwargs)
    return value, TimingSample(
        wall_seconds=(time.perf_counter_ns() - wall_start) * 1e-9,
        cpu_seconds=(time.process_time_ns() - cpu_start) * 1e-9,
    )
