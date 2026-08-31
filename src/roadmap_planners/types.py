from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Point = tuple[int, int]  # (row, column)
Path = list[Point]


@dataclass
class QueryResult:
    """Standard result returned by all released planners."""

    path: Path | None
    planning_time: float
    success: bool
    expansions: int = 0
    nodes_added: int = 0
    stretch: float = float("nan")
    metadata: dict[str, Any] = field(default_factory=dict)
    planning_cpu_time: float = 0.0
