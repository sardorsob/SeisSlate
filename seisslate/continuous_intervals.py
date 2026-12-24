"""Partition a UTC day at indexed file and recording boundaries."""

from collections import defaultdict
from dataclasses import dataclass

from .continuous_index import Index, Run
from .sources import NS_PER_SECOND


@dataclass(frozen=True)
class Interval:
    start_ns: int
    stop_ns: int
    status: str
    rates: tuple[float, ...]
    paths: tuple[str, ...]


def intervals(index: Index, channel: str, midnight: int) -> list[Interval]:
    """Describe each half-open span once, including missing parts of the day."""
    tomorrow = midnight + 86_400 * NS_PER_SECOND
    changes: dict[int, list[tuple[int, Run]]] = defaultdict(list)
    for key, run in enumerate(index.runs):
        start = max(midnight, run.start_ns)
        stop = min(tomorrow, run.stop_ns)
        if run.channel == channel and start < stop:
            changes[start].append((key, run))
            changes[stop].append((key, run))

    active: dict[int, Run] = {}
    result = []
    left = midnight
    for right in sorted(changes.keys() | {tomorrow}):
        if left < right:
            status = "Gap" if not active else "Recorded" if len(active) == 1 else "Overlap"
            rates = tuple(sorted({run.rate for run in active.values()}))
            paths = tuple(sorted({str(run.path) for run in active.values()}))
            result.append(Interval(left, right, status, rates, paths))
        for key, run in changes[right]:
            if run.stop_ns == right:
                del active[key]
            else:
                active[key] = run
        left = right
    return result
