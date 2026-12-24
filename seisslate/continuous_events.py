"""Imported detection counts per live recording hour, with half-open UTC support."""

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from .continuous import NS, Observation


@dataclass(frozen=True)
class Exposure:
    count: int
    eligible: int | None
    seconds: float | None
    per_hour: float | None
    reason: str


def exposure(rows: list[Observation], start_ns: int, stop_ns: int, channel: str,
             samples: np.ndarray | None, rate: float) -> Exposure | None:
    """Intersect declared detector uptime with finite sample cells, excluding masks."""
    if rows and all(row.unit != "detections" for row in rows):
        return None
    rows = [row for row in rows if row.intersects(start_ns, stop_ns)]
    events = [row.start_ns for row in rows if row.end_ns is None and row.value == 1]

    def withheld(reason: str) -> Exposure:
        return Exposure(len(events), None, None, None, reason)

    methods = {row.method for row in rows}
    if len(methods) > 1:
        return withheld("Mixed detector methods")
    if not rows:
        return withheld("No run log in window")
    identity, _, rule = rows[0].method.partition(" ")
    if not channel or identity != channel or not rule.strip():
        return withheld("Expected matching channel and detector rule")
    if samples is None or not samples.size:
        return withheld("No verified waveform support")
    if not math.isfinite(rate) or rate <= 0 or not (NS / rate).is_integer():
        return withheld("Invalid sample rate")
    period = round(NS / rate)
    if samples.ndim != 1 or len(samples) * period != stop_ns - start_ns:
        return withheld("Sample support does not match window")

    live: Counter[int] = Counter()
    masked: Counter[int] = Counter()
    for row in rows:
        if row.unit != "detections":
            return withheld("Mixed catalogue units")
        if row.end_ns is None:
            if row.value != 1:
                return withheld("Expected detection value 1")
            continue
        if row.value not in (0, None) or row.end_ns <= row.start_ns:
            return withheld("Expected live interval 0 or blank mask")
        changes = live if row.value == 0 else masked
        changes[max(start_ns, row.start_ns)] += 1
        changes[min(stop_ns, row.end_ns)] -= 1
    if not live:
        return withheld("No declared run log coverage")

    finite = np.isfinite(samples)
    # Integrate exact fractions at interval edges without rounding log times to samples.
    total = np.cumsum(finite, dtype=np.int64)

    def support_until(t: int) -> int:
        index, offset = divmod(t - start_ns, period)
        full = int(total[index - 1]) * period if index else 0
        return full + (offset if offset and finite[index] else 0)

    active = blocked = duration = eligible = 0
    previous = start_ns
    detections = Counter(events)
    for t in sorted(live.keys() | masked.keys() | detections.keys()):
        if active and not blocked:
            duration += support_until(t) - support_until(previous)
        active += live[t]
        blocked += masked[t]
        if active and not blocked and detections[t] and finite[(t - start_ns) // period]:
            eligible += detections[t]
        previous = t
    if not duration:
        return Exposure(len(events), 0, 0.0, None, "Zero live time after masks and missing samples")
    reason = "Partial live time" if duration < stop_ns - start_ns else ""
    seconds = duration / NS
    return Exposure(len(events), eligible, seconds, eligible * 3600 / seconds, reason)
