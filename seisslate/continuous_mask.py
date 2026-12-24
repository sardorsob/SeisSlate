"""Sensitivity to excluding intervals on a frozen UTC spectral lattice."""

from dataclasses import dataclass, replace

import numpy as np

from .continuous import NS, spectrum, utc
from .continuous_review import Selection, Window

HOUR = 3600 * NS


@dataclass(frozen=True)
class Mark:
    start: float
    stop: float
    reason: str


@dataclass(frozen=True)
class Summary:
    frames: int
    seconds: int | None
    value: float | None
    lost_by_hour: dict[str, float]
    status: str
    matched: bool = False


def _lost(start: int, excluded: np.ndarray) -> dict[str, float]:
    """Split lost whole-second cells at UTC hour boundaries."""
    result = {}
    end = start + len(excluded) * NS
    for hour in range(start // HOUR, (end - 1) // HOUR + 1):
        left = max(start, hour * HOUR) - start
        right = min(end, (hour + 1) * HOUR) - start
        a, b = left // NS, (right - 1) // NS
        loss = int(excluded[a:b+1].sum()) * NS
        loss -= int(excluded[a]) * (left - a * NS)
        loss -= int(excluded[b]) * ((b + 1) * NS - right)
        if loss:
            result[utc(hour * HOUR)] = loss / NS
    return result


def sensitivity(window: Window, choice: Selection, marks: tuple[Mark, ...],
                quiet: float) -> tuple[Summary, Summary, Summary]:
    """Compare independent exclusions relative to the same unedited window."""
    def seconds_ns(value: float) -> int:
        if type(value) not in (int, float) or not 0 <= value <= choice.seconds:
            raise ValueError("Enter a finite offset in this window")
        return round(value * NS)

    intervals = sorted((seconds_ns(m.start), seconds_ns(m.stop)) for m in marks)
    length = sum(b - a for a, b in intervals)
    start = seconds_ns(quiet)
    stop = start + length
    if not marks or any(not isinstance(m.reason, str) or not m.reason.strip() for m in marks):
        raise ValueError("Give each interval a reason")
    if any(a >= b for a, b in intervals):
        raise ValueError("Select a positive interval within the window")
    if any(b > c for (_, b), (c, _) in zip(intervals, intervals[1:])):
        raise ValueError("Marked intervals must be disjoint")
    invalid_control = not 0 <= start < stop <= choice.seconds * NS or any(
        a < stop and start < b for a, b in intervals
    )

    spec = None
    if window.samples is None:
        times = np.rint(window.centers * NS).astype(np.int64)
        frequency = window.frequency
        values = window.db
    else:
        spec = spectrum(window.samples, window.rate, choice.low, choice.high)
        times = (spec.centers - 1) * NS
        frequency = spec.frequency
        values = spec.values
    band = choice.band_mask(frequency)
    valid = np.isfinite(values[band]).all(axis=0) & band.any()

    def remaining(spans: list[tuple[int, int]]) -> np.ndarray:
        keep = valid.copy()
        for left, right in spans:
            # A raw frame ending exactly at the left endpoint is untouched.
            first = times.searchsorted(left - 2 * NS, side="right") if spec else times.searchsorted(left)
            keep[first:times.searchsorted(right)] = False
        return keep

    def support(keep: np.ndarray) -> np.ndarray:
        return np.r_[keep, False] | np.r_[False, keep]

    baseline = support(valid)

    def summary(keep: np.ndarray, status: str, matched: bool = False) -> Summary:
        count = int(keep.sum())
        seconds = value = None
        lost = {}
        if spec:
            used = support(keep)
            seconds = int(used.sum())
            lost = _lost(window.start_ns, baseline & ~used)
        if count:
            with np.errstate(over="ignore", invalid="ignore"):
                selected = values[np.ix_(band, keep)]
                level = selected.mean(axis=1).sum() * 0.5 if spec else selected.mean()
            if np.isfinite(level):
                value = float(level)
            else:
                status = "Nonfinite result"
        else:
            status = "No eligible frames" if band.any() else "No bins in band"
        return Summary(count, seconds, value, lost, status, matched and value is not None)

    before = summary(valid, window.status)
    after = summary(remaining(intervals), "Marked intervals excluded")
    if before.frames and before.frames == after.frames:
        after = replace(after, status="No eligible frames removed · unchanged")
    if invalid_control:
        control = Summary(0, None, None, {}, "Choose a disjoint quiet interval within this window")
    elif spec is None:
        control = summary(remaining([(start, stop)]), "Published timestamps only · duration unknown")
    else:
        keep = remaining([(start, stop)])
        if after.value is None:
            control = Summary(0, None, None, {}, "No masked power for comparison")
        elif before.frames == after.frames == keep.sum():
            control = Summary(before.frames, before.seconds, None, {}, "Withheld · neither removed valid frames")
        elif (after.frames, after.seconds) != (keep.sum(), support(keep).sum()):
            control = Summary(int(keep.sum()), int(support(keep).sum()), None,
                              _lost(window.start_ns, baseline & ~support(keep)),
                              "Withheld · unequal eligible frames or usable time")
        else:
            control = summary(keep, "Equal support · reviewer-declared quiet", True)
    return before, after, control
