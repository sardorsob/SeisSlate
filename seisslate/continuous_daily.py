"""Compare fixed elapsed windows starting at the same local wall time."""

from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta, timezone, tzinfo
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

from .continuous import Grid, NS, utc
from .continuous_index import Index
from .continuous_review import Inputs, Selection, _measure
from .sources import utc_ns


@dataclass(frozen=True)
class DailyRow:
    day: date
    start: int | None
    offset: str
    status: str
    valid: int = 0
    total: int = 0
    line: float | None = None
    level: float | None = None
    observations: str = ""
    neighbor_status: str = ""
    neighbor_valid: int | None = None
    neighbor_line: float | None = None
    neighbor_level: float | None = None
    common: int | None = None


def _zone(name: str) -> tzinfo:
    if name == "UTC":
        return UTC
    match = re.fullmatch(r"(?:UTC)?([+-])([01][0-9]|2[0-3]):([0-5][0-9])", name)
    if match:
        sign, hours, minutes = match.groups()
        delta = timedelta(hours=int(hours), minutes=int(minutes))
        return timezone(delta if sign == "+" else -delta)
    try:
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ValueError("Choose UTC, an IANA zone or a fixed offset like -08:00") from exc


def _starts(day: date, clock: time, zone: tzinfo) -> dict[int, str]:
    """Round trips discard skipped labels and deduplicate unambiguous times."""
    wall = datetime.combine(day, clock)
    starts = {}
    for fold in (0, 1):
        instant = wall.replace(tzinfo=zone, fold=fold).astimezone(UTC)
        local = instant.astimezone(zone)
        if local.replace(tzinfo=None) == wall:
            starts[utc_ns(instant.isoformat())] = local.isoformat(timespec="seconds")[19:]
    return starts


def _observations(inputs: Inputs, choice: Selection, start: int) -> str:
    if not choice.series:
        return ""
    if not inputs.tracks or choice.series not in inputs.tracks.series:
        raise ValueError("Choose a loaded observation series")
    entries = []
    for obs in inputs.tracks.series[choice.series]:
        if obs.intersects(start, start + choice.seconds * NS):
            stamp = utc(obs.start_ns)
            if obs.end_ns is not None:
                stamp += " to " + utc(obs.end_ns)
            value = obs.value if obs.value is not None else "missing"
            entries.append(f"{stamp} · {value} {obs.unit} · {obs.method}")
            if len(entries) > 500:
                raise ValueError("More than 500 observations in one slice. Shorten the window.")
    return " | ".join(entries) or "No aligned observations"


def _raw(inputs: Inputs, choice: Selection, start: int, channel: str):
    window = _measure(inputs, replace(choice, channel=channel, series=""), start)
    valid = ~np.isnan(window.db).any(axis=0)
    band = (window.frequency >= choice.low) & (window.frequency <= choice.high)
    peak = None
    if valid.any():
        density = np.mean(10 ** (window.db[band][:, valid] / 10), axis=1)
        if density.max() > 0:
            peak = float(window.frequency[band][density.argmax()])
    status = window.status
    if window.epoch:
        _, _, begin, end = window.epoch
        status += f" · {utc(begin)} to {utc(end) if end is not None else 'open'}"
    if isinstance(inputs.source, Index) and inputs.source.errors:
        status += " · unresolved file errors"
    return valid, peak, window.power, status


def _slice(inputs: Inputs, choice: Selection, day: date, start: int, offset: str, neighbor: str) -> DailyRow:
    notes = _observations(inputs, choice, start)
    src = inputs.source
    if isinstance(src, Grid):
        stride = src.step * NS
        left = max(0, (start - src.start_ns + stride - 1) // stride)
        right = min(src.values.shape[1], (start + choice.seconds*NS - src.start_ns + stride - 1) // stride)
        status = "Published timestamps · sample support unknown"
        if left >= right:
            return DailyRow(day, start, offset, "No published timestamps · support unknown", observations=notes)
        if start < src.start_ns or start + choice.seconds * NS > src.stop_ns:
            status += " · partial grid extent"
        band = choice.band_mask(src.frequency)
        values = src.values[band, left:right]
        if not len(values):
            raise ValueError("No published frequency bins in the selected band.")
        if values.size > 2_000_000:
            raise ValueError("Shorten the window to at most 2M published cells per slice.")
        valid = np.isfinite(values).all(axis=0)
        if not valid.all():
            status += " · incomplete frequency columns"
        line = level = None
        if valid.any():
            median = np.median(values[:, valid], axis=1)
            line = float(src.frequency[band][median.argmax()])
            level = float(median.max())
        return DailyRow(day, start, offset, status, int(valid.sum()), len(valid), line, level, notes)

    valid, peak, level, status = _raw(inputs, choice, start, choice.channel)
    row = DailyRow(day, start, offset, status, int(valid.sum()), len(valid), peak, level, notes)
    if neighbor:
        other, line, power, flag = _raw(inputs, choice, start, neighbor)
        row = replace(row, neighbor_status=flag, neighbor_valid=int(other.sum()), neighbor_line=line,
                      neighbor_level=power, common=int((valid & other).sum()))
    return row


def daily(inputs: Inputs, choice: Selection, first: date, last: date, clock: time, zone: str,
          neighbor: str = "") -> list[DailyRow]:
    count = (last - first).days + 1
    if not 1 <= count <= 31 or not 2 <= choice.seconds <= 86400:
        raise ValueError("Choose 1–31 dates and a window of 2 to 86,400 seconds.")
    tz = _zone(zone.strip())
    if clock.tzinfo is not None:
        raise ValueError("Supply the local start time and zone separately.")
    calendar = [first + timedelta(days=i) for i in range(count)]
    schedule = [(day, _starts(day, clock, tz)) for day in calendar]
    occurrences = sum(len(starts) for _, starts in schedule)
    if isinstance(inputs.source, Index):
        channels = {r.channel for r in inputs.source.runs if r.rate == choice.rate}
        if choice.channel not in channels or neighbor and neighbor not in channels - {choice.channel}:
            raise ValueError("Choose distinct recorded channels at the selected rate.")
        size = choice.seconds * choice.rate
        if size > 2_000_000 or size * occurrences * (2 if neighbor else 1) > 10_000_000:
            raise ValueError("Reduce the duration or dates to ≤2M samples per slice and ≤10M total.")
    elif neighbor:
        raise ValueError("A published grid has no neighboring channel.")
    rows = []
    for day, starts in schedule:
        if not starts:
            rows.append(DailyRow(day, None, "", "Nonexistent local time · clock change"))
        for start, offset in starts.items():
            rows.append(_slice(inputs, choice, day, start, offset, neighbor))
    return rows
