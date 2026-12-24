"""Compare two UTC windows against one immutable import snapshot."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .continuous import Grid, NS, Observation, Tracks, spectrum, utc
from .continuous_events import Exposure, exposure
from .continuous_index import Index, WindowConflict, coverage
from .continuous_metadata import Inspection, Inventory
from .session import _csv_text

DAY = 86400 * NS
METHOD = "raw-v1: 2 s periodic Hann, 1 s hop, constant detrend, mean one-sided PSD, inclusive bins"


@dataclass(frozen=True)
class Inputs:
    source: Index | Grid
    metadata: Inventory | None = None
    tracks: Tracks | None = None

    def fingerprints(self) -> dict:
        data = self.source
        return {
            "files": data.hashes if isinstance(data, Index) else {"grid": data.sha256},
            "errors": list(data.errors) if isinstance(data, Index) else [],
            "xml": self.metadata.sha256 if self.metadata else None,
            "csv": self.tracks.sha256 if self.tracks else None,
        }


@dataclass(frozen=True)
class Day:
    channel: str
    midnight: int | None
    first: int | None
    rates: tuple[float, ...]
    recorded: int
    gap: int
    overlap: int
    status: str
    paths: tuple[str, ...] = ()


def days(inputs: Inputs) -> list[Day]:
    """Recording coverage by UTC calendar day. No deployment bounds assumed."""
    rows: list[Day] = []
    if isinstance(inputs.source, Grid):
        return rows
    grouped: dict = {}
    for run in inputs.source.runs:
        for day in range(run.start_ns // DAY, (run.stop_ns - 1) // DAY + 1):
            grouped.setdefault(run.channel, {}).setdefault(day, []).append(run)
    for channel, active in grouped.items():
        for day in range(min(active), max(active) + 1):
            runs = active.get(day, [])
            start = day * DAY
            rates = tuple(sorted({r.rate for r in runs}))
            first = None
            status = "No records"
            if runs:
                period = round(NS / runs[0].rate)
                origin = runs[0].start_ns
                first = origin + max(0, (start - origin + period - 1) // period) * period
                status = "No StationXML"
                if inputs.metadata:
                    last = min(start + DAY, max(r.stop_ns for r in runs))
                    status = inputs.metadata.inspect(channel, first, last, rates[0]).status
                if len(rates) > 1:
                    status = "Multiple rates"
            rows.append(Day(channel, start, first, rates, *coverage(runs, start, start + DAY),
                            status, tuple(sorted({str(r.path) for r in runs}))))
    if inputs.metadata:
        for channel in sorted(set(inputs.metadata.channels) - grouped.keys()):
            rows.append(Day(channel, None, None, (), 0, 0, 0, "Inventory only"))
    return rows


@dataclass(frozen=True)
class Selection:
    channel: str
    rate: float
    a: int
    b: int
    seconds: int
    low: float
    high: float
    series: str

    def band_mask(self, frequency: np.ndarray) -> np.ndarray:
        if self.rate == self.low == self.high == 0:
            return np.ones(len(frequency), dtype=bool)  # legacy grid reviews
        if not 0 <= self.low < self.high:
            raise ValueError("Choose an increasing frequency band")
        return (frequency >= self.low) & (frequency <= self.high)


@dataclass(frozen=True)
class Window:
    start_ns: int
    samples: np.ndarray | None
    rate: float
    frequency: np.ndarray
    centers: np.ndarray
    step: float
    db: np.ndarray
    observations: list[Observation]
    rms: float | None
    power: float | None
    status: str
    epoch: tuple | None = None
    events: Exposure | None = None


@dataclass(frozen=True)
class Result:
    pair: tuple[Window, Window]
    ratio: float | None
    reason: str


def _measure(inputs: Inputs, choice: Selection, start: int) -> Window:
    stop = start + choice.seconds * NS
    observations = []
    catalogue = False
    if choice.series:
        if not inputs.tracks or choice.series not in inputs.tracks.series:
            raise ValueError("Choose a loaded observation series")
        rows = inputs.tracks.series[choice.series]
        catalogue = rows[0].unit == "detections"
        observations = [p for p in rows if p.intersects(start, stop)]
    src = inputs.source
    if isinstance(src, Grid):
        if start < src.start_ns or stop > src.stop_ns:
            raise ValueError("Window falls outside the published grid")
        stride = src.step * NS
        left = (start - src.start_ns + stride - 1) // stride
        right = (stop - src.start_ns + stride - 1) // stride
        if left >= right:
            raise ValueError("No published timestamps in this window")
        times = np.arange(left, right) * src.step + (src.start_ns - start) / NS
        events = exposure(observations, start, stop, "", None, 0) if catalogue else None
        return Window(start, None, 0, src.frequency, times, src.step, src.values[:, left:right],
                      observations, None, None, "Published grid", events=events)
    conflict = ""
    try:
        samples = src.window(choice.channel, start, stop, choice.rate)
    except WindowConflict as exc:
        conflict = str(exc)
        samples = np.full(round(choice.seconds * choice.rate), np.nan)
    spec = spectrum(samples, choice.rate, choice.low, choice.high)
    info = (inputs.metadata.inspect(choice.channel, start, stop, choice.rate)
            if inputs.metadata else Inspection("No StationXML"))
    status = [info.status]
    if conflict:
        status.append(conflict)
    elif spec.power is None:
        relevant = (run for run in src.runs if run.channel == choice.channel)
        _, gap, overlap = coverage(relevant, start, stop)
        if gap:
            status.append(f"{gap / NS:g} s gap")
        if overlap:
            status.append(f"{overlap / NS:g} s overlap")
        if not gap and not overlap:
            status.append("Nonfinite samples" if not np.isfinite(samples).all()
                          else "Nonfinite spectral measurement")
    with np.errstate(divide="ignore"):
        db = 10 * np.log10(spec.values)
    events = None
    if catalogue:
        events = exposure(observations, start, stop, choice.channel,
                          None if conflict or src.errors else samples, choice.rate)
    return Window(start, samples, choice.rate, spec.frequency, spec.centers, 1, db, observations,
                  spec.rms, spec.power, " · ".join(status), info.epoch, events)


def compare(inputs: Inputs, choice: Selection) -> Result:
    if not 2 <= choice.seconds <= 86400:
        raise ValueError("Choose a duration of 2 to 86,400 seconds")
    if isinstance(inputs.source, Grid) and not choice.band_mask(inputs.source.frequency).any():
        raise ValueError("No published bins in the selected frequency band")
    if isinstance(inputs.source, Index) and not any(
        r.channel == choice.channel and r.rate == choice.rate for r in inputs.source.runs
    ):
        raise ValueError("Select a recorded channel and rate")
    a, b = (_measure(inputs, choice, start) for start in (choice.a, choice.b))
    ratio = None
    if a.samples is None:
        reason = "Published dB only · no raw samples"
    elif a.power is None or b.power is None:
        reason = "Incomplete sample support"
    elif a.power <= 0 or b.power <= 0:
        reason = "Zero band power"
    elif isinstance(inputs.source, Index) and inputs.source.errors:
        reason = "Unresolved file errors"
    elif a.epoch is None or a.epoch != b.epoch:
        reason = "No shared verified response epoch"
    else:
        ratio = b.power / a.power
        reason = ""
        if not math.isfinite(ratio) or ratio <= 0:
            ratio = None
            reason = "Ratio outside numeric range"
    return Result((a, b), ratio, reason)


def save(path: Path, inputs: Inputs, choice: Selection, *, masks: dict | None = None) -> None:
    snapshot = {"format": "seisslate-continuous-1", "sources": inputs.fingerprints(),
                "selection": asdict(choice)}
    if masks:
        snapshot.update(format="seisslate-continuous-2", masks=masks)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(snapshot, handle, allow_nan=False, indent=2)


def restore(path: Path, inputs: Inputs) -> Selection:
    choice, masks = restore_session(path, inputs)
    if masks:
        raise ValueError("Use restore_session to retain applied masks")
    return choice


def restore_session(path: Path, inputs: Inputs) -> tuple[Selection, dict]:
    """Only restore parameters. Never open a source path from an imported JSON file."""
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(snapshot, dict) or snapshot.get("format") not in ("seisslate-continuous-1", "seisslate-continuous-2")
            or snapshot.get("sources") != inputs.fingerprints()):
        raise ValueError("Sources do not match. Reopen the original data, StationXML and CSV.")
    try:
        choice = Selection(**snapshot["selection"])
        if (not isinstance(choice.channel, str) or not isinstance(choice.series, str)
                or not all(type(i) is int for i in (choice.a, choice.b, choice.seconds))
                or not 2 <= choice.seconds <= 86400
                or not all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1e6
                           for x in (choice.low, choice.high, choice.rate))):
            raise ValueError("Invalid comparison settings")
        utc(choice.a)
        utc(choice.b)
        masks = snapshot.get("masks", {})
        if not isinstance(masks, dict) or bool(masks) != (snapshot["format"] == "seisslate-continuous-2"):
            raise ValueError("Invalid comparison mask state")
        return choice, masks
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid comparison settings") from exc


def export(path: Path, inputs: Inputs, choice: Selection, result: Result) -> None:
    stamp = sha256(json.dumps(inputs.fingerprints(), sort_keys=True).encode()).hexdigest()
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("window", "channel", "start_utc", "stop_utc", "rate_hz", "low_hz", "high_hz",
                         "raw_rms", "raw_band_power", "status", "ratio_b_a", "withheld_reason",
                         "series", "observations", "missing_values", "source_set_sha256", "method",
                         "observation_unit", "observation_methods", "listed_detections", "eligible_detections",
                         "live_seconds", "detections_per_live_hour", "exposure_status"))
        for label, item in zip("AB", result.pair):
            raw = item.samples is not None
            observations = item.observations
            unit = observations[0].unit if observations else ""
            methods = " | ".join(dict.fromkeys(p.method for p in observations))
            e = item.events
            rates = (e.count, e.eligible, e.seconds, e.per_hour, e.reason) if e else (None,) * 5
            writer.writerow((label, _csv_text(choice.channel), utc(item.start_ns), utc(item.start_ns + choice.seconds * NS),
                             item.rate if raw else None, choice.low if raw else None, choice.high if raw else None,
                             item.rms, item.power, item.status, result.ratio, result.reason,
                             _csv_text(choice.series), len(observations), sum(p.value is None for p in observations),
                             stamp, METHOD if raw else "Published dB matrix", _csv_text(unit), _csv_text(methods),
                             *rates))
