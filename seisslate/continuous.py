"""Raw spectral measurements and independently timestamped environmental context."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import io
import math
from pathlib import Path

import numpy as np

from .sources import NS_PER_SECOND as NS, utc_ns


def utc(ns: int) -> str:
    seconds, fraction = divmod(int(ns), NS)
    stamp = datetime(1970, 1, 1) + timedelta(seconds=seconds)
    suffix = f".{fraction:09d}".rstrip("0") if fraction else ""
    return stamp.isoformat() + suffix + "Z"


@dataclass(frozen=True)
class Spectrum:
    frequency: np.ndarray
    centers: np.ndarray
    values: np.ndarray  # linear one-sided density [frequency, frame]
    rms: float | None
    power: float | None


@np.errstate(over="ignore", invalid="ignore")
def spectrum(samples: np.ndarray, rate: float, low: float, high: float) -> Spectrum:
    """Two-second periodic Hann, one-second hop. No padding or gap filling."""
    if not 1 <= rate <= 1_000_000 or int(rate) != rate:
        raise ValueError("Spectra require a whole-number sample rate in Hz")
    hop = int(rate)
    data = np.asarray(samples, dtype=float)
    if data.ndim != 1 or len(data) < 2 * hop or len(data) % hop:
        raise ValueError("Select at least two whole seconds")
    if not 0 < low < high <= rate / 2:
        raise ValueError(f"Select positive band edges up to {rate / 2:g} Hz")
    frequency = np.arange(hop + 1) / 2
    selected = (frequency >= low) & (frequency <= high)
    if not selected.any():
        raise ValueError("Band contains no 0.5 Hz bin centers")
    frames = np.lib.stride_tricks.sliding_window_view(data, hop * 2)[::hop]
    valid = np.isfinite(frames).all(axis=1)
    taper = np.hanning(hop * 2 + 1)[:-1]
    values = np.full((len(frequency), len(frames)), np.nan)
    if valid.any():
        block = frames[valid]
        block -= block.mean(axis=1, keepdims=True)
        density = np.abs(np.fft.rfft(block * taper, axis=1)) ** 2 / (rate * (taper @ taper))
        density[:, 1:-1] *= 2
        density[~np.isfinite(density).all(axis=1)] = np.nan
        values[:, valid] = density.T
    rms = power = None
    if valid.all():
        rms = float(np.sqrt(np.mean(data**2)))
        power = float(values[selected].mean(axis=1).sum() * 0.5)
        if not math.isfinite(rms) or not math.isfinite(power):
            rms = power = None
    return Spectrum(frequency, np.arange(1, len(frames) + 1), values, rms, power)


@dataclass(frozen=True)
class Observation:
    start_ns: int
    end_ns: int | None
    value: float | None
    unit: str
    method: str

    def intersects(self, start: int, stop: int) -> bool:
        return self.start_ns < stop and (self.end_ns if self.end_ns is not None else self.start_ns + 1) > start


@dataclass(frozen=True)
class Tracks:
    series: dict[str, list[Observation]]
    sha256: str


def read_tracks(path: Path) -> Tracks:
    content = path.read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    required = {"utc", "series", "value", "unit", "method"}
    if not required.issubset(fields) or len(fields) != len(set(fields)):
        raise ValueError("CSV needs utc,series,value,unit,method and optional end_utc")
    series: dict[str, list[Observation]] = {}
    seen = set()
    for row in reader:
        try:
            if None in row or None in row.values():
                raise ValueError("Wrong number of columns")
            name, unit, method = (row[key].strip() for key in ("series", "unit", "method"))
            if not name or not unit or not method:
                raise ValueError("Specify series, unit and method")
            start = utc_ns(row["utc"].strip())
            end_text = row.get("end_utc", "").strip()
            end = utc_ns(end_text) if end_text else None
            if end is not None and end <= start:
                raise ValueError("end_utc must follow utc")
            value = float(row["value"]) if row["value"].strip() else None
            if value is not None and not math.isfinite(value):
                raise ValueError("Use a blank value for missing data")
            # A detection can coincide with the start of its run or a mask.
            kind = (end is None, value is None) if unit == "detections" else None
            key = (name, start, kind)
            if key in seen:
                raise ValueError(f"Duplicate time for {name}")
            seen.add(key)
            rows = series.setdefault(name, [])
            if rows and unit != rows[0].unit:
                raise ValueError(f"Mixed units for {name}")
            rows.append(Observation(start, end, value, unit, method))
        except ValueError as error:
            raise ValueError(f"CSV line {reader.line_num}: {error}") from error
    if not series:
        raise ValueError("CSV has no observations")
    for rows in series.values():
        rows.sort(key=lambda item: item.start_ns)
    return Tracks(series, hashlib.sha256(content).hexdigest())


@dataclass(frozen=True)
class Grid:
    start_ns: int
    step: int
    frequency: np.ndarray
    values: np.ndarray
    sha256: str

    @property
    def stop_ns(self) -> int:
        return self.start_ns + self.values.shape[1] * self.step * NS


def read_grid(path: Path) -> Grid:
    """Published matrix, Unix second columns and Hz rows. Never reconstruct samples."""
    content = path.read_bytes()
    stream = io.BytesIO(content)
    times = [int(s.strip(b'"')) for s in stream.readline().strip().split(b"\t")]
    if len(times) < 2 or times[1] <= times[0] or any(
        b - a != times[1] - times[0] for a, b in zip(times, times[1:])
    ):
        raise ValueError("Expected evenly spaced Unix seconds across the first row")
    utc(times[0] * NS)
    utc(times[-1] * NS)
    matrix = np.loadtxt(stream, delimiter="\t", quotechar='"', ndmin=2)
    freq = matrix[:, 0]
    if (len(freq) < 2 or matrix.shape[1] != len(times) + 1 or freq[0] < 0
            or not np.isfinite(freq).all() or (np.diff(freq) <= 0).any()
            or not np.allclose(np.diff(freq), freq[1] - freq[0])):
        raise ValueError("Expected regular increasing Hz rows followed by one dB value per time")
    return Grid(times[0] * NS, times[1] - times[0], freq, matrix[:, 1:], hashlib.sha256(content).hexdigest())
