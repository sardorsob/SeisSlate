"""Local MiniSEED 2 header index and bounded, half-open UTC reads."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
import hashlib
import io
import os
from pathlib import Path
import re
import struct
from typing import BinaryIO

import numpy as np
from obspy import read
from obspy.io.mseed import ObsPyMSEEDError
from obspy.io.mseed.util import get_record_information

from .sources import NS_PER_SECOND, _record_sample_rate


@dataclass(slots=True)
class _Block:
    """Consecutive records with a fixed byte length and sample count."""

    offset: int
    size: int
    start_ns: int
    duration_ns: int
    count: int = 1


@dataclass(slots=True)
class Run:
    channel: str
    start_ns: int
    stop_ns: int
    rate: float
    path: Path
    _stat: os.stat_result = field(repr=False)
    _blocks: list[_Block] = field(default_factory=list, repr=False)

    def _decode(self, start_ns: int, stop_ns: int, period: int) -> Iterable[tuple[int, np.ndarray]]:
        with self.path.open("rb") as file:
            _check_file(file, self._stat)
            for block in self._blocks:
                first = max(0, (start_ns - block.start_ns) // block.duration_ns)
                last = min(block.count, 1 + (stop_ns - 1 - block.start_ns) // block.duration_ns)
                if first >= last:
                    continue
                file.seek(block.offset + first * block.size)
                # Bound compressed bytes even for sparsely populated records.
                while first < last:
                    count = min(last - first, 2**20 // block.size)
                    contents = file.read(count * block.size)
                    begin = block.start_ns + first * block.duration_ns
                    stream = read(io.BytesIO(contents), format="MSEED")
                    if (len(stream) != 1 or stream[0].id != self.channel
                            or stream[0].stats.starttime.ns != begin
                            or len(stream[0].data) * period != count * block.duration_ns):
                        raise ValueError(f"Decoded samples disagree with indexed headers for {self.path}")
                    yield (begin - start_ns) // period, stream[0].data
                    first += count
            _check_file(file, self._stat)


def coverage(runs: Iterable[Run], start_ns: int, stop_ns: int) -> tuple[int, int, int]:
    """Return recorded union, missing and multiply recorded duration in ns."""
    if stop_ns < start_ns:
        raise ValueError("Reversed coverage interval")
    changes: Counter[int] = Counter()
    for run in runs:
        left = max(start_ns, run.start_ns)
        right = min(stop_ns, run.stop_ns)
        if left < right:
            changes[left] += 1
            changes[right] -= 1
    previous = start_ns
    count = recorded = overlap = 0
    for timestamp, change in sorted(changes.items()):
        if count:
            recorded += timestamp - previous
        if count > 1:
            overlap += timestamp - previous
        count += change
        previous = timestamp
    return recorded, stop_ns - start_ns - recorded, overlap


def _check_file(file: BinaryIO, expected: os.stat_result) -> None:
    current = os.fstat(file.fileno())
    if (not os.path.samestat(current, expected)
            or current.st_size != expected.st_size
            or current.st_mtime_ns != expected.st_mtime_ns
            or current.st_ctime_ns != expected.st_ctime_ns):
        raise ValueError(f"File changed, rescan the folder: {file.name}")


def _scan_file(file: BinaryIO, path: Path) -> tuple[list[Run], str]:
    digest = hashlib.sha256()
    runs: list[Run] = []
    latest: dict[str, Run] = {}
    stat = os.fstat(file.fileno())
    size = stat.st_size
    if not size or size % 128:
        raise ValueError("Empty or truncated MiniSEED 2 file")
    while file.tell() < size:
        offset = file.tell()
        if file.read(7)[6:] not in (b"D", b"R", b"Q", b"M"):
            raise ValueError(f"Expected MiniSEED 2 data record at byte {offset}")
        file.seek(offset)
        info = get_record_information(file)
        length = info["record_length"]
        if not 128 <= length <= min(size - offset, 2**20):
            raise ValueError(f"Invalid or incomplete MiniSEED record at byte {offset}")
        record = file.read(length)
        if len(record) != length:
            raise ValueError(f"File changed while scanning {path}")
        digest.update(record)
        if not info["npts"]:
            continue
        rate = _record_sample_rate(record, info["byteorder"])
        if rate <= 0 or (NS_PER_SECOND / rate).denominator != 1:
            raise ValueError(f"Unsupported sample rate {rate} Hz (integer ns period required)")
        channel = ".".join(info[key] for key in ("network", "station", "location", "channel"))
        start = info["starttime"].ns
        stop = start + info["npts"] * int(NS_PER_SECOND / rate)
        run = latest.get(channel)
        if run is None or run.rate != float(rate) or run.stop_ns != start:
            run = latest[channel] = Run(channel, start, stop, float(rate), path, stat)
            runs.append(run)
        run.stop_ns = stop
        block = run._blocks[-1] if run._blocks else None
        if (block and block.size == length and block.duration_ns == stop - start
                and block.offset + block.size * block.count == offset):
            block.count += 1
        else:
            run._blocks.append(_Block(offset, length, start, stop - start))
    _check_file(file, stat)
    if not runs:
        raise ValueError("No MiniSEED samples")
    return runs, digest.hexdigest()


class WindowConflict(ValueError):
    """A recording intersects this window on a different rate or time grid."""


@dataclass(frozen=True)
class Index:
    runs: tuple[Run, ...]
    hashes: dict[str, str]
    errors: tuple[str, ...]

    def window(self, channel: str, start_ns: int, stop_ns: int, rate: float) -> np.ndarray:
        if not 0 < rate <= NS_PER_SECOND or not (NS_PER_SECOND / rate).is_integer():
            raise ValueError("Unsupported sample rate (integer ns period required)")
        period = round(NS_PER_SECOND / rate)
        size, remainder = divmod(stop_ns - start_ns, period)
        if remainder or not 0 < size <= 2_000_000:
            raise ValueError("Expected a sample-aligned window of 1 to 2,000,000 samples")
        data = np.full(size, np.nan)
        recorded = np.zeros(size, dtype=bool)
        for run in self.runs:
            if run.channel != channel or run.stop_ns <= start_ns or stop_ns <= run.start_ns:
                continue
            if run.rate != rate:
                raise WindowConflict("Sample rate changes in this window")
            if (run.start_ns - start_ns) % period:
                raise WindowConflict("Recording and window are on different sample grids")
            for left, values in run._decode(start_ns, stop_ns, period):
                begin = max(0, left)
                end = min(size, left + len(values))
                samples = values[begin - left:end - left]
                data[begin:end] = np.where(recorded[begin:end], np.nan, samples)
                recorded[begin:end] = True
        return data


def scan_folder(root: Path) -> Index:
    root = root.resolve(strict=True)
    runs: list[Run] = []
    hashes: dict[str, str] = {}
    errors: list[str] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in ("", ".mseed", ".miniseed", ".msd", ".seed", ".ms") and not re.search(
            r"\.D\.\d{4}\.\d{3}$", path.name, re.IGNORECASE
        ):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        try:
            with path.open("rb") as file:
                found, hashes[relative] = _scan_file(file, path)
            runs.extend(found)
        except (ValueError, OSError, ObsPyMSEEDError, struct.error, OverflowError, ZeroDivisionError) as error:
            errors.append(f"{relative}: {error}")
    runs.sort(key=lambda run: (run.channel, run.start_ns, run.path))
    return Index(tuple(runs), hashes, tuple(errors))
