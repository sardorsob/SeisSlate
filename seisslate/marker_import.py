"""Convert role-bound marker text to an unconfirmed paired evidence CSV."""

from __future__ import annotations

import csv
import io
import re
import shlex
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import IO

from .paired_import import PAIRED_CSV_FIELDS, _check_receivers, can_import_paired_csv
from .review import PAIRED_CSV_SCHEMA_VERSION, Receiver, ReviewHistory
from .session import _atomic_write, _file_sha256, _same_file
from .sources import SourceCatalog, utc_ns


_NATIVE_HEADER = "# Snuffler Markers File Version"
_PHASE_POINT_FIELDS = {"0.2": 11, "0.3": 12}
_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,9})?(?P<offset>Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?"
)


class MarkerImportError(ValueError):
    """Marker text or the selected paired review cannot be used for conversion."""


@dataclass(frozen=True)
class _MarkerFile:
    path: Path
    fingerprint: str
    timestamps: tuple[str, ...]


@dataclass(frozen=True)
class MarkerImportPlan:
    """Validated marker snapshots tied to the current receiver assignments."""

    original: _MarkerFile
    calibration: _MarkerFile
    receivers: tuple[Receiver, Receiver]
    excluded_outside_window: tuple[int, int] = (0, 0)
    combined: bool = False

    @property
    def original_path(self) -> Path:
        return self.original.path

    @property
    def calibration_path(self) -> Path:
        return self.calibration.path

    @property
    def pair_count(self) -> int:
        return len(self.original.timestamps)


def _receiver_pair(catalog: SourceCatalog, history: ReviewHistory) -> tuple[Receiver, Receiver]:
    if not can_import_paired_csv(history):
        raise MarkerImportError("Marker conversion requires an untouched paired review with no draft or redo")
    receivers = history.current.state.pinned_pair
    assert receivers is not None
    try:
        _check_receivers(catalog, receivers)
    except ValueError as error:
        raise MarkerImportError(str(error)) from error
    return receivers


def _timestamp(text: str) -> tuple[str, int]:
    match = _TIMESTAMP.fullmatch(text)
    if match is None:
        raise ValueError("Expected one ISO timestamp with up to nine fractional digits and an optional UTC offset")
    timestamp = text.replace(" ", "T") + ("" if match["offset"] else "Z")
    try:
        return timestamp, utc_ns(timestamp)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"Invalid timestamp: {error}") from error


def _check_phase_metadata(fields: list[str]) -> None:
    _, event_date, event_time, _, polarity, automatic, *uncertainty = fields
    if (event_date, event_time) != ("None", "None"):
        _timestamp(f"{event_date} {event_time}")
    if polarity not in ("None", "-1", "0", "1") or automatic not in ("None", "False", "True"):
        raise ValueError("Invalid Snuffler phase polarity or automatic flag")
    if uncertainty and uncertainty[0] != "None":
        try:
            spread = float(uncertainty[0])
        except ValueError as error:
            raise ValueError("Invalid Snuffler phase uncertainty") from error
        if not isfinite(spread) or spread < 0:
            raise ValueError("Invalid Snuffler phase uncertainty")


def _snuffler_point(text: str, version: str | None, channels: tuple[str, ...]) -> tuple[str, str]:
    if version is None:
        raise ValueError("Expected one ISO timestamp or a native Snuffler file with a version header")
    lexer = shlex.shlex(text, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    lexer.escapedquotes = "\"'"
    fields = list(lexer)
    if fields[0] == "event:":
        raise ValueError("Snuffler event markers cannot be used as point picks")
    phase = fields[0] == "phase:"
    point_fields = _PHASE_POINT_FIELDS[version] if phase else 4
    if len(fields) == point_fields + 3:
        raise ValueError("Snuffler interval markers cannot be used as point picks")
    if len(fields) != point_fields:
        marker_type = "phase" if phase else "point"
        raise ValueError(f"Invalid Snuffler {marker_type} row for version {version}")
    base = 1 if phase else 0
    date, clock, kind, trace = fields[base:base + 4]
    if re.fullmatch(r"[+-]?[0-9]+", kind) is None:
        raise ValueError("Expected an integer Snuffler marker kind")
    if not trace or trace == "None" or trace not in channels or any(character in trace for character in ",*?[]"):
        assigned = " or ".join(channels)
        raise ValueError(f"Expected exactly one assigned trace ID ({assigned})")
    if phase:
        _check_phase_metadata(fields[5:])
    return f"{date} {clock}", trace


def _read_markers(path: Path, receivers: tuple[Receiver, ...]) -> tuple[_MarkerFile, ...]:
    combined = len(receivers) == 2
    label = "Combined" if combined else receivers[0].role.capitalize()
    source = f"{label} marker file {path.name}"
    if not path.is_file():
        raise MarkerImportError(f"{source}: choose an existing file")
    contents = path.read_bytes()
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        line = len(re.findall(rb"\r\n|\r|\n", error.object[:error.start])) + 1
        raise MarkerImportError(f"{source}, line {line}: expected UTF-8 marker text") from error

    version = None
    native = None
    channels = tuple(receiver.channel for receiver in receivers)
    timestamps: dict[str, list[str]] = {channel: [] for channel in channels}
    seen: dict[str, set[int]] = {channel: set() for channel in channels}
    for line, value in enumerate(io.StringIO(text, newline=None), start=1):
        value = value.strip()
        try:
            if "\0" in value:
                raise ValueError("Marker rows cannot contain null characters")
            if value.startswith(_NATIVE_HEADER):
                if version is not None or native is not None:
                    raise ValueError("Place the Snuffler version header before the marker rows")
                version = value.removeprefix(_NATIVE_HEADER).strip()
                if version not in _PHASE_POINT_FIELDS:
                    raise ValueError("Unsupported Snuffler marker version. Expected 0.2 or 0.3")
            if not value or value.startswith("#"):
                continue
            native_row = len(value.split()) > 2 or value.startswith(("event:", "phase:"))
            if combined and not native_row:
                raise ValueError("Use native Snuffler point rows with assigned trace IDs throughout a combined file")
            if native is not None and native != native_row:
                raise ValueError("Use timestamp-only rows or native Snuffler point rows throughout one file")
            native = native_row
            candidate, channel = _snuffler_point(value, version, channels) if native_row else (value, channels[0])
            timestamp, instant = _timestamp(candidate)
            if instant in seen[channel]:
                raise ValueError(f"Found a duplicate timestamp for trace ID {channel}")
            timestamps[channel].append(timestamp)
            seen[channel].add(instant)
        except ValueError as error:
            raise MarkerImportError(f"{source}, line {line}: {error}") from error
    for receiver in receivers:
        if not timestamps[receiver.channel]:
            role = f" for the {receiver.role} receiver ({receiver.channel})" if combined else ""
            raise MarkerImportError(f"{source}: no point markers found{role}")
    fingerprint = sha256(contents).hexdigest()
    return tuple(_MarkerFile(path, fingerprint, tuple(timestamps[channel])) for channel in channels)


def prepare_marker_import(
    original_path: Path | str, calibration_path: Path | str, catalog: SourceCatalog, history: ReviewHistory,
    *, allow_clip_window: bool = False,
) -> MarkerImportPlan:
    """Read two inputs and pair by row order, optionally proposing a clipped subset for unequal lists."""
    receivers = _receiver_pair(catalog, history)
    original_path, calibration_path = Path(original_path).absolute(), Path(calibration_path).absolute()
    if original_path.resolve() == calibration_path.resolve() or _same_file(original_path, calibration_path):
        raise MarkerImportError("Choose distinct marker files for the original and calibration receivers")
    original, = _read_markers(original_path, (receivers[0],))
    calibration, = _read_markers(calibration_path, (receivers[1],))
    plan = MarkerImportPlan(original, calibration, receivers)
    return _check_marker_counts(plan, catalog, allow_clip_window)


def prepare_combined_marker_import(
    path: Path | str, catalog: SourceCatalog, history: ReviewHistory, *, allow_clip_window: bool = False,
) -> MarkerImportPlan:
    """Split one native Snuffler file by pinned trace ID and propose pairs in per-receiver file order."""
    receivers = _receiver_pair(catalog, history)
    if receivers[0].channel == receivers[1].channel:
        raise MarkerImportError("A combined marker file requires distinct assigned trace IDs")
    original, calibration = _read_markers(Path(path).absolute(), receivers)
    plan = MarkerImportPlan(original, calibration, receivers, combined=True)
    return _check_marker_counts(plan, catalog, allow_clip_window)


def _check_marker_counts(plan: MarkerImportPlan, catalog: SourceCatalog, allow_clip_window: bool) -> MarkerImportPlan:
    counts = len(plan.original.timestamps), len(plan.calibration.timestamps)
    if counts[0] == counts[1]:
        return plan
    if not allow_clip_window:
        label = "receivers" if plan.combined else "files"
        raise MarkerImportError(
            f"Both {label} must have the same number of point markers (original: {counts[0]}, calibration: {counts[1]})"
        )
    return _prepare_clipped_import(plan, catalog)


def _prepare_clipped_import(plan: MarkerImportPlan, catalog: SourceCatalog) -> MarkerImportPlan:
    bounds = []
    for receiver in plan.receivers:
        segments = [
            segment for segment in catalog.segments
            if (segment.source_hash, segment.channel) == (receiver.source_hash, receiver.channel)
        ]
        bounds.append((min(segment.start_ns for segment in segments), max(segment.end_ns for segment in segments)))
    start = max(first for first, _ in bounds)
    end = min(last for _, last in bounds)
    if start > end:
        raise MarkerImportError("The recordings have no shared time window for aligning the unequal marker lists")

    # Keep internal gaps visible as unresolved picks. This step only omits rows outside the shared bounds.
    original, calibration = plan.original, plan.calibration
    original_times = tuple(stamp for stamp in original.timestamps if start <= utc_ns(stamp) <= end)
    calibration_times = tuple(stamp for stamp in calibration.timestamps if start <= utc_ns(stamp) <= end)
    if not original_times or len(original_times) != len(calibration_times):
        raise MarkerImportError(
            "The shared recording window needs the same nonzero number of point markers per receiver "
            f"(original: {len(original_times)}, calibration: {len(calibration_times)}). "
            "Check for missing or extra picks, or import a paired CSV with unmatched rows."
        )
    excluded = len(original.timestamps) - len(original_times), len(calibration.timestamps) - len(calibration_times)
    return replace(
        plan, original=replace(original, timestamps=original_times),
        calibration=replace(calibration, timestamps=calibration_times), excluded_outside_window=excluded,
    )


def _check_marker_paths(destination: Path, plan: MarkerImportPlan) -> None:
    resolved = destination.resolve()
    markers = (plan.original,) if plan.combined else (plan.original, plan.calibration)
    for marker in markers:
        if resolved == marker.path.resolve() or _same_file(destination, marker.path):
            raise MarkerImportError("Choose a CSV destination outside the marker inputs")
        if not marker.path.is_file() or _file_sha256(marker.path) != marker.fingerprint:
            raise MarkerImportError(f"Marker file {marker.path.name} changed after validation. Open it again")
    if not plan.combined and _same_file(plan.original_path, plan.calibration_path):
        raise MarkerImportError("Choose distinct marker files for the original and calibration receivers")
    if destination.is_file() and _file_sha256(destination) in {marker.fingerprint for marker in markers}:
        raise MarkerImportError("Choose a CSV destination outside the marker inputs")


def write_marker_import_csv(
    plan: MarkerImportPlan, destination: Path | str, catalog: SourceCatalog, history: ReviewHistory,
    *, session_path: Path | str | None = None,
) -> Path:
    """Write a real paired CSV, leaving geometry and pairing decisions to review."""
    if _receiver_pair(catalog, history) != plan.receivers:
        raise MarkerImportError("The receiver assignments changed after marker validation. Open the files again")
    destination = Path(destination)
    _check_marker_paths(destination, plan)
    common = {
        "schema_version": str(PAIRED_CSV_SCHEMA_VERSION),
        "pair_status": "ambiguous",
        "pair_reason": "Proposed by marker row order. Confirm the same strike for both receivers.",
        "requested_included": "true",
        "timing_note": "Marker timestamps without an explicit offset are interpreted as UTC.",
    }
    for receiver in plan.receivers:
        common[f"{receiver.role}_trace_id"] = receiver.channel
        common[f"{receiver.role}_sha256"] = receiver.source_hash

    def write(file: IO[str]) -> None:
        writer = csv.DictWriter(file, fieldnames=PAIRED_CSV_FIELDS)
        writer.writeheader()
        for index, (original, calibration) in enumerate(
            zip(plan.original.timestamps, plan.calibration.timestamps, strict=True), start=1,
        ):
            writer.writerow(common | {
                "blow_id": f"B{index:02d}",
                "original_pick_utc": original,
                "calibration_pick_utc": calibration,
            })
        _check_marker_paths(destination, plan)

    _atomic_write(destination, catalog, history, write, session_path=session_path)
    return destination
