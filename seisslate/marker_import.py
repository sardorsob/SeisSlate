"""Convert role-bound marker text to an unconfirmed paired evidence CSV."""

from __future__ import annotations

import csv
import io
import re
import shlex
from bisect import bisect_left
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import IO, Iterator

from .paired_import import PAIRED_CSV_FIELDS, _check_receivers, can_import_paired_csv
from .review import PAIRED_CSV_SCHEMA_VERSION, Receiver, ReviewHistory
from .session import _atomic_write, _file_sha256, _same_file
from .sources import SourceCatalog, utc_ns


_NATIVE_HEADER = "# Snuffler Markers File Version"
_PHASE_POINT_FIELDS = {"0.2": 11, "0.3": 12}
_LAG_BOUND_MS = re.compile(r"\+?(?:[0-9]+(?:\.[0-9]{0,6})?|\.[0-9]{1,6})")
_NS_PER_MS = 1_000_000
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
class MarkerLink:
    """A link between one-based positions in the retained marker lists."""

    original_index: int
    calibration_index: int
    proposed_bound_ns: int | None = None


@dataclass(frozen=True)
class MarkerImportPlan:
    """Validated marker snapshots tied to the current receiver assignments."""

    original: _MarkerFile
    calibration: _MarkerFile
    receivers: tuple[Receiver, Receiver]
    excluded_outside_window: tuple[int, int] = (0, 0)
    combined: bool = False
    links: tuple[MarkerLink, ...] | None = None
    proposal_bounds_ns: tuple[int, ...] = ()

    @property
    def original_path(self) -> Path:
        return self.original.path

    @property
    def calibration_path(self) -> Path:
        return self.calibration.path

    @property
    def pair_count(self) -> int:
        if self.links is not None:
            return len(self.links)
        if self.needs_reconciliation:
            return 0
        return len(self.original.timestamps)

    @property
    def retained_counts(self) -> tuple[int, int]:
        return len(self.original.timestamps), len(self.calibration.timestamps)

    @property
    def needs_reconciliation(self) -> bool:
        original, calibration = self.retained_counts
        return self.links is None and original != calibration


def parse_marker_lag_bound(text: str) -> int:
    """Parse positive milliseconds with nanosecond precision."""
    text = text.strip()
    if _LAG_BOUND_MS.fullmatch(text):
        whole, _, fraction = text.removeprefix("+").partition(".")
        try:
            bound_ns = int(whole or "0") * _NS_PER_MS + int(fraction.ljust(6, "0"))
        except ValueError:
            pass
        else:
            if bound_ns > 0:
                return bound_ns
    raise MarkerImportError("Enter a positive lag bound in ms with up to six decimal places.")


def format_marker_lag(lag_ns: int, *, signed: bool = False) -> str:
    sign = "-" if lag_ns < 0 else "+" if signed else ""
    whole, fraction = divmod(abs(lag_ns), _NS_PER_MS)
    return f"{sign}{whole}.{fraction:06d}".rstrip("0").rstrip(".")


def suggest_marker_links(plan: MarkerImportPlan, bound_ns: int) -> tuple[MarkerLink, ...]:
    """Propose only edges that are the sole candidate of both endpoints."""
    if type(bound_ns) is not int or bound_ns <= 0:
        raise MarkerImportError("The lag bound must be positive.")

    def indexed_times(marker: _MarkerFile) -> list[tuple[int, int]]:
        return sorted((utc_ns(stamp), index) for index, stamp in enumerate(marker.timestamps, 1))

    def unique_neighbors(
        times: list[tuple[int, int]], opposite: list[tuple[int, int]],
    ) -> dict[int, int]:
        neighbors = {}
        for instant, index in times:
            start = bisect_left(opposite, instant - bound_ns, key=lambda point: point[0])
            if (start < len(opposite) and opposite[start][0] <= instant + bound_ns
                    and (start + 1 == len(opposite) or opposite[start + 1][0] > instant + bound_ns)):
                neighbors[index] = opposite[start][1]
        return neighbors

    original, calibration = indexed_times(plan.original), indexed_times(plan.calibration)
    from_original = unique_neighbors(original, calibration)
    from_calibration = unique_neighbors(calibration, original)
    return tuple(
        MarkerLink(orig, cal, bound_ns)
        for orig, cal in sorted(from_original.items())
        if from_calibration.get(cal) == orig
    )


def reconcile_marker_import(
    plan: MarkerImportPlan, links: tuple[MarkerLink, ...], *, proposal_bounds_ns: tuple[int, ...] = (),
) -> MarkerImportPlan:
    """Finish the clipped unequal import without dropping any retained markers."""
    if not plan.needs_reconciliation:
        raise MarkerImportError("These marker lists do not need reconciliation.")
    original_count, calibration_count = plan.retained_counts
    original_used: set[int] = set()
    calibration_used: set[int] = set()
    for link in links:
        orig, cal = link.original_index, link.calibration_index
        if not (type(orig) is int and 1 <= orig <= original_count
                and type(cal) is int and 1 <= cal <= calibration_count):
            raise MarkerImportError("A marker link is outside the retained lists.")
        if orig in original_used or cal in calibration_used:
            raise MarkerImportError("A retained marker can only be linked once.")
        original_used.add(orig)
        calibration_used.add(cal)
    bounds = tuple(dict.fromkeys((
        *proposal_bounds_ns, *(link.proposed_bound_ns for link in links if link.proposed_bound_ns is not None),
    )))
    for bound in bounds:
        candidates = set(suggest_marker_links(plan, bound))
        if any(link not in candidates for link in links if link.proposed_bound_ns == bound):
            raise MarkerImportError("A proposed link must be mutually unique within its lag bound.")
    return replace(plan, links=links, proposal_bounds_ns=bounds)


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
    *, allow_clip_window: bool = False, allow_reconcile: bool = False,
) -> MarkerImportPlan:
    """Read two inputs and pair by row order, optionally proposing a clipped subset for unequal lists."""
    receivers = _receiver_pair(catalog, history)
    original_path, calibration_path = Path(original_path).absolute(), Path(calibration_path).absolute()
    if original_path.resolve() == calibration_path.resolve() or _same_file(original_path, calibration_path):
        raise MarkerImportError("Choose distinct marker files for the original and calibration receivers")
    original, = _read_markers(original_path, (receivers[0],))
    calibration, = _read_markers(calibration_path, (receivers[1],))
    plan = MarkerImportPlan(original, calibration, receivers)
    return _check_marker_counts(plan, catalog, allow_clip_window, allow_reconcile)


def prepare_combined_marker_import(
    path: Path | str, catalog: SourceCatalog, history: ReviewHistory, *, allow_clip_window: bool = False,
    allow_reconcile: bool = False,
) -> MarkerImportPlan:
    """Split one native Snuffler file by pinned trace ID and propose pairs in per-receiver file order."""
    receivers = _receiver_pair(catalog, history)
    if receivers[0].channel == receivers[1].channel:
        raise MarkerImportError("A combined marker file requires distinct assigned trace IDs")
    original, calibration = _read_markers(Path(path).absolute(), receivers)
    plan = MarkerImportPlan(original, calibration, receivers, combined=True)
    return _check_marker_counts(plan, catalog, allow_clip_window, allow_reconcile)


def _check_marker_counts(
    plan: MarkerImportPlan, catalog: SourceCatalog, allow_clip_window: bool, allow_reconcile: bool,
) -> MarkerImportPlan:
    counts = plan.retained_counts
    if counts[0] == counts[1]:
        return plan
    if not allow_clip_window:
        label = "receivers" if plan.combined else "files"
        raise MarkerImportError(
            f"Both {label} must have the same number of point markers (original: {counts[0]}, calibration: {counts[1]})"
        )
    return _prepare_clipped_import(plan, catalog, allow_reconcile)


def _prepare_clipped_import(
    plan: MarkerImportPlan, catalog: SourceCatalog, allow_reconcile: bool,
) -> MarkerImportPlan:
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
    can_reconcile = allow_reconcile and (original_times or calibration_times)
    if not can_reconcile and (not original_times or len(original_times) != len(calibration_times)):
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


def _reconciled_rows(
    plan: MarkerImportPlan, links: tuple[MarkerLink, ...],
) -> Iterator[dict[str, str]]:
    by_original = {link.original_index: link for link in links}
    linked_calibration = {link.calibration_index for link in links}
    for index, original in enumerate(plan.original.timestamps, 1):
        link = by_original.get(index)
        if link is None:
            reason = f"Retained Original marker #{index} has no linked Calibration marker."
            yield {
                "original_pick_utc": original, "pair_status": "unmatched", "pair_reason": reason,
                "requested_included": "false", "inclusion_reason": reason,
            }
            continue
        calibration = plan.calibration.timestamps[link.calibration_index - 1]
        lag = format_marker_lag(utc_ns(original) - utc_ns(calibration), signed=True)
        method = "Manually linked"
        if link.proposed_bound_ns is not None:
            bound = format_marker_lag(link.proposed_bound_ns)
            method = f"Proposed by mutual uniqueness within {bound} ms"
        yield {
            "original_pick_utc": original,
            "calibration_pick_utc": calibration,
            "pair_reason": (
                f"{method}. Retained Original #{index} and Calibration #{link.calibration_index} "
                f"(Original minus Calibration {lag} ms). Confirm the same strike for both receivers."
            ),
        }
    for index, calibration in enumerate(plan.calibration.timestamps, 1):
        if index not in linked_calibration:
            reason = f"Retained Calibration marker #{index} has no linked Original marker."
            yield {
                "calibration_pick_utc": calibration, "pair_status": "unmatched", "pair_reason": reason,
                "requested_included": "false", "inclusion_reason": reason,
            }


def write_marker_import_csv(
    plan: MarkerImportPlan, destination: Path | str, catalog: SourceCatalog, history: ReviewHistory,
    *, session_path: Path | str | None = None,
) -> Path:
    """Write a real paired CSV, leaving geometry and pairing decisions to review."""
    if _receiver_pair(catalog, history) != plan.receivers:
        raise MarkerImportError("The receiver assignments changed after marker validation. Open the files again")
    if plan.needs_reconciliation:
        raise MarkerImportError("Review the unequal marker lists before saving a picks CSV.")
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

    rows: Iterator[dict[str, str]]
    if plan.links is None:
        rows = (
            {"original_pick_utc": original, "calibration_pick_utc": calibration}
            for original, calibration in zip(plan.original.timestamps, plan.calibration.timestamps, strict=True)
        )
    else:
        rows = _reconciled_rows(plan, plan.links)
        original_count, calibration_count = plan.retained_counts
        original_omitted, calibration_omitted = plan.excluded_outside_window
        common["timing_note"] += (
            f" Shared recording window retained {original_count} Original and {calibration_count} Calibration "
            f"markers. Omitted outside the window: {original_omitted} Original and {calibration_omitted} Calibration. "
            f"Reconciliation left {original_count - plan.pair_count} Original and "
            f"{calibration_count - plan.pair_count} Calibration markers unmatched."
        )
        if plan.proposal_bounds_ns:
            bounds = ", ".join(format_marker_lag(bound) for bound in plan.proposal_bounds_ns)
            common["timing_note"] += f" Mutual-unique proposal bounds in ms: {bounds}."

    def write(file: IO[str]) -> None:
        writer = csv.DictWriter(file, fieldnames=PAIRED_CSV_FIELDS)
        writer.writeheader()
        for index, row in enumerate(rows, 1):
            writer.writerow(common | row | {"blow_id": f"B{index:02d}"})
        _check_marker_paths(destination, plan)

    _atomic_write(destination, catalog, history, write, session_path=session_path)
    return destination
