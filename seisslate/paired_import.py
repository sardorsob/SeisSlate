"""Stage a role-pinned paired evidence CSV as a single review revision."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import replace
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import IO, cast

from .review import (
    PAIRED_CSV_SCHEMA_VERSION, Blow, BlowRowRef, PairedImport, PairStatus, Pick, Receiver, ReviewHistory,
    Revision, import_pick,
)
from .session import _atomic_write
from .sources import SourceCatalog, utc_ns


PAIRED_CSV_FIELDS = (
    "schema_version", "blow_id", "original_trace_id", "original_sha256", "original_pick_utc",
    "calibration_trace_id", "calibration_sha256", "calibration_pick_utc", "distance_original_m",
    "distance_calibration_m", "pair_status", "pair_reason", "requested_included", "inclusion_reason", "timing_note",
)
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_UTC_OFFSET = re.compile(r"(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])$")


def can_import_paired_csv(history: ReviewHistory) -> bool:
    return history.can_import_pair


def _check_receivers(catalog: SourceCatalog, receivers: tuple[Receiver, Receiver]) -> None:
    channels = {(segment.source_hash, segment.channel) for segment in catalog.segments}
    for receiver in receivers:
        if (receiver.source_hash, receiver.channel) not in channels:
            raise ValueError(f"The assigned {receiver.role} receiver is missing from the recording catalog")


def _pick(cells: dict[str, str], catalog: SourceCatalog, receiver: Receiver) -> Pick:
    role = receiver.role
    if (cells[f"{role}_trace_id"], cells[f"{role}_sha256"]) != (receiver.channel, receiver.source_hash):
        raise ValueError(f"The {role} trace ID and SHA-256 must match its assigned receiver")
    value = cells[f"{role}_pick_utc"]
    if value and not _UTC_OFFSET.search(value):
        raise ValueError(f"{role}_pick_utc needs an explicit UTC offset")
    try:
        time = utc_ns(value) if value else None
    except ValueError as error:
        raise ValueError(f"{role}_pick_utc: {error}") from error
    return import_pick(catalog, receiver.channel, time, source_hash=receiver.source_hash)


def _distance(value: str, field: str) -> float | None:
    if not value:
        return None
    distance = float(value) if _DECIMAL.fullmatch(value) else float("nan")
    if not isfinite(distance) or distance < 0:
        raise ValueError(f"{field} must be a finite nonnegative distance in metres or blank")
    return distance


def _blow(cells: dict[str, str], catalog: SourceCatalog, receivers: tuple[Receiver, Receiver]) -> Blow:
    pair_status = cells["pair_status"]
    if pair_status not in ("confirmed", "ambiguous", "unmatched"):
        raise ValueError("pair_status must be confirmed, ambiguous, or unmatched")
    if pair_status != "confirmed" and not cells["pair_reason"]:
        raise ValueError("pair_reason is required for ambiguous or unmatched pairs")
    requested = cells["requested_included"]
    if requested not in ("true", "false"):
        raise ValueError("requested_included must be true or false")
    if requested == "false" and not cells["inclusion_reason"]:
        raise ValueError("inclusion_reason is required for excluded rows")
    original, calibration = receivers
    return Blow(
        cells["blow_id"], _pick(cells, catalog, original), _pick(cells, catalog, calibration),
        _distance(cells["distance_original_m"], "distance_original_m"),
        _distance(cells["distance_calibration_m"], "distance_calibration_m"),
        included=requested == "true", reason=cells["inclusion_reason"],
        pair_status=cast(PairStatus, pair_status), pair_reason=cells["pair_reason"],
    )


def preview_paired_csv(path: Path | str, catalog: SourceCatalog, history: ReviewHistory) -> Revision:
    """Read and validate a single byte snapshot before staging an ordinary draft."""
    if not can_import_paired_csv(history):
        raise ValueError("Paired CSV import requires an untouched paired review with no draft or redo")
    state = history.current.state
    receivers = state.pinned_pair
    assert receivers is not None
    _check_receivers(catalog, receivers)
    path = Path(path)
    contents = path.read_bytes()
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        line = len(re.findall(rb"\r\n|\r|\n", error.object[:error.start])) + 1
        raise ValueError(f"Line {line}: expected a UTF-8 paired CSV") from error
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    blows = []
    refs: list[BlowRowRef] = []
    seen = set()
    timing_note = ""
    line = 1
    try:
        header = next(reader, [])
        if len(header) != len(PAIRED_CSV_FIELDS) or set(header) != set(PAIRED_CSV_FIELDS):
            raise ValueError("Expected exactly the paired CSV template columns")
        while True:
            line = reader.line_num + 1
            row = next(reader, None)
            if row is None:
                break
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Expected {len(header)} fields, found {len(row)}")
            if any("\0" in cell for cell in row):
                raise ValueError("CSV cells cannot contain null characters")
            cells = dict(zip(header, (cell.strip() for cell in row), strict=True))
            if cells["schema_version"] != str(PAIRED_CSV_SCHEMA_VERSION):
                raise ValueError(f"Unsupported paired CSV schema version. Expected {PAIRED_CSV_SCHEMA_VERSION}.")
            blow_id = cells["blow_id"]
            ref = BlowRowRef(blow_id, line)
            if blow_id in seen:
                raise ValueError("Blow IDs must be unique")
            if not refs:
                timing_note = cells["timing_note"]
            if cells["timing_note"] != timing_note:
                raise ValueError("timing_note must agree across all rows")
            blows.append(_blow(cells, catalog, receivers))
            refs.append(ref)
            seen.add(blow_id)
        if not refs:
            raise ValueError("Expected at least one paired evidence row")
    except (csv.Error, ValueError) as error:
        raise ValueError(f"Line {line}: {error}") from error
    provenance = PairedImport(
        path.name, sha256(contents).hexdigest(), PAIRED_CSV_SCHEMA_VERSION, timing_note, tuple(refs),
    )
    draft = replace(state, blows=tuple(blows), paired_import=provenance)
    return history.preview(draft, f"Import {len(blows)} paired CSV rows")


def write_paired_csv_template(
    path: Path | str, catalog: SourceCatalog, history: ReviewHistory, *, session_path: Path | str | None = None,
) -> None:
    """Write the CSV header and a starter row with both recording identities."""
    receivers = history.current.state.pinned_pair
    if receivers is None:
        raise ValueError("Open a paired review with two assigned recordings to create a paired CSV template")
    _check_receivers(catalog, receivers)

    def write(file: IO[str]) -> None:
        writer = csv.DictWriter(file, fieldnames=PAIRED_CSV_FIELDS)
        writer.writeheader()
        row = {"schema_version": str(PAIRED_CSV_SCHEMA_VERSION)}
        for receiver in receivers:
            row[f"{receiver.role}_trace_id"] = receiver.channel
            row[f"{receiver.role}_sha256"] = receiver.source_hash
        writer.writerow(row)

    _atomic_write(Path(path), catalog, history, write, session_path=session_path)
