"""Sensitivity of imported candidate spectra and paired correlation curves."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import math

import numpy as np

from .continuous import NS, utc
from .continuous_review import Selection, Window
from .session import _csv_text

FIELDS = "kind channel partner start_utc stop_utc method unit name band x observed value".split()


@dataclass(frozen=True)
class Change:
    name: str
    omitted: str | None
    count: int
    score: float | None
    change: float | None
    reason: str = ""


@dataclass(frozen=True)
class Report:
    digest: str
    rows: tuple[Change, ...]
    summary: str


def _identity(choice: Selection, window: Window) -> tuple[str, str, str]:
    if window.start_ns not in (choice.a, choice.b):
        raise ValueError("Select A or B")
    if _csv_text(choice.channel) != choice.channel or (choice.channel and not choice.channel.isprintable()):
        raise ValueError("Unsafe channel identifier")
    return (choice.channel or "published-grid", utc(window.start_ns),
            utc(window.start_ns + choice.seconds * NS))


def _observations(choice: Selection, window: Window) -> tuple[str, str, dict[float, float]]:
    raw = window.samples is not None
    selected = choice.band_mask(window.frequency) if raw or choice.high else window.frequency > 0
    if selected.sum() > 10_000:
        raise ValueError("Select at most 10,000 frequency bins")
    db = window.db[selected]
    if len(db) < 2 or not db.size:
        raise ValueError("Need at least two frequency bins")
    if np.isnan(db).any() or np.isposinf(db).any() or (not raw and np.isneginf(db).any()):
        raise ValueError("Incomplete spectrum")
    # Subtract the maximum before converting to linear power to avoid overflow.
    top = db.max(axis=1)
    if not np.isfinite(top).all():
        raise ValueError("Zero power in a selected bin")
    values = top + 10 * np.log10(np.mean(10 ** ((db - top[:, None]) / 10), axis=1))
    unit = "dB raw²/Hz" if raw else "published dB"
    method = "Hann 2s hop 1s linear mean" if raw else "published grid linear mean"
    return method, unit, dict(zip(window.frequency[selected].tolist(), values.tolist()))


def template(choice: Selection, window: Window, kind: str) -> str:
    channel, start, stop = _identity(choice, window)
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(FIELDS)
    if kind == "model":
        method, unit, observations = _observations(choice, window)
        for name, bias in (("illustrative +1", 1), ("illustrative −2", -2)):
            for i, (hz, value) in enumerate(observations.items()):
                band = "lower" if i < len(observations) // 2 else "upper"
                writer.writerow((kind, channel, "", start, stop, method, unit, name,
                                 band, hz, value, value + bias))
    elif kind == "stack":
        for name, contrast in (("illustrative one", .6), ("illustrative two", -.2)):
            for lag in (-1, -.5, .5, 1):
                writer.writerow((kind, channel, "example-partner", start, stop, "illustrative",
                                 "correlation", name, "", lag, "", contrast if lag > 0 else 0))
    else:
        raise ValueError("Choose model or stack")
    return stream.getvalue()


def _models(records: list[dict[str, str]], choice: Selection, window: Window) -> list[Change]:
    method, unit, observed = _observations(choice, window)
    errors: dict[str, dict[float, float]] = {}
    bands: dict[float, str] = {}
    for row in records:
        if row["method"] != method or row["unit"] != unit or row["partner"]:
            raise ValueError("Method, unit or channel mismatch")
        x = float(row["x"])
        value = float(row["value"])
        if x not in observed or not math.isclose(float(row["observed"]), observed[x], abs_tol=1e-6,
                                                  rel_tol=0):
            raise ValueError("Observed dB or frequency mismatch")
        if not math.isfinite(value) or not row["band"] or bands.setdefault(x, row["band"]) != row["band"]:
            raise ValueError("Nonfinite prediction or conflicting bands")
        model = errors.setdefault(row["name"], {})
        if x in model:
            raise ValueError("Duplicate frequency")
        model[x] = (value - observed[x]) ** 2
    if len(set(bands.values())) > 64:
        raise ValueError("Use at most 64 bands")
    if len(errors) < 2 or len(set(bands.values())) < 2:
        raise ValueError("Need two models and two bands")
    rows = []
    for name, residual in errors.items():
        if residual.keys() != observed.keys():
            raise ValueError("Models need all frequency bins")
        baseline = math.sqrt(math.fsum(residual.values()) / len(residual))
        rows.append(Change(name, None, len(residual), baseline, 0.))
        for band in sorted(set(bands.values())):
            keep = [e for x, e in residual.items() if bands[x] != band]
            score = math.sqrt(math.fsum(keep) / len(keep))
            rows.append(Change(name, band, len(keep), score, score - baseline))
    return rows


def _stack(records: list[dict[str, str]], duration: int) -> list[Change]:
    curves: dict[str, dict[float, float]] = {}
    for row in records:
        if row["unit"] != "correlation" or row["observed"] or row["band"]:
            raise ValueError("Use correlation units and empty observed and band fields")
        if not row["partner"] or row["partner"] == row["channel"]:
            raise ValueError("Need a distinct partner channel")
        lag, value = float(row["x"]), float(row["value"])
        if not math.isfinite(lag) or lag == 0 or not -1 <= value <= 1:
            raise ValueError("Need nonzero finite lags and coefficients from −1 to 1")
        if abs(lag) >= duration:
            raise ValueError("Each lag must be shorter than the selected window")
        curve = curves.setdefault(row["name"], {})
        if lag in curve:
            raise ValueError("Duplicate member lag")
        curve[lag] = value
    if len(curves) < 2:
        raise ValueError("Need at least two stack members")
    support = next(iter(curves.values())).keys()
    if any(-lag not in support for lag in support):
        raise ValueError("Unpaired lag")
    lags = sorted(t for t in support if t > 0)
    contrasts = {}
    for name, curve in curves.items():
        if curve.keys() != support:
            raise ValueError("Members need identical paired lags")
        contrasts[name] = math.fsum(curve[t] - curve[-t] for t in lags) / len(lags)
    baseline = math.fsum(contrasts.values()) / len(curves)
    rows = [Change("Stack", None, len(curves), baseline, 0.)]
    for omitted in curves:
        keep = [score for name, score in contrasts.items() if name != omitted]
        score = math.fsum(keep) / len(keep)
        rows.append(Change("Stack", omitted, len(keep), score, score - baseline))
    return rows


def influence(payload: bytes, choice: Selection, window: Window, kind: str = "") -> Report:
    digest = sha256(payload).hexdigest()
    context = f"Imported CSV SHA256 {digest}"
    records: list[dict[str, str]] = []
    try:
        if len(payload) > 8_000_000:
            raise ValueError("CSV exceeds 8 MB")
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")), strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError("Use the exact template header")
        channel, start, stop = _identity(choice, window)
        for line, row in enumerate(reader, 2):
            if line > 100_001:
                raise ValueError("Use at most 100,000 rows")
            if None in row or any(v is None or len(v) > 80 or v.strip() != v or
                                  (v and not v.isprintable()) for v in row.values()):
                raise ValueError(f"Malformed fields on row {line}")
            if (row["channel"], row["start_utc"], row["stop_utc"]) != (channel, start, stop):
                raise ValueError(f"Channel or UTC mismatch on row {line}")
            fields = ("kind", "method", "unit", "partner")
            if not row["name"] or not row["method"] or (
                records and any(row[k] != records[0][k] for k in fields)
            ):
                raise ValueError(f"Missing name, method or mixed inputs on row {line}")
            records.append(row)
        if not records:
            raise ValueError("Empty input")
        first = records[0]
        if first["kind"] not in {"model", "stack"}:
            raise ValueError("Choose model or stack")
        if kind and kind != first["kind"]:
            raise ValueError(f"Select {first['kind']} or load a matching file")
        if len({row["name"] for row in records}) > 64:
            raise ValueError("Use at most 64 models or members")
        context += f" · {channel} {start} to {stop} · {first['method']} · {first['unit']}"
        if any("illustrative" in row["name"].lower() for row in records):
            context += " · Includes illustrative controls"
        if first["kind"] == "model":
            rows = _models(records, choice, window)
            if choice.high:
                context += f" · {choice.low}–{choice.high} Hz inclusive"
            else:
                context += " · All positive bins"
            context += (" · Model RMSE in dB over equal Hz bins. Omit one band. "
                        "Observed dB from the linear mean across frames. Calibration unverified.")
        else:
            rows = _stack(records, choice.seconds)
            context += (f" → {first['partner']} · {len(records) // (2 * rows[0].count)} lag pairs. "
                        "Mean C(+t) − C(−t) over paired seconds and members. Omit one member. "
                        "Pair and method supplied by analyst. No velocity estimate.")
        return Report(digest, tuple(rows), context + " Change = retained score minus full score.")
    except (ValueError, csv.Error, OverflowError) as exc:
        reason = str(exc) if len(str(exc)) <= 160 else "Invalid numeric or text field"
        names = dict.fromkeys(row["name"] for row in records if row["name"])
        held = tuple(Change(name, None, 0, None, None, reason) for name in names) if len(names) <= 64 else ()
        if not held:
            held = (Change("Withheld", None, 0, None, None, reason),)
        return Report(digest, held, context + " · Entire comparison withheld")
