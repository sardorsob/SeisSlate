"""Independent classical hammer proposals on the original sample grids."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace
from importlib import import_module
from math import isfinite
from types import ModuleType
from typing import Protocol

import numpy as np
from obspy import Trace

from .review import Blow, Pick, Receiver, ReviewState, Role, add_blow, move_pick, set_pair_status
from .sources import SampleRef, SampleSpan, Segment, SourceCatalog


_MS = 1_000_000
_GUARD = 3000
_SUPPORT = 100
_SPACING = 1000
_WEAK_MIN_CONTRAST = 10
_DEFAULT_MIN_CONTRAST = 14


@dataclass(frozen=True)
class Suggestion:
    role: Role
    ref: SampleRef
    utc_ns: int
    trigger_ns: int
    status: str
    contrast: float
    tier: str = "default"
    supported: bool = False
    winner_ns: int | None = None


@dataclass(frozen=True)
class HammerScan:
    start_ns: int
    stop_ns: int
    original: tuple[Suggestion, ...]
    calibration: tuple[Suggestion, ...]
    weak: tuple[Suggestion, ...] = ()
    alternatives: tuple[Suggestion, ...] = ()


class _Proposal(Protocol):
    sample: int
    trigger: int
    status: str
    contrast: float


@dataclass(frozen=True)
class _Candidates:
    default: tuple[_Proposal, ...]
    alternatives: tuple[tuple[_Proposal, int], ...] = ()
    weak: tuple[_Proposal, ...] = ()


def _receivers(state: ReviewState) -> tuple[Receiver, Receiver]:
    pair = state.pinned_pair
    if pair is None:
        raise ValueError("Hammer suggestions require two assigned recordings.")
    return pair


def _check_masks(state: ReviewState, span: SampleSpan) -> None:
    if any(mask.segment_id == span.segment_id and mask.start < span.stop and span.start < mask.stop
           for mask in state.masks):
        raise ValueError("Choose a hammer window without masked samples.")


def _detect(picker: ModuleType, segment: Segment, span: SampleSpan, config, weak_config) -> _Candidates:
    trace = Trace(data=segment.data[span.start:span.stop].copy(), header={"sampling_rate": 1000})
    if config is None:
        return _Candidates(tuple(picker.pick(trace)))

    triggers = picker.triggers(trace, config)
    refined = [picker.refine(trace.data, trigger, config) for trigger in triggers]
    valid = [item for item in refined if item is not None]
    default = tuple(picker.suppress(valid, config))

    # Match the pinned suppression priority, including trigger order for ties.
    def priority(item: _Proposal) -> tuple[float, int]:
        return (-item.contrast, item.trigger)

    alternatives = {}
    retained_onsets = {item.sample for item in default if item.status == "onset"}
    for item in sorted(valid, key=priority):
        if item.status != "onset" or item.sample in retained_onsets or item.sample in alternatives:
            continue
        index = bisect_left(default, item.sample, key=lambda item: item.sample)
        neighbors = default[max(0, index - 1):index + 1]
        blockers = [winner for winner in neighbors if abs(winner.sample - item.sample) <= config.spacing_ms]
        winner = min(blockers, key=priority)
        alternatives[item.sample] = (item, winner.sample)

    weak = []
    last_sample = len(trace) - 1
    if last_sample >= 2 * _GUARD:
        for trigger, item in zip(triggers, refined, strict=True):
            if item is not None:
                continue
            extra = picker.refine(trace.data, trigger, weak_config)
            if (extra is not None and extra.status == "onset"
                    and _WEAK_MIN_CONTRAST <= extra.contrast < _DEFAULT_MIN_CONTRAST
                    and _GUARD <= extra.sample <= last_sample - _GUARD):
                weak.append(extra)
    return _Candidates(default, tuple(alternatives[sample] for sample in sorted(alternatives)), tuple(weak))


def _near(samples: tuple[int, ...], sample: int, distance: int) -> bool:
    index = bisect_left(samples, sample - distance)
    return index < len(samples) and samples[index] <= sample + distance


def _suggestions(
    picker: ModuleType, receiver: Receiver, segment: Segment, span: SampleSpan,
    candidates: _Candidates, opposite: _Candidates, weak_config,
) -> tuple[tuple[Suggestion, ...], tuple[Suggestion, ...], tuple[Suggestion, ...]]:
    own = tuple(sorted(item.sample for item in candidates.default))
    anchors = tuple(sorted(item.sample for item in opposite.default if item.status == "onset"))
    n_samples = span.stop - span.start

    def suggestion(item: _Proposal, tier: str = "default", winner: int | None = None) -> Suggestion:
        if any(type(i) is not int or not 0 <= i < n_samples for i in (item.sample, item.trigger)):
            raise ValueError("Hammer picker returned a sample outside the scan.")
        if (item.status not in ("onset", "edge", "flat_reference", "unresolved")
                or not isfinite(item.contrast) or item.contrast < 0):
            raise ValueError("Hammer picker returned a duplicate or invalid proposal.")
        sample = span.start + item.sample
        return Suggestion(
            receiver.role, segment.ref(sample), segment.time_ns(sample), segment.time_ns(span.start + item.trigger),
            item.status, item.contrast, tier, item.status == "onset" and _near(anchors, item.sample, _SUPPORT),
            segment.time_ns(span.start + winner) if winner is not None else None,
        )

    default = tuple(suggestion(item) for item in candidates.default)
    if len(set(own)) != len(own):
        raise ValueError("Hammer picker returned a duplicate or invalid proposal.")
    alternatives = tuple(suggestion(item, "alternative", winner) for item, winner in candidates.alternatives)
    weak: tuple[Suggestion, ...] = ()
    if candidates.weak:
        guarded = tuple(sample for sample in anchors if _GUARD <= sample <= n_samples - 1 - _GUARD)
        qualifying = [item for item in candidates.weak
                      if _near(guarded, item.sample, _SUPPORT) and not _near(own, item.sample, _SPACING)]
        weak = tuple(suggestion(item, "weak") for item in picker.suppress(qualifying, weak_config))
    return default, weak, alternatives


def scan_hammer(catalog: SourceCatalog, state: ReviewState, start_ns: int, stop_ns: int) -> HammerScan:
    """Scan a half-open UTC interval clipped to shared coverage, with no gap filling or resampling."""
    if type(start_ns) is not int or type(stop_ns) is not int or start_ns >= stop_ns:
        raise ValueError("Select an ordered hammer window in integer UTC nanoseconds.")
    receivers = _receivers(state)
    for receiver in receivers:
        segments = [s for s in catalog.segments
                    if (s.source_hash, s.channel) == (receiver.source_hash, receiver.channel)]
        if not segments:
            raise ValueError(f"The assigned {receiver.role} recording is missing.")
        start_ns = max(start_ns, min(s.start_ns for s in segments))
        stop_ns = min(stop_ns, max(s.stop_ns for s in segments))
    if start_ns >= stop_ns:
        raise ValueError("The two recordings have no shared coverage in this window.")
    if stop_ns - start_ns > 3600 * 1000 * _MS:
        raise ValueError("Choose a shared hammer window of at most 3600 seconds.")

    windows = []
    for receiver in receivers:
        spans = catalog.spans((receiver.channel,), start_ns, stop_ns, source_hash=receiver.source_hash)
        if len(spans) != 1:
            raise ValueError(f"Choose one continuous {receiver.role} segment without gaps or overlaps.")
        span, = spans
        segment = catalog.segment(span.segment_id)
        if segment.start_ns > start_ns or segment.stop_ns < stop_ns:
            raise ValueError(f"The {receiver.role} recording has a gap in this window.")
        if segment.period_ns != _MS:
            raise ValueError("Hammer suggestions require 1000 Hz recordings.")
        if span.stop - span.start <= 1000:
            raise ValueError("Choose a shared hammer window longer than 1000 samples.")
        _check_masks(state, span)
        if not np.isfinite(segment.data[span.start:span.stop]).all():
            raise ValueError("Hammer suggestions require finite samples.")
        windows.append((segment, span))
    (first, a), (second, b) = windows
    if first.time_ns(a.start) != second.time_ns(b.start):
        raise ValueError("The two 1000 Hz sample grids must be aligned.")
    try:
        picker = import_module("fluvial_seismology.scripts.processing.hammer_picker")
    except ImportError as error:
        raise ValueError(
            'Install fluvial-hammer-picker from the SeisSlate checkout with '
            'python -m pip install -e ".[desktop,hammer]" and restart SeisSlate.'
        ) from error
    enhanced = all(hasattr(picker, name) for name in ("Config", "triggers", "refine", "suppress"))
    config = picker.Config() if enhanced else None
    weak_config = replace(config, min_contrast=_WEAK_MIN_CONTRAST) if config is not None else None
    original = _detect(picker, first, a, config, weak_config)
    calibration = _detect(picker, second, b, config, weak_config)
    default_a, weak_a, alternatives_a = _suggestions(picker, receivers[0], first, a, original, calibration, weak_config)
    default_b, weak_b, alternatives_b = _suggestions(picker, receivers[1], second, b, calibration, original, weak_config)
    return HammerScan(start_ns, stop_ns, default_a, default_b, weak_a + weak_b, alternatives_a + alternatives_b)


def suggestion_difference(
    catalog: SourceCatalog, state: ReviewState, blow_id: str, proposal: Suggestion,
) -> tuple[int, str] | None:
    """Compare an onset against the current sample or an untouched off-grid import."""
    pair = state.pinned_pair
    if proposal.status != "onset" or pair is None:
        return None
    receiver = next((receiver for receiver in pair if receiver.role == proposal.role), None)
    if receiver is None or (proposal.ref.source_hash, proposal.ref.channel) != (receiver.source_hash, receiver.channel):
        return None
    blow = next((blow for blow in state.blows if blow.blow_id == blow_id), None)
    if blow is None:
        return None
    pick: Pick = getattr(blow, proposal.role)
    ref = pick.reviewed_ref
    if ref is not None:
        if (ref.source_hash, ref.channel) != (receiver.source_hash, receiver.channel) or state.is_masked(ref):
            return None
        try:
            return proposal.utc_ns - catalog.time_ns(ref), "current sample"
        except ValueError:
            return None
    if pick.original_ref is not None or pick.imported_ns is None:
        return None
    if any(decision.target == (blow_id, proposal.role) and decision.status == "unresolved"
           for decision in state.pick_decisions):
        return None
    lookup = catalog.lookup(receiver.channel, pick.imported_ns, source_hash=receiver.source_hash)
    if lookup.status != "off_grid" or any(state.is_masked(candidate) for candidate in lookup.candidates):
        return None
    return proposal.utc_ns - pick.imported_ns, "imported UTC (off grid)"


def use_suggestions(
    catalog: SourceCatalog, state: ReviewState, blow_id: str, *, new: bool,
    original: Suggestion | None = None, calibration: Suggestion | None = None,
) -> ReviewState:
    """Build an unconfirmed edit from explicit onset selections. The caller owns preview and Apply."""
    receivers = _receivers(state)
    if original is None and calibration is None:
        raise ValueError("Choose at least one suggested onset.")
    reason = "Classical hammer suggestion. Verify the picks and same-strike pairing."
    if new:
        state = add_blow(state, Blow(
            blow_id, Pick(None), Pick(None), None, None,
            included=False, reason=reason, pair_status="unmatched", pair_reason=reason,
        ))
    for receiver, choice in zip(receivers, (original, calibration), strict=True):
        if choice is None:
            continue
        ref = choice.ref
        segment = catalog.segment(ref)
        if (choice.role != receiver.role or choice.status != "onset" or segment.period_ns != _MS
                or (ref.channel, ref.source_hash) != (receiver.channel, receiver.source_hash)
                or type(choice.utc_ns) is not int or choice.utc_ns != segment.time_ns(ref.sample_index)
                or type(choice.trigger_ns) is not int or not isfinite(choice.contrast) or choice.contrast < 0):
            raise ValueError(f"Choose a valid {receiver.role} hammer onset from the assigned recording.")
        trigger = segment.lower_bound(choice.trigger_ns)
        if trigger == segment.npts or segment.time_ns(trigger) != choice.trigger_ns:
            raise ValueError("The suggested trigger is outside the recording or off its sample grid.")
        low, high = sorted((trigger, ref.sample_index))
        _check_masks(state, SampleSpan(segment.segment_id, low, high + 1))
        if any(getattr(blow, receiver.role).reviewed_ref == ref for blow in state.blows):
            raise ValueError(f"This {receiver.role} onset is already in use.")
        state = move_pick(state, catalog, blow_id, receiver.role, ref)
    blow = state.blow(blow_id)
    both = blow.original.reviewed_ref is not None and blow.calibration.reviewed_ref is not None
    return set_pair_status(state, blow_id, "ambiguous" if both else "unmatched", reason)
