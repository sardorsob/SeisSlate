"""Read-only comparison of default hammer proposals and current review marks."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .hammer import HammerScan, Suggestion
from .review import Pick, Receiver, ReviewState, Role
from .sources import SampleRef, SourceCatalog


_TOLERANCE_NS = 100_000_000


@dataclass(frozen=True)
class Comparison:
    role: Role
    utc_ns: int
    blow_id: str | None
    reference: str
    proposal: Suggestion | None
    delta_ns: int | None


def _sample_time(catalog: SourceCatalog, state: ReviewState, receiver: Receiver, ref: SampleRef) -> int | None:
    if (ref.source_hash, ref.channel) != (receiver.source_hash, receiver.channel) or state.is_masked(ref):
        return None
    try:
        return catalog.time_ns(ref)
    except ValueError:
        return None


def _mark(
    catalog: SourceCatalog, state: ReviewState, receiver: Receiver, pick: Pick, *, unresolved: bool,
) -> tuple[int, str] | None:
    if pick.reviewed_ref is not None:
        time = _sample_time(catalog, state, receiver, pick.reviewed_ref)
        return (time, "current sample") if time is not None else None
    if unresolved or pick.original_ref is not None or pick.imported_ns is None:
        return None
    lookup = catalog.lookup(receiver.channel, pick.imported_ns, source_hash=receiver.source_hash)
    if lookup.status != "off_grid" or any(state.is_masked(ref) for ref in lookup.candidates):
        return None
    return pick.imported_ns, "imported UTC (off grid)"


def _scores(marks: np.ndarray, proposals: np.ndarray, reward: int) -> np.ndarray:
    """Best ordered alignment for each prefix of proposals, with one rolling row."""
    scores = np.zeros(len(proposals) + 1, dtype=proposals.dtype)
    for time in marks:
        distance = np.abs(proposals - time)
        matched = np.where(distance <= _TOLERANCE_NS, scores[:-1] + (reward - distance), 0)
        scores[1:] = np.maximum(scores[1:], np.maximum.accumulate(matched))
    return scores


def _align(marks: np.ndarray, proposals: np.ndarray, reward: int) -> Iterator[tuple[int, int]]:
    """Split an overlapping block without retaining a matrix or enumerating its edges."""
    if not len(marks) or not len(proposals):
        return
    if len(marks) == len(proposals) and np.all(np.abs(marks - proposals) <= _TOLERANCE_NS):
        yield from enumerate(range(len(marks)))
        return
    if marks[0] == marks[-1]:
        distance = np.abs(proposals - marks[0])
        chosen = np.argsort(distance, kind="stable")[:len(marks)]
        yield from enumerate(int(index) for index in np.sort(chosen) if distance[index] <= _TOLERANCE_NS)
        return
    if proposals[0] == proposals[-1]:
        for proposal, mark in _align(proposals, marks, reward):
            yield mark, proposal
        return

    midpoint = len(marks) // 2
    split = int(np.argmax(
        _scores(marks[:midpoint], proposals, reward)
        + _scores(marks[midpoint:][::-1], proposals[::-1], reward)[::-1]
    ))
    yield from _align(marks[:midpoint], proposals[:split], reward)
    for mark, proposal in _align(marks[midpoint:], proposals[split:], reward):
        yield midpoint + mark, split + proposal


def _matches(mark_times: list[int], proposal_times: list[int]) -> Iterator[tuple[int, int]]:
    active = []
    for index, time in enumerate(mark_times):
        start = bisect_left(proposal_times, time - _TOLERANCE_NS)
        stop = bisect_right(proposal_times, time + _TOLERANCE_NS)
        if start < stop:
            active.append((index, start, stop))
    first = 0
    while first < len(active):
        mark, start, stop = active[first]
        end = first + 1
        # Disjoint proposal ranges are independent. Most detector windows contain one proposal.
        while end < len(active) and active[end][1] < stop:
            stop = active[end][2]
            end += 1
        if stop - start == 1:
            chosen = min(range(first, end), key=lambda i: abs(mark_times[active[i][0]] - proposal_times[start]))
            yield active[chosen][0], start
        else:
            # Sorted alignments are sufficient: uncrossing preserves the radius and cannot increase cost.
            origin = mark_times[mark]
            indices = [active[i][0] for i in range(first, end)]
            deltas = [time - origin for time in proposal_times[start:stop]]
            marks = [mark_times[i] - origin for i in indices]
            count = min(len(marks), len(deltas))
            reward = count * _TOLERANCE_NS + 1
            dtype = np.int64 if count * reward <= np.iinfo(np.int64).max else object
            for i, j in _align(np.asarray(marks, dtype=dtype), np.asarray(deltas, dtype=dtype), reward):
                yield indices[i], start + j
        first = end


def compare_hammer(catalog: SourceCatalog, state: ReviewState, scan: HammerScan) -> tuple[Comparison, ...]:
    """Compare each receiver's marks within the full half-open scan interval."""
    pair = state.pinned_pair or ()
    receivers = {receiver.role: receiver for receiver in pair}
    unresolved = {decision.target for decision in state.pick_decisions if decision.status == "unresolved"}
    rows = []
    defaults: tuple[tuple[Role, tuple[Suggestion, ...]], ...] = (
        ("original", scan.original), ("calibration", scan.calibration),
    )
    for role, choices in defaults:
        proposals = tuple(choice for choice in choices if choice.tier == "default")
        receiver = receivers.get(role)
        marks = []
        onsets = []
        if receiver is not None:
            for blow in state.blows:
                reference = _mark(catalog, state, receiver, getattr(blow, role),
                                  unresolved=(blow.blow_id, role) in unresolved)
                if reference is not None and scan.start_ns <= reference[0] < scan.stop_ns:
                    marks.append((reference[0], blow.blow_id, reference[1]))
            for index, proposal in enumerate(proposals):
                if (proposal.role == role and proposal.status == "onset" and type(proposal.utc_ns) is int
                        and scan.start_ns <= proposal.utc_ns < scan.stop_ns
                        and _sample_time(catalog, state, receiver, proposal.ref) == proposal.utc_ns):
                    onsets.append((proposal.utc_ns, index))
        marks.sort()
        onsets.sort()

        matches = {mark: onsets[onset][1] for mark, onset in _matches(
            [time for time, _, _ in marks], [time for time, _ in onsets],
        )}
        linked = set(matches.values())
        for index, (time, blow_id, reference_kind) in enumerate(marks):
            matched = proposals[matches[index]] if index in matches else None
            delta = matched.utc_ns - time if matched is not None else None
            rows.append(Comparison(role, time, blow_id, reference_kind, matched, delta))
        rows.extend(Comparison(role, p.utc_ns, None, "", p, None)
                    for index, p in enumerate(proposals) if index not in linked)

    return tuple(sorted(rows, key=lambda row: (row.utc_ns, row.role != "original", row.blow_id is None)))


def possible_clipping(samples: np.ndarray) -> bool:
    """Flag an interior, nonzero plateau of at least three samples at a local extremum."""
    if samples.ndim != 1 or len(samples) < 5:
        return False
    changes = np.flatnonzero(samples[1:] != samples[:-1]) + 1
    starts, stops = changes[:-1], changes[1:]
    long = stops - starts >= 3
    starts, stops = starts[long], stops[long]
    before, plateau, after = samples[starts - 1], samples[starts], samples[stops]
    extrema = ((plateau > before) & (plateau > after)) | ((plateau < before) & (plateau < after))
    return bool(np.any((plateau != 0) & np.isfinite(plateau) & extrema))
