"""Paired synthetic recovery on disjoint copies of raw sample support."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .continuous import Grid, NS
from .continuous_review import Inputs, Result, Selection

PROTOCOL = (
    "Recovery v1 · Unfiltered raw units. Earliest disjoint 2 s blocks, A wins ties. "
    "First second sets mean and population SD. Trigger in the next second "
    "at absolute deviation ≥5 SD from that mean. One unmodified sham per block. "
    "Lower noise ≤ pooled median reference SD, higher above. Positive impulse or "
    "triangle max(0, 1 − 8 × |sample offset| / Hz) at floor(Hz/2) in test second. "
    "Shared peaks 2, 4, 8 × median SD. Gains count new triggers among sham negatives. "
    "All conditions reuse support. Natural completeness, false triggers and review effort unknown."
)


@dataclass(frozen=True)
class Score:
    window: str
    noise: str
    shape: str
    peak: float
    trials: int
    eligible: int
    gains: int
    paired_hits: int

    @property
    def hits(self) -> int:
        return self.gains + self.paired_hits


@dataclass(frozen=True)
class Recovery:
    scale: float | None
    support_s: int
    sham_hits: int
    rows: tuple[Score, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class _Block:
    window: str
    sd: float
    deviation: np.ndarray
    sham: bool


def _blocks(choice: Selection, result: Result) -> tuple[list[_Block], list[str]]:
    rate = int(choice.rate)
    blocks: list[_Block] = []
    notes = []
    end = None
    for label, window in sorted(zip("AB", result.pair), key=lambda item: item[1].start_ns):
        raw = window.samples
        if raw is None or len(raw) != choice.seconds * rate or choice.seconds < 2:
            notes.append(f"{label} withheld · insufficient raw support")
            continue
        if not np.isfinite(raw).all():
            notes.append(f"{label} withheld · incomplete raw support ({window.status})")
            continue
        count = 0
        overlap = silent = 0
        for offset in range(0, choice.seconds - 1, 2):
            start = window.start_ns + offset * NS
            if end is not None and start < end:
                overlap += 1
                continue
            ref = raw[offset * rate:(offset + 1) * rate].astype(float)
            sd = float(ref.std())
            if sd == 0:
                silent += 1
                continue
            deviation = raw[(offset + 1) * rate:(offset + 2) * rate] - ref.mean()
            sham = bool(np.max(np.abs(deviation)) >= 5 * sd)
            blocks.append(_Block(label, sd, deviation, sham))
            count += 1
            end = start + 2 * NS
        notes.append(
            f"{label} · {count} blocks at even offsets (s), {overlap} overlap skips, "
            f"{silent} flat references, {choice.seconds % 2} s tail. {window.status}"
        )
    return blocks, notes


def recovery(inputs: Inputs, choice: Selection, result: Result) -> Recovery:
    if isinstance(inputs.source, Grid):
        return Recovery(None, 0, 0, (), ("Published grid · no raw samples",))
    if inputs.source.errors:
        return Recovery(None, 0, 0, (), ("Unresolved file errors",))
    if not 9 <= choice.rate <= 1_000_000 or int(choice.rate) != choice.rate:
        return Recovery(None, 0, 0, (), ("Requires a whole-number rate of 9–1,000,000 Hz",))

    first, second = result.pair
    conflicts = ("Multiple epochs", "Epoch boundary", "Rate mismatch", "Invalid epoch", "Invalid response")
    if first.epoch != second.epoch or any(w.status.startswith(conflicts) for w in result.pair):
        return Recovery(None, 0, 0, (), ("Withheld · incompatible response epochs or metadata",))
    try:
        with np.errstate(over="raise", invalid="raise"):
            blocks, notes = _blocks(choice, result)
            if not blocks:
                return Recovery(None, 0, 0, (), (*notes, "No eligible blocks"))
            if first.epoch is None:
                notes.append("Gain unverified · pooled raw amplitudes assume the same instrument settings.")
            return _score(blocks, notes, int(choice.rate))
    except FloatingPointError:
        return Recovery(None, 0, 0, (), ("Raw values outside numeric range",))


def _score(blocks: list[_Block], notes: list[str], rate: int) -> Recovery:
    scale = float(np.median([b.sd for b in blocks]))
    distance = np.abs(np.arange(rate) - rate // 2)
    shapes = {"Impulse": distance == 0, "Triangle": np.maximum(0., 1 - 8 * distance / rate)}
    rows = []
    groups: dict[tuple[str, str], list[_Block]] = {}
    for block in blocks:
        noise = "Lower" if block.sd <= scale else "Higher"
        groups.setdefault((block.window, noise), []).append(block)
    for (label, noise), group in groups.items():
        eligible = sum(not b.sham for b in group)
        for shape, template in shapes.items():
            for factor in (2, 4, 8):
                peak = factor * scale
                signal = template * peak
                gains = paired = 0
                for block in group:
                    hit = np.max(np.abs(block.deviation + signal)) >= 5 * block.sd
                    if hit and block.sham:
                        paired += 1
                    elif hit:
                        gains += 1
                rows.append(Score(label, noise, shape, peak, len(group),
                                  eligible, gains, paired))
    return Recovery(scale, 2 * len(blocks), sum(b.sham for b in blocks),
                    tuple(rows), tuple(notes))
