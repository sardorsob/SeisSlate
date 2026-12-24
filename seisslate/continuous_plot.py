"""Two UTC excerpts on shared elapsed-time, amplitude and spectral scales."""

from __future__ import annotations

from textwrap import shorten
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .continuous import NS, utc

if TYPE_CHECKING:
    from .continuous_review import Window


def _waveform(samples: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Keep the time-ordered extrema of each bin and breaks across missing samples."""
    if len(samples) <= 4000:
        return np.arange(len(samples)) / rate, samples
    width = (len(samples) + 1499) // 1500
    padded = np.pad(np.asarray(samples, dtype=float), (0, -len(samples) % width), constant_values=np.nan)
    blocks = padded.reshape(-1, width)
    valid = np.isfinite(blocks)
    low = np.where(valid, blocks, np.inf).argmin(axis=1)
    high = np.where(valid, blocks, -np.inf).argmax(axis=1)
    base = np.arange(len(blocks)) * width
    indices = np.unique(np.concatenate((base + low, base + high, [len(samples) - 1])))
    indices = indices[indices < len(samples)]
    # Keep the first missing sample between each pair of consecutive extrema.
    # A single bin may contain several finite segments separated by gaps.
    missing = np.flatnonzero(~valid.ravel()[:len(samples)])
    if missing.size:
        intervals = indices.searchsorted(missing)
        first = np.r_[True, intervals[1:] != intervals[:-1]]
        indices = np.union1d(indices, missing[first])
    return indices / rate, samples[indices]


def _observations(ax: Axes, window: Window, series: str) -> None:
    rows = window.observations
    if not rows:
        ax.set_title("No observations", loc="left", fontsize=9)
        return
    methods = ", ".join(dict.fromkeys(row.method for row in rows))
    missing = sum(row.value is None for row in rows)
    suffix = f"   × {missing} missing" if missing else ""
    label = shorten(f"{series} · {methods}", width=48, placeholder="…")
    ax.set_title(label + suffix, loc="left", fontsize=9, parse_math=False)
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.grid(axis="y", color="#e2e7eb")
    points, intervals = [], []
    for row in rows:
        first = (row.start_ns - window.start_ns) / NS
        last = (row.end_ns - window.start_ns) / NS if row.end_ns is not None else first
        if row.value is None:
            if row.end_ns is None:
                ax.axvline(first, color="#9e3a1c", ls=":", lw=1.5)
            else:
                ax.axvspan(first, last, facecolor="#f7e9e4", hatch="//", edgecolor="#9e3a1c")
        elif row.end_ns is None:
            points.append((first, row.value))
        else:
            intervals.append((row.value, first, last))
    if points:
        ax.plot(*zip(*points), ls="none", marker="o", ms=4, color="#166477")
    if intervals:
        ax.hlines(*zip(*intervals), color="#166477", linewidth=3)
    ax.margins(y=0.2)


def draw(figure: Figure, pair: tuple[Window, Window], seconds: int,
         low: float, high: float, series: str) -> None:
    raw = pair[0].samples is not None
    heights = ([1.1] if raw else []) + [2.6] + ([1.2] if series else [])
    axes = figure.subplots(len(heights), 2, sharex=True, sharey="row", squeeze=False,
                           height_ratios=heights)
    limits = []
    for window in pair:
        finite = np.isfinite(window.db)
        if finite.any():
            limits.append((window.db.min(where=finite, initial=np.inf),
                           window.db.max(where=finite, initial=-np.inf)))
    vmin = min((lo for lo, _ in limits), default=0)
    vmax = max((hi for _, hi in limits), default=1)
    if vmin == vmax:
        vmin, vmax = vmin - 1, vmax + 1
    spectral = axes[int(raw)]
    for column, window in enumerate(pair):
        title = f"{'AB'[column]}   {utc(window.start_ns)}"
        axes[0, column].set_title(title, loc="left", weight="bold", fontsize=10)
        if window.samples is not None:
            wave = axes[0, column]
            wave.plot(*_waveform(window.samples, window.rate), color="#1e527a", lw=0.8)
            wave.yaxis.set_major_locator(MaxNLocator(3))
        ax = spectral[column]
        half = window.step / 2
        freq = window.frequency
        half_bin = (freq[1] - freq[0]) / 2
        bounds = (window.centers[0] - half, window.centers[-1] + half,
                  freq[0] - half_bin, freq[-1] + half_bin)
        # Zero linear power is -inf in dB. Keep it at the bottom of the common
        # display range while leaving missing measurements transparent.
        values = np.where(np.isneginf(window.db), vmin, window.db)
        image = ax.imshow(np.ma.masked_invalid(values), origin="lower", interpolation="nearest",
                          aspect="auto", extent=bounds, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_ylim(max(0, bounds[2]), bounds[3])
        if raw:
            for edge in (low, high):
                ax.axhline(edge, color="white", ls="--", lw=1)
        if series:
            _observations(axes[-1, column], window, series)
        axes[-1, column].set_xlabel("Elapsed time (s)")
    axes[0, 0].set_xlim(0, seconds)
    if raw:
        axes[0, 0].set_ylabel("Raw")
    if series:
        unit = next((row.unit for w in pair for row in w.observations), "")
        axes[-1, 0].set_ylabel(unit, parse_math=False)
    spectral[0].set_ylabel("Frequency (Hz)")
    bar = figure.colorbar(image, ax=spectral.tolist(), pad=0.02, aspect=18)
    bar.set_label("dB re 1 raw²/Hz" if raw else "Published dB")
    for ax in axes.flat:
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
