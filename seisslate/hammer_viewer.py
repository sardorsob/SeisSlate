"""Inspect receiver-local hammer comparisons on the original recordings."""

from __future__ import annotations

from typing import Literal

import numpy as np
from PyQt5 import QtCore as qc, QtWidgets as qw
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .hammer import HammerScan, Suggestion
from .hammer_compare import Comparison, possible_clipping
from .marker_import import format_marker_lag
from .raw_view import _utc
from .review import ReviewState
from .sources import SourceCatalog, utc_ns


_MS = 1_000_000
_FILTERS = (
    ("All results", "all"), ("Matched marks", "matches"), ("Missed marks", "misses"),
    ("Matches over 30 ms", "over30"), ("Unmatched onsets", "unmatched"),
    ("Opposite-receiver support", "supported"), ("Weak candidates", "weak"),
    ("Suppressed alternatives", "alternatives"),
)
_MARKERS: dict[str, tuple[str, str, Literal["-", "--", ":", "-."]]] = {
    "mark": ("Reference", "#00578d", "-"),
    "default": ("Default onset", "#a34000", "--"),
    "weak": ("Weak candidate", "#218766", ":"),
    "alternative": ("Alternative", "#565057", "-."),
}


def _matches_mode(row: Comparison, mode: str) -> bool:
    proposal = row.proposal
    if mode == "all":
        return True
    if mode == "matches":
        return bool(row.reference) and proposal is not None
    if mode == "misses":
        return bool(row.reference) and proposal is None
    if mode == "over30":
        return row.delta_ns is not None and abs(row.delta_ns) > 30 * _MS
    if mode == "unmatched":
        return not row.reference and proposal is not None and proposal.status == "onset" and proposal.tier == "default"
    if mode == "supported":
        return proposal is not None and proposal.supported
    return proposal is not None and proposal.tier == ("alternative" if mode == "alternatives" else mode)


def _status(row: Comparison, rejected: frozenset[Suggestion]) -> str:
    proposal = row.proposal
    if proposal in rejected:
        return "Rejected match"
    if row.reference:
        return "Matched mark" if proposal is not None else "Missed mark"
    if proposal is None:
        return "No candidate"
    if proposal.status != "onset":
        return f"{proposal.status.replace('_', ' ').capitalize()} trigger"
    labels = {"default": "Unmatched onset", "weak": "Weak candidate", "alternative": "Suppressed alternative"}
    return labels[proposal.tier]


def _signed_ms(delta_ns: int) -> str:
    sign = "+" if delta_ns > 0 else "−" if delta_ns < 0 else ""
    return f"{sign}{format_marker_lag(abs(delta_ns))} ms"


def _short_utc(timestamp: str) -> str:
    return timestamp[11:23] if timestamp[10:11] == "T" else timestamp


class HammerComparisonDialog(qw.QDialog):
    """Review a frozen scan without changing the target or pairing receivers."""

    def __init__(
        self, catalog: SourceCatalog, state: ReviewState, scan: HammerScan,
        comparisons: tuple[Comparison, ...], rejected: frozenset[Suggestion], parent: qw.QWidget,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare hammer picks")
        self.setModal(True)
        screen = self.screen()
        if screen is not None:
            available = screen.availableGeometry()
            self.resize(min(1120, available.width() - 24), min(690, available.height() - 60))
        self.catalog = catalog
        self.state = state
        self.scan = scan
        self.comparisons = comparisons
        self.candidates = tuple(
            proposal for proposal in (*scan.original, *scan.calibration, *scan.weak, *scan.alternatives)
            if proposal not in rejected
        )
        additional = (
            Comparison(proposal.role, proposal.utc_ns, None, "", proposal, None)
            for proposal in (*scan.weak, *scan.alternatives)
        )
        self.rows = sorted(
            (row for row in (*comparisons, *additional) if row.reference or row.proposal not in rejected),
            key=lambda row: (row.utc_ns, row.role),
        )
        self.rejected_proposals = rejected
        self.visible_rows: list[Comparison] = []
        self.selected_proposal: Suggestion | None = None

        layout = qw.QVBoxLayout(self)
        controls = qw.QHBoxLayout()
        layout.addLayout(controls)
        self.mode = qw.QComboBox()
        self.mode.setAccessibleName("Result filter")
        for label, mode in _FILTERS:
            self.mode.addItem(label, mode)
        controls.addWidget(self.mode)
        self.receiver = qw.QComboBox()
        self.receiver.setAccessibleName("Receiver filter")
        for label, role in (("Both receivers", "all"), ("Original", "original"), ("Calibration", "calibration")):
            self.receiver.addItem(label, role)
        controls.addWidget(self.receiver)
        self.search = qw.QLineEdit()
        self.search.setAccessibleName("Find UTC")
        self.search.setPlaceholderText("Find UTC (date or time)")
        self.search.setClearButtonEnabled(True)
        controls.addWidget(self.search, 1)
        self.zoom = qw.QComboBox()
        self.zoom.setAccessibleName("Time span on both waveforms")
        for half_ms in (400, 160, 40, 10):
            self.zoom.addItem(f"±{half_ms} ms", half_ms)
        controls.addWidget(self.zoom)

        views = qw.QSplitter(qc.Qt.Orientation.Horizontal)
        views.setChildrenCollapsible(False)
        layout.addWidget(views, 1)
        self.table = qw.QTableWidget(0, 5)
        self.table.setAccessibleName("Hammer comparison results")
        self.table.setHorizontalHeaderLabels(("Result", "Receiver", "UTC time", "Blow", "Reference / offset"))
        self.table.setSelectionBehavior(qw.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qw.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(qw.QAbstractItemView.NoEditTriggers)
        vertical = self.table.verticalHeader()
        horizontal = self.table.horizontalHeader()
        assert vertical is not None and horizontal is not None
        vertical.hide()
        horizontal.setSectionResizeMode(qw.QHeaderView.ResizeToContents)
        horizontal.moveSection(horizontal.visualIndex(2), 0)
        horizontal.moveSection(horizontal.visualIndex(1), 1)
        views.addWidget(self.table)

        panel = qw.QWidget()
        plot_layout = qw.QVBoxLayout(panel)
        plot_layout.setContentsMargins(4, 0, 0, 0)
        self.detail = qw.QLabel()
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(qc.Qt.TextFormat.PlainText)
        self.detail.setTextInteractionFlags(qc.Qt.TextInteractionFlag.TextSelectableByMouse)
        plot_layout.addWidget(self.detail)
        figure = Figure(figsize=(7, 4), layout="constrained")
        self.canvas = FigureCanvasQTAgg(figure)
        self.canvas.setAccessibleName("Stacked raw waveforms on a shared relative millisecond axis")
        self.canvas.setMinimumSize(420, 260)
        first = figure.add_subplot(211)
        self.axes = (first, figure.add_subplot(212, sharex=first))
        figure.legend(handles=[
            Line2D([0], [0], color=color, linestyle=style, label=label)
            for label, color, style in _MARKERS.values()
        ], loc="outside lower center", ncols=2, fontsize=10, frameon=False)
        plot_layout.addWidget(self.canvas, 1)
        self.note = qw.QLabel()
        self.note.setWordWrap(True)
        plot_layout.addWidget(self.note)
        views.addWidget(panel)
        views.setStretchFactor(0, 1)
        views.setStretchFactor(1, 2)
        views.setSizes([455, 650])

        actions = qw.QHBoxLayout()
        layout.addLayout(actions)
        self.count = qw.QLabel()
        actions.addWidget(self.count)
        self.target = qw.QLabel()
        self.target.setTextFormat(qc.Qt.TextFormat.PlainText)
        self.target.setWordWrap(True)
        actions.addWidget(self.target, 1)
        self.choose = qw.QPushButton("Check onset in suggestions")
        self.choose.setAutoDefault(False)
        actions.addWidget(self.choose)
        close = qw.QPushButton("Close")
        close.setAutoDefault(False)
        actions.addWidget(close)
        close.clicked.connect(self.reject)
        self.choose.clicked.connect(self._choose)
        self.mode.currentIndexChanged.connect(self._filter)
        self.receiver.currentIndexChanged.connect(self._filter)
        self.search.textChanged.connect(self._filter)
        self.zoom.currentIndexChanged.connect(self._inspect)
        self.table.currentCellChanged.connect(self._inspect)
        self._filter()

    def set_target(self, blow_id: str | None) -> None:
        update = f". Selected update target is {blow_id}." if blow_id else ". No blow selected for update."
        self.target.setText(f"Checking returns one onset to the suggestions dock{update}")

    def _filter(self, *_: object) -> None:
        selected = self._selected_row()
        role = self.receiver.currentData()
        mode = self.mode.currentData()
        query = self.search.text().strip()
        try:
            timestamp = utc_ns(query)
        except ValueError:
            timestamp = None
        query = query.upper().replace(" UTC", "Z").replace(" ", "T")

        def contains_utc(row: Comparison) -> bool:
            times = (row.utc_ns,) if row.proposal is None else (row.utc_ns, row.proposal.utc_ns)
            return any(t == timestamp or query in _utc(t).upper() for t in times)

        self.visible_rows = [
            row for row in self.rows
            if (role == "all" or row.role == role) and _matches_mode(row, mode) and contains_utc(row)
        ]
        with qc.QSignalBlocker(self.table):
            self.table.clearContents()
            self.table.setRowCount(len(self.visible_rows))
            for index, row in enumerate(self.visible_rows):
                detail = row.reference
                if row.delta_ns is not None:
                    detail = f"{_signed_ms(row.delta_ns)} · {detail}"
                utc = _utc(row.utc_ns)
                values = (_status(row, self.rejected_proposals), row.role.capitalize(), _short_utc(utc),
                          row.blow_id or "—", detail or "—")
                for column, value in enumerate(values):
                    cell = qw.QTableWidgetItem(value)
                    if column == 2:
                        cell.setToolTip(utc)
                    self.table.setItem(index, column, cell)
            if self.visible_rows:
                index = self.visible_rows.index(selected) if selected in self.visible_rows else 0
                self.table.setCurrentCell(index, 2)
        self.count.setText(f"{len(self.visible_rows)} of {len(self.rows)} results")
        self._inspect()

    def _selected_row(self) -> Comparison | None:
        index = self.table.currentRow()
        return self.visible_rows[index] if 0 <= index < len(self.visible_rows) else None

    def _choose(self) -> None:
        row = self._selected_row()
        proposal = row.proposal if row is not None else None
        if proposal is not None and proposal in self.candidates and proposal.status == "onset":
            self.selected_proposal = proposal
            self.accept()

    def _inspect(self, *_: object) -> None:
        row = self._selected_row()
        proposal = row.proposal if row is not None else None
        self.choose.setEnabled(proposal is not None and proposal.status == "onset" and proposal in self.candidates)
        self.canvas.setVisible(row is not None)
        self.note.setVisible(row is not None)
        if row is None:
            self.detail.setText("No results for these filters.")
            return

        head = f"{row.role.capitalize()} · {_status(row, self.rejected_proposals)}"
        if row.blow_id is not None:
            head += f" · Mark {row.blow_id}"
        summary = [head, _utc(row.utc_ns)]
        if row.reference:
            summary.append(row.reference[0].upper() + row.reference[1:])
        if proposal is not None:
            if proposal.status == "onset":
                if proposal.utc_ns != row.utc_ns:
                    summary.append(f"Onset {_utc(proposal.utc_ns)}")
                summary.append(f"Contrast {proposal.contrast:.6g}")
            if proposal.winner_ns is not None:
                summary.append(f"Retained result {_utc(proposal.winner_ns)}")
            if proposal.supported:
                summary.append("Opposite-receiver timing support")
        if row.delta_ns is not None:
            summary.append(f"Onset minus mark {_signed_ms(row.delta_ns)}")
        half_ms = self.zoom.currentData()
        if row.reference and proposal is None:
            nearby = self._nearby_onsets(row, half_ms)
            summary.extend(nearby or ["No same-receiver onsets within ±500 ms"])
        elif proposal is not None and proposal.tier in ("weak", "alternative"):
            nearest = min(
                (mark for mark in self.comparisons if mark.reference and mark.role == row.role
                 and abs(mark.utc_ns - row.utc_ns) <= 500 * _MS),
                key=lambda mark: abs(mark.utc_ns - row.utc_ns), default=None,
            )
            if nearest is not None:
                delta = nearest.utc_ns - row.utc_ns
                hint = " (outside zoom)" if abs(delta) > half_ms * _MS else ""
                summary.append(f"Nearest mark {nearest.blow_id} {_signed_ms(delta)} from onset{hint}")
        self.detail.setText(" · ".join(summary))
        self._plot(row)

    def _nearby_onsets(self, row: Comparison, half_ms: int) -> list[str]:
        near = [p for p in self.candidates if p.role == row.role and p.status == "onset"
                and abs(p.utc_ns - row.utc_ns) <= 500 * _MS]
        details = []
        tiers = (("default", "Default onset"), ("weak", "Weak candidate"), ("alternative", "Suppressed alternative"))
        for tier, name in tiers:
            closest = min((p for p in near if p.tier == tier),
                          key=lambda p: (abs(p.utc_ns - row.utc_ns), p.utc_ns), default=None)
            if closest is not None:
                delta = closest.utc_ns - row.utc_ns
                hint = " (outside zoom)" if abs(delta) > half_ms * _MS else ""
                details.append(f"{name} {_signed_ms(delta)}{hint}")
        return details

    def _plot(self, row: Comparison) -> None:
        pair = self.state.pinned_pair
        assert pair is not None
        half_ms = self.zoom.currentData()
        first_ns = max(self.scan.start_ns, row.utc_ns - half_ms * _MS)
        stop_ns = min(self.scan.stop_ns, row.utc_ns + half_ms * _MS + 1)
        ticks = [-half_ms, -(half_ms // 2), 0, half_ms // 2, half_ms]
        clipped = []
        for axis, receiver in zip(self.axes, pair, strict=True):
            axis.clear()
            channel = receiver.channel
            peak = 0.0
            has_samples = False
            spans = self.catalog.spans((channel,), first_ns, stop_ns, source_hash=receiver.source_hash)
            for span in spans:
                segment = self.catalog.segment(span.segment_id)
                samples = segment.data[span.start:span.stop]
                offsets = np.array([segment.time_ns(i) - row.utc_ns for i in range(span.start, span.stop)]) / _MS
                masks = [mask for mask in self.state.masks if mask.segment_id == span.segment_id
                         and mask.start < span.stop and span.start < mask.stop]
                if masks:
                    samples = samples.astype(float, copy=True)
                    for mask in masks:
                        samples[max(0, mask.start - span.start):mask.stop - span.start] = np.nan
                finite = np.isfinite(samples)
                if finite.any():
                    has_samples = True
                    peak = max(peak, float(np.max(np.abs(samples[finite].astype(float, copy=False)))))
                    axis.plot(offsets, np.where(finite, samples, np.nan), color="#293d49", linewidth=1)
                    if finite.all() and possible_clipping(samples):
                        clipped.append(receiver.role.capitalize())
            if not has_samples:
                axis.text(.5, .5, "No unmasked raw samples in this span", transform=axis.transAxes,
                          ha="center", va="center", color="#525866")
            markers = [
                (mark.utc_ns, "mark") for mark in self.comparisons
                if mark.role == receiver.role and mark.reference and first_ns <= mark.utc_ns < stop_ns
            ]
            markers.extend(
                (p.utc_ns, p.tier) for p in self.candidates
                if p.role == receiver.role and p.status == "onset" and first_ns <= p.utc_ns < stop_ns
            )
            for timestamp, tier in markers:
                _, color, style = _MARKERS[tier]
                axis.axvline((timestamp - row.utc_ns) / _MS, color=color, linestyle=style, linewidth=1.7)
            height = peak * 1.08 if peak else 1.0
            axis.set_ylim(-height, height)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.set_ylabel("Native units")
            axis.set_title(f"{receiver.role.capitalize()} · {channel}", loc="left")
            axis.grid(axis="x", color="#d7dee2", linewidth=.7)
            axis.set_axisbelow(True)
        first, last = self.axes
        first.tick_params(labelbottom=False)
        last.set_xticks(ticks)
        last.set_xlim(-half_ms, half_ms)
        origin = "mark" if row.reference else "result"
        last.set_xlabel(f"Milliseconds from selected {origin}")
        note = "Raw samples within the scan interval. Each receiver has its own amplitude scale."
        if clipped:
            note += f" Possible clipping in the displayed span ({', '.join(dict.fromkeys(clipped))})."
        self.note.setText(note)
        self.canvas.draw_idle()
