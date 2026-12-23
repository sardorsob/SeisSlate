"""Run the local hammer scan and let a reviewer stage explicit onsets."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt5 import QtCore as qc, QtWidgets as qw

from .hammer import HammerScan, Suggestion, scan_hammer, use_suggestions
from .raw_view import RawView, _utc
from .review import ReviewState, Revision
from .sources import NS_PER_SECOND, SampleSpan, SourceCatalog

if TYPE_CHECKING:
    from .ui import Workbench


class _ScanSignals(qc.QObject):
    finished = qc.pyqtSignal(object)


class _ScanTask(qc.QRunnable):
    def __init__(self, signals: _ScanSignals, catalog: SourceCatalog, state: ReviewState, start: int, stop: int):
        super().__init__()
        self.signals = signals
        self.catalog = catalog
        self.state = state
        self.start = start
        self.stop = stop

    def run(self) -> None:
        try:
            outcome: HammerScan | Exception = scan_hammer(self.catalog, self.state, self.start, self.stop)
        except Exception as error:
            outcome = error.with_traceback(None)
        self.signals.finished.emit(outcome)


def _interval(scan: HammerScan) -> str:
    return f"[{_utc(scan.start_ns)}, {_utc(scan.stop_ns)})"


class _Suggestions(qw.QDockWidget):
    dismissed = qc.pyqtSignal()

    def __init__(self, review: HammerReview, scan: HammerScan):
        super().__init__("Hammer suggestions", review.workbench.window)
        self.review = review
        self.scan = scan
        self.proposals = sorted((*scan.original, *scan.calibration), key=lambda item: item.utc_ns)
        self.setAllowedAreas(qc.Qt.DockWidgetArea.BottomDockWidgetArea)
        self.setFeatures(qw.QDockWidget.DockWidgetClosable)
        panel = qw.QWidget()
        self.setWidget(panel)
        layout = qw.QVBoxLayout(panel)
        self.notice = qw.QLabel(f"Scanned {_interval(scan)} UTC. Select a row to inspect it. Check one onset per receiver.")
        self.notice.setTextFormat(qc.Qt.TextFormat.PlainText)
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        views = qw.QSplitter(qc.Qt.Orientation.Horizontal)
        layout.addWidget(views, 1)
        self.table = qw.QTableWidget(len(self.proposals), 5)
        self.table.setAccessibleName("Hammer suggestions")
        self.table.setHorizontalHeaderLabels(("Use", "Receiver", "Result", "Onset or trigger UTC", "Contrast"))
        self.table.setSelectionBehavior(qw.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qw.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(qw.QAbstractItemView.NoEditTriggers)
        vertical = self.table.verticalHeader()
        horizontal = self.table.horizontalHeader()
        assert vertical is not None and horizontal is not None
        vertical.hide()
        horizontal.setSectionResizeMode(qw.QHeaderView.ResizeToContents)
        views.addWidget(self.table)
        self.raw = RawView()
        self.raw.setAccessibleName("Raw hammer waveform")
        sample_row = self.raw.sample_control.parentWidget()
        assert sample_row is not None
        sample_row.hide()
        self.raw.readout.hide()
        views.addWidget(self.raw)
        views.setSizes([625, 355])
        for row, proposal in enumerate(self.proposals):
            onset = proposal.status == "onset"
            contrast = "—" if proposal.status in ("edge", "flat_reference") else f"{proposal.contrast:.6g}"
            for column, value in enumerate((
                "" if onset else "—", proposal.role.capitalize(),
                "Onset" if onset else f"{proposal.status.replace('_', ' ').capitalize()} trigger",
                _utc(proposal.utc_ns if onset else proposal.trigger_ns), contrast,
            )):
                item = qw.QTableWidgetItem(value)
                flags = qc.Qt.ItemFlags(qc.Qt.ItemFlag.ItemIsEnabled) | qc.Qt.ItemFlag.ItemIsSelectable
                item.setFlags(flags | qc.Qt.ItemFlag.ItemIsUserCheckable if onset and column == 0 else flags)
                if onset and column == 0:
                    item.setCheckState(qc.Qt.CheckState.Unchecked)
                self.table.setItem(row, column, item)

        actions = qw.QHBoxLayout()
        layout.addLayout(actions)
        self.reject_button = qw.QPushButton("Reject row")
        self.new_button = qw.QPushButton("Preview new excluded blow")
        self.update_button = qw.QPushButton()
        dismiss = qw.QPushButton("Dismiss")
        actions.addWidget(self.reject_button)
        actions.addStretch()
        actions.addWidget(self.new_button)
        actions.addWidget(self.update_button)
        actions.addWidget(dismiss)
        self.reject_button.clicked.connect(self.reject_row)
        self.new_button.clicked.connect(lambda: self.review.stage(new=True))
        self.update_button.clicked.connect(lambda: self.review.stage(new=False))
        dismiss.clicked.connect(self.review._dismiss)
        self.table.itemChanged.connect(self.check_onset)
        self.table.currentCellChanged.connect(self.inspect_row)
        self.update_controls()

    def closeEvent(self, event):
        super().closeEvent(event)
        self.dismissed.emit()

    def checked(self) -> dict[str, Suggestion]:
        return {proposal.role: proposal for row, proposal in enumerate(self.proposals)
                if self._check_cell(row).checkState() == qc.Qt.CheckState.Checked}

    def _check_cell(self, row: int) -> qw.QTableWidgetItem:
        item = self.table.item(row, 0)
        assert item is not None
        return item

    def check_onset(self, item: qw.QTableWidgetItem) -> None:
        if item.column() == 0 and item.checkState() == qc.Qt.CheckState.Checked:
            role = self.proposals[item.row()].role
            with qc.QSignalBlocker(self.table):
                for row, proposal in enumerate(self.proposals):
                    if row != item.row() and proposal.role == role and proposal.status == "onset":
                        self._check_cell(row).setCheckState(qc.Qt.CheckState.Unchecked)
        self.update_controls()

    def update_controls(self) -> None:
        blow_id = self.review.workbench.selected_blow_id
        selected = bool(self.checked())
        self.reject_button.setEnabled(self.table.currentRow() >= 0)
        self.new_button.setEnabled(selected)
        self.update_button.setText(f"Preview update to {blow_id}" if blow_id else "")
        self.update_button.setVisible(blow_id is not None)
        self.update_button.setEnabled(selected and blow_id is not None)

    def inspect_row(self, row: int, *_: int) -> None:
        if 0 <= row < len(self.proposals):
            self.review.inspect(self.proposals[row], self.raw)
        else:
            self.raw.clear()
        self.update_controls()

    def reject_row(self) -> None:
        row = self.table.currentRow()
        if row >= 0:
            with qc.QSignalBlocker(self.table):
                del self.proposals[row]
                self.table.removeRow(row)
            self.inspect_row(self.table.currentRow())
            if not self.proposals:
                self.notice.setText("All suggestions rejected.")


class HammerReview(qc.QObject):
    def __init__(self, workbench: Workbench):
        super().__init__(workbench)
        self.workbench = workbench
        self.progress: qw.QProgressDialog | None = None
        self.panel: _Suggestions | None = None
        self._revision: Revision | None = None
        self._last_window: tuple[int, int] | None = None
        self._previous_corner: qc.Qt.DockWidgetArea | None = None
        self._running = False
        # Keep the relay alive while a cancelled worker finishes in the shared pool.
        self._signals = _ScanSignals()
        self._signals.finished.connect(self._finished)

    def _available(self) -> bool:
        wb = self.workbench
        return (wb._active is not None and wb.state().pinned_pair is not None and wb.history.draft is None
                and wb._raw_draft is None and not wb.evidence_dock.isVisible())

    def _current(self) -> bool:
        return self._available() and self._revision is self.workbench.history.current

    def sync(self) -> None:
        if self._revision is not None and not self._current():
            self.discard()
        enabled = self._available() and not self._running
        self.workbench.hammer_action.setEnabled(enabled)
        self.workbench.hammer_rescan_action.setEnabled(enabled and self._last_window is not None and self.panel is None)
        if self.panel is not None:
            self.panel.update_controls()

    def start(self, start: int, stop: int) -> None:
        if not self._available() or self._running:
            raise ValueError("Open an assigned receiver pair and finish any preview or raw review first.")
        if self.panel is not None:
            self.panel.show()
            self.panel.raise_()
            return
        wb = self.workbench
        self._revision = wb.history.current
        self._running = True
        self.progress = qw.QProgressDialog("Scanning the visible waveform…", "Cancel", 0, 0, wb.window)
        self.progress.setWindowTitle("Suggest hammer picks")
        self.progress.setMinimumDuration(0)
        self.progress.canceled.connect(self._cancel)
        self.progress.show()
        self.sync()
        pool = qc.QThreadPool.globalInstance()
        assert pool is not None
        pool.start(_ScanTask(self._signals, wb.catalog, self._revision.state, start, stop))

    def rescan(self) -> None:
        if self._last_window is not None:
            self.start(*self._last_window)

    def _close_progress(self) -> None:
        progress, self.progress = self.progress, None
        if progress is not None:
            progress.hide()
            progress.deleteLater()

    def discard(self) -> None:
        self._revision = None
        self._close_progress()
        panel, self.panel = self.panel, None
        if panel is not None:
            window = self.workbench.window
            window.removeDockWidget(panel)
            if self._previous_corner is not None:
                window.setCorner(qc.Qt.Corner.BottomRightCorner, self._previous_corner)
                self._previous_corner = None
            panel.deleteLater()

    def _dismiss(self) -> None:
        self.discard()
        self.sync()

    def reset(self) -> None:
        self._last_window = None
        self.discard()

    def _cancel(self) -> None:
        self.discard()
        self.workbench.status.setText("Hammer scan cancelled. You can scan again when the current scan ends.")

    @qc.pyqtSlot(object)
    def _finished(self, outcome: HammerScan | Exception) -> None:
        self._running = False
        self._close_progress()
        if not self._current():
            self.sync()
            return
        wb = self.workbench
        if isinstance(outcome, Exception):
            message = str(outcome)
            if "longer than 1000 samples" in message:
                message += " Zoom out to show more than one second of both recordings and try again."
            elif "window" in message:
                message += " Adjust the waveform zoom and try again."
            self.discard()
            wb._focus_review(0, wb.table)
            wb.status.setText(f"Hammer scan unavailable. {message}")
        elif not (outcome.original or outcome.calibration):
            self.discard()
            wb._focus_review(0, wb.table)
            wb.status.setText(f"No hammer suggestions in {_interval(outcome)} UTC.")
        else:
            self._last_window = outcome.start_ns, outcome.stop_ns
            self.panel = _Suggestions(self, outcome)
            self.panel.dismissed.connect(self._dismiss)
            corner = qc.Qt.Corner.BottomRightCorner
            self._previous_corner = wb.window.corner(corner)
            wb.window.setCorner(corner, qc.Qt.DockWidgetArea.BottomDockWidgetArea)
            wb.window.addDockWidget(qc.Qt.DockWidgetArea.BottomDockWidgetArea, self.panel)
            self.panel.show()
            wb.window.resizeDocks([self.panel], [min(320, wb.window.height() // 2)], qc.Qt.Orientation.Vertical)
            self.panel.table.setCurrentCell(0, 1)
            self.panel.table.setFocus()
        self.sync()

    def inspect(self, proposal: Suggestion, raw: RawView) -> None:
        wb = self.workbench
        segment = wb.catalog.segment(proposal.ref)
        anchor = proposal.ref.sample_index if proposal.status == "onset" else segment.lower_bound(proposal.trigger_ns)
        first, stop = max(0, anchor - 150), min(segment.npts, anchor + 151)
        raw.show_span(segment, SampleSpan(segment.segment_id, first, stop), point=segment.ref(anchor))
        raw.axes.set_xlabel("")
        raw.canvas.draw_idle()
        raw.span_label.setText(f"{segment.channel} · Sample {anchor}\n"
                               f"Trigger {_utc(proposal.trigger_ns)}\nTime from span start (s)")
        wb.window.tabs.setCurrentWidget(wb.window.pile_viewer)
        start_s = segment.time_ns(first) / NS_PER_SECOND
        stop_s = (segment.time_ns(stop) if stop < segment.npts else segment.stop_ns) / NS_PER_SECOND
        wb._ensure_waveform_samples(start_s, stop_s)
        wb.viewer.set_time_range(start_s, stop_s)
        wb.viewer.update()

    def stage(self, *, new: bool) -> None:
        panel = self.panel
        if panel is None or not self._current():
            self.sync()
            return
        wb = self.workbench
        blow_id = wb.next_blow_id() if new else wb.selected_blow_id
        if blow_id is None:
            return
        choices = panel.checked()
        try:
            state = use_suggestions(wb.catalog, wb.state(), blow_id, new=new,
                                    original=choices.get("original"), calibration=choices.get("calibration"))
            picks = "; ".join(
                f"{p.role} {p.ref.channel} sample {p.ref.sample_index} onset {_utc(p.utc_ns)} trigger {_utc(p.trigger_ns)}"
                for p in choices.values()
            )
            wb.preview(state, f"{blow_id} · Classical hammer_picker.pick (defaults) · "
                       f"UTC scan {_interval(panel.scan)} · {picks}", use_edit_reason=False)
        except ValueError as error:
            panel.notice.setText(str(error))
            return
        wb._focus_review(0, wb.buttons["apply"])
