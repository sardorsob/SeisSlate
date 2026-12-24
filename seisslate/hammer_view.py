"""Run the local hammer scan and let a reviewer stage explicit onsets."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt5 import QtCore as qc, QtWidgets as qw

from .hammer import HammerScan, Suggestion, scan_hammer, suggestion_difference, use_suggestions
from .hammer_compare import Comparison, compare_hammer
from .hammer_viewer import HammerComparisonDialog
from .marker_import import format_marker_lag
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

    def __init__(self, review: HammerReview, scan: HammerScan, comparisons: tuple[Comparison, ...]):
        super().__init__("Hammer suggestions", review.workbench.window)
        self.review = review
        self.scan = scan
        self.comparisons = comparisons
        self.comparison_dialog: HammerComparisonDialog | None = None
        self.rejected: set[Suggestion] = set()
        self._target = review.workbench.selected_blow_id
        self.proposals = sorted((*scan.original, *scan.calibration), key=lambda item: item.utc_ns)
        self.setAllowedAreas(qc.Qt.DockWidgetArea.BottomDockWidgetArea)
        self.setFeatures(qw.QDockWidget.DockWidgetClosable)
        panel = qw.QWidget()
        self.setWidget(panel)
        layout = qw.QVBoxLayout(panel)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)
        self.notice = qw.QLabel()
        self.notice.setTextFormat(qc.Qt.TextFormat.PlainText)
        self.notice.setWordWrap(True)
        # Reserve both lines before Qt sizes the splitter on smaller screens.
        self.notice.setMinimumHeight(2 * self.notice.fontMetrics().lineSpacing())
        self._stage_error = ""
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
        self.raw.canvas.setMinimumHeight(140)
        self.raw.setAccessibleName("Raw hammer waveform")
        sample_row = self.raw.sample_control.parentWidget()
        assert sample_row is not None
        sample_row.hide()
        self.raw.readout.hide()
        views.addWidget(self.raw)
        views.setSizes([625, 355])
        for row, proposal in enumerate(self.proposals):
            self._write_row(row, proposal)

        actions = qw.QHBoxLayout()
        layout.addLayout(actions)
        self.reject_button = qw.QPushButton("Reject row")
        self.compare_button = qw.QPushButton("Compare picks…")
        self.new_button = qw.QPushButton("Preview new excluded blow")
        self.update_button = qw.QPushButton()
        dismiss = qw.QPushButton("Dismiss")
        actions.addWidget(self.reject_button)
        actions.addWidget(self.compare_button)
        actions.addStretch()
        actions.addWidget(self.new_button)
        actions.addWidget(self.update_button)
        actions.addWidget(dismiss)
        self.reject_button.clicked.connect(self.reject_row)
        self.compare_button.clicked.connect(self.open_comparison)
        self.new_button.clicked.connect(lambda: self.review.stage(new=True))
        self.update_button.clicked.connect(lambda: self.review.stage(new=False))
        dismiss.clicked.connect(self.review._dismiss)
        self.table.itemChanged.connect(self.check_onset)
        self.table.currentCellChanged.connect(self.inspect_row)
        self.update_controls()

    def _write_row(self, row: int, proposal: Suggestion) -> None:
        onset = proposal.status == "onset"
        contrast = "—" if proposal.status in ("edge", "flat_reference") else f"{proposal.contrast:.6g}"
        if onset:
            result = {"default": "Onset", "weak": "Weak candidate", "alternative": "Suppressed alternative"}[proposal.tier]
        else:
            result = f"{proposal.status.replace('_', ' ').capitalize()} trigger"
        for column, value in enumerate((
            "" if onset else "—", proposal.role.capitalize(), result,
            _utc(proposal.utc_ns if onset else proposal.trigger_ns), contrast,
        )):
            item = qw.QTableWidgetItem(value)
            flags = qc.Qt.ItemFlags(qc.Qt.ItemFlag.ItemIsEnabled) | qc.Qt.ItemFlag.ItemIsSelectable
            if onset and column == 0:
                flags |= qc.Qt.ItemFlag.ItemIsUserCheckable
                item.setCheckState(qc.Qt.CheckState.Unchecked)
            item.setFlags(flags)
            self.table.setItem(row, column, item)

    def closeEvent(self, event):
        super().closeEvent(event)
        self.dismissed.emit()

    def checked(self) -> dict[str, Suggestion]:
        return {proposal.role: proposal for row, proposal in enumerate(self.proposals)
                if (proposal.status == "onset" and proposal not in self.rejected
                    and self._check_cell(row).checkState() == qc.Qt.CheckState.Checked)}

    def _check_cell(self, row: int) -> qw.QTableWidgetItem:
        item = self.table.item(row, 0)
        assert item is not None
        return item

    def check_onset(self, item: qw.QTableWidgetItem) -> None:
        self._stage_error = ""
        if item.column() == 0 and item.checkState() == qc.Qt.CheckState.Checked:
            role = self.proposals[item.row()].role
            with qc.QSignalBlocker(self.table):
                for row, proposal in enumerate(self.proposals):
                    if row != item.row() and proposal.role == role and proposal.status == "onset":
                        self._check_cell(row).setCheckState(qc.Qt.CheckState.Unchecked)
        self.update_controls()

    def update_controls(self) -> None:
        wb = self.review.workbench
        blow_id = wb.selected_blow_id
        if blow_id != self._target:
            self._target = blow_id
            self._stage_error = ""
            with qc.QSignalBlocker(self.table):
                for index, proposal in enumerate(self.proposals):
                    if proposal.status == "onset":
                        self._check_cell(index).setCheckState(qc.Qt.CheckState.Unchecked)
            if self.comparison_dialog is not None:
                self.comparison_dialog.set_target(blow_id)
        row = self.table.currentRow()
        selected = bool(self.checked())
        self.reject_button.setEnabled(row >= 0)
        self.new_button.setEnabled(selected)
        self.update_button.setText(f"Preview update to {blow_id}" if blow_id else "")
        self.update_button.setVisible(blow_id is not None)
        self.update_button.setEnabled(selected and blow_id is not None)
        if not self.proposals:
            if self.rejected:
                detail = "All suggestions in the dock were rejected. Open Compare picks for remaining results."
            else:
                detail = "Open Compare picks to inspect marks or additional candidates in this scan."
            self.notice.setText(f"Scanned {_interval(self.scan)} UTC. {detail}")
            return

        detail = "Select a row to inspect it. Check one onset per receiver."
        if blow_id is not None and 0 <= row < len(self.proposals):
            proposal = self.proposals[row]
            comparison = suggestion_difference(wb.catalog, wb.state(), blow_id, proposal)
            if comparison is not None:
                delta, reference = comparison
                relation = f"matches {reference}"
                if delta:
                    direction = "later" if delta > 0 else "earlier"
                    relation = f"{format_marker_lag(abs(delta))} ms {direction} than {reference}"
                detail = f"{blow_id} · {proposal.role.capitalize()} onset {relation}."
        self.notice.setText(f"Scanned {_interval(self.scan)} UTC. {self._stage_error or detail}")

    def open_comparison(self) -> None:
        if self.comparison_dialog is not None or self.review.panel is not self or not self.review._current():
            return
        wb = self.review.workbench
        dialog = HammerComparisonDialog(wb.catalog, wb.state(), self.scan, self.comparisons,
                                        frozenset(self.rejected), self)
        self.comparison_dialog = dialog
        dialog.set_target(wb.selected_blow_id)
        dialog.finished.connect(self._finish_comparison)
        dialog.open()

    def _finish_comparison(self, result: int) -> None:
        dialog, self.comparison_dialog = self.comparison_dialog, None
        assert dialog is not None
        proposal = dialog.selected_proposal
        dialog.deleteLater()
        if (result != qw.QDialog.Accepted or proposal is None or proposal in self.rejected
                or self.review.panel is not self or not self.review._current()):
            return
        self.update_controls()
        if proposal not in self.proposals:
            row = len(self.proposals)
            with qc.QSignalBlocker(self.table):
                self.proposals.append(proposal)
                self.table.insertRow(row)
                self._write_row(row, proposal)
        row = self.proposals.index(proposal)
        self.table.setCurrentCell(row, 1)
        self._check_cell(row).setCheckState(qc.Qt.CheckState.Checked)
        self.table.setFocus()

    def show_stage_error(self, error: ValueError) -> None:
        self._stage_error = str(error)
        self.update_controls()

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
                self.rejected.add(self.proposals.pop(row))
                self.table.removeRow(row)
            self._stage_error = ""
            self.inspect_row(self.table.currentRow())


class HammerReview(qc.QObject):
    def __init__(self, workbench: Workbench):
        super().__init__(workbench)
        self.workbench = workbench
        self.progress: qw.QProgressDialog | None = None
        self.panel: _Suggestions | None = None
        self._revision: Revision | None = None
        self._last_window: tuple[int, int] | None = None
        self._previous_corner: qc.Qt.DockWidgetArea | None = None
        self._tab_minimum = workbench.review_tabs.minimumHeight()
        workbench.review_tabs.currentChanged.connect(self._size_tabs)
        self._running = False
        # Keep the relay alive while a cancelled worker finishes in the shared pool.
        self._signals = _ScanSignals()
        self._signals.finished.connect(self._finished)

    def _size_tabs(self) -> None:
        # The hidden group tab otherwise forces the scrollable pick list to its full height.
        tabs = self.workbench.review_tabs
        compact = self.panel is not None and tabs.currentIndex() == 0
        tabs.setMinimumHeight(tabs.tabBar().sizeHint().height() + self.workbench.table.minimumHeight()
                              if compact else self._tab_minimum)
        tabs.parentWidget().layout().activate()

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
            if panel.comparison_dialog is not None:
                panel.comparison_dialog.reject()
            window = self.workbench.window
            window.removeDockWidget(panel)
            self._size_tabs()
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
        else:
            comparisons = compare_hammer(wb.catalog, wb.state(), outcome)
            if not (comparisons or outcome.original or outcome.calibration or outcome.weak or outcome.alternatives):
                self.discard()
                wb._focus_review(0, wb.table)
                wb.status.setText(f"No hammer suggestions in {_interval(outcome)} UTC.")
                self.sync()
                return
            self._last_window = outcome.start_ns, outcome.stop_ns
            self.panel = _Suggestions(self, outcome, comparisons)
            self._size_tabs()
            self.panel.dismissed.connect(self._dismiss)
            corner = qc.Qt.Corner.BottomRightCorner
            self._previous_corner = wb.window.corner(corner)
            wb.window.setCorner(corner, qc.Qt.DockWidgetArea.BottomDockWidgetArea)
            wb.window.addDockWidget(qc.Qt.DockWidgetArea.BottomDockWidgetArea, self.panel)
            self.panel.show()
            wb.window.resizeDocks([self.panel], [min(250, wb.window.height() // 3)], qc.Qt.Orientation.Vertical)
            if self.panel.proposals:
                self.panel.table.setCurrentCell(0, 1)
                self.panel.table.setFocus()
            else:
                self.panel.compare_button.setFocus()
        self.sync()

    def inspect(self, proposal: Suggestion, raw: RawView) -> None:
        wb = self.workbench
        segment = wb.catalog.segment(proposal.ref)
        anchor = proposal.ref.sample_index if proposal.status == "onset" else segment.lower_bound(proposal.trigger_ns)
        first, stop = max(0, anchor - 150), min(segment.npts, anchor + 151)
        raw.show_span(segment, SampleSpan(segment.segment_id, first, stop), point=segment.ref(anchor))
        raw.span_label.setText(f"{segment.channel} · Sample {anchor}\nTrigger {_utc(proposal.trigger_ns)}")
        raw._fit_labels()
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
        panel.update_controls()
        choices = panel.checked()
        try:
            state = use_suggestions(wb.catalog, wb.state(), blow_id, new=new,
                                    original=choices.get("original"), calibration=choices.get("calibration"))
            picks = "; ".join(
                f"{p.role} ({_proposal_source(p)}) {p.ref.channel} sample {p.ref.sample_index} "
                f"onset {_utc(p.utc_ns)} trigger {_utc(p.trigger_ns)}"
                for p in choices.values()
            )
            wb.preview(state, f"{blow_id} · Classical hammer suggestions · UTC scan {_interval(panel.scan)} · {picks}",
                       use_edit_reason=False)
        except ValueError as error:
            panel.show_stage_error(error)
            return
        wb._focus_review(0, wb.buttons["apply"])


def _proposal_source(proposal: Suggestion) -> str:
    source = {"default": "hammer_picker.pick defaults", "weak": "weak contrast candidate",
              "alternative": "suppressed alternative"}[proposal.tier]
    if proposal.supported:
        source += ", opposite-receiver support"
    if proposal.winner_ns is not None:
        source += f", retained result {_utc(proposal.winner_ns)}"
    return source
