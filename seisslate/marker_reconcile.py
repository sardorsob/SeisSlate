"""Review explicit links between unequal retained marker lists."""

from __future__ import annotations

from PyQt5 import QtCore as qc
from PyQt5 import QtWidgets as qw

from .marker_import import (
    MarkerImportError, MarkerImportPlan, MarkerLink, format_marker_lag, parse_marker_lag_bound,
    reconcile_marker_import, suggest_marker_links,
)
from .raw_view import _utc
from .sources import utc_ns


class _MarkerReconciliationDialog(qw.QDialog):
    def __init__(self, parent: qw.QWidget | None, plan: MarkerImportPlan) -> None:
        super().__init__(parent)
        self.setWindowTitle("Reconcile marker picks")
        self.resize(960, 590)
        self.plan = plan
        self.result_plan: MarkerImportPlan | None = None
        self.links: dict[int, MarkerLink] = {}
        self.proposal_bounds_ns: list[int] = []
        self.original_times = tuple(map(utc_ns, plan.original.timestamps))
        self.calibration_times = tuple(map(utc_ns, plan.calibration.timestamps))

        layout = qw.QVBoxLayout(self)
        guidance = qw.QLabel(
            "Times without an offset are interpreted as UTC. Check the picks and link any likely pairs. "
            "Linked pairs stay ambiguous until confirmed in the workbench. Unlinked picks stay in the CSV "
            "as excluded rows. Distances stay blank.",
        )
        guidance.setWordWrap(True)
        layout.addWidget(guidance)
        self.counts = qw.QLabel()
        self.counts.setObjectName("reconciliationCounts")
        layout.addWidget(self.counts)

        lists = qw.QHBoxLayout()
        self.original = qw.QListWidget()
        self.original.setObjectName("originalMarkers")
        self.calibration = qw.QListWidget()
        self.calibration.setObjectName("calibrationMarkers")
        for receiver, path, widget in zip(
            plan.receivers, (plan.original_path, plan.calibration_path),
            (self.original, self.calibration), strict=True,
        ):
            group = qw.QGroupBox(f"Unlinked {receiver.role.capitalize()} picks")
            group_layout = qw.QVBoxLayout(group)
            source = qw.QLabel(f"{receiver.channel}  ·  {path.name}")
            source.setTextFormat(qc.Qt.TextFormat.PlainText)
            source.setWordWrap(True)
            source.setToolTip(str(path))
            group_layout.addWidget(source)
            widget.setAccessibleName(group.title())
            widget.setUniformItemSizes(True)
            group_layout.addWidget(widget)
            lists.addWidget(group, 1)
            widget.itemSelectionChanged.connect(self._selection_changed)
        layout.addLayout(lists, 1)

        self.selected_lag = qw.QLabel()
        self.selected_lag.setObjectName("selectedLag")
        self.link_button = qw.QPushButton("Link selected picks")
        self.link_button.setObjectName("linkSelected")
        self.link_button.setAutoDefault(False)
        self.link_button.clicked.connect(self._link)
        link_controls = qw.QHBoxLayout()
        link_controls.addWidget(self.link_button)
        link_controls.addWidget(self.selected_lag, 1)
        layout.addLayout(link_controls)

        proposals = qw.QHBoxLayout()
        bound_label = qw.QLabel("Lag &bound (ms)")
        self.bound = qw.QLineEdit()
        self.bound.setObjectName("lagBoundMs")
        self.bound.setPlaceholderText("Optional")
        self.bound.setMaximumWidth(145)
        bound_label.setBuddy(self.bound)
        self.propose_button = qw.QPushButton("Propose links")
        self.propose_button.setObjectName("proposeLinks")
        self.propose_button.setAutoDefault(False)
        self.propose_button.setToolTip(
            "A proposal requires exactly one candidate for each pick within the bound "
            "across both full retained lists.",
        )
        self.propose_button.clicked.connect(self._propose)
        self.bound.setEnabled(bool(self.original_times and self.calibration_times))
        self.bound.textChanged.connect(self._bound_changed)
        self._bound_changed(self.bound.text())
        proposals.addWidget(bound_label)
        proposals.addWidget(self.bound)
        proposals.addWidget(self.propose_button)
        proposals.addStretch()
        layout.addLayout(proposals)
        self.status = qw.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.link_table = qw.QTableWidget(0, 4)
        self.link_table.setObjectName("markerLinks")
        self.link_table.setAccessibleName("Linked picks")
        self.link_table.setHorizontalHeaderLabels(
            ("Original pick (UTC)", "Calibration pick (UTC)", "Orig − Cal (ms)", "Method"),
        )
        self.link_table.setWordWrap(False)
        row_header = self.link_table.verticalHeader()
        header = self.link_table.horizontalHeader()
        assert header is not None and row_header is not None
        row_header.hide()
        header.setSectionResizeMode(qw.QHeaderView.ResizeToContents)
        header.setStretchLastSection(True)
        self.link_table.setSelectionBehavior(qw.QAbstractItemView.SelectRows)
        self.link_table.setSelectionMode(qw.QAbstractItemView.SingleSelection)
        self.link_table.setEditTriggers(qw.QAbstractItemView.NoEditTriggers)
        layout.addWidget(self.link_table, 1)

        self.split_button = qw.QPushButton("Split selected link")
        self.split_button.setObjectName("splitSelected")
        self.split_button.setAutoDefault(False)
        self.split_button.clicked.connect(self._split)
        self.link_table.itemSelectionChanged.connect(self._selection_changed)
        layout.addWidget(self.split_button, alignment=qc.Qt.AlignmentFlag.AlignLeft)

        buttons = qw.QDialogButtonBox(qw.QDialogButtonBox.Cancel)
        proceed = qw.QPushButton("Continue to save CSV…")
        proceed.setObjectName("continueToCsv")
        proceed.setAutoDefault(False)
        buttons.addButton(proceed, qw.QDialogButtonBox.AcceptRole)
        cancel = buttons.button(qw.QDialogButtonBox.Cancel)
        assert cancel is not None
        cancel.setAutoDefault(False)
        buttons.accepted.connect(self._finish)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh()

    @staticmethod
    def _pick_text(index: int, instant: int) -> str:
        return f"#{index}  {_utc(instant)}"

    def _refresh(self) -> None:
        linked_calibration = {link.calibration_index for link in self.links.values()}
        for widget, times, linked in (
            (self.original, self.original_times, self.links),
            (self.calibration, self.calibration_times, linked_calibration),
        ):
            widget.clear()
            for index, instant in enumerate(times, 1):
                if index not in linked:
                    item = qw.QListWidgetItem(self._pick_text(index, instant))
                    item.setData(qc.Qt.ItemDataRole.UserRole, index)
                    widget.addItem(item)

        self.link_table.clearSelection()
        self.link_table.setRowCount(len(self.links))
        for row, (index, link) in enumerate(sorted(self.links.items())):
            original = self.original_times[index - 1]
            calibration = self.calibration_times[link.calibration_index - 1]
            method = "Manual"
            if link.proposed_bound_ns is not None:
                method = f"Proposed · ≤{format_marker_lag(link.proposed_bound_ns)} ms"
            values = (
                self._pick_text(index, original), self._pick_text(link.calibration_index, calibration),
                format_marker_lag(original - calibration, signed=True), method,
            )
            for column, value in enumerate(values):
                cell = qw.QTableWidgetItem(value)
                cell.setData(qc.Qt.ItemDataRole.UserRole, index)
                cell.setToolTip(value)
                self.link_table.setItem(row, column, cell)
        outside_original, outside_calibration = self.plan.excluded_outside_window
        self.counts.setText(
            f"Retained Original {len(self.original_times)} · Calibration {len(self.calibration_times)}\n"
            f"Omitted outside the shared window  Original {outside_original} · Calibration {outside_calibration}\n"
            f"Linked {len(self.links)} · Unlinked Original {self.original.count()} · Calibration {self.calibration.count()}"
        )
        self._selection_changed()

    def _selection_changed(self) -> None:
        original, calibration = self.original.selectedItems(), self.calibration.selectedItems()
        self.link_button.setEnabled(bool(original and calibration))
        self.split_button.setEnabled(bool(self.link_table.selectedItems()))
        if original and calibration:
            orig_index = original[0].data(qc.Qt.ItemDataRole.UserRole)
            cal_index = calibration[0].data(qc.Qt.ItemDataRole.UserRole)
            lag = self.original_times[orig_index - 1] - self.calibration_times[cal_index - 1]
            self.selected_lag.setText(f"Original − Calibration  {format_marker_lag(lag, signed=True)} ms")
        else:
            self.selected_lag.setText("Select one pick on each side to see the signed lag.")

    def _bound_changed(self, text: str) -> None:
        self.propose_button.setEnabled(self.bound.isEnabled() and bool(text.strip()))

    def _link(self) -> None:
        original = self.original.selectedItems()[0].data(qc.Qt.ItemDataRole.UserRole)
        calibration = self.calibration.selectedItems()[0].data(qc.Qt.ItemDataRole.UserRole)
        self.links[original] = MarkerLink(original, calibration)
        self.status.clear()
        self._refresh()

    def _split(self) -> None:
        original = self.link_table.selectedItems()[0].data(qc.Qt.ItemDataRole.UserRole)
        del self.links[original]
        self.status.clear()
        self._refresh()

    def _propose(self) -> None:
        try:
            bound_ns = parse_marker_lag_bound(self.bound.text())
        except MarkerImportError as error:
            self.status.setText(str(error))
            self.bound.setFocus()
            return
        candidates = suggest_marker_links(self.plan, bound_ns)
        linked_calibration = {link.calibration_index for link in self.links.values()}
        added = 0
        for link in candidates:
            if link.original_index not in self.links and link.calibration_index not in linked_calibration:
                self.links[link.original_index] = link
                added += 1
        if bound_ns not in self.proposal_bounds_ns:
            self.proposal_bounds_ns.append(bound_ns)
        self.status.setText(f"Added {added} mutually unique proposal(s). Review or split them before continuing.")
        if added:
            self._refresh()

    def _finish(self) -> None:
        self.result_plan = reconcile_marker_import(
            self.plan, tuple(self.links.values()), proposal_bounds_ns=tuple(self.proposal_bounds_ns),
        )
        self.accept()


def reconcile_markers(parent: qw.QWidget | None, plan: MarkerImportPlan) -> MarkerImportPlan | None:
    """Return an explicit reconciliation or None when the reviewer cancels."""
    if not plan.needs_reconciliation:
        return plan
    dialog = _MarkerReconciliationDialog(parent, plan)
    try:
        return dialog.result_plan if dialog.exec_() == qw.QDialog.Accepted else None
    finally:
        dialog.deleteLater()
