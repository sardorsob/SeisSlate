"""Shared table, worker and source identity for the four comparison diagnostics."""

from __future__ import annotations

import csv
from hashlib import sha256
from html import escape
import json
from pathlib import Path

from PyQt5 import QtCore as qc, QtWidgets as qw

from .continuous import utc
from .continuous_view import _label, _Read, _Relay
from .session import _csv_text


class Panel(qw.QWidget):
    def __init__(self, inputs, choice, result):
        super().__init__()
        self.inputs, self.choice, self.result = inputs, choice, result
        self.body = qw.QVBoxLayout(self)
        self.controls = qw.QHBoxLayout()
        self.body.addLayout(self.controls)
        self.table = qw.QTableWidget()
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(qw.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(qw.QAbstractItemView.SelectRows)
        self.table.verticalHeader().setDefaultSectionSize(23)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.body.addWidget(self.table, 1)
        self.status = _label()
        self.status.setTextInteractionFlags(qc.Qt.TextSelectableByMouse)
        self.body.addWidget(self.status)
        self.export_button = qw.QPushButton("Export table…")
        self.export_button.clicked.connect(self._write)
        self.body.addWidget(self.export_button, 0, qc.Qt.AlignRight)
        self.busy = False
        self._relay = _Relay()
        self._relay.done.connect(self._finish)
        self.invalidate()

    def invalidate(self, *_):
        self.export_button.setEnabled(False)
        self._rows = ()
        self.table.setRowCount(0)
        self.status.clear()

    def display(self, headers, rows, caption):
        self._headers = tuple(headers)
        self._rows = tuple(tuple(row) for row in rows)
        self._caption = caption
        self.table.setColumnCount(len(self._headers))
        self.table.setHorizontalHeaderLabels(self._headers)
        self.table.setRowCount(len(self._rows))
        for i, row in enumerate(self._rows):
            for j, cell in enumerate(row):
                value = "—" if cell is None else f"{cell:.6g}" if isinstance(cell, float) else str(cell)
                item = qw.QTableWidgetItem(value)
                item.setToolTip("<qt>" + escape(str(cell)[:512]) + "</qt>" if cell is not None else "Unavailable")
                if isinstance(cell, (int, float)):
                    item.setTextAlignment(qc.Qt.AlignRight | qc.Qt.AlignVCenter)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        for j in range(len(self._headers)):
            if self.table.columnWidth(j) > 440:
                self.table.setColumnWidth(j, 440)
        self.status.setText(caption)
        self.export_button.setEnabled(bool(self._rows))

    def task(self, compute, on_success):
        if self.busy:
            return
        self.invalidate()
        self.busy = True
        self._receive = on_success
        self.setEnabled(False)
        self.status.setText("Checking selected data…")
        qc.QThreadPool.globalInstance().start(_Read(compute, self._relay))

    @qc.pyqtSlot(object)
    def _finish(self, value):
        self.busy = False
        self.setEnabled(True)
        try:
            if isinstance(value, Exception):
                raise value
            self._receive(value)
        except Exception as error:
            self.invalidate()
            self.status.setText(str(error))

    def export(self, path: Path):
        if not self._rows or self.busy:
            raise ValueError("Run the check before exporting.")
        stamp = sha256(json.dumps(self.inputs.fingerprints(), sort_keys=True).encode()).hexdigest()
        c = self.choice
        fields = ("source_set_sha256", "review_channel", "a_utc", "b_utc", "window_seconds",
                  "review_hz", "review_low_hz", "review_high_hz", "series", "summary")
        context = (stamp, c.channel, utc(c.a), utc(c.b), c.seconds, c.rate or None,
                   c.low, c.high, c.series, self._caption)
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(_csv_text(str(key)) for key in (*self._headers, *fields))
            for row in self._rows:
                writer.writerow(_csv_text(v) if isinstance(v, str) else v for v in (*row, *context))

    def _write(self):
        name, _ = qw.QFileDialog.getSaveFileName(self, "Export to a new file", "diagnostic.csv", "CSV (*.csv)")
        if name:
            try:
                self.export(Path(name))
                self.status.setText(f"Saved {name}  ·  {self._caption}")
            except (OSError, ValueError) as error:
                self.status.setText(str(error))
