"""Modeless continuous recording review alongside the Snuffler workbench."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5 import QtCore as qc, QtWidgets as qw

from .continuous import Grid, NS, read_grid, read_tracks, utc
from .continuous_index import Index, scan_folder
from .continuous_intervals import intervals
from .continuous_metadata import read_metadata
from .continuous_plot import draw
from .continuous_review import DAY, Inputs, Selection, compare, days, export, restore_session, save
from .sources import utc_ns


class _Relay(qc.QObject):
    done = qc.pyqtSignal(object)


class _Read(qc.QRunnable):
    def __init__(self, task, relay):
        super().__init__()
        self.task = task
        self.relay = relay

    def run(self):
        try:
            value = self.task()
        except Exception as error:
            value = error.with_traceback(None)
        self.relay.done.emit(value)


def _label(text=""):
    label = qw.QLabel(text)
    label.setTextFormat(qc.Qt.PlainText)
    label.setWordWrap(True)
    return label


def _button(row, text, action):
    button = qw.QPushButton(text)
    button.clicked.connect(action)
    row.addWidget(button)
    return button


class ContinuousReview(qw.QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Continuous Review — SeisSlate")
        self.resize(1170, 820)
        self.busy = False
        self.inputs = self.result = None
        self.diagnostics = None
        self._marks: dict[Selection, dict] = {}
        self.relay = _Relay()
        self.relay.done.connect(self._finish)
        self.body = qw.QWidget()
        self.setCentralWidget(self.body)
        layout = qw.QVBoxLayout(self.body)
        layout.setSpacing(6)
        files = qw.QHBoxLayout()
        layout.addLayout(files)
        self.folder_button = _button(files, "Open folder…", self._folder)
        _button(files, "Published grid…", lambda: self._open("grid"))
        self.xml_button = _button(files, "StationXML…", lambda: self._open("xml"))
        self.csv_button = _button(files, "Observations CSV…", lambda: self._open("csv"))
        self.intervals_button = _button(files, "Intervals…", self._intervals)
        self.intervals_button.hide()
        self.issues = _button(files, "Scan issues", self._issues)
        self.issues.hide()
        files.addStretch()
        self.restore_button = _button(files, "Restore…", lambda: self._open("json"))
        self.save_button = _button(files, "Save…", lambda: self._write(False))
        self.export_button = _button(files, "Export CSV…", lambda: self._write(True))
        self.source = _label("Open a MiniSEED folder or a published time–frequency grid to begin.")
        layout.addWidget(self.source)
        self.table = qw.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Channel", "Day (UTC)", "Rate (Hz)", "Recorded (s)", "Gap (s)", "Overlap (s)", "Metadata"])
        self.table.setSelectionBehavior(qw.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qw.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(qw.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(qw.QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(23)
        self.table.setAlternatingRowColors(True)
        self.table.setMaximumHeight(128)
        self.table.currentCellChanged.connect(self._row)
        layout.addWidget(self.table)
        self.table.hide()
        self.form = qw.QGroupBox("Comparison windows")
        layout.addWidget(self.form)
        grid = qw.QGridLayout(self.form)
        self.a, self.b = qw.QLineEdit(), qw.QLineEdit()
        self.duration = qw.QSpinBox()
        self.duration.setRange(2, 86400)
        self.duration.setValue(60)
        self.duration.setSuffix(" s")
        self.low, self.high = qw.QDoubleSpinBox(), qw.QDoubleSpinBox()
        self.series = qw.QComboBox()
        self.series.setMinimumWidth(135)
        self.series.setSizeAdjustPolicy(qw.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.band = _label("Band (Hz)")
        for i, field in enumerate((self.a, self.b)):
            field.setPlaceholderText("YYYY-MM-DDThh:mm:ssZ")
            field.setMinimumWidth(218)
            field.textChanged.connect(self._dirty)
            field.returnPressed.connect(self.run)
            grid.addWidget(_label("AB"[i] + " start UTC"), i, 0)
            grid.addWidget(field, i, 1)
        grid.addWidget(_label("Length"), 0, 2)
        grid.addWidget(self.duration, 0, 3)
        self.rates = qw.QComboBox()
        self.rates.currentIndexChanged.connect(self._rate)
        grid.addWidget(self.rates, 0, 4)
        grid.addWidget(self.band, 1, 2)
        for i, box in enumerate((self.low, self.high)):
            box.setRange(0, 1e6)
            box.setDecimals(3)
            box.setValue((2, 20)[i])
            box.setSingleStep(0.5)
            box.valueChanged.connect(self._dirty)
            grid.addWidget(box, 1, 3+i)
        grid.addWidget(_label("Observations"), 0, 5)
        grid.addWidget(self.series, 1, 5)
        self.details = qw.QPushButton("Details…")
        self.details.clicked.connect(self._details)
        grid.addWidget(self.details, 0, 6)
        self.compare_button = qw.QPushButton("Compare")
        self.compare_button.clicked.connect(self.run)
        grid.addWidget(self.compare_button, 1, 6)
        self.duration.valueChanged.connect(self._dirty)
        self.series.currentIndexChanged.connect(self._dirty)
        self.summary = _label()
        layout.addWidget(self.summary)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(245)
        layout.addWidget(self.canvas, 1)
        self.nav = NavigationToolbar2QT(self.canvas, self, coordinates=False)
        self.nav.addSeparator()
        self.diagnostics_button = qw.QPushButton("Diagnostics…")
        self.diagnostics_button.clicked.connect(self._diagnose)
        self.nav.addWidget(self.diagnostics_button)
        layout.addWidget(self.nav)
        self.status = _label()
        layout.addWidget(self.status)
        self._dirty()
        self.form.setEnabled(False)
        for button in (self.xml_button, self.csv_button, self.restore_button):
            button.setEnabled(False)
        self.figure.text(0.5, 0.54, "Compare two windows on a shared time scale", ha="center", fontsize=15)
        self.figure.text(0.5, 0.46, "Select a recording folder above to inspect UTC coverage and metadata.",
                         ha="center", color="#465563")

    def _work(self, message, task, receive):
        if self.busy:
            return
        self.busy = True
        self.receive = receive
        self.body.setEnabled(False)
        self.status.setText(message)
        qc.QThreadPool.globalInstance().start(_Read(task, self.relay))

    @qc.pyqtSlot(object)
    def _finish(self, result):
        self.busy = False
        self.body.setEnabled(True)
        try:
            if isinstance(result, Exception):
                raise result
            self.receive(result)
        except Exception as error:
            self.status.setText(f"Could not complete the action. {error}")

    def _dirty(self):
        if self.diagnostics is not None:
            self._marks[self.choice] = self.diagnostics.mask.state()
            self.diagnostics.deleteLater()
            self.diagnostics = None
        self.diagnostics_button.setEnabled(False)
        self.diagnostics_button.setText("Diagnostics…")
        self.result = None
        self.markers = []
        self.details.setEnabled(False)
        self.save_button.setEnabled(False)
        self.export_button.setEnabled(False)
        if self.figure.axes:
            self.figure.clear()
            self.nav.update()
            self.canvas.draw_idle()
        self.summary.clear()
        self.status.setText("Select Compare to apply changes." if self.inputs else "")

    def _folder(self):
        folder = qw.QFileDialog.getExistingDirectory(self, "Open a MiniSEED recording folder")
        if folder:
            path = Path(folder)
            self._work("Reading MiniSEED headers and fingerprints…", lambda: scan_folder(path),
                       lambda data: self._loaded(path, data))

    def _open(self, kind):
        title, pattern = {
            "xml": ("Open StationXML", "StationXML (*.xml *.stationxml)"),
            "csv": ("Open observations with utc, series, value, unit, method", "Observations (*.csv)"),
            "json": ("Restore comparison for these inputs", "Continuous comparison (*.json)"),
            "grid": ("Open dB matrix with Unix second columns and Hz rows", "Tab-separated grid (*.txt *.tsv)"),
        }[kind]
        selected, _ = qw.QFileDialog.getOpenFileName(self, title, "", pattern + ";;All files (*)")
        if not selected:
            return
        path = Path(selected)
        snapshot = self.inputs
        if kind == "grid":
            self._work("Reading published grid…", lambda: read_grid(path), lambda data: self._loaded(path, data))
        elif kind == "json":
            self._work("Checking comparison sources…", lambda: restore_session(path, snapshot), self._restore)
        else:
            reader = read_metadata if kind == "xml" else read_tracks
            self._work(f"Reading {path.name}…", lambda: reader(path), lambda data: self._attach(kind, path, data))

    def _issues(self):
        dialog = qw.QMessageBox(self)
        dialog.setWindowTitle("MiniSEED scan")
        dialog.setText("Some files could not be indexed. Check details before interpreting coverage.")
        dialog.setDetailedText("\n".join(self.inputs.source.errors))
        dialog.exec_()

    def _loaded(self, path, data):
        self._dirty()
        self._marks.clear()
        self.inputs = Inputs(data)
        self.csv_button.setToolTip("")
        self.xml_button.setToolTip("")
        self.title = path.name or str(path)
        self.source.setToolTip(str(path))
        self.series.clear()
        self.series.addItem("None", "")
        self.series.setEnabled(False)
        self.restore_button.setEnabled(True)
        raw = isinstance(data, Index)
        self.xml_button.setEnabled(raw)
        self.csv_button.setEnabled(True)
        self.table.setVisible(raw)
        self.intervals_button.setVisible(raw and bool(data.runs))
        self.form.setEnabled(True)
        self.rates.setVisible(raw)
        self.band.setText("Band (Hz)" if raw else "Check Hz")
        self.issues.setVisible(raw and bool(data.errors))
        if raw:
            self.issues.setText(f"Scan issues ({len(data.errors)})")
            self.title += f"   ·   {len(data.hashes)} files"
            self._table()
            if not data.runs:
                self.form.setEnabled(False)
                self.status.setText("No readable MiniSEED records in this folder.")
                self.figure.clear()
                self.canvas.draw_idle()
                return
            self.table.selectRow(0)
        else:
            self.channel, self.rate = "", 0
            self.low.setValue(2 if data.frequency[-1] > 2 else 0)
            self.high.setValue(min(20, float(data.frequency[-1])))
            self.form.setTitle("Published grid  ·  displayed as supplied")
            seconds = max(2, min(3600, (data.stop_ns - data.start_ns) // (2 * NS)))
            self.duration.setValue(seconds)
            self.a.setText(utc(data.start_ns))
            self.b.setText(utc(data.stop_ns - seconds * NS))
            self.source.setText(f"{self.title}   ·   {utc(data.start_ns)} to {utc(data.stop_ns-data.step*NS)}"
                                f"   ·   {data.step} s spacing")
        self.run()

    def _table(self):
        self.rows = days(self.inputs)
        self.source.setText(self.title + "   ·   UTC calendar days, including overlapping time in recorded seconds")
        with qc.QSignalBlocker(self.table):
            self.table.setRowCount(0)
            self.table.setRowCount(len(self.rows))
            for i, day in enumerate(self.rows):
                values = [day.channel, utc(day.midnight)[:10] if day.midnight is not None else "—",
                          ", ".join(f"{r:g}" for r in day.rates) or "—",
                          *(f"{n/NS:.12g}" if day.midnight is not None else "—"
                            for n in (day.recorded, day.gap, day.overlap)), day.status]
                for column, value in enumerate(values):
                    item = qw.QTableWidgetItem(value)
                    item.setToolTip("\n".join(day.paths) or day.status)
                    if column in (2, 3, 4, 5):
                        item.setTextAlignment(qc.Qt.AlignRight | qc.Qt.AlignVCenter)
                    self.table.setItem(i, column, item)

    def _row(self, row, column=None, old_row=-1, old_column=None):
        if row < 0 or row == old_row:
            return
        self._dirty()
        day = self.rows[row]
        self.intervals_button.setEnabled(day.first is not None)
        self.form.setEnabled(day.first is not None)
        if day.first is None:
            self.status.setText("No local samples for this row. Select a recorded day.")
            return
        with qc.QSignalBlocker(self.rates):
            self.rates.clear()
            for rate in day.rates:
                self.rates.addItem(f"{rate:g} Hz", rate)
            self.rates.setEnabled(len(day.rates) > 1)
            first = next(r for r in self.inputs.source.runs if r.channel == day.channel
                         and r.start_ns < day.midnight + DAY and r.stop_ns > day.midnight)
            self.rates.setCurrentIndex(self.rates.findData(first.rate))
        self._rate()

    def _rate(self):
        self._dirty()
        day = self.rows[self.table.currentRow()]
        self.channel, self.rate = day.channel, self.rates.currentData()
        first = next(r for r in self.inputs.source.runs
                     if r.channel == day.channel and r.rate == self.rate
                     and r.start_ns < day.midnight + DAY and r.stop_ns > day.midnight)
        period = round(NS / self.rate)
        start = first.start_ns + max(0, (day.midnight - first.start_ns + period - 1) // period) * period
        self.form.setTitle(f"{day.channel}   ·   {self.rate:g} Hz   ·   equal windows")
        self.duration.setValue(max(2, min(60, (first.stop_ns-start) // (2*NS), int(2e6 / self.rate))))
        self.a.setText(utc(start))
        self.b.setText(utc(start + self.duration.value() * NS))
        self.low.setValue(min(2, self.rate / 4))
        self.high.setValue(min(20, self.rate / 2))

    def _attach(self, kind, path, data):
        self._dirty()
        previous = self.inputs.metadata if kind == "xml" else self.inputs.tracks
        if previous is None or previous.sha256 != data.sha256:
            self._marks.clear()
        if kind == "xml":
            self.inputs = replace(self.inputs, metadata=data)
            self.xml_button.setToolTip(str(path))
            row = self.table.currentRow()
            self._table()
            with qc.QSignalBlocker(self.table):
                self.table.selectRow(row)
        else:
            self.inputs = replace(self.inputs, tracks=data)
            self.csv_button.setToolTip(str(path))
            self.series.clear()
            self.series.addItem("None", "")
            for key in data.series:
                self.series.addItem(key, key)
            self.series.setEnabled(True)
            self.series.setCurrentIndex(1)
        if self.form.isEnabled():
            self.run()
        else:
            self.status.setText("Select a recorded day to compare.")

    def _intervals(self):
        day = self.rows[self.table.currentRow()]
        spans = intervals(self.inputs.source, day.channel, day.midnight)
        dialog = qw.QDialog(self)
        dialog.setWindowTitle(f"{day.channel} — UTC coverage")
        dialog.resize(920, 370)
        layout = qw.QVBoxLayout(dialog)
        table = qw.QTableWidget(len(spans), 5)
        table.setHorizontalHeaderLabels(["Status", "Start UTC", "Stop UTC", "Hz", "Files"])
        table.setSelectionBehavior(qw.QAbstractItemView.SelectRows)
        table.setSelectionMode(qw.QAbstractItemView.SingleSelection)
        table.setEditTriggers(qw.QAbstractItemView.NoEditTriggers)
        for i, span in enumerate(spans):
            cells = (span.status, utc(span.start_ns), utc(span.stop_ns),
                     ", ".join(f"{r:g}" for r in span.rates), ", ".join(Path(p).name for p in span.paths))
            for column, value in enumerate(cells):
                item = qw.QTableWidgetItem(value)
                item.setToolTip("\n".join(span.paths))
                table.setItem(i, column, item)
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        table.selectRow(0)
        layout.addWidget(table)
        buttons = qw.QHBoxLayout()
        layout.addLayout(buttons)
        buttons.addStretch()
        _button(buttons, "Start A here", lambda: dialog.done(1))
        _button(buttons, "Start B here", lambda: dialog.done(2))
        target = dialog.exec_()
        if target:
            span = spans[table.currentRow()]
            if len(span.rates) == 1 and span.rates[0] != self.rate:
                self.status.setText("Select the interval's sample rate before comparing.")
            else:
                (self.a, self.b)[target - 1].setText(utc(span.start_ns))
                self.run()
        dialog.deleteLater()

    def _restore(self, saved):
        choice, marks = saved
        if isinstance(self.inputs.source, Index):
            row = next((i for i, day in enumerate(self.rows)
                        if day.channel == choice.channel and choice.rate in day.rates
                        and day.midnight <= choice.a < day.midnight + DAY), None)
            if row is None:
                row = next((i for i, day in enumerate(self.rows)
                            if day.channel == choice.channel and choice.rate in day.rates), None)
            if row is None:
                raise ValueError("Channel or sample rate unavailable")
            self.table.selectRow(row)
            self._row(row)
            self.rates.setCurrentIndex(self.rates.findData(choice.rate))
        self.a.setText(utc(choice.a))
        self.b.setText(utc(choice.b))
        self.duration.setValue(choice.seconds)
        self.low.setValue(choice.low)
        self.high.setValue(choice.high)
        self.series.setCurrentIndex(self.series.findData(choice.series))
        if self._choice() != choice:
            raise ValueError("Comparison parameters unavailable")
        self._dirty()
        self._compare(choice, marks)

    def _choice(self):
        return Selection(self.channel, self.rate, utc_ns(self.a.text().strip()), utc_ns(self.b.text().strip()),
                         self.duration.value(), self.low.value(), self.high.value(), self.series.currentData())

    def run(self):
        self._dirty()
        try:
            choice = self._choice()
        except ValueError as error:
            self.status.setText(str(error))
            return
        self._compare(choice, self._marks.get(choice, {}))

    def _compare(self, choice, marks):
        snapshot = self.inputs
        self._work("Comparing selected windows…", lambda: compare(snapshot, choice),
                   lambda result: self._show(choice, result, marks))

    def _show(self, choice, result, marks):
        if marks:
            from .continuous_diagnostics import Diagnostics
            dialog = Diagnostics(self, self.inputs, choice, result)
            try:
                dialog.mask.restore_state(marks)
            except Exception:
                dialog.deleteLater()
                raise
            self.diagnostics = dialog
        self._marks[choice] = marks
        self.figure.clear()
        self.nav.update()
        draw(self.figure, result.pair, choice.seconds, choice.low, choice.high, choice.series)
        self.canvas.draw_idle()
        labels = []
        for label, item in zip("AB", result.pair):
            if item.samples is not None:
                values = (f"RMS {item.rms:.5g}   Power {item.power:.5g}" if item.power is not None
                          else "Measurements withheld")
                labels.append(f"{label}   {values}   ({item.status})")
            elif choice.series:
                labels.append(f"{label}   {len(item.observations)} observations")
        counts = []
        for label, item in zip("AB", result.pair):
            e = item.events
            if e is not None:
                text = (f"{e.eligible}/{e.count} detections in {e.seconds:g} live s · {e.per_hour:.5g} per live h"
                        if e.per_hour is not None else f"{e.count} listed · rate withheld")
                counts.append(f"{label}   {text}" + (f" · {e.reason}" if e.reason else ""))
        self.summary.setText("      |      ".join(labels) + ("\n" + "      |      ".join(counts) if counts else ""))
        if isinstance(self.inputs.source, Grid):
            message = result.reason
        else:
            ratio = f"{result.ratio:.5g}" if result.ratio is not None else f"withheld · {result.reason}"
            message = f"Band power B/A  {ratio}     |     Raw units²   ·   2 s Hann, 50% overlap   ·   0.5 Hz bins"
        self.status.setText(message)
        self.result = result
        self.choice = choice
        self.diagnostics_button.setEnabled(True)
        self._mark_count(marks)
        self.details.setEnabled(bool(choice.series))
        self.save_button.setEnabled(True)
        self.export_button.setEnabled(True)

    def _mark_count(self, marks):
        count = len(marks.get("marks", ()))
        self.diagnostics_button.setText(f"Diagnostics ({count} marked)…" if count else "Diagnostics…")

    def _diagnose(self):
        from .continuous_diagnostics import Diagnostics
        if self.diagnostics is None:
            self.diagnostics = Diagnostics(self, self.inputs, self.choice, self.result)
        self.diagnostics.exec_()
        self._mark_count(self.diagnostics.mask.state())

    def observation_table(self):
        table = qw.QTableWidget(0, 6)
        table.setHorizontalHeaderLabels(["Window", "UTC start", "UTC end", "Value", "Unit", "Method"])
        table.setEditTriggers(qw.QAbstractItemView.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.setRowCount(sum(len(w.observations) for w in self.result.pair))
        row = 0
        for label, window in zip("AB", self.result.pair):
            for p in window.observations:
                values = (label, utc(p.start_ns), utc(p.end_ns) if p.end_ns is not None else "Point",
                          str(p.value) if p.value is not None else "Missing", p.unit, p.method)
                for column, value in enumerate(values):
                    table.setItem(row, column, qw.QTableWidgetItem(value))
                row += 1
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        return table

    def _details(self):
        dialog = qw.QDialog(self)
        dialog.setWindowTitle(f"Observations — {self.choice.series}")
        dialog.resize(850, 430)
        layout = qw.QVBoxLayout(dialog)
        layout.addWidget(_label("Double-click a row to mark its time on the plots."))
        table = self.observation_table()
        table.cellDoubleClicked.connect(lambda *_: dialog.accept())
        layout.addWidget(table)
        if dialog.exec_() and table.currentRow() >= 0:
            self.highlight_observation(table, table.currentRow())
        dialog.deleteLater()

    def highlight_observation(self, table, row):
        for line in self.markers:
            line.remove()
        self.markers.clear()
        column = "AB".index(table.item(row, 0).text())
        window = self.result.pair[column]
        start = (utc_ns(table.item(row, 1).text()) - window.start_ns) / NS
        end = table.item(row, 2).text()
        for axis in self.figure.axes[:-1][column::2]:
            if end == "Point":
                mark = axis.axvline(start, color="#ba4212", lw=1.5, ls=":")
            else:
                stop = (utc_ns(end) - window.start_ns) / NS
                mark = axis.axvspan(start, stop, color="#ba4212", alpha=0.22)
            self.markers.append(mark)
        self.canvas.draw_idle()

    def _write(self, as_csv):
        pattern = "Measurements (*.csv)" if as_csv else "Comparison (*.json)"
        name = "measurements.csv" if as_csv else "comparison.json"
        target, _ = qw.QFileDialog.getSaveFileName(self, "Save to a new file", name, pattern)
        if target:
            try:
                if as_csv:
                    export(Path(target), self.inputs, self.choice, self.result)
                else:
                    marks = self.diagnostics.mask.state() if self.diagnostics is not None else None
                    save(Path(target), self.inputs, self.choice, masks=marks)
                self.status.setText(f"Saved {target}")
            except FileExistsError:
                self.status.setText("Choose a new filename to preserve the existing file.")
            except OSError as error:
                self.status.setText(str(error))
