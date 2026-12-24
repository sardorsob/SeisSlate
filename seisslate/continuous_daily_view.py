"""Daily comparison controls for one frozen continuous review."""

from datetime import UTC, datetime

from PyQt5 import QtCore as qc, QtWidgets as qw

from .continuous import NS, utc
from .continuous_daily import DailyRow, daily
from .continuous_index import Index
from .continuous_panel import Panel
from .continuous_review import METHOD


class DailyPanel(Panel):
    def __init__(self, inputs, choice, result):
        super().__init__(inputs, choice, result)
        a = datetime.fromtimestamp(choice.a // NS, UTC)
        self.first = qw.QDateEdit(qc.QDate(a.year, a.month, a.day))
        self.last = qw.QDateEdit(self.first.date().addDays(6))
        for edit in (self.first, self.last):
            edit.setDisplayFormat("yyyy-MM-dd")
            edit.setCalendarPopup(True)
            edit.dateChanged.connect(self.invalidate)
        self.clock = qw.QTimeEdit(qc.QTime(a.hour, a.minute, a.second, choice.a % NS // 1_000_000))
        self.clock.setDisplayFormat("HH:mm:ss.zzz")
        self.clock.timeChanged.connect(self.invalidate)
        self.zone = qw.QComboBox()
        self.zone.setEditable(True)
        self.zone.addItems(["UTC", "America/Los_Angeles", "Arctic/Longyearbyen", "Asia/Jerusalem"])
        self.zone.setToolTip("Enter an IANA zone or a fixed UTC offset such as +05:30")
        self.zone.currentTextChanged.connect(self.invalidate)
        for label, widget in (("From", self.first), ("Through", self.last), ("Local start", self.clock),
                              ("Zone", self.zone)):
            self.controls.addWidget(qw.QLabel(label))
            self.controls.addWidget(widget)

        self.neighbor = qw.QComboBox()
        self.neighbor.addItem("None", "")
        if isinstance(inputs.source, Index):
            channels = {r.channel for r in inputs.source.runs if r.rate == choice.rate}
            for name in sorted(channels - {choice.channel}):
                self.neighbor.addItem(name, name)
        self.neighbor.currentIndexChanged.connect(self.invalidate)
        self.neighbor.setEnabled(self.neighbor.count() > 1)
        self.run = qw.QPushButton("Compare dates")
        self.run.clicked.connect(self._run)
        options = qw.QHBoxLayout()
        options.addWidget(qw.QLabel("Neighbor at same rate"))
        options.addWidget(self.neighbor)
        options.addWidget(qw.QLabel(f"{choice.seconds} elapsed seconds per start · up to 31 dates"))
        options.addStretch()
        options.addWidget(self.run)
        self.body.insertLayout(1, options)

    def _run(self):
        args = (self.inputs, self.choice, self.first.date().toPyDate(), self.last.date().toPyDate(),
                self.clock.time().toPyTime(), self.zone.currentText().strip(), self.neighbor.currentData())
        self.task(lambda: daily(*args), self._show)

    def _show(self, rows: list[DailyRow]):
        c = self.choice
        zone = self.zone.currentText().strip()
        clock = self.clock.text()
        neighbor = self.neighbor.currentData()
        raw = isinstance(self.inputs.source, Index)
        support = "Frames" if raw else "Timestamps"
        level = "Band power (raw units²)" if raw else "Peak median (dB)"
        headers = ["Local date", "Day", "Local start", "Zone", "Offset", f"Valid {support.lower()}",
                   f"Total {support.lower()}", "Peak (Hz)", level, "Quality", "UTC start", "UTC end"]
        if neighbor:
            headers.extend(["Neighbor", "Neighbor valid frames", "Common frames", "Neighbor peak (Hz)",
                            "Neighbor power (raw units²)", "Neighbor quality"])
        if c.series:
            headers.append("Observations · UTC, value, method")
        table = []
        for row in rows:
            start = row.start
            cells = [row.day.isoformat(), row.day.strftime("%a"), clock, zone, row.offset,
                     row.valid, row.total, row.line, row.level, row.status,
                     utc(start) if start is not None else None,
                     utc(start + c.seconds * NS) if start is not None else None]
            if neighbor:
                cells.extend([neighbor, row.neighbor_valid, row.common, row.neighbor_line,
                              row.neighbor_level, row.neighbor_status])
            if c.series:
                cells.append(row.observations)
            table.append(cells)
        dates = {r.day for r in rows if r.valid}
        caption = f"{len(dates)} of {len({r.day for r in rows})} distinct dates with valid {support.lower()}. "
        lines: dict[float, set] = {}
        for row in rows:
            if row.line is not None:
                lines.setdefault(row.line, set()).add(row.day)
        if lines:
            peak = max(lines, key=lambda hz: len(lines[hz]))
            ties = sum(len(days) == len(lines[peak]) for days in lines.values())
            unit = "date" if len(lines[peak]) == 1 else "dates"
            if len(lines[peak]) < 2:
                caption += "No peak repeated across dates. " if len(dates) > 1 else "Only one date with a peak. "
            else:
                caption += f"Most frequent peak {peak:g} Hz on {len(lines[peak])} {unit}"
                caption += f" ({ties} tied bins). " if ties > 1 else ". "
        if raw:
            caption += (f"{METHOD}. Strongest bin over valid frames in {c.low:g}–{c.high:g} Hz. "
                        "Band power requires complete support. Levels are channel-specific.")
        else:
            band = f"{c.low:g}–{c.high:g} Hz" if c.high > c.low else "all published frequencies"
            caption += f"Strongest median dB bin across {band}. Sample support unknown."
        if c.series:
            caption += f" {c.series} · supplied timestamps, relative clock unknown."
        # Lead with daily evidence so the adjacent channel is visible at laptop widths.
        order = [0, 1, 4, 5, 6, 7, 8]
        if neighbor:
            order.extend([14, 15])
        order.extend(i for i in range(len(headers)) if i not in order)
        self.display([headers[i] for i in order], [[row[i] for i in order] for row in table], caption)
        if c.series:
            self.table.setColumnWidth(len(headers)-1, 430)
