"""Import analyst predictions or member correlations against a fixed UTC selection."""

from pathlib import Path

from PyQt5 import QtWidgets as qw

from .continuous_influence import Report, influence, template
from .continuous_panel import Panel
from .continuous_view import _label


class InfluencePanel(Panel):
    def __init__(self, inputs, choice, result):
        super().__init__(inputs, choice, result)
        self.selection = qw.QComboBox()
        self.selection.addItems(["A", "B"])
        self.kind = qw.QComboBox()
        self.kind.addItems(["model", "stack"])
        self.save = qw.QPushButton("Save example…")
        self.load = qw.QPushButton("Load CSV…")
        self.save.clicked.connect(self._save)
        self.load.clicked.connect(self._load)
        for combo in (self.selection, self.kind):
            combo.currentIndexChanged.connect(self.invalidate)
        self.controls.addWidget(qw.QLabel("Window"))
        self.controls.addWidget(self.selection)
        self.controls.addWidget(self.kind)
        self.controls.addWidget(self.save)
        self.controls.addWidget(self.load)
        self.controls.addStretch()
        self.help = _label()
        self.body.insertWidget(1, self.help)
        self.kind.currentIndexChanged.connect(self._guide)
        self._guide()

    def _guide(self):
        if self.kind.currentText() == "model":
            instructions = ("Keep observed dB and frequencies (x in Hz). Supply predicted dB in value "
                            "for each named model on every bin. Use the same bands throughout.")
        else:
            instructions = ("Set the partner channel, method and member names. Supply correlations "
                            "at identical signed lags (x in seconds) for each member. Pair every +lag "
                            "with −lag. Use nonzero lags shorter than the window.")
        self.help.setText("Save a UTF-8 example and replace the illustrative controls. " + instructions)

    def _save(self):
        kind = self.kind.currentText()
        name, _ = qw.QFileDialog.getSaveFileName(
            self, "Save to a new file", f"illustrative-{kind}.csv", "CSV (*.csv)"
        )
        if not name:
            return
        try:
            text = template(self.choice, self.result.pair[self.selection.currentIndex()], kind)
            with Path(name).open("x", encoding="utf-8", newline="") as stream:
                stream.write(text)
            self.status.setText(f"Saved illustrative controls to {name}")
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))

    def _load(self):
        name, _ = qw.QFileDialog.getOpenFileName(self, "Load analyst CSV", "", "CSV (*.csv)")
        if not name:
            return
        window = self.result.pair[self.selection.currentIndex()]
        kind = self.kind.currentText()

        def read():
            with Path(name).open("rb") as stream:
                data = stream.read(8_000_001)
            if len(data) > 8_000_000:
                raise ValueError("CSV exceeds 8 MB")
            return influence(data, self.choice, window, kind)

        self.task(read, self._show)

    def _show(self, report: Report) -> None:
        model = self.kind.currentText() == "model"
        headers = ("Model" if model else "Curve", "Omitted band" if model else "Omitted member",
                   "Bins" if model else "Members", "RMSE (dB)" if model else "Lag contrast",
                   "Change", "Review note")
        full = {r.name: r.score for r in report.rows if r.omitted is None}
        largest = max((abs(r.change) for r in report.rows if r.change is not None), default=0)
        rows = []
        for r in report.rows:
            note = r.reason
            if r.omitted is not None and r.change is not None:
                if largest and abs(r.change) == largest:
                    note = "Largest absolute change"
                baseline = full[r.name]
                if not model and baseline is not None and r.score is not None and baseline * r.score < 0:
                    note = "Sign reversal" + (" · " + note if note else "")
            rows.append((r.name, r.omitted or "Full", r.count, r.score, r.change, note))
        self.display(headers, rows, f"Window {self.selection.currentText()} · {report.summary}")
