"""Review disjoint exclusions without changing the parent A/B measurement."""

from dataclasses import asdict

from matplotlib.backend_bases import MouseButton
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import SpanSelector
from PyQt5 import QtWidgets as qw

from .continuous import NS, utc
from .continuous_mask import Mark, sensitivity
from .continuous_panel import Panel
from .continuous_plot import _waveform
from .continuous_review import METHOD

MAX_MARKS = 256


class MaskPanel(Panel):
    selector: SpanSelector

    def __init__(self, inputs, choice, result):
        super().__init__(inputs, choice, result)
        self._applied: tuple[Mark, ...] = ()
        self._quiet = 0.0
        self._history: list[tuple[tuple[Mark, ...], float]] = []
        self.side = qw.QComboBox()
        self.side.addItems(["A", "B"])
        self.start, self.stop, self.quiet = (qw.QDoubleSpinBox() for _ in range(3))
        for label, box in (("Window", self.side), ("From (s)", self.start),
                           ("Until (s)", self.stop), ("Quiet start (s)", self.quiet)):
            self.controls.addWidget(qw.QLabel(label))
            self.controls.addWidget(box)
            if isinstance(box, qw.QDoubleSpinBox):
                box.setDecimals(6)
                box.setRange(0, choice.seconds)
                box.valueChanged.connect(self.invalidate)
        self.stop.setValue(1)
        self.quiet.setValue(choice.seconds - 1)
        self.side.currentIndexChanged.connect(self.invalidate)
        self.reason = qw.QLineEdit()
        self.reason.setPlaceholderText("Reason for exclusion")
        self.reason.setMaxLength(200)
        self.reason.textChanged.connect(self.invalidate)
        row = qw.QHBoxLayout()
        row.addWidget(self.reason, 1)
        self.preview = qw.QPushButton("Preview")
        self.apply = qw.QPushButton("Apply")
        self.undo = qw.QPushButton("Undo")
        self.restore = qw.QPushButton("Restore all")
        for button in (self.preview, self.apply, self.undo, self.restore):
            row.addWidget(button)
        self.preview.clicked.connect(lambda: self._add(False))
        self.apply.clicked.connect(lambda: self._add(True))
        self.undo.clicked.connect(self._undo)
        self.restore.clicked.connect(self._clear)
        self.body.insertLayout(1, row)
        self.info = qw.QLabel()
        self.info.setWordWrap(True)
        self.body.insertWidget(2, self.info)
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(7, 1.8), layout="constrained"))
        self.canvas.setMinimumHeight(155)
        self.canvas.setMaximumHeight(175)
        self.body.insertWidget(3, self.canvas)
        self.ax = self.canvas.figure.subplots()
        self.side.currentIndexChanged.connect(self._baseline)
        for box in (self.start, self.stop, self.quiet):
            box.valueChanged.connect(self._shade)
        self._baseline()
        self._update()

    def _select(self, start, stop):
        self.start.setValue(start)
        self.stop.setValue(stop)

    def _baseline(self):
        w = self.result.pair[self.side.currentIndex()]
        if hasattr(self, "selector"):
            self.selector.disconnect_events()
        self.ax.clear()
        self.selector = SpanSelector(self.ax, self._select, "horizontal", button=MouseButton.LEFT)
        self._shading = []
        if w.samples is None:
            band = self.choice.band_mask(w.frequency)
            if band.any():
                self.ax.plot(w.centers, w.db[band].mean(axis=0), ".", color="#1e527a", ms=4)
            self.ax.set_ylabel("Band mean (dB)")
        else:
            self.ax.plot(*_waveform(w.samples, w.rate), color="#1e527a", lw=0.8)
            self.ax.set_ylabel("Raw")
        self.ax.set_xlim(0, self.choice.seconds)
        self.ax.set_xlabel(f"Seconds from {utc(w.start_ns)} · Original {self.side.currentText()}")
        self.ax.yaxis.set_major_locator(MaxNLocator(3))
        self.ax.grid(axis="y", color="#e2e7eb")
        self.ax.spines[["top", "right"]].set_visible(False)
        self._shade()

    def _shade(self):
        for patch in self._shading:
            patch.remove()
        self._shading.clear()

        def shade(start, stop, **style):
            if start < stop:
                self._shading.append(self.ax.axvspan(start, stop, **style))
        for mark in self._applied:
            shade(mark.start, mark.stop, color="#9e3a1c", alpha=0.25)
        length = sum(m.stop - m.start for m in self._applied)
        if self.start.value() < self.stop.value():
            shade(self.start.value(), self.stop.value(), facecolor="none",
                            edgecolor="#9e3a1c", linestyle="--")
            length += self.stop.value() - self.start.value()
        shade(self.quiet.value(), self.quiet.value() + length,
                        facecolor="none", edgecolor="#166477", hatch="//")
        self.canvas.draw_idle()

    def state(self) -> dict:
        if not self._applied:
            return {}
        return {"side": self.side.currentIndex(), "marks": [asdict(m) for m in self._applied],
                "quiet": self._quiet}

    def restore_state(self, state: dict):
        if not isinstance(state, dict) or self.busy:
            raise ValueError("Expected saved exclusions and an idle panel")
        if not state:
            self._clear()
            return

        def offset(value):
            return (type(value) in (float, int) and 0 <= value <= self.choice.seconds
                    and round(value, 6) == value)

        if (state.keys() != {"side", "marks", "quiet"} or type(state["side"]) is not int
                or state["side"] not in (0, 1) or not offset(state["quiet"])
                or not isinstance(state["marks"], list) or not 1 <= len(state["marks"]) <= MAX_MARKS):
            raise ValueError("Invalid saved exclusion settings")
        marks = []
        for row in state["marks"]:
            if (not isinstance(row, dict) or row.keys() != {"start", "stop", "reason"}
                    or not offset(row["start"]) or not offset(row["stop"])
                    or row["start"] >= row["stop"] or not isinstance(row["reason"], str)
                    or not row["reason"].strip() or len(row["reason"]) > 200):
                raise ValueError("Invalid saved exclusion")
            marks.append(Mark(**row))
        ordered = sorted(marks, key=lambda m: m.start)
        if any(a.stop > b.start for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Overlapping saved exclusions")
        self._clear()
        self.side.setCurrentIndex(state["side"])
        self.quiet.setValue(state["quiet"])
        self._applied, self._quiet = tuple(marks), self.quiet.value()
        self._update()
        self._run(self._applied, self._quiet, "Replay")

    def _clear(self):
        self._history.clear()
        self._applied = ()
        self.reason.clear()
        self.start.setValue(0)
        self.stop.setValue(0)
        self.invalidate()
        self._update()

    def _update(self):
        self.side.setEnabled(not self._applied)
        self.undo.setEnabled(bool(self._applied))
        self.restore.setEnabled(bool(self._applied))
        self._shade()
        self.info.setText(
            f"{len(self._applied)} applied · Drag to mark [start, end). "
            "Dashed outline is the draft, solid marks are applied. "
            "Hatching shows the quiet control of equal length. Set its start and preview again to adjust it."
        )

    def _add(self, apply):
        if self._applied and self.start.value() == self.stop.value() and not self.reason.text():
            self._run(self._applied, self.quiet.value(), "Applied" if apply else "Preview")
            return
        if len(self._applied) >= MAX_MARKS:
            self.invalidate()
            self.status.setText(f"At most {MAX_MARKS} intervals per review")
            return
        mark = Mark(self.start.value(), self.stop.value(), self.reason.text().strip())
        self._run((*self._applied, mark), self.quiet.value(), "Applied" if apply else "Preview")

    def _undo(self):
        if self._history:
            marks, quiet = self._history.pop()
        else:
            marks, quiet = self._applied[:-1], self._quiet
        if not marks:
            self._clear()
            return
        self.quiet.setValue(quiet)
        self._run(marks, quiet, "Undo")

    def _run(self, marks, quiet, action):
        side = self.side.currentIndex()
        window = self.result.pair[side]

        def show(rows):
            if action != "Preview":
                if action == "Applied" and self._applied and (marks, quiet) != (self._applied, self._quiet):
                    self._history.append((self._applied, self._quiet))
                self._applied, self._quiet = marks, quiet
                self.reason.clear()
                self.stop.setValue(self.start.value())
                self._update()
            grid = window.samples is None
            method = "Mean published dB across band bins and timestamps" if grid else METHOD
            headers = ("Window", "State", "Scenario", "Timestamps" if grid else "Frames",
                       "Unique s", "Mean dB" if grid else "Raw unit²", "Support check",
                       "Excluded [start, stop) UTC", "Lost s by UTC hour")
            spans = " | ".join(
                f"[{utc(window.start_ns + round(m.start * NS))}, "
                f"{utc(window.start_ns + round(m.stop * NS))}) {m.reason}" for m in marks
            )
            left = window.start_ns + round(quiet * NS)
            right = left + sum(round(m.stop * NS) - round(m.start * NS) for m in marks)
            control = f"[{utc(left)}, {utc(right)}) reviewer-selected"
            report = []
            for name, summary, bounds in zip(("Before", "After", "Quiet control"), rows,
                                             ("", spans, control)):
                losses = " | ".join(f"{hour} {lost:g}" for hour, lost in summary.lost_by_hour.items())
                report.append(("AB"[side], action, name, summary.frames, summary.seconds,
                               summary.value, summary.status, bounds, losses))
            self.display(headers, report, f"{method} · {self.choice.low:g}–{self.choice.high:g} Hz · "
                         + ("Published timestamps only. Sample duration unknown." if grid else
                            "Sensitivity only. Review lost time by hour for a change in coverage."))

        self.task(lambda: sensitivity(window, self.choice, marks, quiet), show)
