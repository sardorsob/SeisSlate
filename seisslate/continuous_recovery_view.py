"""Fixed protocol for the paired synthetic recovery check."""

from PyQt5 import QtWidgets as qw

from .continuous_panel import Panel
from .continuous_recovery import PROTOCOL, Recovery, recovery
from .continuous_view import _label


class RecoveryPanel(Panel):
    def __init__(self, inputs, choice, result):
        super().__init__(inputs, choice, result)
        self.run = qw.QPushButton("Run paired injections")
        self.run.clicked.connect(self._run)
        self.controls.addWidget(self.run)
        self.controls.addStretch()
        self.body.insertWidget(1, _label(
            "Test positive pulses on copies of A and B. Read Gains against Sham negatives. "
            "Each row reuses the same blocks for its window and noise group."
        ))

    def _run(self):
        self.task(lambda: recovery(self.inputs, self.choice, self.result), self._show_report)

    def _show_report(self, report: Recovery) -> None:
        headers = ("Window", "Noise", "Shape", "Peak (raw)", "Trials", "Hits", "Sham hits",
                   "Both hit", "Sham negatives", "Gains", "Gain %")
        rows: list[tuple[object, ...]] = [
            (r.window, r.noise, r.shape, r.peak, r.trials, r.hits, r.trials - r.eligible,
             r.paired_hits, r.eligible, r.gains, 100 * r.gains / r.eligible if r.eligible else None)
            for r in report.rows
        ]
        if not rows:
            rows.append(("Withheld",) + (None,) * (len(headers) - 1))
        caption = " · ".join(report.notes)
        if report.scale is not None:
            caption = (
                f"{report.support_s} s unique support · {report.sham_hits} triggers in "
                f"{report.support_s // 2} unique shams · median SD {report.scale:.8g} raw. "
                f"{caption}"
            )
        self.display(headers, rows, f"{caption}\n{PROTOCOL}")
