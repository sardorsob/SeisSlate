"""Tools operating on the same frozen Continuous Review comparison."""

from PyQt5 import QtWidgets as qw

from .continuous import utc
from .continuous_daily_view import DailyPanel
from .continuous_influence_view import InfluencePanel
from .continuous_mask_view import MaskPanel
from .continuous_recovery_view import RecoveryPanel
from .continuous_view import _label


class Diagnostics(qw.QDialog):
    def __init__(self, parent, inputs, choice, result):
        super().__init__(parent)
        self.setWindowTitle("Continuous diagnostics — SeisSlate")
        self.resize(1080, 640)
        layout = qw.QVBoxLayout(self)
        layout.addWidget(_label(
            f"{choice.channel or 'Published grid'}    ·    A   {utc(choice.a)}    ·    B   {utc(choice.b)}"
            f"    ·    {choice.seconds} s each    ·    {choice.low:g}–{choice.high:g} Hz"
        ))
        self.tabs = qw.QTabWidget()
        layout.addWidget(self.tabs)
        self.mask = MaskPanel(inputs, choice, result)
        self.daily = DailyPanel(inputs, choice, result)
        self.recovery = RecoveryPanel(inputs, choice, result)
        self.influence = InfluencePanel(inputs, choice, result)
        self.tabs.addTab(self.mask, "Exclude bursts")
        self.tabs.addTab(self.daily, "Compare local times")
        self.tabs.addTab(self.recovery, "Test detection")
        self.tabs.addTab(self.influence, "Inspect models and stacks")
        footer = qw.QHBoxLayout()
        footer.addWidget(_label("Checks use the original windows. Save the comparison to keep applied exclusions."), 1)
        close = qw.QPushButton("Close")
        close.clicked.connect(self.reject)
        footer.addWidget(close)
        layout.addLayout(footer)
        for button in self.findChildren(qw.QPushButton):
            button.setAutoDefault(False)

    def reject(self):
        # The parent must never save or switch sources mid-application.
        if not self.mask.busy:
            super().reject()
