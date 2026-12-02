"""Check that a long source load cannot replace a review edited while it was pending."""

from importlib.util import find_spec
from pathlib import Path
from threading import Event
from time import monotonic
from unittest import TestCase, skipUnless
from unittest.mock import patch

HAS_DESKTOP = all(find_spec(module) for module in ("pyrocko", "PyQt5"))


@skipUnless(HAS_DESKTOP, "Install SeisSlate with the desktop extra")
class SourceLoadingWorkbenchTest(TestCase):
    def test_busy_decode_preserves_edits_then_allows_new_open(self):
        from PyQt5.QtTest import QTest
        from PyQt5.QtWidgets import QFileDialog, QInputDialog

        from seisslate.example import load_example
        from seisslate.sources import load_source
        from seisslate.ui import launch_workbench

        root = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
        paths = [(str(root / f"{name}.mseed"), "") for name in ("original", "calibration")]
        first_started = Event()
        release = Event()

        def await_ui(predicate):
            limit = monotonic() + 4
            while not predicate() and monotonic() < limit:
                QTest.qWait(10)
            self.assertTrue(predicate())

        def decode(path):
            first_started.set()
            if not release.wait(4):
                raise RuntimeError("Test did not release source decode")
            return load_source(path)

        def exercise(wb):
            initial = wb.history
            try:
                with patch("seisslate.ui.BACKGROUND_SOURCE_BYTES", 0, create=True), patch(
                    "seisslate.source_loading.load_source", side_effect=decode
                ), patch.object(QFileDialog, "getOpenFileName", side_effect=paths * 2), patch.object(
                    QInputDialog, "getMultiLineText", return_value=("", True)
                ):
                    wb.open_pair_action.trigger()
                    await_ui(first_started.is_set)
                    self.assertIs(wb.history, initial)
                    self.assertIsNotNone(wb._load_dialog)
                    wb.reason.setText("Keep this in-progress edit")
                    release.set()
                    await_ui(lambda: wb._load_dialog is None)
                    self.assertIs(wb.history, initial)
                    self.assertEqual(wb.reason.text(), "Keep this in-progress edit")
                    self.assertIn("changed", wb.status.text().lower())
                    wb.open_pair_action.trigger()
                    await_ui(lambda: wb.history is not initial)
                    self.assertEqual(wb.table.rowCount(), 0)
            finally:
                release.set()

        launch_workbench(initial=load_example(), check=exercise)
