from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from tests.test_ui import HAS_DESKTOP
from tests.test_sources import write_source


@skipUnless(HAS_DESKTOP, "Install the desktop extra")
class DiagnosticsTest(TestCase):
    def test_dialog_preserves_original_and_replays_only_applied_masks(self):
        from PyQt5 import QtWidgets as qw
        from PyQt5.QtTest import QTest
        from seisslate.continuous_view import ContinuousReview
        self.app = qw.QApplication.instance() or qw.QApplication([])
        view = ContinuousReview()
        self.addCleanup(view.close)

        def wait():
            for i in range(500):
                QTest.qWait(10)
                if not view.busy:
                    break
            self.assertFalse(view.busy)
            self.assertIsNotNone(view.result, view.status.text())

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_source(root / "wave.mseed", [(0, 100, [0, 2, 0, -2] * 3000)])
            self.assertFalse(view.diagnostics_button.isEnabled())
            with patch.object(qw.QFileDialog, "getExistingDirectory", return_value=tmp):
                view.folder_button.click()
            wait()
            original = view.result
            with patch.object(qw.QDialog, "exec_", return_value=0):
                view.diagnostics_button.click()
            dialog = view.diagnostics
            self.assertEqual(dialog.tabs.count(), 4)
            state = {"side": 0, "marks": [{"start": 4.0, "stop": 6.0, "reason": "pulse"}], "quiet": 40.0}
            dialog.show()
            dialog.mask.restore_state(state)
            dialog.reject()
            self.assertTrue(dialog.isVisible())
            while dialog.mask.busy:
                QTest.qWait(10)
            dialog.reject()
            self.assertFalse(dialog.isVisible())
            self.assertIs(view.result, original)
            path = root / "review.json"
            with patch.object(qw.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                view.save_button.click()
            view.a.setText("invalid")
            self.assertFalse(view.diagnostics_button.isEnabled())
            with patch.object(qw.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                view.restore_button.click()
            wait()
            self.assertEqual(view.diagnostics.mask.state(), state)
            self.assertEqual(view.result.pair[0].power, original.pair[0].power)
            from seisslate.continuous_metadata import Inventory
            while view.diagnostics.mask.busy:
                QTest.qWait(10)
            view._attach("xml", root / "new.xml", Inventory((), "different", {}))
            self.assertFalse(view._marks.get(view.choice))
            wait()
