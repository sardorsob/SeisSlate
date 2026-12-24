from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from tests.test_ui import HAS_DESKTOP
from tests.test_sources import write_source, EPOCH
from seisslate.continuous import utc


@skipUnless(HAS_DESKTOP, "Install SeisSlate with the desktop extra")
class ContinuousViewTest(TestCase):
    def test_review_is_separate_and_replay_restores_measurements(self):
        from PyQt5.QtTest import QTest
        from PyQt5.QtWidgets import QFileDialog
        from seisslate.ui import launch_workbench

        def wait(view):
            for _ in range(500):
                QTest.qWait(10)
                if not view.busy:
                    return
            self.fail("Timed out waiting for continuous review")

        def check(wb):
            before = wb._active
            wb.continuous_action.trigger()
            view = wb.continuous
            self.assertTrue(view.isVisible())
            with patch.object(QFileDialog, "getExistingDirectory", return_value=str(root)):
                view.folder_button.click()
            wait(view)
            self.assertIsNotNone(view.result, view.status.text())
            self.assertEqual(view.table.rowCount(), 1)
            self.assertEqual(len(view.figure.axes), 5)
            self.assertTrue(view.save_button.isEnabled())
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(saved), "")):
                view.save_button.click()
            view.a.setText("invalid")
            self.assertFalse(view.export_button.isEnabled())
            view.compare_button.click()
            self.assertIsNone(view.result)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(saved), "")):
                view.restore_button.click()
            wait(view)
            self.assertEqual(view.a.text(), utc(EPOCH))
            self.assertTrue(view.export_button.isEnabled(), view.status.text())
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(tracks), "")):
                view.csv_button.click()
            wait(view)
            self.assertEqual(len(view.figure.axes), 7)
            self.assertEqual(len(view.result.pair[0].observations), 1)
            table = view.observation_table()
            self.assertEqual(table.item(0, 5).text(), "manual")
            self.assertEqual(table.item(0, 1).text(), utc(EPOCH))
            view.highlight_observation(table, 0)
            self.assertEqual(len(view.markers), 3)
            table.deleteLater()
            from PyQt5.QtCore import QTimer
            from PyQt5.QtWidgets import QApplication, QTableWidget, QPushButton

            def choose_gap():
                dialog = QApplication.activeModalWidget()
                spans = dialog.findChild(QTableWidget)
                spans.selectRow(1)
                next(b for b in dialog.findChildren(QPushButton) if b.text() == "Start B here").click()

            QTimer.singleShot(0, choose_gap)
            view.intervals_button.click()
            wait(view)
            self.assertEqual(view.b.text(), utc(EPOCH + 120_000_000_000))
            self.assertIn("gap", view.result.pair[1].status)
            self.assertIsNotNone(view.result.pair[0].power)
            write_source(root / "later.mseed", [(120_000_000_000, 50, [1, -1]*3000)])
            with patch.object(QFileDialog, "getExistingDirectory", return_value=str(root)):
                view.folder_button.click()
            wait(view)
            self.assertEqual(view.rate, 100)
            self.assertIsNotNone(view.result.pair[0].power)
            view.rates.setCurrentIndex(view.rates.findData(50.0))
            self.assertEqual(view.a.text(), utc(EPOCH + 120_000_000_000))
            view.compare_button.click()
            wait(view)
            self.assertIsNotNone(view.result.pair[0].power)
            self.assertEqual(view.rate, 50)
            view.close()
            self.assertIs(wb._active, before)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_source(root / "source.mseed", [(0, 100, [2, 4, 3, -5] * 3000)])
            saved = root / "comparison.json"
            tracks = root / "stage.csv"
            tracks.write_text("utc,series,value,unit,method\n2000-01-01T00:00:00Z,stage,1,m,manual\n")
            launch_workbench(check=check)
