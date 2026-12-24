"""Exercise the actual Qt reconciliation controls with synthetic marker times."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from seisslate.example import load_example
from seisslate.marker_import import MarkerLink, prepare_marker_import
from seisslate.review import ReviewHistory


HAS_DESKTOP = all(find_spec(name) is not None for name in ("pyrocko", "PyQt5", "matplotlib"))


@skipUnless(HAS_DESKTOP, "Install the desktop extra")
class MarkerReconciliationDialogTest(TestCase):
    def setUp(self):
        from pyrocko.gui.util import get_app

        self.app = get_app()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.original = self.folder / "original.txt"
        self.calibration = self.folder / "calibration.txt"
        self.catalog, history = load_example()
        self.history = ReviewHistory(replace(history.current.state, blows=()))
        self.original.write_text(
            "2000-01-01 00:00:00.100\n2000-01-01 00:00:00.103\n"
            "1999-12-31 16:00:00.500-08:00\n2000-01-01 00:00:03.100\n",
            encoding="utf-8",
        )
        self.calibration.write_text(
            "2000-01-01 00:00:00.100\n2000-01-01 00:00:00.101\n"
            "2000-01-01 00:00:00.498\n2000-01-01 00:00:02.100\n2000-01-01 00:00:03.200\n",
            encoding="utf-8",
        )
        self.plan = prepare_marker_import(
            self.original, self.calibration, self.catalog, self.history,
            allow_clip_window=True, allow_reconcile=True,
        )

    def run_dialog(self, exercise):
        from PyQt5.QtCore import QTimer
        from PyQt5.QtWidgets import QDialog, QWidget

        from seisslate.marker_reconcile import reconcile_markers

        parent = QWidget()
        errors = []

        def drive():
            dialog = parent.findChild(QDialog)
            try:
                self.assertIsNotNone(dialog)
                self.assertTrue(dialog.isVisible())
                exercise(dialog)
            except Exception as error:
                errors.append(error)
            finally:
                if dialog is not None and dialog.isVisible():
                    dialog.reject()

        QTimer.singleShot(0, drive)
        result = reconcile_markers(parent, self.plan)
        if errors:
            raise errors[0]
        return result

    def test_manual_link_split_and_propose_keep_original_graph_and_signed_lag(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QLabel, QLineEdit, QListWidget, QPushButton, QTableWidget

        def exercise(dialog):
            original = dialog.findChild(QListWidget, "originalMarkers")
            calibration = dialog.findChild(QListWidget, "calibrationMarkers")
            bound = dialog.findChild(QLineEdit, "lagBoundMs")
            table = dialog.findChild(QTableWidget, "markerLinks")
            link = dialog.findChild(QPushButton, "linkSelected")
            split = dialog.findChild(QPushButton, "splitSelected")
            propose = dialog.findChild(QPushButton, "proposeLinks")
            counts = dialog.findChild(QLabel, "reconciliationCounts")
            lag = dialog.findChild(QLabel, "selectedLag")
            self.assertIn("Retained Original 3 · Calibration 4", counts.text())
            self.assertIn("Original 1 · Calibration 1", counts.text())
            self.assertIn("2000-01-01T00:00:00.500000000Z", original.item(2).text())
            self.assertEqual(bound.text(), "")
            self.assertFalse(propose.isEnabled())
            self.assertFalse(link.isEnabled())
            self.assertFalse(split.isEnabled())

            original.setCurrentRow(0)
            calibration.setCurrentRow(0)
            link.click()
            self.assertEqual(table.item(0, 3).text(), "Manual")
            self.assertEqual((original.count(), calibration.count()), (2, 3))
            bound.setText("NaN")
            propose.click()
            self.assertEqual(table.rowCount(), 1)
            bound.setText("2")
            propose.click()
            self.assertEqual(table.rowCount(), 2)
            self.assertIn("#3", table.item(1, 0).text())
            self.assertEqual(table.item(1, 2).text(), "+2")
            self.assertEqual(original.item(0).data(Qt.ItemDataRole.UserRole), 2)
            self.assertEqual(calibration.item(0).data(Qt.ItemDataRole.UserRole), 2)

            table.selectRow(1)
            split.click()
            self.assertEqual(table.rowCount(), 1)
            original.setCurrentRow(1)
            calibration.setCurrentRow(2)
            self.assertIn("Original − Calibration", lag.text())
            self.assertIn("-1600 ms", lag.text())
            link.click()
            self.assertEqual(table.item(1, 2).text(), "-1600")
            dialog.findChild(QPushButton, "continueToCsv").click()

        result = self.run_dialog(exercise)
        self.assertIsNotNone(result)
        self.assertEqual(result.links, (MarkerLink(1, 1), MarkerLink(3, 4)))
        self.assertEqual(result.proposal_bounds_ns, (2_000_000,))
        self.assertIsNone(self.history.draft)

    def test_cancel_discards_dialog_edits_without_writing_files_or_previewing(self):
        from PyQt5.QtWidgets import QDialogButtonBox, QListWidget, QPushButton

        before = {file.name: file.read_bytes() for file in self.folder.iterdir()}

        def exercise(dialog):
            dialog.findChild(QListWidget, "originalMarkers").setCurrentRow(0)
            dialog.findChild(QListWidget, "calibrationMarkers").setCurrentRow(0)
            dialog.findChild(QPushButton, "linkSelected").click()
            buttons = dialog.findChild(QDialogButtonBox)
            buttons.button(QDialogButtonBox.Cancel).click()

        self.assertIsNone(self.run_dialog(exercise))
        self.assertIsNone(self.history.draft)
        self.assertTrue(self.plan.needs_reconciliation)
        self.assertEqual({file.name: file.read_bytes() for file in self.folder.iterdir()}, before)
