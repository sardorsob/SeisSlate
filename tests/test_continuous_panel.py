import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from tests.test_ui import HAS_DESKTOP
from seisslate.continuous_index import Index
from seisslate.continuous_review import Inputs, Selection


@skipUnless(HAS_DESKTOP, "Install SeisSlate with the desktop extra")
class PanelTest(TestCase):
    def test_export_snapshot_safety_and_stale_result(self):
        from PyQt5.QtWidgets import QApplication
        from seisslate.continuous_panel import Panel
        self.app = QApplication.instance() or QApplication([])
        choice = Selection("XX.A..Z", 100, 0, 60_000_000_000, 60, 2, 20, "=stage")
        panel = Panel(Inputs(Index((), {"local.mseed": "abc"}, ())), choice, None)
        self.addCleanup(panel.deleteLater)
        panel.display(["Lag (s)", "Label"], [[-1.5, "=1+1"], [None, "missing"]], "Synthetic")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "check.csv"
            panel.export(path)
            with path.open() as stream:
                one, two = csv.DictReader(stream)
            self.assertEqual(one["Lag (s)"], "-1.5")
            self.assertEqual(two["Lag (s)"], "")
            self.assertEqual(one["Label"], "'=1+1")
            self.assertEqual(one["series"], "'=stage")
            self.assertEqual(len(one["source_set_sha256"]), 64)
            with self.assertRaises(FileExistsError):
                panel.export(path)
            panel.invalidate()
            self.assertEqual(panel.table.rowCount(), 0)
            with self.assertRaises(ValueError):
                panel.export(Path(tmp) / "stale.csv")
        self.app.processEvents()
