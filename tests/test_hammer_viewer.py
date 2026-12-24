"""Exercise the comparison dialog through the hammer scan and preview workflow."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase, skipUnless
from unittest.mock import patch


HAS_DESKTOP = all(find_spec(name) for name in ("pyrocko", "PyQt5"))
BASE = 1_700_000_000
MS = 1_000_000


@skipUnless(HAS_DESKTOP, "Install SeisSlate with the desktop extra")
class HammerComparisonViewerTest(TestCase):
    def setUp(self):
        import numpy as np
        from obspy import Trace, UTCDateTime

        from seisslate.review import Blow, Pick, Receiver, ReviewHistory, ReviewState
        from seisslate.sources import SourceCatalog, load_source

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        sources = []
        receivers = []
        for role, station, offset, gain in (("original", "ORIG", 0, 1), ("calibration", "CALB", 0.1, 100)):
            samples = (gain * np.linspace(-1, 1, 5000)).astype("float64")
            trace = Trace(samples, header={"network": "XX", "station": station, "channel": "EHZ",
                                           "starttime": UTCDateTime(BASE + offset), "sampling_rate": 1000})
            path = Path(directory.name) / f"{role}.mseed"
            trace.write(str(path), format="MSEED")
            source = load_source(path)
            sources.append(source)
            receivers.append(Receiver(role, trace.id, source.sha256))
        self.catalog = SourceCatalog(tuple(sources))
        a, b = self.catalog.segments
        self.state = ReviewState((
            Blow("B01", Pick(a.time_ns(2500) + 250_001), Pick(None), None, None, included=False),
            Blow("B02", Pick(a.time_ns(3000), a.ref(3000), a.ref(3000)),
                 Pick(b.time_ns(2900), b.ref(2900), b.ref(2900)), None, None, included=False),
        ), receivers=tuple(receivers))
        self.history = ReviewHistory(self.state)

    def scan(self, wb, *, original=(), calibration=(), **entries):
        from PyQt5.QtTest import QTest

        from seisslate.hammer import HammerScan

        a, _ = self.catalog.segments
        result = HammerScan(a.time_ns(500), a.time_ns(4500), original, calibration, **entries)
        with patch("seisslate.hammer_view.scan_hammer", return_value=result):
            wb.viewer.set_time_range(BASE + .5, BASE + 4.5)
            wb.hammer_action.trigger()
            deadline = monotonic() + 5
            while not wb.hammer_action.isEnabled() and monotonic() < deadline:
                QTest.qWait(10)
        return wb.hammer_review.panel

    def compare(self, panel):
        from PyQt5.QtWidgets import QApplication, QDialog, QPushButton

        self.assertIsNotNone(panel, "A scan with marks or proposals needs a review panel")
        button = next((btn for btn in panel.findChildren(QPushButton) if btn.text() == "Compare picks…"), None)
        self.assertIsNotNone(button, "Expose the comparison viewer in the suggestions dock")
        button.click()
        QApplication.processEvents()
        dialog = QApplication.activeModalWidget()
        self.assertIsInstance(dialog, QDialog)
        self.assertEqual(dialog.windowTitle(), "Compare hammer picks")
        return dialog

    def normal(self):
        from seisslate.hammer import Suggestion

        a, b = self.catalog.segments
        return (
            Suggestion("original", a.ref(2540), a.time_ns(2540), a.time_ns(2546), "onset", 30.0),
            Suggestion("calibration", b.ref(2500), b.time_ns(2500), b.time_ns(2508), "onset", 20.0),
        )

    def test_empty_scan_exposes_marks_and_draws_a_shared_axis_without_snapping(self):
        from seisslate.ui import launch_workbench

        def exercise(wb):
            panel = self.scan(wb)
            dialog = self.compare(panel)
            self.assertEqual(dialog.table.rowCount(), 3)
            self.assertTrue(dialog.table.item(0, 2).text().startswith("Missed mark"))
            self.assertIn("off grid", dialog.table.item(0, 4).text())
            self.assertIn("Imported UTC (off grid)", dialog.detail.text())
            self.assertFalse(dialog.choose.isEnabled())
            self.assertEqual(dialog.axes[0].get_xlim(), (-400, 400))
            dialog.zoom.setCurrentIndex(dialog.zoom.findData(10))
            first, second = dialog.axes
            self.assertEqual(first.get_xlim(), (-10, 10))
            self.assertEqual(first.get_xlim(), second.get_xlim())
            self.assertEqual(list(first.get_xticks()), [-10, -5, 0, 5, 10])
            self.assertLess(first.get_ylim()[1], second.get_ylim()[1])
            self.assertAlmostEqual(first.lines[0].get_xdata()[0], -9.250001)
            self.assertEqual(len(first.lines[0].get_xdata()), 20)
            dialog.reject()
            self.assertEqual(wb.state(), self.state)
            self.assertIsNone(wb.history.draft)

        launch_workbench(initial=(self.catalog, self.history), check=exercise)

    def test_filters_and_utc_search_limit_candidates_to_visible_rows(self):
        from PyQt5.QtWidgets import QApplication

        from seisslate.ui import launch_workbench

        original, calibration = self.normal()

        def exercise(wb):
            panel = self.scan(wb, original=(original,), calibration=(calibration,))
            dialog = self.compare(panel)
            dialog.mode.setCurrentIndex(dialog.mode.findData("over30"))
            self.assertEqual(dialog.table.rowCount(), 1)
            self.assertIn("+39.749999", dialog.table.item(0, 4).text())
            scrollbar = dialog.table.horizontalScrollBar()
            scrollbar.setValue(scrollbar.maximum())
            self.assertGreater(scrollbar.value(), 0)
            dialog.receiver.setCurrentIndex(dialog.receiver.findData("calibration"))
            QApplication.processEvents()
            self.assertEqual(dialog.table.rowCount(), 0)
            self.assertFalse(dialog.choose.isEnabled())
            self.assertEqual(scrollbar.value(), 0)
            dialog.mode.setCurrentIndex(dialog.mode.findData("unmatched"))
            self.assertEqual(dialog.table.rowCount(), 1)
            dialog.search.setText("22:13:22.601")
            self.assertEqual(dialog.table.rowCount(), 0)
            self.assertFalse(dialog.choose.isEnabled())
            dialog.search.setText("22:13:22.600")
            self.assertEqual(dialog.table.rowCount(), 1)
            self.assertTrue(dialog.choose.isEnabled())
            self.assertEqual(panel.checked(), {})
            dialog.reject()

        launch_workbench(initial=(self.catalog, self.history), check=exercise)

    def test_only_explicit_choice_stages_weak_and_preserves_mixed_provenance(self):
        from seisslate.ui import launch_workbench

        original, calibration = self.normal()
        a, _ = self.catalog.segments

        def exercise(wb):
            panel = self.scan(wb, original=(original,), calibration=(calibration,))
            self.compare(panel).reject()
            panel.close()
            weak = replace(original, ref=a.ref(2550), utc_ns=a.time_ns(2550), tier="weak", supported=True)
            alt = replace(original, ref=a.ref(2640), utc_ns=a.time_ns(2640), trigger_ns=a.time_ns(2649),
                          tier="alternative", winner_ns=original.utc_ns)
            panel = self.scan(wb, original=(original,), calibration=(calibration,), weak=(weak,), alternatives=(alt,))
            dialog = self.compare(panel)
            dialog.mode.setCurrentIndex(dialog.mode.findData("alternatives"))
            self.assertEqual(dialog.table.rowCount(), 1)
            self.assertTrue(dialog.choose.isEnabled())
            dialog.reject()
            self.assertEqual(panel.checked(), {})
            dialog = self.compare(panel)
            dialog.mode.setCurrentIndex(dialog.mode.findData("supported"))
            self.assertEqual(dialog.table.rowCount(), 1)
            dialog.choose.click()
            self.assertEqual(panel.checked(), {"original": weak})
            self.assertIsNone(wb.history.draft)
            from PyQt5.QtCore import Qt

            row = panel.proposals.index(calibration)
            panel.table.item(row, 0).setCheckState(Qt.Checked)
            panel.new_button.click()
            self.assertIsNotNone(wb.history.draft)
            self.assertIn("weak", wb.history.draft.reason.lower())
            self.assertIn("defaults", wb.history.draft.reason)
            self.assertIn("sample 2550", wb.history.draft.reason)
            self.assertIn("sample 2500", wb.history.draft.reason)
            self.assertEqual(wb.history.draft.state.blow("B03").pair_status, "ambiguous")
            wb.buttons["cancel"].click()
            self.assertEqual(wb.state(), self.state)

        launch_workbench(initial=(self.catalog, self.history), check=exercise)

    def test_reject_target_change_and_stale_revision_cannot_reuse_choices(self):
        from seisslate.ui import launch_workbench

        original, calibration = self.normal()

        def exercise(wb):
            panel = self.scan(wb, original=(original,), calibration=(calibration,))
            dialog = self.compare(panel)
            dialog.mode.setCurrentIndex(dialog.mode.findData("over30"))
            dialog.choose.click()
            self.assertEqual(panel.checked(), {"original": original})
            wb.select_blow("B02", zoom=False)
            self.assertEqual(panel.checked(), {})
            self.assertFalse(panel.update_button.isEnabled())
            panel.table.setCurrentCell(panel.proposals.index(original), 1)
            panel.reject_button.click()
            dialog = self.compare(panel)
            dialog.mode.setCurrentIndex(dialog.mode.findData("over30"))
            self.assertFalse(dialog.choose.isEnabled())
            wb.set_session(self.catalog, type(self.history)(self.state))
            self.assertFalse(dialog.isVisible())
            self.assertIsNone(wb.hammer_review.panel)
            self.assertIsNone(wb.history.draft)

        launch_workbench(initial=(self.catalog, self.history), check=exercise)

    def test_nearby_times_explain_a_missed_mark_and_an_alternative(self):
        from seisslate.ui import launch_workbench

        original, calibration = self.normal()
        a, _ = self.catalog.segments

        def exercise(wb):
            weak = replace(original, ref=a.ref(2900), utc_ns=a.time_ns(2900), trigger_ns=a.time_ns(2906),
                           tier="weak", contrast=3.5)
            alt = replace(original, ref=a.ref(3020), utc_ns=a.time_ns(3020), trigger_ns=a.time_ns(3026),
                          tier="alternative", winner_ns=original.utc_ns, contrast=12.0)
            panel = self.scan(wb, original=(original,), calibration=(calibration,), weak=(weak,), alternatives=(alt,))
            dialog = self.compare(panel)
            dialog.mode.setCurrentIndex(dialog.mode.findData("misses"))
            dialog.receiver.setCurrentIndex(dialog.receiver.findData("original"))
            self.assertIn("Default onset −460 ms (outside zoom)", dialog.detail.text())
            self.assertIn("Weak candidate −100 ms", dialog.detail.text())
            self.assertIn("Suppressed alternative +20 ms", dialog.detail.text())
            dialog.mode.setCurrentIndex(dialog.mode.findData("alternatives"))
            self.assertEqual(dialog.table.item(0, 0).text(), "22:13:23.020")
            self.assertIn("2023-11-14T22:13:23.020000000Z", dialog.table.item(0, 0).toolTip())
            self.assertIn("Nearest mark B02 −20 ms from onset", dialog.detail.text())
            self.assertIn("Contrast 12", dialog.detail.text())
            self.assertIn("Retained result", dialog.detail.text())
            self.assertEqual(dialog.detail.text().count("2023-11-14T22:13:23.020000000Z"), 1)
            self.assertIn("B01", dialog.target.text())
            dialog.choose.click()
            self.assertEqual(panel.checked(), {"original": alt})
            self.assertEqual(wb.selected_blow_id, "B01")
            self.assertIsNone(wb.history.draft)

        launch_workbench(initial=(self.catalog, self.history), check=exercise)
