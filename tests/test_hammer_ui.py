"""Exercise asynchronous hammer review on local synthetic waveforms."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from time import monotonic
from unittest import TestCase, skipUnless
from unittest.mock import patch


HAS_DESKTOP = all(find_spec(name) for name in ("pyrocko", "PyQt5"))
PICKER = "fluvial_seismology.scripts.processing.hammer_picker"
BASE = 1_700_000_000


@skipUnless(HAS_DESKTOP, "Install SeisSlate with the desktop extra")
class HammerWorkbenchTest(TestCase):
    def setUp(self):
        import numpy as np
        from obspy import Trace, UTCDateTime

        from seisslate.review import Receiver, ReviewHistory, ReviewState
        from seisslate.sources import SourceCatalog, load_source

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        sources = []
        receivers = []
        for role, station, offset, onset in (("original", "ORIG", 0, 2600), ("calibration", "CALB", 0.1, 2507)):
            data = np.random.default_rng(7).normal(size=5000)
            data[onset:onset + 40] += 100 * np.cos(np.arange(40) * 0.4)
            trace = Trace(data, header={"network": "XX", "station": station, "channel": "EHZ",
                                        "starttime": UTCDateTime(BASE + offset), "sampling_rate": 1000})
            path = self.directory / f"{role}.mseed"
            trace.write(str(path), format="MSEED")
            source = load_source(path)
            sources.append(source)
            receivers.append(Receiver(role, trace.id, source.sha256))
        self.catalog = SourceCatalog(tuple(sources))
        self.state = ReviewState((), receivers=tuple(receivers))
        self.history = ReviewHistory(self.state)

    def wait_for(self, wb, predicate):
        from PyQt5.QtTest import QTest

        deadline = monotonic() + 5
        while not predicate() and monotonic() < deadline:
            QTest.qWait(10)
        self.assertTrue(predicate(), wb.status.text())

    def proposals(self):
        from seisslate.hammer import HammerScan, Suggestion

        a, b = self.catalog.segments

        def proposal(role, segment, index, status="onset"):
            return Suggestion(role, segment.ref(index), segment.time_ns(index), segment.time_ns(index - 7), status, 20.)

        return HammerScan(a.time_ns(500), a.time_ns(4500), (
            proposal("original", a, 1800, "edge"), proposal("original", a, 2600), proposal("original", a, 2800),
        ), (proposal("calibration", b, 2507),))

    def test_analyze_file_inspect_reject_preview_apply_undo_and_reopen(self):
        from PyQt5.QtCore import Qt, QTimer
        from PyQt5.QtTest import QTest
        from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

        from seisslate.ui import launch_workbench

        proposal_set = self.proposals()
        main_thread = get_ident()
        requests = []

        def scan(catalog, state, start, stop):
            requests.append((get_ident(), start, stop))
            return proposal_set

        def choose_analyze_action():
            dialog = QApplication.activeModalWidget()
            button = next((button for button in dialog.buttons() if button.text() == "Suggest picks…"), None)
            (button.click if button is not None else dialog.close)()

        def exercise(wb):
            file_menu = next(action.menu() for action in wb.window.menuBar().actions() if action.text() == "&File")
            self.assertIn(wb.hammer_action, file_menu.actions())
            self.assertIn(wb.hammer_rescan_action, file_menu.actions())
            self.assertTrue(wb.hammer_action.isEnabled())
            self.assertFalse(wb.hammer_rescan_action.isEnabled())

            def show_results(*, analyze=False, rescan=False):
                if analyze:
                    wb.window.resize(1024, 768)
                    QApplication.processEvents()
                if not rescan:
                    wb.viewer.set_time_range(BASE + 0.5, BASE + 4.5)
                if rescan:
                    self.assertTrue(wb.hammer_rescan_action.isEnabled())
                    wb.hammer_rescan_action.trigger()
                elif analyze:
                    QTimer.singleShot(0, choose_analyze_action)
                    wb.analyze_action.trigger()
                else:
                    wb.hammer_action.trigger()
                self.wait_for(wb, lambda: wb.hammer_review.panel is not None)
                return wb.hammer_review.panel

            with patch("seisslate.hammer_view.scan_hammer", side_effect=scan):
                original_minimum = wb.review_tabs.minimumHeight()
                panel = show_results(analyze=True)
                QTest.qWait(40)
                self.assertLessEqual(panel.raw.canvas.geometry().bottom(), panel.raw.height() - 1)
                self.assertLessEqual(wb.window.height(), max(768, wb.window.minimumSizeHint().height()))
                self.assertNotEqual(requests[0][0], main_thread)
                self.assertEqual(requests[0][1:], (proposal_set.start_ns, proposal_set.stop_ns))
                self.assertEqual(panel.table.item(0, 2).text(), "Edge trigger")
                self.assertFalse(panel.table.item(0, 0).flags() & Qt.ItemIsUserCheckable)
                self.assertIn("Z", panel.table.item(0, 3).text())
                self.assertEqual(panel.table.item(0, 4).text(), "—")
                self.assertEqual(panel.table.item(1, 4).text(), "20")
                panel.reject_button.click()
                self.assertEqual(panel.table.rowCount(), 3)
                self.assertIsNone(wb.history.draft)
                panel.close()
                self.assertEqual(wb.review_tabs.minimumHeight(), original_minimum)
                self.assertIsNone(wb.hammer_review.panel)
                self.assertEqual(wb.state(), self.state)

                panel = show_results()
                panel.table.setCurrentCell(1, 1)
                self.assertEqual(panel.raw.view.point, proposal_set.original[1].ref)
                start, stop = wb.viewer.get_time_range()
                self.assertLess(start, BASE + 2.6)
                self.assertGreater(stop, BASE + 2.6)
                panel.table.item(1, 0).setCheckState(Qt.Checked)
                self.assertFalse(panel.update_button.isEnabled())
                panel.new_button.click()
                self.assertEqual(wb.history.draft.state.blow("B01").pair_status, "unmatched")
                self.assertFalse(wb.hammer_action.isEnabled())
                self.assertFalse(wb.hammer_rescan_action.isEnabled())
                self.assertNotIn("Suggest picks…", {label for label, _ in wb.paired_analysis_actions()[1]})
                wb.buttons["cancel"].click()
                self.assertEqual(wb.state(), self.state)

                panel = show_results(rescan=True)
                self.assertEqual(requests[-1][1:], (proposal_set.start_ns, proposal_set.stop_ns))
                panel.table.item(3, 0).setCheckState(Qt.Checked)
                panel.table.item(1, 0).setCheckState(Qt.Checked)
                self.assertEqual(panel.table.item(3, 0).checkState(), Qt.Unchecked)
                panel.table.item(2, 0).setCheckState(Qt.Checked)
                wb.reason.setText("An unrelated edit reason")
                panel.new_button.click()
                self.assertIsNone(wb.hammer_review.panel)
                self.assertEqual(wb.table.rowCount(), 0)
                self.assertEqual(wb.state(), self.state)
                for detail in ("hammer_picker.pick", "UTC scan", "sample 2600", "sample 2507", "trigger"):
                    self.assertIn(detail, wb.history.draft.reason)
                self.assertNotIn("An unrelated", wb.history.draft.reason)
                wb.buttons["apply"].click()
                first = wb.state().blow("B01")
                self.assertEqual(first.pair_status, "ambiguous")
                self.assertFalse(first.included)
                self.assertIsNone(first.distance_original_m)
                self.assertIsNone(first.original.imported_ns)
                self.assertEqual(wb.state().pick_decisions, ())

                wb.buttons["raw_review"].click()
                self.assertFalse(wb.hammer_action.isEnabled())
                self.assertFalse(wb.hammer_rescan_action.isEnabled())
                wb.close_raw_review()
                self.assertTrue(wb.hammer_action.isEnabled())
                panel = show_results(rescan=True)
                panel.table.item(3, 0).setCheckState(Qt.Checked)
                self.assertEqual(panel.update_button.text(), "Preview update to B01")
                panel.update_button.click()
                wb.buttons["apply"].click()
                updated = wb.state().blow("B01")
                self.assertEqual(updated.original.reviewed_ref, proposal_set.original[2].ref)
                self.assertEqual(updated.calibration, first.calibration)
                self.assertEqual(updated.pair_status, "ambiguous")
                wb.buttons["undo"].click()
                self.assertEqual(wb.state().blow("B01"), first)

            session = self.directory / "hammer-review.json"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(session), "")):
                wb.save_action.trigger()
            self.assertTrue(session.is_file(), wb.status.text())
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(session), "")), patch.object(
                QMessageBox, "question", return_value=QMessageBox.Discard,
            ):
                wb.open_session_action.trigger()
            self.assertIsNot(wb.history, self.history)
            self.assertFalse(wb.hammer_rescan_action.isEnabled())
            self.assertEqual(wb.state().blow("B01"), first)
            self.assertIn("hammer_picker.pick", wb.history.current.reason)
            wb.buttons["redo"].click()
            self.assertEqual(wb.state().blow("B01"), updated)

        launch_workbench(initial=(self.catalog, self.history), check=exercise)

    def test_comparison_follows_highlighted_proposal_and_selected_blow(self):
        from PyQt5.QtCore import Qt

        from seisslate.review import Blow, Pick, ReviewHistory
        from seisslate.ui import launch_workbench

        a, _ = self.catalog.segments
        result = self.proposals()
        calibration = result.calibration[0]
        before = replace(self.state, blows=(
            Blow("B01", Pick(a.time_ns(2600) + 3_250_001), Pick(None), None, None, included=False),
            Blow("B02", Pick(a.time_ns(2597), a.ref(2597), a.ref(2597)),
                 Pick(calibration.utc_ns, calibration.ref, calibration.ref), None, None, included=False),
        ))
        history = ReviewHistory(before)

        def exercise(wb):
            with patch("seisslate.hammer_view.scan_hammer", return_value=result):
                wb.hammer_action.trigger()
                self.wait_for(wb, lambda: wb.hammer_review.panel is not None)
            panel = wb.hammer_review.panel
            panel.table.setCurrentCell(1, 1)
            self.assertIn("B01 · Original onset 3.250001 ms earlier than imported UTC (off grid)", panel.notice.text())
            panel.table.setCurrentCell(2, 1)
            self.assertNotIn("Calibration onset", panel.notice.text())
            wb.select_blow("B02", zoom=False)
            self.assertIn("B02 · Calibration onset matches current sample", panel.notice.text())
            panel.table.setCurrentCell(1, 1)
            self.assertIn("B02 · Original onset 3 ms later than current sample", panel.notice.text())
            panel.table.setCurrentCell(0, 1)
            self.assertNotIn("Original onset", panel.notice.text())
            self.assertEqual(wb.state(), before)
            self.assertIsNone(history.draft)

            panel.table.item(2, 0).setCheckState(Qt.Checked)
            panel.update_button.click()
            panel.table.setCurrentCell(1, 1)
            self.assertIn("onset is already in use", panel.notice.text())
            self.assertIsNone(history.draft)
            panel.close()

        launch_workbench(initial=(self.catalog, history), check=exercise)

    def test_cancel_and_discard_stale_result_after_revision_or_session_change(self):
        from PyQt5.QtWidgets import QPushButton

        from seisslate.review import Blow, Pick, ReviewHistory, add_blow
        from seisslate.ui import launch_workbench

        release = Event()
        started = Event()

        def scan(*args):
            started.set()
            if not release.wait(5):
                raise RuntimeError("Test did not release the worker")
            return self.proposals()

        def exercise(wb):
            for change in ("cancel", "revision", "session"):
                with self.subTest(change=change), patch("seisslate.hammer_view.scan_hammer", side_effect=scan):
                    release.clear()
                    started.clear()
                    wb.hammer_action.trigger()
                    try:
                        self.wait_for(wb, started.is_set)
                        self.assertIsNotNone(wb.hammer_review.progress)
                        self.assertFalse(wb.hammer_action.isEnabled())
                        if change == "cancel":
                            wb.hammer_review.progress.findChild(QPushButton).click()
                            self.assertIn("cancelled", wb.status.text())
                        elif change == "revision":
                            blow = Blow("manually added", Pick(None), Pick(None), None, None, included=False)
                            wb.preview(add_blow(wb.state(), blow), "Add a blow during scan")
                            wb.buttons["apply"].click()
                            self.assertEqual(wb.state().blows, (blow,))
                        else:
                            wb.set_session(self.catalog, ReviewHistory(self.state))
                        self.assertIsNone(wb.hammer_review.progress)
                    finally:
                        release.set()
                    self.wait_for(wb, wb.hammer_action.isEnabled)
                    self.assertIsNone(wb.hammer_review.panel)
                    self.assertIsNone(wb.history.draft)

        launch_workbench(initial=(self.catalog, self.history), check=exercise)

    def test_missing_picker_narrow_window_empty_and_real_picker_when_installed(self):
        from seisslate.hammer import HammerScan
        from seisslate.ui import launch_workbench

        def exercise(wb):
            def scan_for_status(text):
                wb.hammer_action.trigger()
                self.wait_for(wb, lambda: text in wb.status.text())
                self.assertIsNone(wb.hammer_review.panel)
                self.assertIsNone(wb.history.draft)

            wb.viewer.set_time_range(BASE + 2.5, BASE + 2.7)
            scan_for_status("Zoom out")
            wb.viewer.set_time_range(BASE + 0.5, BASE + 4.5)
            with patch.dict(sys.modules, {PICKER: None}):
                scan_for_status('pip install -e ".[desktop,hammer]"')
            with patch("seisslate.hammer_view.scan_hammer", side_effect=lambda c, s, a, b: HammerScan(a, b, (), ())):
                scan_for_status("No hammer suggestions")

            try:
                available = find_spec(PICKER) is not None
            except ModuleNotFoundError:
                available = False
            if available:
                wb.hammer_action.trigger()
                self.wait_for(wb, lambda: wb.hammer_review.panel is not None)
                self.assertEqual([(p.ref.sample_index, p.status) for p in wb.hammer_review.panel.proposals],
                                 [(2600, "onset"), (2507, "onset")])
                wb.hammer_review.panel.close()

        launch_workbench(initial=(self.catalog, self.history), check=exercise)
