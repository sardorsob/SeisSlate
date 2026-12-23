"""Exercise the synthetic review through the real Qt controls and Snuffler view."""

import csv
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch


HAS_DESKTOP = all(importlib.util.find_spec(name) for name in ("pyrocko", "PyQt5"))


@skipUnless(HAS_DESKTOP, "Install SeisSlate with the desktop extra")
class WorkbenchTest(TestCase):
    def inspect_analysis(self, wb, choice, *expected):
        from PyQt5.QtCore import QTimer
        from PyQt5.QtWidgets import QApplication, QMessageBox

        action = getattr(wb, "analyze_action", None)
        self.assertIsNotNone(action, "Analyze must be available even on startup.")
        self.assertTrue(action.isEnabled())
        captured = {}

        def inspect():
            dialog = QApplication.activeModalWidget()
            if isinstance(dialog, QMessageBox):
                captured["text"] = dialog.text() + "\n" + dialog.informativeText()
                buttons = {button.text(): button for button in dialog.buttons()}
                captured["choices"] = set(buttons)
                button = buttons.get(choice)
                if button is None:
                    dialog.close()
                else:
                    button.click()

        QTimer.singleShot(0, inspect)
        action.trigger()
        self.assertIn(choice, captured.get("choices", {}))
        for fragment in expected:
            self.assertIn(fragment, captured["text"])
        return captured["choices"]

    def test_open_pair_draws_both_waveforms_in_a_long_overview(self):
        import numpy as np
        from obspy import Stream, Trace
        from PyQt5.QtWidgets import QFileDialog, QInputDialog

        from seisslate.ui import launch_workbench

        with TemporaryDirectory() as directory:
            files = []
            for station in ("ORIG", "CALB"):
                file = Path(directory) / f"{station}.mseed"
                samples = np.arange(180_001, dtype=np.int32) % 23
                header = {"network": "XX", "station": station, "channel": "EHZ", "sampling_rate": 1000}
                Stream([Trace(samples, header)]).write(str(file), format="MSEED")
                files.append((str(file), ""))

            def exercise(wb):
                with patch.object(QFileDialog, "getOpenFileName", side_effect=files), patch.object(
                    QInputDialog, "getMultiLineText", return_value=("", True)
                ):
                    wb.open_pair_action.trigger()
                start, end = wb.viewer.get_time_range()
                self.assertLess(start, 0)
                self.assertGreater(end, 180)
                wb.viewer.grab()
                plotted = set().union(*wb.viewer.track_to_nslc_ids.values())
                self.assertEqual(plotted, {("XX", "ORIG", "", "EHZ"), ("XX", "CALB", "", "EHZ")})

            launch_workbench(check=exercise)

    def test_analyze_guides_a_raw_pair_through_manual_fit_and_reopen(self):
        from PyQt5.QtWidgets import QFileDialog, QInputDialog, QMessageBox
        from pyrocko.gui.snuffler.marker import Marker

        from seisslate.ui import launch_workbench

        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"

        def exercise(wb):
            with patch.object(QFileDialog, "getOpenFileName", side_effect=[
                (str(fixture / "original.mseed"), ""), (str(fixture / "calibration.mseed"), ""),
            ]), patch.object(QInputDialog, "getMultiLineText", return_value=("", True)):
                choices = self.inspect_analysis(wb, "Open pair…", "MiniSEED 2", "distinct channel IDs")
            self.assertTrue({"Open single channel…", "Open review…", "Try synthetic example"} <= set(choices))
            self.assertEqual(wb.table.rowCount(), 0)
            self.assertEqual(wb.history.current.revision_id, 0)

            with patch.object(QInputDialog, "getText", return_value=("B01", True)):
                self.inspect_analysis(wb, "Add blow…", "No observations", "Use point", "Apply",
                                      "Imported reference curves unavailable")
            self.assertEqual(wb.table.rowCount(), 0)
            draft = wb.history.draft
            choices = self.inspect_analysis(wb, "Return to preview", "Applied revision 0", "Apply or Cancel")
            self.assertNotIn("Add blow…", choices)
            self.assertIs(wb.history.draft, draft)
            wb.buttons["apply"].click()
            wb.fit_toggle.setChecked(False)
            _, end = wb.viewer.get_time_range()
            wb.viewer.set_time_range(end + 10, end + 20)
            choices = self.inspect_analysis(wb, "Show paired review", "1 incomplete", "At least two valid included pairs",
                                            "Use point", "Toggle fit inclusion")
            self.assertNotIn("Review next issue", choices)
            start, end = wb.viewer.get_time_range()
            self.assertLess(start, 946684800)
            self.assertGreater(end, 946684802.999)
            self.assertTrue(wb.canvas.isVisible())
            self.assertIn("Numerical fit unavailable", [label.get_text() for label in wb.axes.texts])
            self.assertFalse(wb.axes.axison)
            self.assertFalse(wb.axes.lines)

            def complete(blow_id, points, distances):
                wb.select_blow(blow_id, zoom=False)
                for role, offset in zip(("original", "calibration"), points, strict=True):
                    wb.role.setCurrentIndex(wb.role.findData(role))
                    channel = tuple(wb.receivers[role].channel.split("."))
                    stamp = 946_684_800 + offset
                    marker = Marker([channel], stamp, stamp)
                    wb.viewer.add_marker(marker)
                    wb.viewer.set_selected_markers([marker])
                    with patch.object(QMessageBox, "question", return_value=QMessageBox.Ok):
                        wb.buttons["point"].click()
                    wb.buttons["apply"].click()
                with patch.object(QInputDialog, "getItem", return_value=("confirmed", True)):
                    wb.buttons["pairing"].click()
                wb.buttons["apply"].click()
                with patch.object(QInputDialog, "getText", side_effect=[(str(d), True) for d in distances]):
                    wb.buttons["geometry"].click()
                wb.buttons["apply"].click()
                wb.buttons["inclusion"].click()
                wb.buttons["apply"].click()

            complete("B01", (0.36, 0.40), (42, 60))
            self.inspect_analysis(wb, "Show paired review", "1 usable", "Numerical fit unavailable")
            with patch.object(QInputDialog, "getText", return_value=("B02", True)):
                wb.buttons["add"].click()
            wb.buttons["apply"].click()
            complete("B02", (0.815, 0.80), (69.5, 60))
            wb.review_tabs.setCurrentIndex(1)
            wb.fit_toggle.setChecked(False)
            self.inspect_analysis(wb, "Show paired review", "2 usable", "500.00 m/s",
                                  "zero residual degrees of freedom", "Field velocity withheld")
            self.assertEqual(wb.review_tabs.currentIndex(), 0)
            self.assertTrue(wb.fit_toggle.isChecked())
            self.assertTrue(wb.axes.axison)
            self.assertEqual(wb.table.rowCount(), 2)

            wb.select_blow("B01", role="original")
            wb.buttons["raw_review"].click()
            wb.evidence_reviewer.setText("Reviewer")
            self.inspect_analysis(wb, "Return to raw evidence", "Show raw span", "Confirm review", "Apply")
            self.assertEqual(wb.evidence_reviewer.text(), "Reviewer")
            self.assertIsNone(wb.history.draft)
            wb.reason.setText("Checked source samples")
            wb.buttons["confirm_raw_review"].click()
            raw_draft = wb.history.draft
            self.assertIsNotNone(raw_draft)
            wb.evidence_dock.hide()
            self.inspect_analysis(wb, "Review raw preview", "500.00 m/s", "Apply or Cancel")
            self.assertTrue(wb.evidence_dock.isVisible())
            self.assertIs(wb.history.draft, raw_draft)
            wb.buttons["cancel"].click()
            wb.close_raw_review()

            with TemporaryDirectory() as directory:
                session = Path(directory) / "manual pair.json"
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(session), "")):
                    wb.save_action.trigger()
                before = wb.history
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(session), "")):
                    wb.open_session_action.trigger()
                self.assertIsNot(wb.history, before)
                self.assertEqual(wb.history.current, before.current)
                self.inspect_analysis(wb, "Show paired review", "500.00 m/s", "Field velocity withheld")

        launch_workbench(check=exercise)

    def test_analyze_rms_keeps_window_edits_and_preview_separate(self):
        from PyQt5.QtWidgets import QFileDialog

        from seisslate.ui import launch_workbench

        source = Path(__file__).resolve().parents[1] / "fixtures" / "rms-comparison" / "integer.mseed"

        def exercise(wb):
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")):
                self.inspect_analysis(wb, "Open single channel…", "MiniSEED 2")
            self.inspect_analysis(wb, "Show Event / Background", "Missing window", "equal-length", "Preview windows")
            self.assertEqual(wb.review_tabs.currentIndex(), wb.rms_tab)
            base = wb.history.current
            panel = wb.rms_panel
            panel.event.start.setText("0")
            panel.event.stop.setText("2")
            panel.background.start.setText("6")
            panel.background.stop.setText("8")
            self.inspect_analysis(wb, "Show Event / Background", "Window edits pending", "Missing window")
            self.assertIsNone(wb.history.draft)
            panel.preview_button.click()
            draft = wb.history.draft
            self.assertIsNotNone(draft)
            self.inspect_analysis(wb, "Show Event / Background", "Missing window", "Apply or Cancel")
            self.assertIs(wb.history.draft, draft)
            self.assertIs(wb.history.current, base)
            wb.buttons["apply"].click()
            self.inspect_analysis(wb, "Show Event / Background", "Contrast", "Epoch unknown", "raw units unknown")

        launch_workbench(check=exercise)

    def test_analyze_guides_requested_issues_with_a_partial_fit(self):
        from dataclasses import replace

        from seisslate.example import load_example
        from seisslate.review import Pick, ReviewHistory
        from seisslate.sources import SampleSpan, utc_ns
        from seisslate.ui import launch_workbench

        catalog, history = load_example()
        state = history.current.state
        first, second, third = state.blows[:3]
        omitted = replace(first, blow_id="omit", included=False, pair_status="unmatched", pair_reason="Omitted")
        cal_ref = third.calibration.reviewed_ref
        assert cal_ref is not None
        masked = SampleSpan(cal_ref.segment_id, cal_ref.sample_index, cal_ref.sample_index + 1)
        off_grid = Pick(utc_ns("2000-01-01T00:00:00.880500Z"))
        gap = Pick(utc_ns("2000-01-01T00:00:02.165Z"))
        cases = (
            (replace(third, pair_status="ambiguous", pair_reason="Check strike"), (), "pairing", None, "same strike"),
            (replace(third, calibration=Pick(None)), (), "point", "calibration", "arrival is missing"),
            (replace(third, calibration=off_grid), (), "point", "calibration", "between samples"),
            (replace(third, original=gap), (), "point", "original", "recording gap"),
            (third, (masked,), "restore", "calibration", "masked interval"),
            (replace(third, distance_original_m=None), (), "geometry", None, "both distances"),
        )

        def exercise(wb):
            for blow, masks, button, role, explanation in cases:
                with self.subTest(explanation=explanation):
                    history = ReviewHistory(replace(state, blows=(omitted, first, second, blow), masks=masks))
                    wb.set_session(catalog, history)
                    applied = history.current
                    self.assertEqual(wb.selected_blow_id, "omit")
                    self.inspect_analysis(wb, "Review next issue", "2 usable", "500.00 m/s", "B03", explanation)
                    self.assertEqual(wb.selected_blow_id, "B03")
                    self.assertEqual(wb.review_tabs.currentIndex(), 0)
                    self.assertIs(wb.window.focusWidget(), wb.buttons[button])
                    if role:
                        self.assertEqual(wb.role.currentData(), role)
                    start, stop = wb.viewer.get_time_range()
                    self.assertGreater(stop, 946_684_800.91)
                    self.assertLess(start, 946_684_800.91)
                    self.assertLess(stop - start, 1.5)
                    self.assertIs(history.current, applied)
                    self.assertIsNone(history.draft)

        launch_workbench(check=exercise)

    def test_compact_window_keeps_waveform_and_paired_actions_usable(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest
        from PyQt5.QtWidgets import QApplication

        from seisslate.example import load_example
        from seisslate.ui import launch_workbench

        def exercise(wb):
            wb.window.resize(1024, 768)
            QApplication.processEvents()
            self.assertEqual((wb.window.width(), wb.window.height()), (1024, 768))
            self.assertEqual(wb.window.dockWidgetArea(wb.review_dock), Qt.RightDockWidgetArea)
            self.assertGreaterEqual(wb.viewer.width(), 350)
            self.assertGreaterEqual(wb.viewer.height(), 300)
            self.assertFalse(wb.canvas.isVisible())
            self.assertIn("B01", wb.details.text())
            self.assertTrue(wb.role.isVisibleTo(wb.window))
            for widget in (wb.reason, wb.status, *(wb.buttons[name] for name in (
                "point", "mask", "restore", "inclusion", "geometry", "pairing", "raw_review",
                "mark_unresolved", "apply", "cancel", "undo", "redo",
            ))):
                self.assertTrue(widget.isVisibleTo(wb.window))
                self.assertTrue(widget.visibleRegion().contains(widget.rect()), widget.accessibleName()
                                or (widget.text() if hasattr(widget, "text") else type(widget).__name__))
                self.assertGreaterEqual(widget.width(), widget.minimumSizeHint().width())
                self.assertGreaterEqual(widget.height(), widget.minimumSizeHint().height())

            wb.fit_toggle.setFocus()
            QTest.keyClick(wb.fit_toggle, Qt.Key_Space)
            self.assertTrue(wb.canvas.isVisible())
            wb.canvas.setFixedHeight(175)
            QApplication.processEvents()
            wb.canvas.draw()
            self.assertEqual(wb.canvas.height(), 175)
            self.assertIn("(ms)", wb.axes.get_xlabel())
            self.assertIn("Original − Calibration", wb.axes.get_xlabel())
            self.assertIn("(m)", wb.axes.get_ylabel())
            legend = wb.axes.get_legend()
            self.assertEqual([label.get_text() for label in legend.get_texts()],
                             ["Imported all", "Imported strict", "Reviewed"])
            renderer = wb.canvas.get_renderer()
            for label in (wb.axes.xaxis.label, wb.axes.yaxis.label, legend):
                bounds = label.get_window_extent(renderer)
                self.assertTrue(wb.fig.bbox.contains(bounds.x0, bounds.y0), bounds)
                self.assertTrue(wb.fig.bbox.contains(bounds.x1, bounds.y1), bounds)
            QTest.keyClick(wb.fit_toggle, Qt.Key_Space)
            self.assertFalse(wb.canvas.isVisible())
            wb.buttons["later"].setFocus()
            QTest.keyClick(wb.buttons["later"], Qt.Key_Space)
            self.assertTrue(wb.buttons["apply"].isEnabled())
            self.assertIn("Preview", wb.status.text())
            wb.buttons["cancel"].setFocus()
            QTest.keyClick(wb.buttons["cancel"], Qt.Key_Space)
            self.assertIsNone(wb.history.draft)

        launch_workbench(load_example(), check=exercise)

    def test_apply_mask_undo_and_reopen(self):
        from PyQt5.QtCore import QPoint, Qt
        from PyQt5.QtTest import QTest
        from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

        from seisslate.ui import launch_workbench
        from seisslate.example import load_example

        catalog, history = load_example()

        def exercise(workbench):
            viewer = workbench.viewer
            QApplication.processEvents()

            def click(name):
                button = workbench.buttons[name]
                self.assertTrue(button.isEnabled(), name)
                QTest.mouseClick(button, Qt.LeftButton)
                QApplication.processEvents()

            canvas = workbench.canvas
            canvas.draw()
            row = next(row for row in workbench.result.reviewed.observations if row.blow_id == "B03")
            x, y = workbench.axes.transData.transform((row.lag_ns / 1e6, row.dx_m))
            # Convert Matplotlib's physical pixels to Qt's logical mouse coordinates.
            ratio = canvas.device_pixel_ratio
            height = canvas.get_width_height()[1]
            point = QPoint(round(x / ratio), round(height - y / ratio))
            QTest.mouseClick(canvas, Qt.LeftButton, pos=point)
            self.assertEqual(workbench.selected_blow_id, "B03")
            self.assertTrue(workbench.table.item(2, 0).isSelected())

            first_row = workbench.table.visualItemRect(workbench.table.item(0, 0)).center()
            QTest.mouseClick(workbench.table.viewport(), Qt.LeftButton, pos=first_row)
            QApplication.processEvents()
            self.assertEqual(workbench.selected_blow_id, "B01")
            low, high = viewer.get_time_range()
            self.assertLess(high - low, 0.1)
            self.assertLess(low, 946684800.360)
            self.assertGreater(high, 946684800.400)
            baseline_slope = workbench.result.reviewed.slope_m_per_s
            click("later")
            self.assertIsNotNone(history.draft)
            self.assertFalse(workbench.export_action.isEnabled())
            self.assertEqual(workbench.result.reviewed.slope_m_per_s, baseline_slope)
            click("cancel")
            self.assertIsNone(history.draft)
            self.assertEqual(history.current.state.blows[0].original.reviewed_ref.sample_index, 360)

            click("later")
            click("apply")
            moved = history.current.state.blows[0]
            nudged_slope = workbench.result.reviewed.slope_m_per_s
            self.assertEqual(moved.original.reviewed_ref.sample_index, 361)
            self.assertEqual(moved.calibration.reviewed_ref.sample_index, 400)
            self.assertNotEqual(nudged_slope, baseline_slope)
            self.assertEqual(workbench.table.item(0, 2).text(), "-39.000")

            click("later")
            click("apply")
            self.assertEqual(history.current.state.blows[0].original.reviewed_ref.sample_index, 362)
            click("undo")
            self.assertEqual(history.current.state.blows[0], moved)

            time_s = catalog.time_ns(moved.original.reviewed_ref) / 1e9
            nslc = tuple(moved.original.reviewed_ref.channel.split("."))
            track = next(index for index in range(2) if nslc in viewer.get_nslc_ids_for_track(index))
            y = round(viewer.height() * (track + 0.5) / 2)

            point_time = time_s + 0.0014
            point = QPoint(round((point_time - low) * viewer.width() / (high - low)), y)
            QTest.mouseMove(viewer, point)
            QTest.mouseDClick(viewer, Qt.LeftButton, pos=point)
            QTest.mouseRelease(viewer, Qt.LeftButton, pos=point)
            QTest.mouseClick(viewer, Qt.LeftButton, pos=point)
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Ok) as confirm:
                click("point")
            confirm.assert_called_once()
            self.assertEqual(history.draft.state.blows[0].original.reviewed_ref.sample_index, 362)
            click("cancel")

            start = QPoint(round((time_s - 0.00035 - low) * viewer.width() / (high - low)), y)
            stop = QPoint(round((time_s + 0.00035 - low) * viewer.width() / (high - low)), y)
            QTest.mouseMove(viewer, start)
            QTest.mouseDClick(viewer, Qt.LeftButton, pos=start)
            QTest.mouseRelease(viewer, Qt.LeftButton, pos=start)
            QTest.mousePress(viewer, Qt.LeftButton, pos=start)
            QTest.mouseMove(viewer, stop)
            QTest.mouseRelease(viewer, Qt.LeftButton, pos=stop)
            interval, = workbench.overlay.get_selected_markers()
            self.assertEqual(list(interval.get_nslc_ids()), [nslc])
            self.assertLess(interval.get_tmin(), time_s)
            self.assertGreater(interval.get_tmax(), time_s)
            workbench.role.setCurrentIndex(workbench.role.findData("calibration"))
            click("mask")
            self.assertIsNone(history.draft)
            self.assertIn("Calibration", workbench.status.text())
            workbench.role.setCurrentIndex(workbench.role.findData("original"))
            click("mask")
            self.assertIsNone(history.draft)
            self.assertIn("reason", workbench.status.text().lower())
            workbench.reason.setText("Transient obscures the original pick")
            click("mask")
            self.assertEqual(history.draft.state.interval_actions[-1].reason, "Transient obscures the original pick")
            self.assertIn("Masked interval", history.draft.reason)
            preview = list(workbench.managed_markers)
            self.assertTrue(any(marker.kind == 4 and marker.get_tmin() < marker.get_tmax() for marker in preview))
            click("apply")
            self.assertNotIn("B01", workbench.result.reviewed.blow_ids)
            self.assertEqual(history.current.state.blows[0].calibration, moved.calibration)

            viewer.add_marker(interval)
            viewer.set_selected_markers([interval])
            click("restore")
            self.assertIsNone(history.draft)
            self.assertIn("reason", workbench.status.text().lower())
            workbench.reason.setText("Confirmed artefact does not affect the arrival")
            click("restore")
            self.assertEqual(history.draft.state.interval_actions[-1].action, "restore")
            self.assertIn("Restored interval", history.draft.reason)
            click("apply")
            self.assertIn("B01", workbench.result.reviewed.blow_ids)
            click("undo")
            self.assertNotIn("B01", workbench.result.reviewed.blow_ids)
            click("undo")
            self.assertEqual(workbench.result.reviewed.slope_m_per_s, nudged_slope)
            self.assertIn("B01", workbench.result.reviewed.blow_ids)

            before_exclusion = workbench.result.reviewed.observations[0]
            click("inclusion")
            self.assertIsNone(history.draft)
            self.assertIn("reason", workbench.status.text().lower())
            workbench.reason.setText("Geometry requires field confirmation")
            click("inclusion")
            self.assertEqual(history.draft.state.blow("B01").reason, "Geometry requires field confirmation")
            self.assertIn("Excluded", history.draft.reason)
            click("apply")
            after_exclusion = workbench.result.reviewed.observations[0]
            self.assertEqual(after_exclusion.lag_ns, before_exclusion.lag_ns)
            self.assertFalse(after_exclusion.requested_included)
            self.assertFalse(after_exclusion.effective_included)
            click("undo")

            with TemporaryDirectory() as destination:
                path = Path(destination) / "Saved review é.json"
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                    workbench.save_action.trigger()
                self.assertTrue(path.is_file(), workbench.status.text())
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                    workbench.open_session_action.trigger()
                self.assertIsNot(workbench.history, history)
                self.assertEqual(workbench.history.current.state, history.current.state)
                self.assertEqual(workbench.result.reviewed.slope_m_per_s, nudged_slope)
                self.assertEqual(workbench.selected_blow_id, "B01")
                self.assertTrue(workbench.table.item(0, 0).isSelected())
                self.assertTrue(workbench.buttons["later"].isEnabled())
                self.assertTrue(workbench.buttons["undo"].isEnabled())
                self.assertTrue(workbench.buttons["redo"].isEnabled())
                exported = Path(destination) / "Applied review é.csv"
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(exported), "")):
                    workbench.export_action.trigger()
                with exported.open(newline="", encoding="utf-8") as table:
                    row = next(csv.DictReader(table))
                self.assertEqual(row["revision_id"], str(history.current.revision_id))
                self.assertEqual(row["lag_ns"], "-39000000")
                self.assertEqual(row["original_sample_index"], "361")

            screenshot = os.environ.get("SEISSLATE_TEST_SCREENSHOT")
            if screenshot:
                self.assertTrue(workbench.window.grab().save(screenshot))

        launch_workbench((catalog, history), check=exercise)

    def test_empty_window_exposes_open_actions(self):
        from seisslate.ui import launch_workbench

        def exercise(workbench):
            self.assertTrue(workbench.open_pair_action.isEnabled())
            self.assertTrue(workbench.open_session_action.isEnabled())
            self.assertFalse(workbench.save_action.isEnabled())
            self.assertFalse(workbench.buttons["later"].isEnabled())
            self.assertEqual(workbench.table.rowCount(), 0)
            self.assertFalse(workbench.viewer.acceptDrops())
            file_menu = next(action.menu() for action in workbench.window.menuBar().actions()
                             if action.text() == "&File")
            for action in file_menu.actions():
                if action.text().startswith("Open waveform "):
                    self.assertFalse(action.isEnabled(), action.text())

        launch_workbench(check=exercise)
