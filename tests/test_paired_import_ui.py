"""Exercise the evidence import through the native workbench."""

import csv
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch


HAS_DESKTOP = all(find_spec(name) for name in ("pyrocko", "PyQt5"))


@skipUnless(HAS_DESKTOP, "Install SeisSlate with the desktop extra")
class PairedImportWorkbenchTest(TestCase):
    def test_import_extensionless_combined_snuffler_markers_from_analyze_and_file(self):
        from PyQt5.QtCore import QTimer
        from PyQt5.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

        from seisslate.ui import launch_workbench

        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
        with TemporaryDirectory() as directory:
            markers = Path(directory) / "picks"
            output = Path(directory) / "review.csv"
            marker_text = (
                "# Snuffler Markers File Version 0.2\n"
                "2000-01-01 00:00:03.500 0 XX.ORIG..EHZ\n"
                "2000-01-01 00:00:00.400 0 XX.CALB..EHZ\n"
                "2000-01-01 00:00:00.360000001 0 XX.ORIG..EHZ\n"
                "2000-01-01 00:00:02.165 0 XX.ORIG..EHZ\n"
                "2000-01-01 00:00:02.145 0 XX.CALB..EHZ\n"
            )
            markers.write_text(marker_text, encoding="utf-8")

            def exercise(wb):
                self.assertFalse(wb.import_combined_action.isEnabled())
                files = [(str(fixture / f"{role}.mseed"), "") for role in ("original", "calibration")]
                with patch.object(QFileDialog, "getOpenFileName", side_effect=files), patch.object(
                    QInputDialog, "getMultiLineText", return_value=("", True)
                ):
                    wb.open_pair_action.trigger()
                file_menu = next(action.menu() for action in wb.window.menuBar().actions() if action.text() == "&File")
                self.assertIn(wb.import_combined_action, file_menu.actions())
                self.assertTrue(wb.import_combined_action.isEnabled())
                wb.window.resize(1024, 768)
                seen = {}
                execute = QMessageBox.exec_

                def choose_import():
                    dialog = QApplication.activeModalWidget()
                    buttons = {button.text(): button for button in dialog.buttons()}
                    seen["width"] = dialog.width()
                    button = buttons.get("Import combined markers…")
                    if button is None:
                        dialog.close()
                    else:
                        button.click()

                def review(dialog):
                    if dialog.text() == "Paired review":
                        self.assertIn("one Snuffler file with both receivers", dialog.informativeText())
                        self.assertIn("two marker files", dialog.informativeText())
                        self.assertIn("paired CSV", dialog.informativeText())
                        QTimer.singleShot(0, choose_import)
                        return execute(dialog)
                    if dialog.standardButtons() & QMessageBox.Yes:
                        for identity in (markers.name, "XX.ORIG..EHZ", "XX.CALB..EHZ"):
                            self.assertIn(identity, dialog.text())
                        for detail in ("2 pick(s) per receiver", "1 Original and 0 Calibration", "order", "UTC"):
                            self.assertIn(detail, dialog.informativeText())
                        self.assertEqual(dialog.standardButton(dialog.defaultButton()), QMessageBox.Cancel)
                        return QMessageBox.Cancel if not output_chosen else QMessageBox.Yes
                    self.assertIn("observations", dialog.text())
                    self.assertEqual(wb.table.rowCount(), 0)
                    self.assertIsNotNone(wb.history.draft)
                    return QMessageBox.Ok

                output_chosen = False
                with (
                    patch.object(QFileDialog, "getOpenFileName", return_value=(str(markers), "All files (*)")) as opened,
                    patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")) as save,
                    patch.object(QMessageBox, "exec_", new=review),
                ):
                    wb.analyze_action.trigger()
                    self.assertIn("width", seen, wb.status.text())
                    self.assertLess(seen["width"], wb.window.width() * 0.7)
                    self.assertEqual(opened.call_count, 1)
                    self.assertEqual(opened.call_args.args[-1].split(";;")[0], "All files (*)")
                    save.assert_not_called()
                    self.assertFalse(output.exists())
                    self.assertIsNone(wb.history.draft)
                    output_chosen = True
                    wb.import_combined_action.trigger()
                    self.assertEqual(opened.call_count, 2)
                    save.assert_called_once()
                    self.assertTrue(output.is_file(), wb.status.text())
                    self.assertFalse(wb.import_combined_action.isEnabled())
                    wb.buttons["apply"].click()

                first, second = wb.state().blows
                self.assertEqual((first.original.imported_ns, first.calibration.imported_ns),
                                 (946684800360000001, 946684800400000000))
                self.assertEqual(second.original.imported_ns, 946684802165000000)
                self.assertIsNone(second.original.reviewed_ref)
                self.assertEqual(first.pair_status, "ambiguous")
                self.assertIsNone(first.distance_original_m)
                self.assertFalse(wb.import_combined_action.isEnabled())

            launch_workbench(check=exercise)
            self.assertEqual(markers.read_text(encoding="utf-8"), marker_text)

    def test_import_full_marker_lists_into_a_recording_clip(self):
        from PyQt5.QtWidgets import QFileDialog, QInputDialog, QMessageBox

        from seisslate.ui import launch_workbench

        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original.txt"
            calibration = root / "calibration.txt"
            output = root / "review.csv"
            original_bytes = (
                b"1999-12-31T23:59:59.999999999Z\n2000-01-01T00:00:00.360000001Z\n"
                b"2000-01-01T00:00:02.165Z\n2000-01-01T00:00:00Z\n2000-01-01T00:00:02.999Z\n"
            )
            calibration_bytes = (
                b"2000-01-01T00:00:00.400Z\n2000-01-01T00:00:02.145Z\n"
                b"2000-01-01T00:00:00Z\n2000-01-01T00:00:02.999Z\n"
                b"2000-01-01T00:00:02.999000001Z\n2000-01-01T00:00:03Z\n"
            )
            original.write_bytes(original_bytes)
            calibration.write_bytes(calibration_bytes)

            def exercise(wb):
                with patch.object(QFileDialog, "getOpenFileName", side_effect=[
                    (str(fixture / f"{role}.mseed"), "") for role in ("original", "calibration")
                ]), patch.object(QInputDialog, "getMultiLineText", return_value=("", True)):
                    wb.open_pair_action.trigger()

                def import_once(accept):
                    def review_dialog(dialog):
                        if dialog.standardButtons() & QMessageBox.Yes:
                            preview = dialog.informativeText()
                            self.assertIn("4 pick(s) per receiver", preview)
                            self.assertIn("1 Original and 2 Calibration", preview)
                            self.assertEqual(dialog.standardButton(dialog.defaultButton()), QMessageBox.Cancel)
                            return QMessageBox.Yes if accept else QMessageBox.Cancel
                        self.assertEqual(len(wb.managed_markers), 8)
                        self.assertEqual(wb.table.rowCount(), 0)
                        return QMessageBox.Ok

                    with patch.object(QFileDialog, "getOpenFileName", side_effect=[
                        (str(original), ""), (str(calibration), ""),
                    ]), patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")), patch.object(
                        QMessageBox, "exec_", new=review_dialog
                    ):
                        wb.import_marker_action.trigger()

                import_once(accept=False)
                self.assertFalse(output.exists())
                self.assertIsNone(wb.history.draft)
                import_once(accept=True)
                self.assertTrue(output.is_file(), wb.status.text())
                wb.buttons["apply"].click()
                first, second, at_start, at_end = wb.state().blows
                self.assertEqual(first.original.imported_ns, 946684800360000001)
                self.assertIsNone(first.original.reviewed_ref)
                self.assertIsNone(second.original.reviewed_ref)
                self.assertEqual(first.pair_status, "ambiguous")
                self.assertIsNone(first.distance_original_m)
                self.assertEqual(at_start.original.imported_ns, 946684800000000000)
                self.assertEqual(at_end.original.imported_ns, 946684802999000000)
                self.assertEqual(len(wb.managed_markers), 8)
                self.assertIsNone(wb.result.reviewed.slope_m_per_s)

            launch_workbench(check=exercise)
            self.assertEqual(original.read_bytes(), original_bytes)
            self.assertEqual(calibration.read_bytes(), calibration_bytes)

    def test_marker_text_is_previewed_then_can_feed_the_fit(self):
        from PyQt5.QtWidgets import QFileDialog, QInputDialog, QMessageBox

        from seisslate.ui import launch_workbench

        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original picks.txt"
            calibration = root / "calibration picks.txt"
            output = root / "review picks.csv"
            original.write_text("# Snuffler\n2000-01-01 00:00:00.360\n2000-01-01 00:00:00.815\n", encoding="utf-8")
            calibration.write_text(
                "# Snuffler Markers File Version 0.3\n"
                "2000-01-01 00:00:00.400 0 XX.CALB..EHZ\n2000-01-01 00:00:00.800 0 XX.CALB..EHZ\n",
                encoding="utf-8",
            )

            def exercise(wb):
                self.assertFalse(wb.import_marker_action.isEnabled())
                with patch.object(QFileDialog, "getOpenFileName", side_effect=[
                    (str(fixture / f"{role}.mseed"), "") for role in ("original", "calibration")
                ]), patch.object(QInputDialog, "getMultiLineText", return_value=("", True)):
                    wb.open_pair_action.trigger()
                self.assertIn(wb.import_marker_action.text(), dict(wb.paired_analysis_actions()[1]))
                with patch.object(QFileDialog, "getOpenFileName", side_effect=[
                    (str(original), ""), (str(calibration), ""),
                ]), patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")), patch.object(
                    QMessageBox, "exec_", side_effect=[QMessageBox.Yes, QMessageBox.Ok]
                ):
                    wb.import_marker_action.trigger()
                self.assertTrue(output.is_file(), wb.status.text())
                self.assertEqual(wb.table.rowCount(), 0)
                self.assertFalse(wb.import_marker_action.isEnabled())
                wb.buttons["apply"].click()
                self.assertEqual(wb.table.rowCount(), 2)
                blow = wb.state().blows[0]
                self.assertEqual((blow.blow_id, blow.pair_status), ("B01", "ambiguous"))
                self.assertIsNone(blow.distance_original_m)
                self.assertIsNotNone(blow.original.reviewed_ref)
                self.assertIsNone(wb.result.reviewed.slope_m_per_s)
                self.assertNotIn("Use point", " ".join(wb.paired_analysis_actions()[0]))

                for blow_id, distances in (("B01", (13.1, 31.1)), ("B02", (26.85, 17.35))):
                    wb.select_blow(blow_id, zoom=False)
                    with patch.object(QInputDialog, "getItem", return_value=("confirmed", True)):
                        wb.change_pairing()
                    wb.buttons["apply"].click()
                    with patch.object(QInputDialog, "getText", side_effect=[(str(value), True) for value in distances]):
                        wb.change_geometry()
                    wb.buttons["apply"].click()
                self.assertAlmostEqual(wb.result.reviewed.slope_m_per_s, 500)
                self.assertIsNone(wb.result.field_velocity_m_per_s)

            launch_workbench(check=exercise)

    def test_import_preview_apply_cancel_and_save_through_workbench(self):
        from PyQt5.QtWidgets import QFileDialog, QInputDialog, QMessageBox

        from seisslate.session import load_session
        from seisslate.ui import launch_workbench

        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            table = root / "hammer picks.csv"
            template = root / "template.csv"
            review = root / "saved review.json"

            def exercise(wb):
                files = [(str(fixture / f"{role}.mseed"), "") for role in ("original", "calibration")]
                with patch.object(QFileDialog, "getOpenFileName", side_effect=files), patch.object(
                    QInputDialog, "getMultiLineText", return_value=("", True)
                ):
                    wb.open_pair_action.trigger()
                self.assertEqual(wb.table.rowCount(), 0)
                self.assertTrue(wb.import_paired_action.isEnabled())
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(template), "")):
                    wb.paired_template_action.trigger()
                with template.open(newline="", encoding="utf-8-sig") as handle:
                    columns = csv.DictReader(handle).fieldnames
                self.assertIsNotNone(columns)
                with (fixture / "baseline.csv").open(newline="", encoding="utf-8") as handle:
                    known = list(csv.DictReader(handle))[:3]
                with table.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, columns)
                    writer.writeheader()
                    for row in known:
                        input_row = {
                            key: row[key] for key in ("blow_id", "distance_original_m", "distance_calibration_m",
                                                      "original_pick_utc", "calibration_pick_utc")
                        }
                        input_row.update(schema_version="1", pair_status="confirmed", requested_included="true",
                                         pair_reason="", inclusion_reason="", timing_note="Synthetic reference only")
                        for role in ("original", "calibration"):
                            receiver = wb.receivers[role]
                            input_row[f"{role}_trace_id"] = receiver.channel
                            input_row[f"{role}_sha256"] = receiver.source_hash
                        writer.writerow(input_row)

                def import_once():
                    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(table), "")), patch.object(
                        QMessageBox, "exec_", return_value=QMessageBox.Ok
                    ) as preview:
                        wb.import_paired_action.trigger()
                    self.assertTrue(preview.called, wb.status.text())
                    self.assertIsNotNone(wb.history.draft)
                    self.assertEqual(wb.table.rowCount(), 0)
                    self.assertEqual(len(wb.history.draft.state.blows), 3)
                    self.assertFalse(wb.import_paired_action.isEnabled())

                import_once()
                wb.buttons["cancel"].click()
                self.assertEqual(wb.table.rowCount(), 0)
                self.assertTrue(wb.import_paired_action.isEnabled())
                import_once()
                wb.buttons["apply"].click()
                self.assertEqual(wb.table.rowCount(), 3)
                self.assertAlmostEqual(wb.result.reviewed.slope_m_per_s, 500)
                self.assertIsNone(wb.result.field_velocity_m_per_s)
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(review), "")):
                    wb.save_action.trigger()
                _, reopened = load_session(review)
                self.assertEqual(reopened.current.state, wb.state())
                wb.buttons["undo"].click()
                self.assertEqual(wb.table.rowCount(), 0)
                self.assertFalse(wb.import_paired_action.isEnabled(), "Redo history still owns the imported evidence")
                wb.buttons["redo"].click()
                self.assertEqual(wb.table.rowCount(), 3)

            launch_workbench(check=exercise)
