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
