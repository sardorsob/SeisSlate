import csv
from dataclasses import replace
import hashlib
import io
import unittest

import numpy as np

from seisslate.continuous import NS
from seisslate.continuous_influence import influence, template
from seisslate.continuous_review import Selection, Window
from tests.test_ui import HAS_DESKTOP


def payload(rows):
    output = io.StringIO()
    csv.writer(output).writerows(rows)
    return output.getvalue().encode()


class InfluenceTests(unittest.TestCase):
    def setUp(self):
        self.choice = Selection("XX.TEST..Z", 10, 0, 6 * NS, 6, 1, 2, "")
        self.window = Window(0, np.ones(60), 10, np.arange(4), np.array([1, 2]), 1,
                             np.array([[0., 0.], [0., 10.], [0., 0.], [0., 0.]]),
                             [], None, None, "No StationXML")

    def example(self, kind):
        return list(csv.reader(io.StringIO(template(self.choice, self.window, kind))))

    def test_model_baseline_and_each_band_use_common_observations(self):
        rows = self.example("model")
        self.assertAlmostEqual(float(rows[1][-2]), 7.40362689494)
        for row, error in zip(rows[1:], [3, 4, 1, 1], strict=True):
            row[-1] = str(float(row[-2]) + error)
        data = payload(rows)
        report = influence(data, self.choice, self.window)
        self.assertEqual(report.digest, hashlib.sha256(data).hexdigest())
        self.assertEqual(len(report.rows), 6)
        baseline, low, high = report.rows[:3]
        self.assertAlmostEqual(baseline.score, np.sqrt(12.5))
        self.assertEqual(baseline.change, 0)
        self.assertAlmostEqual(low.score, 4)
        self.assertAlmostEqual(high.change, 3 - np.sqrt(12.5))
        self.assertAlmostEqual(report.rows[3].score, 1)
        self.assertIn("illustrative", report.summary.lower())

    def test_lag_pairs_must_fit_the_selected_duration(self):
        rows = self.example("stack")
        for row in rows[1:]:
            row[9] = str(float(row[9]) * 100)
        self.assertIsNone(influence(payload(rows), self.choice, self.window).rows[0].score)
        self.choice = replace(self.choice, seconds=2)
        self.assertEqual(len(influence(payload(self.example("stack")), self.choice, self.window).rows), 3)

    def test_published_missing_bins_cannot_be_zero_power(self):
        self.window = replace(self.window, samples=None, rate=0)
        self.choice = replace(self.choice, channel="", rate=0)
        self.window.db[1, 0] = -np.inf
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.example("model")

    def test_stack_sign_and_orientation(self):
        rows = self.example("stack")
        report = influence(payload(rows), self.choice, self.window)
        self.assertEqual(len(report.rows), 3)
        full, minus_one, minus_two = report.rows
        self.assertAlmostEqual(full.score, .2)
        self.assertEqual(full.count, 2)
        self.assertAlmostEqual(minus_one.score, -.2)
        self.assertAlmostEqual(minus_one.change, -.4)
        self.assertAlmostEqual(minus_two.score, .6)
        self.assertIn("example-partner", report.summary)

    def test_withhold_entire_comparison_on_unsupported_input(self):
        for kind in ("stack", "model"):
            rows = self.example(kind)
            cases = [[], rows[:1], rows[:-1], rows + [rows[1]], rows[:3]]
            for key, wrong in [("start_utc", "missing"), ("unit", "wrong"), ("value", "NaN"),
                               ("channel", "other"), ("method", "different"), ("x", "99"),
                               ("name", ""), ("partner", "other")]:
                changed = [r.copy() for r in rows]
                changed[1][rows[0].index(key)] = wrong
                cases.append(changed)
            for case in cases:
                with self.subTest(kind=kind, row=case[1:2]):
                    result = influence(payload(case), self.choice, self.window)
                    self.assertIsNone(result.rows[0].score)
                    self.assertTrue(result.rows[0].reason)

    def test_grid_observations_must_match_including_all_bins(self):
        self.window = replace(self.window, samples=None, rate=0)
        self.choice = replace(self.choice, channel="", rate=0)
        rows = self.example("model")
        self.assertEqual(len(rows), 5)
        self.assertEqual(len(list(csv.reader(io.StringIO(template(
            replace(self.choice, low=0, high=0), self.window, "model"
        ))))), 7)
        self.assertAlmostEqual(influence(payload(rows), self.choice, self.window).rows[0].score, 1)
        rows[-1][-2] = "0.002"
        self.assertIn("mismatch", influence(payload(rows), self.choice, self.window).rows[0].reason)

    @unittest.skipUnless(HAS_DESKTOP, "Qt extra")
    def test_import_export_and_changed_selection(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from PyQt5.QtTest import QTest
        from PyQt5.QtWidgets import QApplication, QFileDialog

        from seisslate.continuous_index import Index
        from seisslate.continuous_influence_view import InfluencePanel
        from seisslate.continuous_review import Inputs, Result

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        windows = (self.window, replace(self.window, start_ns=self.choice.b))
        panel = InfluencePanel(Inputs(Index((), {}, ())), self.choice, Result(windows, None, ""))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "control.csv"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                panel.save.click()
            original = path.read_bytes()
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                panel.load.click()
            for _ in range(500):
                if not panel.busy:
                    break
                QTest.qWait(10)
            self.assertEqual(panel.table.rowCount(), 6, panel.status.text())
            self.assertIn(hashlib.sha256(original).hexdigest(), panel.status.text())
            self.assertTrue(panel.export_button.isEnabled())
            with self.assertRaises(FileExistsError):
                panel.export(path)
            self.assertEqual(path.read_bytes(), original)
            panel.selection.setCurrentIndex(1)
            self.assertFalse(panel.export_button.isEnabled())


    def test_kind_limits_and_csv_formula_controls(self):
        rows = self.example("stack")
        mismatch = influence(payload(rows), self.choice, self.window, "model")
        self.assertIn("Select stack", mismatch.rows[0].reason)
        rows[1][7] = "x" * 81
        self.assertIn("Malformed", influence(payload(rows), self.choice, self.window).rows[0].reason)
        with self.assertRaisesRegex(ValueError, "channel"):
            template(replace(self.choice, channel="=bad"), self.window, "model")
