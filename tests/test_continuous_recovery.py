from dataclasses import replace
import unittest

import numpy as np

from seisslate.continuous import NS, Grid
from seisslate.continuous_index import Index
from seisslate.continuous_recovery import recovery
from seisslate.continuous_review import Inputs, Result, Selection, Window
from tests.test_ui import HAS_DESKTOP


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.inputs = Inputs(Index((), {}, ()))
        self.choice = Selection("XX.TEST..Z", 16, 0, 6 * NS, 6, 1, 8, "")
        self.ref = np.tile([-1., 1.], 8)
        self.quiet = np.zeros(16)

    def trial(self, a, b, inputs=None):
        def window(start, data):
            return Window(start, data, 16, np.array([]), np.array([]), 1,
                          np.empty((0, 0)), [], None, None, "No StationXML")
        pair = (window(self.choice.a, a), window(self.choice.b, b))
        return recovery(inputs or self.inputs, self.choice, Result(pair, None, ""))

    def test_epoch_changes_block_pooled_injections(self):
        raw = np.tile(np.concatenate([self.ref, self.quiet]), 3)
        a = Window(0, raw, 16, np.array([]), np.array([]), 1, np.empty((0, 0)), [],
                   None, None, "Response present", ("XX", "Z", 0, 6*NS))
        b = replace(a, start_ns=self.choice.b, samples=raw * 100, epoch=("XX", "Z", 6*NS, None))
        for other in (b, replace(b, epoch=None, status="Multiple epochs")):
            report = recovery(self.inputs, self.choice, Result((a, other), None, ""))
            self.assertFalse(report.rows)
            self.assertIn("epoch", report.notes[0])

    def test_common_peaks_paired_shams_and_immutable_windows(self):
        triggered = self.quiet.copy()
        triggered[8] = 5  # exactly at the inclusive threshold
        a = np.concatenate([self.ref, self.quiet, self.ref, triggered, self.ref, self.quiet])
        b = np.tile(np.concatenate([3 * self.ref, self.quiet]), 3)
        originals = a.copy(), b.copy()
        report = self.trial(a, b)
        self.assertEqual(report, self.trial(a, b))
        np.testing.assert_array_equal(a, originals[0])
        np.testing.assert_array_equal(b, originals[1])
        self.assertEqual(report.scale, 2)
        self.assertEqual(report.support_s, 12)
        self.assertEqual(report.sham_hits, 1)
        self.assertEqual(len(report.rows), 12)
        for row in report.rows:
            self.assertIn(row.peak, (4, 8, 16))
            self.assertEqual(row.trials, 3)
            if row.window == "A":
                self.assertEqual(row.noise, "Lower")
                self.assertEqual(row.paired_hits, 1)
                self.assertEqual(row.eligible, 2)
                self.assertEqual(row.gains, 2 if row.peak >= 8 else 0)
            else:
                self.assertEqual(row.noise, "Higher")
                self.assertEqual(row.paired_hits, 0)
                self.assertEqual(row.eligible, 3)
                self.assertEqual(row.gains, 3 if row.peak == 16 else 0)

    def test_duplicate_windows_overlap_missing_and_unsupported_support(self):
        raw = np.tile(np.concatenate([self.ref, self.quiet]), 3)
        self.choice = replace(self.choice, b=0)
        report = self.trial(raw, raw)
        self.assertEqual(report.support_s, 6)
        self.assertEqual({r.window for r in report.rows}, {"A"})
        self.assertIn("3 overlap", report.notes[1])
        self.choice = replace(self.choice, a=3 * NS)
        report = self.trial(raw, raw)
        self.assertEqual(report.support_s, 8)  # B at 0, 2, 4 then A at 7
        self.assertEqual(sum(row.trials for row in report.rows if row.shape == "Impulse"
                             and row.peak == 2), 4)
        incomplete = raw.copy()
        incomplete[0] = np.nan
        for data, reason in [(incomplete, "incomplete"), (raw[:20], "insufficient"),
                             (raw * 0, "flat"), (None, "insufficient")]:
            with self.subTest(reason=reason):
                report = self.trial(data, data)
                self.assertEqual(report.support_s, 0)
                self.assertIsNone(report.scale)
                self.assertFalse(report.rows)
                self.assertIn(reason, report.notes[0])
        grid = Inputs(Grid(0, 1, np.array([1]), np.zeros((1, 12)), "test"))
        self.assertIn("grid", self.trial(None, None, grid).notes[0])
        self.assertFalse(self.trial(raw, raw, Inputs(Index((), {}, ("bad",)))).rows)

    def test_off_center_cancellation_and_sham_only_stratum(self):
        # SD 1, peak 4. A test residual +4 one sample right of center
        # crosses threshold only with the triangular shoulder (+2).
        test = self.quiet.copy()
        test[9] = 4
        a = np.tile(np.concatenate([self.ref, test]), 3)
        test[9] = 0
        test[8] = -8
        b = np.tile(np.concatenate([self.ref, test]), 3)
        report = self.trial(a, b)
        self.assertEqual(report.sham_hits, 3)
        for row in report.rows:
            if row.window == "A" and row.peak == 4:
                self.assertEqual(row.gains, 3 if row.shape == "Triangle" else 0)
            if row.window == "B" and row.peak == 8:
                self.assertEqual(row.hits, 0)
                self.assertEqual(row.eligible, 0)
                self.assertEqual(row.gains, 0)

    @unittest.skipUnless(HAS_DESKTOP, "Install SeisSlate with the desktop extra")
    def test_panel_exports_distinct_support_and_replayable_controls(self):
        import csv
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtTest import QTest

        from seisslate.continuous_recovery_view import RecoveryPanel

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        raw = np.tile(np.concatenate([self.ref, self.quiet]), 3)
        window = Window(0, raw, 16, np.array([]), np.array([]), 1, np.empty((0, 0)),
                        [], None, None, "No StationXML")
        pair = (window, replace(window, start_ns=self.choice.b))
        panel = RecoveryPanel(self.inputs, self.choice, Result(pair, None, ""))
        panel.run.click()
        for _ in range(500):
            if not panel.busy:
                break
            QTest.qWait(10)
        self.assertEqual(panel.table.rowCount(), 12, panel.status.text())
        with TemporaryDirectory() as folder:
            path = Path(folder) / "recovery.csv"
            panel.export(path)
            with path.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 12)
            self.assertIn("12 s", rows[0]["summary"])
            self.assertIn("5 SD", rows[0]["summary"])
            self.assertEqual(rows[-1]["Gains"], "3")
            self.assertEqual(rows[-1]["Sham negatives"], "3")

    def test_shapes_must_have_distinct_sample_support(self):
        self.choice = replace(self.choice, rate=8)
        report = self.trial(self.ref, self.ref)
        self.assertIn("9", report.notes[0])
