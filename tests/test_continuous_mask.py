from dataclasses import replace
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from seisslate.continuous import NS, Grid
from seisslate.continuous_mask import Mark, sensitivity
from seisslate.continuous_review import Inputs, Selection, Window, compare


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.choice = Selection("XX.TEST..Z", 4, -3 * NS, 0, 8, 0.5, 2, "")
        data = np.tile([0., 1., 0., -1.], 8)
        data[9] = 10
        self.window = Window(-3 * NS, data, 4, np.array([]), np.array([]), 1,
                             np.empty((0, 0)), [], None, None, "No StationXML")

    def test_two_gaps_cannot_count_as_matched_exclusions(self):
        self.window.samples[4:8] = np.nan
        self.window.samples[20:24] = np.nan
        before, after, quiet = sensitivity(self.window, self.choice, (Mark(1, 2, "gap"),), 5)
        self.assertEqual(before.frames, after.frames)
        self.assertFalse(quiet.matched)
        self.assertIsNone(quiet.value)
        self.assertIn("unchanged", after.status)

    def test_frozen_frame_boundaries_and_unique_support_across_midnight(self):
        original = self.window.samples.copy()
        before, after, control = sensitivity(self.window, self.choice, (Mark(2, 3, "burst"),), 5)
        self.assertEqual([(r.frames, r.seconds) for r in (before, after, control)],
                         [(7, 8), (5, 7), (5, 7)])
        self.assertEqual(after.lost_by_hour, {"1969-12-31T23:00:00Z": 1})
        self.assertTrue(control.matched)
        self.assertAlmostEqual(after.value, 0.5)
        self.assertGreater(control.value, after.value)
        np.testing.assert_array_equal(self.window.samples, original)

    def test_fractional_marks_and_clock_split(self):
        shifted = replace(self.window, start_ns=-5 * NS // 2)
        _, after, control = sensitivity(shifted, self.choice, (Mark(2.1, 2.7, "burst"),), 5.1)
        self.assertEqual(after.lost_by_hour,
                         {"1969-12-31T23:00:00Z": 0.5, "1970-01-01T00:00:00Z": 0.5})
        self.assertTrue(control.matched)
        for offset in (float("inf"), float("nan"), True, "1"):
            with self.assertRaises(ValueError):
                sensitivity(shifted, self.choice, (Mark(offset, 2.7, "burst"),), 5.1)

    def test_partial_support_and_quiet_mismatch(self):
        self.window.samples[0] = np.nan
        before, after, quiet = sensitivity(self.window, self.choice, (Mark(3, 4, "burst"),), 0)
        self.assertEqual((before.frames, before.seconds), (6, 7))
        self.assertEqual((after.frames, after.seconds), (4, 6))
        self.assertFalse(quiet.matched)
        self.assertIsNone(quiet.value)
        self.assertIn("unequal", quiet.status)

    def test_all_excluded_or_overlapping_control(self):
        for end in (3, 8):
            _, masked, quiet = sensitivity(self.window, self.choice, (Mark(0, end, "noise"),), 1)
            self.assertFalse(quiet.matched)
            self.assertIsNone(quiet.value)
            if end == 8:
                self.assertEqual((masked.frames, masked.seconds, masked.value), (0, 0, None))

    def test_different_frame_count_at_edges_and_invalid_marks(self):
        _, _, quiet = sensitivity(self.window, self.choice, (Mark(0, 1, "edge"),), 4)
        self.assertFalse(quiet.matched)
        for marks in ((Mark(1, 2, " "),), (Mark(1, 2, "a"), Mark(1.5, 3, "b")),
                      (Mark(-1, 1, "noise"),), (Mark(1, 9, "noise"),)):
            with self.assertRaises(ValueError):
                sensitivity(self.window, self.choice, marks, 4)

    def test_grid_uses_only_band_timestamps_and_never_invents_duration(self):
        grid = Grid(0, 2, np.array([0., 1.]), np.array([[4, 4, 4, 4], [0, 8, 0, 0]]), "x")
        choice = replace(self.choice, a=0, rate=0, channel="")
        window = compare(Inputs(grid), choice).pair[0]
        rows = sensitivity(window, choice, (Mark(1, 3, "test"),), 6)
        self.assertEqual([r.value for r in rows], [2., 0., 8/3])
        self.assertTrue(all(r.seconds is None and not r.lost_by_hour for r in rows))
        self.assertFalse(rows[-1].matched)
        self.assertIn("timestamp", rows[-1].status)


class MaskPanelTests(unittest.TestCase):
    def test_preview_apply_undo_restore_and_replay(self):
        from tests.test_ui import HAS_DESKTOP
        if not HAS_DESKTOP:
            self.skipTest("Install SeisSlate with the desktop extra")
        from PyQt5.QtTest import QTest
        from PyQt5.QtWidgets import QApplication
        from seisslate.continuous_mask_view import MaskPanel

        app = QApplication.instance() or QApplication([])
        grid = Grid(0, 1, np.array([0., 1.]), np.ones((2, 16)), "x")
        inputs = Inputs(grid)
        choice = Selection("", 0, 0, 8 * NS, 8, 0.5, 1, "")
        result = compare(inputs, choice)
        panel = MaskPanel(inputs, choice, result)

        def wait():
            for _ in range(200):
                QTest.qWait(5)
                if not panel.busy:
                    return
            self.fail("Mask task did not complete")

        empty = panel.state()
        panel.side.setCurrentIndex(1)
        panel.selector.onselect(1, 2)
        self.assertEqual((panel.start.value(), panel.stop.value()), (1, 2))
        panel.stop.setValue(2)
        panel.quiet.setValue(6)
        panel.reason.setText("derived burst")
        panel.preview.click()
        wait()
        self.assertEqual(panel.state(), empty)
        self.assertEqual(panel.table.rowCount(), 3, panel.status.text())
        panel.apply.click()
        wait()
        saved = panel.state()
        self.assertNotEqual(saved, empty)
        panel.start.setValue(3)
        panel.stop.setValue(4)
        panel.reason.setText('second interval')
        self.assertFalse(panel.export_button.isEnabled())
        panel.apply.click()
        wait()
        self.assertNotEqual(panel.state(), saved)
        panel.undo.click()
        wait()
        self.assertEqual(panel.state(), saved)
        panel.restore.click()
        self.assertEqual(panel.state(), empty)
        panel.restore_state(saved)
        self.assertEqual(panel.state(), saved)
        wait()
        self.assertEqual(panel.state(), saved)
        self.assertEqual(panel.side.currentText(), "B")
        self.assertTrue(panel.export_button.isEnabled())
        with self.assertRaises(ValueError):
            panel.restore_state(dict(saved, side=-1))
        with self.assertRaises(ValueError):
            panel.restore_state(dict(saved, marks=saved["marks"] * 257))
        self.assertEqual(panel.state(), saved)
        panel.quiet.setValue(0)
        panel.preview.click()
        wait()
        self.assertTrue(panel.export_button.isEnabled(), panel.status.text())
        self.assertEqual(panel.state(), saved)
        panel.apply.click()
        wait()
        self.assertEqual(panel.state(), dict(saved, quiet=0))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "excluded.csv"
            panel.export(path)
            with path.open(newline="", encoding="utf8") as handle:
                exports = list(csv.DictReader(handle))
            self.assertEqual(exports[1]["Excluded [start, stop) UTC"],
                             "[1970-01-01T00:00:09Z, 1970-01-01T00:00:10Z) derived burst")
            self.assertEqual(exports[1]["Unique s"], "")
            self.assertIn("0.5–1 Hz", exports[1]["summary"])
        panel.undo.click()
        wait()
        self.assertEqual(panel.state(), saved)
        panel.close()
        app.processEvents()
