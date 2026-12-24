from dataclasses import replace
from datetime import date, time
from pathlib import Path
import tempfile
import unittest

import numpy as np
from obspy import read

from seisslate.continuous import Grid, NS, Observation, Tracks, utc
from seisslate.continuous_daily import daily
from seisslate.continuous_index import scan_folder
from seisslate.continuous_review import DAY, Inputs, Selection
from seisslate.sources import utc_ns
from tests.test_sources import CHANNEL, EPOCH, write_source
from tests.test_ui import HAS_DESKTOP


class DailyTests(unittest.TestCase):
    def setUp(self):
        self.choice = Selection(CHANNEL, 100, EPOCH, EPOCH, 4, 2, 35, "")
        self.first = date(2000, 1, 1)
        self.grid = Inputs(Grid(EPOCH, 1, np.array([0, 1]), np.array([[-20]*4, [-5]*4]), "grid"))

    @unittest.skipUnless(HAS_DESKTOP, "Install the desktop extra")
    def test_panel_counts_distinct_dates_and_invalidates_edits(self):
        from PyQt5.QtTest import QTest
        from PyQt5.QtWidgets import QApplication
        from seisslate.continuous_daily_view import DailyPanel
        from seisslate.continuous_review import compare

        app = QApplication.instance() or QApplication([])
        start = utc_ns("2024-11-03T08:30:00Z")
        grid = replace(self.grid.source, start_ns=start, step=3600)
        inputs = Inputs(grid)
        choice = replace(self.choice, channel="", rate=0, a=start, b=start+3600*NS, low=0, high=0)
        panel = DailyPanel(inputs, choice, compare(inputs, choice))
        self.addCleanup(app.processEvents)
        self.addCleanup(panel.close)
        panel.zone.setCurrentText("America/Los_Angeles")
        panel.clock.setTime(time(1, 30))
        panel.last.setDate(date(2024, 11, 3))
        panel.run.click()
        for _ in range(200):
            QTest.qWait(10)
            if not panel.busy:
                break
        self.assertEqual(panel.table.rowCount(), 2, panel.status.text())
        self.assertIn("1 of 1", panel.status.text())
        self.assertIn("Only one date with a peak", panel.status.text())
        self.assertTrue(panel.export_button.isEnabled())
        panel.zone.setCurrentText("UTC")
        self.assertFalse(panel.export_button.isEnabled())
        self.assertEqual(panel.table.rowCount(), 0)
        app.processEvents()

    def test_invalid_grid_band_cannot_silently_use_all_bins(self):
        for high in (1, 2):
            with self.assertRaisesRegex(ValueError, "band"):
                daily(self.grid, replace(self.choice, low=2, high=high), self.first, self.first, time(), "UTC")

    def test_local_dst_gaps_and_folds(self):
        zone = "America/Los_Angeles"
        spring = date(2024, 3, 10)
        gap, = daily(self.grid, replace(self.choice, rate=0, low=0, high=0), spring, spring, time(2, 30), zone)
        self.assertIsNone(gap.start)
        self.assertIn("Nonexistent", gap.status)
        fall = date(2024, 11, 3)
        start = utc_ns("2024-11-03T08:30:00Z")
        grid = Grid(start, 3600, np.array([1, 2]), np.array([[-2, -3], [-5, -4]]), "g")
        rows = daily(Inputs(grid), replace(self.choice, rate=0, low=0, high=0), fall, fall, time(1, 30), zone)
        self.assertEqual([utc(r.start) for r in rows],
                         ["2024-11-03T08:30:00Z", "2024-11-03T09:30:00Z"])
        self.assertEqual([r.offset for r in rows], ["-07:00", "-08:00"])
        self.assertEqual({r.day for r in rows if r.valid}, {fall})
        self.assertEqual([r.level for r in rows], [-2, -3])
        self.assertTrue(all("unknown" in r.status.lower() for r in rows))

    def test_grid_limits_peak_and_missing_values_to_selected_band(self):
        grid = Grid(EPOCH, 1, np.array([1, 2, 3]), np.array([[0, np.nan], [-3, -5], [-4, -7]]), "g")
        row, = daily(Inputs(grid), replace(self.choice, low=2, high=3),
                     self.first, self.first, time(), "UTC")
        self.assertEqual((row.valid, row.line, row.level), (2, 2, -4))

    def test_fixed_offset_and_invalid_controls(self):
        row, = daily(self.grid, replace(self.choice, rate=0, low=0, high=0), self.first, self.first, time(5, 30), "+05:30")
        self.assertEqual(row.start, EPOCH)
        for zone in ["", "Mars/Nowhere", "+24:00", "-02:60"]:
            with self.subTest(zone=zone), self.assertRaises(ValueError):
                daily(self.grid, self.choice, self.first, self.first, time(), zone)
        with self.assertRaises(ValueError):
            daily(self.grid, self.choice, self.first, date(2020, 1, 1), time(), "UTC")

    def test_known_line_separate_neighbor_support_and_missing_day(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wave = [0, 4, 0, -4] * 100
            write_source(root/"a.mseed", [(0, 100, wave), (2*DAY, 100, wave)])
            write_source(root/"b.mseed", [(0, 100, wave[:300])])
            stream = read(str(root/"b.mseed"))
            stream[0].stats.station = "OTHER"
            stream.write(str(root/"b.mseed"), format="MSEED")
            index = scan_folder(root)
            other = "XX.OTHER..EHZ"
            tracks = Tracks({"stage": [Observation(EPOCH, None, 12, "cm", "manual"),
                                       Observation(EPOCH+4*NS, None, 11, "cm", "gauge")]}, "csv")
            rows = daily(Inputs(index, tracks=tracks), replace(self.choice, series="stage"),
                         self.first, date(2000, 1, 3), time(), "UTC", other)
            a, missing, b = rows
            self.assertEqual([r.line for r in rows], [25, None, 25])
            self.assertAlmostEqual(a.level, 8)
            self.assertEqual((a.valid, a.common, b.common), (3, 2, 0))
            self.assertEqual(missing.valid, 0)
            self.assertIn("gap", missing.status)
            self.assertIn("12 cm", a.observations)
            self.assertIn("manual", a.observations)
            self.assertNotIn("gauge", a.observations)
            with self.assertRaises(ValueError):
                daily(Inputs(index), replace(self.choice, seconds=86400), self.first,
                      self.first, time(), "UTC")
