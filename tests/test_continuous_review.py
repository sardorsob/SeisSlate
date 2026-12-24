import csv
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from tests.test_sources import CHANNEL, EPOCH, write_source
from seisslate.continuous import NS, read_grid, read_tracks, utc
from seisslate.continuous_index import scan_folder
from seisslate.continuous_metadata import Inspection
from seisslate.continuous_review import Inputs, Selection, compare, days, save, restore, export


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "field.mseed"
        wave = [0, 4, 0, -4] * 50
        write_source(self.file, [(-2*NS, 100, wave), (0, 100, wave), (3*NS, 100, wave)])
        self.inputs = Inputs(scan_folder(self.root))
        self.settings = Selection(CHANNEL, 100, EPOCH-2*NS, EPOCH, 2, 2, 35, "")

    def test_coverage_and_comparability(self):
        self.assertEqual([day.recorded for day in days(self.inputs)], [2*NS, 4*NS])
        result = compare(self.inputs, self.settings)
        self.assertIsNone(result.ratio)
        self.assertAlmostEqual(result.pair[0].power, 8)
        meta = Mock(channels=[CHANNEL])
        meta.inspect.return_value = Inspection("Response present", ("x", CHANNEL, 0, None))
        inputs = Inputs(self.inputs.source, meta)
        self.assertEqual(compare(inputs, self.settings).ratio, 1)
        gap = compare(inputs, replace(self.settings, b=EPOCH+NS))
        self.assertIsNone(gap.ratio)
        self.assertIsNone(gap.pair[1].power)
        self.assertIn("gap", gap.pair[1].status.lower())
        meta.inspect.side_effect = [Inspection("Response present", ("x", CHANNEL, n, None)) for n in (1, 2)]
        self.assertIsNone(compare(inputs, self.settings).ratio)

    def test_rate_change_and_grid_conflict_leave_the_other_window_usable(self):
        wave = [0, 4, 0, -4] * 50
        write_source(self.file, [(-2*NS, 100, wave), (0, 50, wave), (5*NS + 1000, 100, wave)])
        log = self.root / "live.csv"
        log.write_text("utc,series,value,unit,method,end_utc\n"
                       "1999-12-31T23:59:58Z,Events,0,detections,XX.ORIG..EHZ test-v1 single,2000-01-01T00:00:10Z\n")
        inputs = Inputs(scan_folder(self.root), tracks=read_tracks(log))
        for start, message in [(EPOCH, "rate"), (EPOCH + 5*NS, "grid")]:
            for key in ("a", "b"):
                with self.subTest(start=start, key=key):
                    settings = replace(self.settings, a=EPOCH-2*NS, b=EPOCH-2*NS, series="Events")
                    result = compare(inputs, replace(settings, **{key: start}))
                    blank, good = result.pair if key == "a" else result.pair[::-1]
                    self.assertIn(message, blank.status)
                    self.assertTrue(np.isnan(blank.samples).all())
                    self.assertTrue(np.isnan(blank.db).all())
                    self.assertIsNone(blank.power)
                    self.assertIsNone(blank.rms)
                    self.assertIsNone(result.ratio)
                    self.assertAlmostEqual(good.power, 8)
                    self.assertIsNone(blank.events.seconds)
                    self.assertIsNone(blank.events.eligible)
                    self.assertEqual(good.events.seconds, 2)
                    self.assertEqual(good.events.per_hour, 0)
        write_source(self.file, [(0, 100, wave)])
        with self.assertRaisesRegex(ValueError, "changed"):
            compare(inputs, self.settings)

    def test_nonfinite_ratio_and_spectral_overflow_are_withheld(self):
        meta = Mock()
        meta.inspect.return_value = Inspection("Response present", ("x", CHANNEL, 0, None))
        inputs = Inputs(self.inputs.source, meta)
        wave = np.tile([0., 1., 0., -1.], 50)
        for scale_a, scale_b in [(1e-140, 1e140), (1e140, 1e-140), (1, 1e300)]:
            with self.subTest(a=scale_a, b=scale_b), patch.object(
                type(inputs.source), "window", side_effect=[wave * scale_a, wave * scale_b]
            ):
                result = compare(inputs, self.settings)
                self.assertIsNone(result.ratio)
                if scale_b == 1e300:
                    self.assertIn("Nonfinite spectral", result.pair[1].status)
                    self.assertIsNone(result.pair[1].power)
                else:
                    self.assertIn("numeric range", result.reason)

    def test_export_keeps_method_order_and_quotes_formula_text(self):
        track = self.root / "context.csv"
        track.write_text("utc,series,value,unit,method\n"
                         "2000-01-01T00:00:01Z,=stage,,@cm,alpha\n"
                         "2000-01-01T00:00:00Z,=stage,1,@cm,+probe\n")
        inputs = Inputs(self.inputs.source, tracks=read_tracks(track))
        settings = replace(self.settings, series="=stage")
        table = self.root / "summary.csv"
        export(table, inputs, settings, compare(inputs, settings))
        with table.open() as handle:
            first, second = csv.DictReader(handle)
        self.assertEqual(first["observation_methods"], "")
        self.assertEqual(second["series"], "'=stage")
        self.assertEqual(second["observation_unit"], "'@cm")
        self.assertEqual(second["observation_methods"], "'+probe | alpha")
        self.assertEqual(second["missing_values"], "1")

    def test_replay_requires_matching_sources_and_protects_inputs(self):
        path = self.root / "saved.json"
        save(path, self.inputs, self.settings)
        self.assertEqual(restore(path, self.inputs), self.settings)
        with self.assertRaises(FileExistsError):
            save(self.file, self.inputs, self.settings)
        result = compare(self.inputs, self.settings)
        table = self.root / "measurements.csv"
        export(table, self.inputs, self.settings, result)
        with table.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["start_utc"] for row in rows], [utc(EPOCH-2*NS), utc(EPOCH)])
        self.assertEqual(rows[0]["ratio_b_a"], "")
        write_source(self.file, [(0, 100, range(400))])
        with self.assertRaisesRegex(ValueError, "match"):
            restore(path, Inputs(scan_folder(self.root)))

    def test_published_db_never_becomes_a_raw_measurement(self):
        path = self.root / "grid.txt"
        path.write_text('10\t20\t30\t40\n0\t-1\t-2\t-3\t-4\n1\t-5\t-6\t-7\t-8\n')
        track = self.root / "levels.csv"
        track.write_text('utc,series,value,unit,method\n1970-01-01T00:00:30Z,level,1,m,gauge\n')
        inputs = Inputs(read_grid(path), tracks=read_tracks(track))
        settings = Selection("", 0, 10*NS, 30*NS, 20, 0, 0, "level")
        a, b = compare(inputs, settings).pair
        self.assertIsNone(a.samples)
        self.assertIsNone(a.power)
        np.testing.assert_equal(b.db[0], [-3, -4])
        self.assertEqual([len(item.observations) for item in (a,b)], [0,1])

    def test_live_time_is_distinct_from_an_empty_catalogue(self):
        from dataclasses import replace
        path = self.root / "catalogue.csv"
        path.write_text(
            "utc,series,value,unit,method,end_utc\n"
            "1999-12-31T23:59:58Z,Events,0,detections,XX.ORIG..EHZ sta-v1 single,2000-01-01T00:00:00Z\n"
            "1999-12-31T23:59:58Z,Events,1,detections,XX.ORIG..EHZ sta-v1 single,\n"
        )
        inputs = replace(self.inputs, tracks=read_tracks(path))
        choice = replace(self.settings, series="Events")
        result = compare(inputs, choice)
        self.assertEqual(result.pair[0].events.per_hour, 1800)
        self.assertIsNone(result.pair[1].events.per_hour)
        export(self.root / "events.csv", inputs, choice, result)
        with (self.root / "events.csv").open() as f:
            first, second = csv.DictReader(f)
        self.assertEqual(float(first["live_seconds"]), 2)
        self.assertEqual(second["detections_per_live_hour"], "")

    def test_masked_comparison_round_trip_requires_source_and_preserves_v1(self):
        from seisslate.continuous_review import restore_session
        path = self.root / "marks.json"
        masks = {"side": 0, "marks": [{"start": 0, "stop": 1, "reason": "burst"}], "quiet": 1}
        save(path, self.inputs, self.settings, masks=masks)
        self.assertEqual(restore_session(path, self.inputs), (self.settings, masks))
        with self.assertRaisesRegex(ValueError, "mask"):
            restore(path, self.inputs)
        with self.assertRaisesRegex(ValueError, "match"):
            restore_session(
                path, replace(self.inputs, source=replace(self.inputs.source, hashes={})))
        old = self.root / "v1.json"
        save(old, self.inputs, self.settings)
        self.assertEqual(restore_session(old, self.inputs), (self.settings, {}))
