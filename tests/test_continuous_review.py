import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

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
        from dataclasses import replace
        gap = compare(inputs, replace(self.settings, b=EPOCH+NS))
        self.assertIsNone(gap.ratio)
        self.assertIsNone(gap.pair[1].power)
        self.assertIn("gap", gap.pair[1].status.lower())
        meta.inspect.side_effect = [Inspection("Response present", ("x", CHANNEL, n, None)) for n in (1, 2)]
        self.assertIsNone(compare(inputs, self.settings).ratio)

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
