import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_sources import CHANNEL, EPOCH, MS, write_source


class ContinuousIndexTests(unittest.TestCase):
    def setUp(self):
        from seisslate import continuous_index

        self.api = continuous_index
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()

    def test_midnight_clip_uses_header_identity_and_half_open_bounds(self):
        folder = self.folder / "nested"
        folder.mkdir()
        path = folder / "XX.X..EHZ.D.2021.207"
        write_source(path, [(-2 * MS, 1000, [1, 2, 3, 4])])
        index = self.api.scan_folder(self.folder)
        self.assertEqual(index.errors, ())
        self.assertEqual(index.hashes, {
            f"nested/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
        run, = index.runs
        self.assertEqual((run.channel, run.rate, run.path), (CHANNEL, 1000, path))
        self.assertEqual((run.start_ns, run.stop_ns), (EPOCH - 2 * MS, EPOCH + 2 * MS))
        self.assertEqual(self.api.coverage(index.runs, EPOCH, EPOCH + 3 * MS), (2 * MS, MS, 0))
        data = index.window(CHANNEL, EPOCH - MS, EPOCH + 3 * MS, 1000)
        np.testing.assert_equal(data, [2, 3, 4, np.nan])
        self.assertEqual(data.dtype, np.float64)

    def test_overlap_is_withheld_even_if_values_match_or_a_third_copy_disagrees(self):
        write_source(self.folder / "first.mseed", [(0, 1000, [1, 2, 3, 4])])
        write_source(self.folder / "second", [(MS, 1000, [2, 3])])
        write_source(self.folder / "third.msd", [(2 * MS, 1000, [-3, -4, 5])])
        index = self.api.scan_folder(self.folder)
        self.assertEqual(self.api.coverage(index.runs, EPOCH, EPOCH + 6 * MS), (5 * MS, MS, 3 * MS))
        np.testing.assert_equal(index.window(CHANNEL, EPOCH, EPOCH + 6 * MS, 1000),
                                [1, np.nan, np.nan, np.nan, 5, np.nan])

    def test_subsample_jump_and_rate_change_require_a_separate_window(self):
        write_source(self.folder / "mixed.MINISEED", [
            (0, 1000, [1, 2]), (2 * MS + 1000, 1000, [3, 4]), (6 * MS, 500, [5, 6]),
        ])
        index = self.api.scan_folder(self.folder)
        self.assertEqual([run.start_ns - EPOCH for run in index.runs], [0, 2 * MS + 1000, 6 * MS])
        with self.assertRaisesRegex(self.api.WindowConflict, "grid"):
            index.window(CHANNEL, EPOCH, EPOCH + 5 * MS, 1000)
        with self.assertRaisesRegex(self.api.WindowConflict, "rate"):
            index.window(CHANNEL, EPOCH + 5 * MS, EPOCH + 10 * MS, 1000)
        for rate in (0, -1, 3, np.nan, np.inf):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "rate"):
                index.window(CHANNEL, EPOCH, EPOCH + MS, rate)
        with self.assertRaisesRegex(ValueError, "aligned"):
            index.window(CHANNEL, EPOCH, EPOCH + MS + 1, 1000)
        with self.assertRaisesRegex(ValueError, "2,000,000"):
            index.window(CHANNEL, EPOCH, EPOCH + MS * 2_000_001, 1000)

    def test_file_replacement_invalidates_only_affected_window(self):
        path = self.folder / "stream.seed"
        write_source(path, [(0, 1000, [10, 11])])
        write_source(self.folder / "other.mseed", [(2 * MS, 1000, [12, 13])])
        index = self.api.scan_folder(self.folder)
        replacement = self.folder / "replacement.seed"
        write_source(replacement, [(0, 1000, [100, 110])])
        replacement.replace(path)
        later = index.window(CHANNEL, EPOCH + 2 * MS, EPOCH + 4 * MS, 1000)
        np.testing.assert_equal(later, [12, 13])
        with self.assertRaisesRegex(ValueError, "changed"):
            index.window(CHANNEL, EPOCH, EPOCH + MS, 1000)

    def test_malformed_files_report_errors_without_partial_runs(self):
        path = self.folder / "bad.mseed"
        write_source(path, [(0, 1000, [1, 2])])
        path.write_bytes(path.read_bytes() + b"000000D " + bytes(120))
        write_source(self.folder / "thirds.mseed", [(0, 3, [4, 5])])
        write_source(self.folder / "valid.MSEED", [(0, 1000, [6])])
        (self.folder / "notes.txt").write_text("unrelated")
        index = self.api.scan_folder(self.folder)
        self.assertEqual(list(index.hashes), ["valid.MSEED"])
        self.assertEqual(len(index.runs), 1)
        self.assertEqual(len(index.errors), 2)
        self.assertIn("bad.mseed", index.errors[0])
        self.assertIn("Unsupported sample rate", index.errors[1])

    def test_header_scan_and_window_decode_only_intersecting_records(self):
        path = self.folder / "long.mseed"
        write_source(path, [(0, 1000, range(170))])
        with patch.object(self.api, "read", wraps=self.api.read) as decode:
            index = self.api.scan_folder(self.folder)
            decode.assert_not_called()
            run, = index.runs
            self.assertEqual(run.stop_ns, EPOCH + 170 * MS)
            data = index.window(CHANNEL, EPOCH + 99 * MS, EPOCH + 101 * MS, 1000)
            np.testing.assert_equal(data, [99, 100])
            self.assertEqual(sum(len(call.args[0].getvalue()) for call in decode.call_args_list), 512)
            self.assertLess(512, path.stat().st_size)
        np.testing.assert_equal(index.window(CHANNEL, EPOCH, EPOCH + 170 * MS, 1000), np.arange(170))

    def test_adjacent_files_and_interleaved_channels_preserve_all_subwindows(self):
        path = self.folder / "day1.mseed"
        write_source(path, [(-3 * MS, 1000, [0, 1]), (-MS, 1000, [2])])
        other = self.folder / "sidecar.mseed"
        write_source(other, [(-3 * MS, 1000, [10, 11, 12])])
        alternate = other.read_bytes().replace(b"ORIG ", b"TEST ")
        first = path.read_bytes()
        path.write_bytes(first[:256] + alternate + first[256:])
        other.unlink()
        write_source(self.folder / "day2.mseed", [(0, 1000, [3, 4, 5])])
        index = self.api.scan_folder(self.folder)
        self.assertEqual(len(index.runs), 3)
        np.testing.assert_equal(index.window("XX.TEST..EHZ", EPOCH - 3 * MS, EPOCH, 1000), [10, 11, 12])
        for left in range(6):
            for right in range(left + 1, 7):
                data = index.window(CHANNEL, EPOCH + (left - 3) * MS, EPOCH + (right - 3) * MS, 1000)
                np.testing.assert_equal(data, np.arange(left, right))
