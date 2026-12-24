from pathlib import Path
import tempfile
import unittest

from seisslate.continuous_index import scan_folder
from tests.test_sources import CHANNEL, EPOCH, MS, write_source


class IntervalTests(unittest.TestCase):
    def test_two_runs_from_one_file_overlap_up_to_exclusive_midnight(self):
        from seisslate.continuous_intervals import intervals

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            path = root / "double.mseed"
            write_source(path, [(-MS, 1000, [1, 2]), (-MS, 1000, [1, 2])])
            index = scan_folder(root)
        midnight = EPOCH - 86_400_000_000_000
        gap, duplicate = intervals(index, CHANNEL, midnight)
        self.assertEqual((gap.status, gap.stop_ns), ("Gap", EPOCH - MS))
        self.assertEqual((duplicate.status, duplicate.stop_ns), ("Overlap", EPOCH))
        self.assertEqual((duplicate.rates, duplicate.paths), ((1000,), (str(path),)))

    def test_day_partition_preserves_file_boundaries_and_overlaps(self):
        from seisslate.continuous_intervals import intervals

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            write_source(root / "a.mseed", [(-MS, 1000, [1, 2, 3])])
            write_source(root / "b.mseed", [(MS, 500, [4, 5])])
            write_source(root / "c.mseed", [(5 * MS, 500, [6])])
            index = scan_folder(root)
        # The index alone suffices even after the fixture directory is gone.
        rows = intervals(index, CHANNEL, EPOCH)
        tomorrow = EPOCH + 86_400_000_000_000
        self.assertEqual([r.start_ns - EPOCH for r in rows], [0, MS, 2 * MS, 5 * MS, 7 * MS])
        self.assertEqual([r.stop_ns for r in rows], [r.start_ns for r in rows[1:]] + [tomorrow])
        self.assertEqual([r.status for r in rows], ["Recorded", "Overlap", "Recorded", "Recorded", "Gap"])
        self.assertEqual(rows[1].rates, (500, 1000))
        self.assertEqual(rows[1].paths, (str(root / "a.mseed"), str(root / "b.mseed")))
        self.assertEqual((rows[-1].rates, rows[-1].paths), ((), ()))
        missing, = intervals(index, "XX.MISS..EHZ", EPOCH)
        self.assertEqual((missing.start_ns, missing.stop_ns, missing.status), (EPOCH, tomorrow, "Gap"))
