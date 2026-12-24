import unittest

import numpy as np

from seisslate.continuous import NS, Observation
from seisslate.continuous_events import exposure


CHANNEL = "XX.B11..Z"
METHOD = CHANNEL + " STA/LTA v1 single"
DAY = 86400


def row(start, stop=None, value=1, method=METHOD, unit="detections"):
    return Observation(round(start * NS), None if stop is None else round(stop * NS),
                       value, unit, method)


class ExposureTests(unittest.TestCase):
    def test_daily_counts_and_partial_day_use_declared_support(self):
        data = np.ones(DAY)
        for length, count in [(DAY, 24), (DAY // 2, 12), (DAY, 0)]:
            with self.subTest(length=length, count=count):
                rows = [row(0, length, 0)] + [row(i * 3600) for i in range(count)]
                result = exposure(rows, 0, DAY * NS, CHANNEL, data, 1)
                self.assertEqual((result.count, result.eligible, result.seconds), (count, count, length))
                self.assertEqual(result.per_hour, 1 if count else 0)
                self.assertEqual(bool(result.reason), length < DAY)

    def test_masks_and_overlapping_run_logs_are_counted_once(self):
        rows = [row(-1, 6, 0), row(2, 10, 0), row(1, 4, None), row(3, 5, None)]
        rows += [row(i) for i in [-1, 0, 1, 3, 4, 5, 6, 7, 8]]
        data = np.array([1, 1, np.nan, 1, 1, 1, np.inf, 1])
        result = exposure(rows, 0, 8 * NS, CHANNEL, data, 1)
        self.assertEqual((result.count, result.eligible, result.seconds), (7, 3, 3))
        self.assertEqual(result.per_hour, 3600)
        self.assertIn("Partial", result.reason)

    def test_subsample_cutoffs_and_shifted_origin_are_half_open(self):
        data = np.array([2, np.nan, 4, 5])
        rows = [row(10.25, 11.75, 0), row(10.25), row(10.5), row(11), row(11.75)]
        result = exposure(rows, 10 * NS, 12 * NS, CHANNEL, data, 2)
        self.assertEqual((result.count, result.eligible, result.seconds), (4, 2, 1))
        self.assertEqual(result.per_hour, 7200)

    def test_zero_exposure_is_distinct_from_unknown_and_from_zero_detections(self):
        live = row(0, 2, 0)
        for rows, samples in [([live], np.full(2, np.nan)),
                              ([live, row(-1, 3, None)], np.ones(2))]:
            result = exposure(rows, 0, 2 * NS, CHANNEL, samples, 1)
            self.assertEqual((result.seconds, result.eligible), (0.0, 0))
            self.assertIsNone(result.per_hour)
            self.assertTrue(result.reason)

    def test_unknown_exposure_is_withheld(self):
        live = row(0, 2, 0)
        data = np.ones(2)
        for rows, samples in [
            ([], data), ([row(1)], data), ([live], None), ([live], np.ones(1)),
            ([live, row(1, method=METHOD + " changed")], data),
            ([row(0, 2, 0, method=CHANNEL + "X detector")], data),
            ([row(0, 2, 0, method=CHANNEL)], data),
            ([live, row(1, value=0)], data), ([live, row(1, 2, 1)], data),
        ]:
            with self.subTest(rows=rows, samples=samples):
                result = exposure(rows, 0, 2 * NS, CHANNEL, samples, 1)
                self.assertIsNone(result.seconds)
                self.assertIsNone(result.eligible)
                self.assertIsNone(result.per_hour)
                self.assertTrue(result.reason)
        self.assertIsNone(exposure([row(0, unit="cm")], 0, 2 * NS, CHANNEL, data, 1))
