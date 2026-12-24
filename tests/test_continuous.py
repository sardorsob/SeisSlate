import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.signal import welch

from seisslate.continuous import spectrum, read_tracks, read_grid


class ContinuousTests(unittest.TestCase):
    def test_tones_with_equal_rms_and_different_bands(self):
        time = np.arange(400) / 50
        a, b = (spectrum(np.sin(2 * np.pi * hz * time), 50, 4, 6) for hz in (5, 15))
        self.assertAlmostEqual(a.rms, b.rms)
        self.assertAlmostEqual(a.power, 0.5)
        self.assertLess(b.power, 1e-20)
        np.testing.assert_array_equal(a.centers, np.arange(1, 8))

    def test_independent_welch_and_partial_support(self):
        data = np.random.default_rng(10).normal(size=1000)
        result = spectrum(data, 100, 0.5, 50)
        frequency, density = welch(data, fs=100, window="hann", nperseg=200, noverlap=100)
        np.testing.assert_allclose(result.values.mean(axis=1), density)
        np.testing.assert_array_equal(result.frequency, frequency)
        self.assertAlmostEqual(result.power, 0.5 * density[1:].sum())
        data[200] = np.nan
        partial = spectrum(data, 100, 2, 10)
        self.assertIsNone(partial.power)
        self.assertIsNone(partial.rms)
        np.testing.assert_equal(np.isnan(partial.values).all(axis=0), [False, True, True] + [False]*6)
        self.assertEqual(spectrum(np.zeros(200), 100, 1, 3).power, 0)
        for low, high in [(0, 2), (1, 51), (1.1, 1.2), (3, 2)]:
            with self.assertRaises(ValueError):
                spectrum(data, 100, low, high)

    def test_finite_samples_with_overflow_do_not_produce_measurements(self):
        for values in ([1e300, -1e300], [1e300, 1e300]):
            with self.subTest(values=values), np.errstate(all="raise"):
                result = spectrum(np.tile(values, 100), 100, 1, 50)
                self.assertIsNone(result.power)
                self.assertIsNone(result.rms)
                self.assertFalse(np.isinf(result.values).any())

    def test_csv_instant_intervals_missing_offsets_and_invalid(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "context.csv"
            header = "utc,series,value,unit,method,end_utc\n"
            first = "2021-01-01T01:00:00+01:00,stage,12,cm,manual,\n"
            second = "2021-01-01T00:00:01Z,stage,,cm,gauge,2021-01-01T00:01:01Z\n"
            path.write_text(header + second + first)
            rows = read_tracks(path).series["stage"]
            self.assertEqual(rows[0].start_ns, 1609459200000000000)
            self.assertIsNone(rows[1].value)
            self.assertEqual(rows[1].method, "gauge")
            for row in [first, second.replace("Z", ""), second.replace("cm", "mm"),
                        second.replace(",,", ",inf,"), second.replace("00:01:01", "00:00:00")]:
                path.write_text(header + first + row)
                with self.assertRaises(ValueError):
                    read_tracks(path)

    def test_published_grid_retains_time_and_native_scale(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "grid.txt"
            path.write_text('"10"\t"20"\t"30"\n"0"\t-1\t-2\t-3\n"1"\t-5\t-6\t-7\n')
            grid = read_grid(path)
            self.assertEqual(grid.start_ns, 10**10)
            np.testing.assert_equal(grid.values[1], [-5, -6, -7])
            path.write_text(path.read_text().replace('"30"', '"31"'))
            with self.assertRaises(ValueError):
                read_grid(path)
