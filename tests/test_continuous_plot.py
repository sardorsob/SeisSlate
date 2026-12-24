import unittest
from types import SimpleNamespace

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from seisslate.continuous import Observation


def example(start=0):
    return SimpleNamespace(
        start_ns=start, samples=np.zeros(120_000), rate=2000.0,
        frequency=np.arange(2001) / 2, centers=np.arange(1, 60),
        db=np.full((2001, 59), -30.0), step=1, observations=[],
    )


class ContinuousPlotTests(unittest.TestCase):
    def setUp(self):
        from seisslate.continuous_plot import draw
        self.draw = draw
        self.fig = Figure(figsize=(10.6, 4.4), layout="constrained")
        FigureCanvasAgg(self.fig)

    def test_raw_spikes_gaps_shared_axes_and_exact_titles(self):
        a, b = example(), example(123456789)
        a.samples[14:16] = [-10, 18]
        a.samples[899:902] = [-7, np.nan, 13]
        a.samples[885] = np.nan
        b.samples = np.zeros(120_001)
        b.db[:, 23] = np.nan
        b.db[:, 24] = -np.inf
        b.db[1, 3] = -12
        self.draw(self.fig, (a, b), 60, 5, 50, "")
        self.fig.canvas.draw()
        top, right, first, second, bar = self.fig.axes
        self.assertIn("1970-01-01T00:00:00.123456789Z", right.get_title(loc="left"))
        self.assertEqual(first.get_xlim(), (0, 60))
        self.assertTrue(top.get_shared_x_axes().joined(top, second))
        self.assertEqual(top.get_ylim(), right.get_ylim())
        trace, = top.lines
        self.assertLess(len(trace.get_xdata()), 10000)
        self.assertEqual(np.nanmin(trace.get_ydata()), -10)
        self.assertEqual(np.nanmax(trace.get_ydata()), 18)
        self.assertTrue(np.isnan(trace.get_ydata()).any())
        self.assertTrue(np.isnan(trace.get_ydata()[trace.get_xdata() == 900 / a.rate]).all())
        self.assertTrue(np.any(trace.get_xdata() == 900 / a.rate))
        self.assertTrue(np.any(trace.get_xdata() == 899 / a.rate))
        self.assertTrue(np.any(trace.get_xdata() == 901 / a.rate))
        for x1, x2, y1, y2 in zip(trace.get_xdata()[:-1], trace.get_xdata()[1:],
                                  trace.get_ydata()[:-1], trace.get_ydata()[1:]):
            if np.isfinite(y1) and np.isfinite(y2):
                self.assertTrue(np.isfinite(a.samples[round(x1 * a.rate):round(x2 * a.rate)]).all())
        self.assertEqual(first.images[0].get_clim(), second.images[0].get_clim())
        self.assertTrue(second.images[0].get_array().mask[:, 23].all())
        self.assertFalse(second.images[0].get_array().mask[:, 24].any())
        self.assertEqual(second.images[0].get_array()[0, 24], -30)
        self.assertIn("Hz", bar.get_ylabel())
        self.assertEqual([line.get_ydata()[0] for line in first.lines], [5, 50])

    def test_published_centers_no_band_overlay_and_explicit_observations(self):
        a, b = example(), example(60_000_000_000)
        for window in (a, b):
            window.samples = None
            window.rate = 0
            window.frequency = np.arange(20)
            window.step = 10
            window.centers = np.arange(0, 60, 10)
            window.db = np.full((20, 6), np.nan)
        a.observations = [
            Observation(2_000_000_000, None, 1.0, "cm", "staff"),
            Observation(5_000_000_000, 20_000_000_000, 2.0, "cm", "pressure"),
            Observation(35_000_000_000, None, None, "cm", "staff"),
        ]
        self.draw(self.fig, (a, b), 60, 5, 10, "Stage")
        self.fig.canvas.draw()
        first, second, track, missing, bar = self.fig.axes
        self.assertEqual(tuple(first.images[0].get_extent()), (-5, 55, -0.5, 19.5))
        self.assertFalse(first.lines)
        self.assertIn("Published", bar.get_ylabel())
        self.assertIn("cm", track.get_ylabel())
        self.assertIn("staff", track.get_title(loc="left"))
        self.assertIn("pressure", track.get_title(loc="left"))
        self.assertIn("missing", track.get_title(loc="left"))
        self.assertIn("No observations", missing.get_title(loc="left"))
        self.assertEqual(track.get_ylim(), missing.get_ylim())
        self.assertTrue(any(np.allclose(line.get_xdata(), [35, 35]) and len(line.get_xdata()) == 2
                            for line in track.lines))

    def test_dense_points_are_batched_without_connecting_or_resampling(self):
        a, b = example(), example()
        a.observations = [Observation(i * 1_000_000, None, 0.1, "m", "sensor") for i in range(500)]
        self.draw(self.fig, (a, b), 60, 5, 50, "Stage")
        series = self.fig.axes[4].lines
        self.assertEqual(len(series), 1)
        self.assertEqual(series[0].get_linestyle(), "None")
        np.testing.assert_allclose(series[0].get_xdata(), np.arange(500) / 1000)
