from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from seisslate.hammer import scan_hammer
from seisslate.review import Receiver, ReviewState
from seisslate.sources import Segment, Source, SourceCatalog


MS = 1_000_000
BASE = 1_700_000_000_000_000_123


class EnhancedHammerTests(unittest.TestCase):
    def setUp(self):
        try:
            from fluvial_seismology.scripts.processing import hammer_picker
        except ModuleNotFoundError as error:
            if not error.name or not "fluvial_seismology.scripts.processing.hammer_picker".startswith(error.name):
                raise
            self.skipTest("optional hammer picker unavailable")
        self.picker = hammer_picker
        self.a = Segment("a" * 64, "XX.A..EHZ", "a", BASE - 100 * MS, 1000, np.ones(24101))
        self.b = Segment("b" * 64, "XX.B..EHZ", "b", BASE, 1000, np.full(24001, 2))
        self.catalog = SourceCatalog(tuple(
            Source(Path(segment.segment_id), segment.source_hash, 0, (segment,))
            for segment in (self.a, self.b)
        ))
        self.state = ReviewState((), receivers=(
            Receiver("original", self.a.channel, self.a.source_hash),
            Receiver("calibration", self.b.channel, self.b.source_hash),
        ))

    def proposal(self, sample, contrast, *, trigger=None, status="onset"):
        return self.picker.Proposal(sample, sample + 10 if trigger is None else trigger, status, contrast)

    def scan(self, original, calibration):
        # Supply deterministic refinement results while keeping the real ranking and spacing.
        results = {key: {item.trigger: item for item in items}
                   for key, items in ((1, original), (2, calibration))}

        def triggers(trace, _config):
            return sorted(results[trace.data[0]])

        def refine(data, trigger, config):
            item = results[data[0]][trigger]
            return item if item.contrast >= config.min_contrast else None

        with patch.object(self.picker, "triggers", triggers), patch.object(self.picker, "refine", refine):
            return scan_hammer(self.catalog, self.state, BASE - MS, BASE + 25000 * MS)

    def test_weak_tier_uses_guarded_support_contrast_and_same_receiver_spacing(self):
        original = [self.proposal(sample, contrast) for sample, contrast in (
            (2999, 13), (3000, 10), (5000, 13.999), (5050, 11), (6500, 9.999),
            (7000, 14), (8000, 13), (8001, 10), (10020, 12), (13000, 11),
            (16000, 12), (17000, 11), (21000, 12), (21001, 13),
        )] + [self.proposal(15000, 20, status="unresolved"), self.proposal(18200, 12, status="unresolved")]
        calibration = [self.proposal(sample, contrast) for sample, contrast in (
            (3099, 21), (4950, 22), (6400, 20), (8100, 33), (10000, 12),
            (12050, 30), (13000, 20), (16010, 20), (17101, 20), (18201, 20), (21000, 24),
        )]
        scan = self.scan(original, calibration)
        self.assertEqual([(item.role, (item.utc_ns - BASE) // MS) for item in scan.weak], [
            ("original", 3000), ("original", 5000), ("original", 8001), ("original", 21000),
        ])
        self.assertTrue(all(item.tier == "weak" and item.supported and item.winner_ns is None for item in scan.weak))
        first = scan.weak[0]
        self.assertEqual((first.ref, first.trigger_ns, first.contrast), (self.a.ref(3100), BASE + 3010 * MS, 10))
        self.assertEqual([(item.status, item.contrast) for item in scan.original], [("onset", 14), ("unresolved", 20)])
        self.assertFalse(scan.calibration[0].supported)

    def test_default_support_can_include_an_edge_onset_but_weak_support_requires_guard(self):
        scan = self.scan(
            [self.proposal(3000, 12), self.proposal(21000, 20)],
            [self.proposal(2999, 20), self.proposal(21100, 20)],
        )
        self.assertEqual(scan.weak, ())
        self.assertTrue(scan.original[0].supported)
        self.assertTrue(scan.calibration[-1].supported)

    def test_alternative_resolves_to_highest_priority_retained_neighbor(self):
        original = [
            self.proposal(5000, 20), self.proposal(5000, 18, trigger=5011),
            self.proposal(5850, 16, trigger=5851), self.proposal(5850, 17, trigger=5852),
            self.proposal(5850, 17, trigger=5853), self.proposal(6700, 28),
            self.proposal(9300, 18), self.proposal(9510, 25, status="unresolved"),
            self.proposal(9520, 20, status="unresolved"),
        ]
        calibration = [self.proposal(sample, 24) for sample in (5750, 6800, 9510)]
        scan = self.scan(original, calibration)
        self.assertEqual([(item.status, item.supported) for item in scan.original], [
            ("onset", False), ("onset", True), ("unresolved", False),
        ])
        first, second = scan.alternatives
        self.assertEqual((first.tier, first.ref, first.utc_ns, first.trigger_ns, first.contrast), (
            "alternative", self.a.ref(5950), BASE + 5850 * MS, BASE + 5852 * MS, 17,
        ))
        self.assertEqual((first.supported, first.winner_ns), (True, BASE + 6700 * MS))
        self.assertEqual((second.utc_ns, second.supported, second.winner_ns), (
            BASE + 9300 * MS, False, BASE + 9510 * MS,
        ))
        self.assertEqual(scan.weak, ())
