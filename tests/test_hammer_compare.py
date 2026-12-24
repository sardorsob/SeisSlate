from dataclasses import replace
from pathlib import Path
from time import perf_counter
import unittest

import numpy as np

from seisslate.evidence import PickDecision
from seisslate.hammer import HammerScan, Suggestion
from seisslate.hammer_compare import Comparison, compare_hammer, possible_clipping
from seisslate.review import Blow, Pick, Receiver, ReviewState
from seisslate.sources import SampleSpan, Segment, Source, SourceCatalog


MS = 1_000_000
BASE = 1_700_000_000_000_000_123


class HammerCompareTests(unittest.TestCase):
    def setUp(self):
        self.original, self.calibration = (
            Segment(key * 64, "XX.A..EHZ", key, BASE, 1000, np.zeros(5000, dtype="i1"))
            for key in ("a", "b")
        )
        self.catalog = SourceCatalog(tuple(
            Source(Path(s.segment_id), s.source_hash, 0, (s,))
            for s in (self.original, self.calibration)
        ))
        self.state = ReviewState((), receivers=(
            Receiver("original", self.original.channel, self.original.source_hash),
            Receiver("calibration", self.calibration.channel, self.calibration.source_hash),
        ))

    def proposal(self, sample, role="original", status="onset"):
        segment = getattr(self, role)
        time = segment.time_ns(sample)
        return Suggestion(role, segment.ref(sample), time, time, status, 20.)

    def scan(self, original=(), calibration=()):
        return HammerScan(BASE, self.original.stop_ns, original, calibration)

    def test_full_scan_preserves_current_sample_at_boundary_and_proposal_only_diagnostic(self):
        current = self.original.ref(0)
        mark = Blow("B1", Pick(None, reviewed_ref=current), Pick(None), None, None, included=False)
        state = replace(self.state, blows=(mark,))
        proposal = self.proposal(100)
        diagnostic = self.proposal(101, status="unresolved")
        self.assertEqual(compare_hammer(self.catalog, state, self.scan((proposal, diagnostic))), (
            Comparison("original", BASE, "B1", "current sample", proposal, 100 * MS),
            Comparison("original", diagnostic.utc_ns, None, "", diagnostic, None),
        ))

    def test_conflicts_maximize_count_then_minimize_total_absolute_delta(self):
        state = replace(self.state, blows=tuple(
            Blow(blow_id, Pick(None, reviewed_ref=self.original.ref(sample)), Pick(None), None, None)
            for blow_id, sample in (("B3", 1080), ("B2", 1080), ("B1", 1000))
        ))
        early, late = self.proposal(910), self.proposal(1010)
        rows = compare_hammer(self.catalog, state, self.scan((late, early)))
        self.assertEqual([(row.blow_id, row.proposal, row.delta_ns) for row in rows], [
            ("B1", early, -90 * MS), ("B2", late, -70 * MS), ("B3", None, None),
        ])
        with_closer = compare_hammer(self.catalog, state, self.scan((late, self.proposal(950), early)))
        self.assertEqual([r.delta_ns for r in with_closer if r.blow_id], [-50 * MS, -70 * MS, None])

    def test_off_grid_reference_uses_integer_utc_and_receiver_identity(self):
        original = self.proposal(50)
        calibration = self.proposal(50, "calibration")
        row = Blow("B", Pick(original.utc_ns - 1), Pick(calibration.utc_ns + 1), None, None)
        state = replace(self.state, blows=(row,))
        self.assertEqual(compare_hammer(self.catalog, state, self.scan((original,), (calibration,))), (
            Comparison("original", original.utc_ns - 1, "B", "imported UTC (off grid)", original, 1),
            Comparison("calibration", calibration.utc_ns + 1, "B", "imported UTC (off grid)", calibration, -1),
        ))

    def test_masked_cleared_wrong_source_unmapped_and_unavailable_marks_are_omitted(self):
        ref = self.original.ref(50)
        time = self.original.time_ns(50)
        choices = (
            Pick(time, reviewed_ref=ref), Pick(time + 1), Pick(time - 1), Pick(time, original_ref=ref),
            Pick(time + 1, reviewed_ref=self.calibration.ref(50)), Pick(time + 5 * MS),
            Pick(time, reviewed_ref=replace(ref, segment_id="missing")),
        )
        state = replace(self.state, masks=(SampleSpan("a", 50, 51),), blows=tuple(
            Blow(str(index), pick, Pick(None), None, None) for index, pick in enumerate(choices)
        ))
        self.assertEqual(compare_hammer(self.catalog, state, self.scan()), ())

    def test_empty_detector_keeps_eligible_misses_with_half_open_scan(self):
        state = replace(self.state, blows=tuple(
            Blow(blow_id, Pick(None, reviewed_ref=self.original.ref(sample)), Pick(None), None, None)
            for blow_id, sample in (("in", 125), ("out", 250))
        ))
        scan = replace(self.scan(), stop_ns=self.original.time_ns(250))
        self.assertEqual(compare_hammer(self.catalog, state, scan), (
            Comparison("original", self.original.time_ns(125), "in", "current sample", None, None),
        ))
        self.assertEqual(compare_hammer(self.catalog, self.state, scan), ())

    def test_invalid_proposal_identity_is_only_displayed(self):
        ref = self.original.ref(100)
        row = Blow("valid", Pick(None, reviewed_ref=ref), Pick(None), None, None)
        state = replace(self.state, blows=(row,))
        incorrect = replace(self.proposal(100), ref=self.calibration.ref(100))
        stale = replace(self.proposal(100), utc_ns=self.original.time_ns(100) + 1)
        rows = compare_hammer(self.catalog, state, self.scan((incorrect, stale)))
        self.assertEqual([r.proposal for r in rows], [None, incorrect, stale])
        self.assertEqual([r.blow_id for r in rows], ["valid", None, None])

    def test_reviewed_as_unresolved_has_no_untouched_import_reference(self):
        time = self.original.time_ns(50) + 1
        mark = Blow("B", Pick(time), Pick(None), None, None)
        decision = PickDecision("B", "original", None, "unresolved", reason="Arrival unclear", intended_utc_ns=time)
        state = replace(self.state, blows=(mark,), pick_decisions=(decision,))
        self.assertEqual(compare_hammer(self.catalog, state, self.scan()), ())

    def test_default_comparison_omits_the_display_only_tiers(self):
        ref = self.original.ref(100)
        state = replace(self.state, blows=(Blow("B", Pick(None, reviewed_ref=ref), Pick(None), None, None),))
        weak = replace(self.proposal(100), tier="weak")
        alternative = replace(self.proposal(101), tier="alternative")
        scan = replace(self.scan((weak,)), weak=(weak,), alternatives=(alternative,))
        self.assertEqual(compare_hammer(self.catalog, state, scan), (
            Comparison("original", self.original.time_ns(100), "B", "current sample", None, None),
        ))

    def test_hour_of_sparse_proposals_remains_fast_for_both_receivers(self):
        original, calibration = (
            Segment(s.source_hash, s.channel, s.segment_id, BASE, 1000, np.zeros(3_600_000, dtype="i1"))
            for s in (self.original, self.calibration)
        )
        catalog = SourceCatalog(tuple(
            Source(Path(s.segment_id), s.source_hash, 0, (s,)) for s in (original, calibration)
        ))
        times = range(0, original.npts, 1100)
        state = replace(self.state, blows=tuple(
            Blow(str(sample), Pick(None, reviewed_ref=original.ref(sample)),
                 Pick(None, reviewed_ref=calibration.ref(sample)), None, None)
            for sample in times
        ))
        scan = HammerScan(BASE, original.stop_ns, *(
            tuple(Suggestion(role, segment.ref(i + 2), segment.time_ns(i + 2), segment.time_ns(i), "onset", 20.)
                  for i in times)
            for role, segment in (("original", original), ("calibration", calibration))
        ))
        start = perf_counter()
        rows = compare_hammer(catalog, state, scan)
        self.assertLess(perf_counter() - start, 5.0)
        self.assertEqual(len(rows), 2 * len(times))
        self.assertEqual({r.delta_ns for r in rows}, {2 * MS})

    def test_dense_same_time_conflicts_preserve_each_mark_and_each_proposal(self):
        # More than 25 million possible edges with duplicates, without constructing an edge per match.
        rows = tuple(
            Blow(f"B{i:04d}", Pick(None, reviewed_ref=self.original.ref(45)), Pick(None), None, None)
            for i in range(5500)
        )
        state = replace(self.state, blows=rows)
        original = (self.proposal(30),) * 1500 + (self.proposal(46),) * 3500
        start = perf_counter()
        compared = compare_hammer(self.catalog, state, self.scan(original))
        self.assertLess(perf_counter() - start, 5.0)
        self.assertEqual(len(compared), 5500)
        self.assertEqual([r.delta_ns for r in compared], [-15 * MS] * 1500 + [MS] * 3500 + [None] * 500)

    def test_possible_clipping_requires_a_nonzero_turning_plateau(self):
        for samples in ([0, 6, 6, 6, 1, 9], [0, -3, -3, -3, -3, -1], [8, 3, 3, 3, 9]):
            with self.subTest(samples=samples):
                self.assertTrue(possible_clipping(np.asarray(samples)))
        for samples in ([], [7] * 8, [0] * 8, [7, 0, 0, 0, 7], [0, 1, 1, 1, 2], [0, 8, 8, 0],
                        [8, 8, 8, 0, 1], [0.0, np.inf, np.inf, np.inf, 0.0]):
            with self.subTest(samples=samples):
                self.assertFalse(possible_clipping(np.asarray(samples)))
