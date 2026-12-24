from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from obspy import Trace

from seisslate.evidence import PickDecision
from seisslate.hammer import Suggestion, scan_hammer, suggestion_difference, use_suggestions
from seisslate.review import Blow, Pick, Receiver, ReviewHistory, ReviewState
from seisslate.sources import SampleSpan, Segment, Source, SourceCatalog


PICKER = "fluvial_seismology.scripts.processing.hammer_picker"
MS = 1_000_000
BASE = 1_700_000_000_000_000_123


def recording(key, offset, arrival):
    data = np.random.default_rng(7).normal(size=5000)
    data[arrival:arrival + 40] += 100 * np.cos(np.arange(40) * 0.4)
    return Segment(key * 64, f"XX.{key}..EHZ", key, BASE + offset * MS, 1000, data)


def catalog(first, *others):
    return SourceCatalog((
        Source(Path("a"), first.source_hash, 0, (first,)),
        Source(Path("b"), others[0].source_hash, 0, others),
    ))


class HammerTests(unittest.TestCase):
    def setUp(self):
        self.a = recording("a", 0, 2600)
        self.b = recording("b", 100, 2507)
        self.catalog = catalog(self.a, self.b)
        self.state = ReviewState((), receivers=(
            Receiver("original", self.a.channel, self.a.source_hash),
            Receiver("calibration", self.b.channel, self.b.source_hash),
        ))
        self.onset = Suggestion("original", self.a.ref(2600), self.a.time_ns(2600),
                                self.a.time_ns(2589), "onset", 30.)
        self.other = Suggestion("calibration", self.b.ref(2507), self.b.time_ns(2507),
                                self.b.time_ns(2495), "onset", 29.)

    def test_synthetic_pulses_or_optional_dependency_message(self):
        try:
            from fluvial_seismology.scripts.processing import hammer_picker
        except ModuleNotFoundError as error:
            if not error.name or not PICKER.startswith(error.name):
                raise
            with self.assertRaisesRegex(ValueError, "fluvial-hammer-picker"):
                scan_hammer(self.catalog, self.state, BASE, BASE + 5000 * MS)
            return
        before = tuple(s.data.tobytes() for s in self.catalog.segments)
        with patch.object(hammer_picker, "triggers", wraps=hammer_picker.triggers) as detector:
            result = scan_hammer(self.catalog, self.state, BASE + 500 * MS, BASE + 4500 * MS)
            self.assertEqual(detector.call_count, 2)
        for choices, expected, segment, start in (
            (result.original, self.onset, self.a, 500), (result.calibration, self.other, self.b, 400),
        ):
            choice, = choices
            self.assertEqual((choice.ref, choice.utc_ns, choice.status), (expected.ref, expected.utc_ns, "onset"))
            self.assertGreater(choice.contrast, 14)
            self.assertLess(abs(choice.trigger_ns - expected.utc_ns), 50 * MS)
            trace = Trace(data=segment.data[start:start + 4000].copy(), header={"sampling_rate": 1000})
            direct, = hammer_picker.pick(trace)
            self.assertEqual(
                (choice.ref, choice.utc_ns, choice.trigger_ns, choice.status, choice.contrast),
                (segment.ref(start + direct.sample), segment.time_ns(start + direct.sample),
                 segment.time_ns(start + direct.trigger), direct.status, direct.contrast),
            )
        self.assertEqual(tuple(s.data.tobytes() for s in self.catalog.segments), before)

    def test_clips_to_shared_bounds_and_keeps_trigger_diagnostics_separate(self):
        def pick(trace):
            self.assertEqual(len(trace), 4900)
            self.assertEqual(trace.stats.sampling_rate, 1000)
            trace.data[0] = 0
            return [SimpleNamespace(sample=90, trigger=90, status="edge", contrast=0.)]

        before = self.a.data[100]
        with patch.dict(sys.modules, {PICKER: SimpleNamespace(pick=pick)}):
            result = scan_hammer(self.catalog, self.state, BASE - MS, BASE + 5100 * MS)
        self.assertEqual((result.start_ns, result.stop_ns), (self.b.start_ns, self.a.stop_ns))
        self.assertEqual(result.original[0].ref, self.a.ref(190))
        self.assertEqual(result.calibration[0].ref, self.b.ref(90))
        self.assertEqual(result.original[0].trigger_ns, self.a.time_ns(190))
        self.assertEqual(self.a.data[100], before)
        with self.assertRaisesRegex(ValueError, "onset"):
            use_suggestions(self.catalog, self.state, "B1", new=True, original=result.original[0])

    def test_missing_package_and_invalid_detector_results(self):
        with patch.dict(sys.modules, {PICKER: None}):
            with self.assertRaisesRegex(ValueError, "fluvial-hammer-picker"):
                scan_hammer(self.catalog, self.state, BASE, self.a.stop_ns)
        for sample, trigger in ((-1, 0), (0, 2000), (4.5, 1000)):
            invalid = SimpleNamespace(sample=sample, trigger=trigger, status="onset", contrast=1.)
            module = SimpleNamespace(pick=lambda trace: [invalid])
            with patch.dict(sys.modules, {PICKER: module}), self.assertRaisesRegex(ValueError, "outside"):
                scan_hammer(self.catalog, self.state, BASE + 500 * MS, BASE + 2500 * MS)

    def test_invalid_windows_and_assignments(self):
        for start, stop in ((100, 100), (100, 1100), (5100, 5500)):
            with self.assertRaises(ValueError):
                scan_hammer(self.catalog, self.state, BASE + start * MS, BASE + stop * MS)
        with self.assertRaisesRegex(ValueError, "assigned"):
            scan_hammer(self.catalog, ReviewState(()), BASE, self.a.stop_ns)
        for rate, shift, data, message in (
            (500, 0, self.b.data, "1000 Hz"), (1000, 1, self.b.data, "aligned"),
            (1000, 0, np.full(5000, np.nan), "finite"),
        ):
            bad = Segment(self.b.source_hash, self.b.channel, "b", BASE + shift, rate, data)
            with self.assertRaisesRegex(ValueError, message):
                scan_hammer(catalog(self.a, bad), self.state, BASE, self.a.stop_ns)
        with self.assertRaisesRegex(ValueError, "3600"):
            long = tuple(Segment(s.source_hash, s.channel, s.segment_id, BASE, 1000, np.zeros(3600001, "i1"))
                         for s in (self.a, self.b))
            scan_hammer(catalog(*long), self.state, BASE, long[0].stop_ns)

    def test_gaps_overlaps_and_masks(self):
        first = Segment(self.b.source_hash, self.b.channel, "b", BASE, 1000, self.b.data[:3000])
        for start in (1000, 6000):
            extra = Segment(self.b.source_hash, self.b.channel, "b2", BASE + start * MS, 1000, self.b.data)
            with self.assertRaisesRegex(ValueError, "overlaps|gap"):
                scan_hammer(catalog(self.a, first, extra), self.state, BASE, self.a.stop_ns)
        masked = replace(self.state, masks=(SampleSpan("b", 10, 20),))
        with self.assertRaisesRegex(ValueError, "masked"):
            scan_hammer(self.catalog, masked, BASE, self.a.stop_ns)

    def test_new_rows_are_unconfirmed_excluded_and_reversible(self):
        history = ReviewHistory(self.state)
        for peer, expected in ((None, "unmatched"), (self.other, "ambiguous")):
            state = use_suggestions(self.catalog, self.state, "B1", new=True, original=self.onset, calibration=peer)
            row = state.blow("B1")
            self.assertEqual(row.pair_status, expected)
            self.assertFalse(row.included)
            self.assertTrue(row.reason and row.pair_reason)
            self.assertEqual(row.original, Pick(None, reviewed_ref=self.onset.ref))
            self.assertEqual(state.pick_decisions, ())
            history.preview(state, "Review suggestions")
            self.assertEqual(history.current.state, self.state)
            history.cancel()
        history.preview(state, "Review suggestions")
        history.apply()
        history.undo()
        self.assertEqual(history.current.state, self.state)
        history.redo()
        self.assertEqual(history.current.state, state)

    def test_replacing_one_side_preserves_source_evidence_and_untouched_decision(self):
        old = Pick(self.a.time_ns(2601), self.a.ref(2601), self.a.ref(2601))
        peer = Pick(self.other.utc_ns, self.other.ref, self.other.ref)
        row = Blow("B1", old, peer, 50., 24.)
        original = PickDecision("B1", "original", old.reviewed_ref, "candidate")
        calibration = PickDecision("B1", "calibration", peer.reviewed_ref, "candidate")
        before = replace(self.state, blows=(row,), pick_decisions=(original, calibration))
        after = use_suggestions(self.catalog, before, "B1", new=False, original=self.onset)
        changed = after.blow("B1")
        self.assertEqual(after.pick_decisions, (calibration,))
        self.assertEqual(changed.pair_status, "ambiguous")
        self.assertEqual(changed, replace(row, original=replace(old, reviewed_ref=self.onset.ref),
                                          pair_status="ambiguous", pair_reason=changed.pair_reason))

    def test_unsnapped_peer_keeps_its_imported_time_and_requires_review(self):
        peer = Pick(self.other.utc_ns + 1)
        row = Blow("B1", Pick(None), peer, None, None)
        before = replace(self.state, blows=(row,))
        changed = use_suggestions(self.catalog, before, "B1", new=False, original=self.onset).blow("B1")
        self.assertEqual(changed.calibration, peer)
        self.assertEqual(changed.pair_status, "unmatched")
        self.assertTrue(changed.pair_reason)

    def test_difference_prefers_reviewed_sample_and_keeps_fractional_import_offsets(self):
        original_time = self.onset.utc_ns - MS // 4
        calibration_time = self.other.utc_ns + 1
        row = Blow("B1", Pick(original_time), Pick(calibration_time), None, None)
        imported = replace(self.state, blows=(row,))
        self.assertEqual(
            suggestion_difference(self.catalog, imported, "B1", self.onset), (250_000, "imported UTC (off grid)"),
        )
        self.assertEqual(
            suggestion_difference(self.catalog, imported, "B1", self.other), (-1, "imported UTC (off grid)"),
        )
        moved = replace(row, original=replace(row.original, reviewed_ref=self.a.ref(2602)))
        reviewed = replace(self.state, blows=(moved,))
        self.assertEqual(
            suggestion_difference(self.catalog, reviewed, "B1", self.onset), (-2_000_000, "current sample"),
        )

    def test_difference_suppresses_missing_cleared_masked_ambiguous_and_wrong_source(self):
        off_grid = self.onset.utc_ns + 1
        row = Blow("B1", Pick(off_grid), Pick(None), None, None)
        imported = replace(self.state, blows=(row,))
        overlap = Segment(
            self.a.source_hash, self.a.channel, "overlap", self.a.start_ns, self.a.sampling_rate_hz, self.a.data,
        )
        ambiguous = SourceCatalog((
            replace(self.catalog.sources[0], segments=(self.a, overlap)), self.catalog.sources[1],
        ))
        for label, recs, state, proposal in (
            ("missing", self.catalog, replace(imported, blows=(replace(row, original=Pick(None)),)), self.onset),
            ("gap", self.catalog, replace(imported, blows=(replace(row, original=Pick(BASE - 1)),)), self.onset),
            ("exact without reference", self.catalog,
             replace(imported, blows=(replace(row, original=Pick(self.onset.utc_ns)),)), self.onset),
            ("cleared", self.catalog,
             replace(imported, blows=(replace(row, original=Pick(self.onset.utc_ns, self.onset.ref)),)), self.onset),
            ("masked lower neighbor", self.catalog, replace(imported, masks=(SampleSpan("a", 2600, 2601),)), self.onset),
            ("masked upper neighbor", self.catalog, replace(imported, masks=(SampleSpan("a", 2601, 2602),)), self.onset),
            ("masked reviewed", self.catalog,
             replace(imported, blows=(replace(row, original=Pick(off_grid, reviewed_ref=self.a.ref(2602))),),
                     masks=(SampleSpan("a", 2602, 2603),)), self.onset),
            ("wrong reviewed source", self.catalog,
             replace(imported, blows=(replace(row, original=Pick(off_grid, reviewed_ref=self.other.ref)),)), self.onset),
            ("ambiguous", ambiguous, imported, self.onset),
            ("wrong proposal role", self.catalog, imported, replace(self.onset, role="calibration")),
            ("diagnostic", self.catalog, imported, replace(self.onset, status="edge")),
            ("missing pins", self.catalog, replace(imported, receivers=()), self.onset),
        ):
            with self.subTest(label=label):
                self.assertIsNone(suggestion_difference(recs, state, "B1", proposal))
        self.assertIsNone(suggestion_difference(self.catalog, imported, "absent", self.onset))

    def test_rejects_invalid_stale_duplicate_and_unchanged_choices(self):
        for change in (dict(role="calibration"), dict(ref=self.b.ref(2507)), dict(utc_ns=BASE),
                       dict(trigger_ns=BASE - MS), dict(trigger_ns=BASE + 1), dict(status="unresolved"),
                       dict(ref=replace(self.onset.ref, sample_index=5000))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                use_suggestions(self.catalog, self.state, "B1", new=True, original=replace(self.onset, **change))
        masked = replace(self.state, masks=(SampleSpan("a", 2600, 2601),))
        with self.assertRaisesRegex(ValueError, "masked"):
            use_suggestions(self.catalog, masked, "B1", new=True, original=self.onset)
        with self.assertRaisesRegex(ValueError, "at least one"):
            use_suggestions(self.catalog, self.state, "B1", new=True)
        edited = use_suggestions(self.catalog, self.state, "B1", new=True, original=self.onset)
        for target, new in (("B1", False), ("B2", True)):
            with self.assertRaisesRegex(ValueError, "already"):
                use_suggestions(self.catalog, edited, target, new=new, original=self.onset)
