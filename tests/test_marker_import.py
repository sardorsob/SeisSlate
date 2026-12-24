import codecs
import csv
import os
import shutil
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from seisslate import paired_import
from seisslate.analysis import analyze
from seisslate.example import load_example
from seisslate.marker_import import (
    MarkerImportError,
    MarkerImportPlan,
    MarkerLink,
    parse_marker_lag_bound,
    prepare_combined_marker_import,
    prepare_marker_import,
    reconcile_marker_import,
    suggest_marker_links,
    write_marker_import_csv,
)
from seisslate.review import ReviewHistory
from seisslate.session import load_session, save_session
from seisslate.sources import Segment, utc_ns


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
ORIGINAL_TIME = "2000-01-01 00:00:00.360"
CALIBRATION_TIME = "2000-01-01 00:00:00.400"


class MarkerImportTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        shutil.copytree(FIXTURE, self.folder / "recordings")
        self.catalog, example = load_example(self.folder / "recordings")
        self.history = ReviewHistory(replace(example.current.state, blows=()))
        self.original, self.calibration = self.history.current.state.receivers
        self.original_path = self.folder / "original.txt"
        self.calibration_path = self.folder / "calibration.txt"
        self.output = self.folder / "paired é.csv"
        self.original_path.write_text(ORIGINAL_TIME + "\n", encoding="utf-8")
        self.calibration_path.write_text(CALIBRATION_TIME + "\n", encoding="utf-8")

    def prepare(self) -> MarkerImportPlan:
        return prepare_marker_import(self.original_path, self.calibration_path, self.catalog, self.history)

    def prepare_combined(
        self, *rows: str, version: str = "0.3", allow_clip_window: bool = False, allow_reconcile: bool = False,
    ) -> MarkerImportPlan:
        self.original_path.write_text(
            "\n".join((f"# Snuffler Markers File Version {version}", *rows)) + "\n", encoding="utf-8",
        )
        return prepare_combined_marker_import(
            self.original_path, self.catalog, self.history, allow_clip_window=allow_clip_window,
            allow_reconcile=allow_reconcile,
        )

    def prepare_unequal(
        self, original: list[str], calibration: list[str], *, combined: bool = False,
    ) -> MarkerImportPlan:
        if combined:
            return self.prepare_combined(
                *(f"{stamp} 0 {self.original.channel}" for stamp in original),
                *(f"{stamp} 0 {self.calibration.channel}" for stamp in calibration),
                allow_clip_window=True, allow_reconcile=True,
            )
        self.original_path.write_text("\n".join(original) + "\n", encoding="utf-8")
        self.calibration_path.write_text("\n".join(calibration) + "\n", encoding="utf-8")
        return prepare_marker_import(
            self.original_path, self.calibration_path, self.catalog, self.history,
            allow_clip_window=True, allow_reconcile=True,
        )

    def read_export(self, plan: MarkerImportPlan | None = None) -> list[dict[str, str]]:
        if plan is None:
            plan = self.prepare()
        self.assertEqual(write_marker_import_csv(plan, self.output, self.catalog, self.history), self.output)
        with self.output.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            self.assertEqual(reader.fieldnames, list(paired_import.PAIRED_CSV_FIELDS))
            return list(reader)

    def test_timestamp_lists_create_role_pinned_unconfirmed_exact_nanos(self) -> None:
        self.original_path.write_bytes(
            codecs.BOM_UTF8
            + b"# Snuffler\r\n2000-01-01 00:00:00.815\r\n\r\n2000-01-01 00:00:00.360000001\r\n"
        )
        self.calibration_path.write_text(
            "# Snuffler Markers File Version 0.3\n"
            "1999-12-31T16:00:00.800-08:00\n2000-01-01T00:00:00.400Z\n",
            encoding="utf-8",
        )
        rows = self.read_export()
        self.assertEqual([row["blow_id"] for row in rows], ["B01", "B02"])
        for row in rows:
            self.assertEqual(row["original_trace_id"], self.original.channel)
            self.assertEqual(row["original_sha256"], self.original.source_hash)
            self.assertEqual(row["calibration_trace_id"], self.calibration.channel)
            self.assertEqual(row["calibration_sha256"], self.calibration.source_hash)
            self.assertEqual(row["pair_status"], "ambiguous")
            self.assertIn("row order", row["pair_reason"].lower())
            self.assertEqual(row["distance_original_m"], "")
            self.assertEqual(row["distance_calibration_m"], "")
            self.assertEqual(row["requested_included"], "true")
        self.assertIsNone(self.history.draft)

        draft = paired_import.preview_paired_csv(self.output, self.catalog, self.history)
        first, second = draft.state.blows
        assert first.original.original_ref is not None
        assert first.calibration.original_ref is not None
        self.assertEqual(first.original.original_ref.sample_index, 815)
        self.assertEqual(first.calibration.original_ref.sample_index, 800)
        self.assertEqual(second.original.imported_ns, 946684800360000001)
        self.assertIsNone(second.original.original_ref)
        result = analyze(self.catalog, self.history.current.state, draft.state)
        self.assertEqual(result.reviewed.blow_ids, ())

    def test_native_plain_and_phase_points_from_each_supported_version(self) -> None:
        for version, tail in (
            ("0.2", "None None None 'Hammer strike' -1 False"),
            ("0.3", "None None None 'Hammer strike' 1 False 0.00005"),
        ):
            with self.subTest(version=version):
                self.original_path.write_text(
                    f"# Snuffler Markers File Version {version}\n{ORIGINAL_TIME} 0 {self.original.channel}\n",
                    encoding="utf-8",
                )
                self.calibration_path.write_text(
                    f"# Snuffler Markers File Version {version}\n"
                    f"phase: {CALIBRATION_TIME} 1 {self.calibration.channel} {tail}\n",
                    encoding="utf-8",
                )
                row, = self.read_export()
                self.assertEqual(row["original_pick_utc"], "2000-01-01T00:00:00.360Z")
                self.assertEqual(row["calibration_pick_utc"], "2000-01-01T00:00:00.400Z")

    def test_combined_splits_by_exact_channel_and_preserves_each_channels_file_order(self) -> None:
        for version, tail in (
            ("0.2", "None None None 'Hammer strike' -1 False"),
            ("0.3", "None None None 'Hammer strike' 1 False 0.00005"),
        ):
            with self.subTest(version=version):
                plan = self.prepare_combined(
                    f"{CALIBRATION_TIME} 0 {self.calibration.channel}",
                    f"phase: {ORIGINAL_TIME} 1 {self.calibration.channel} {tail}",
                    f"phase: 2000-01-01 00:00:00.815 1 {self.original.channel} {tail}",
                    f"{ORIGINAL_TIME} 0 {self.original.channel}",
                    version=version,
                )
                self.assertEqual(plan.pair_count, 2)
                self.assertEqual(plan.excluded_outside_window, (0, 0))
                first, second = self.read_export(plan)
                self.assertEqual(first["original_pick_utc"], "2000-01-01T00:00:00.815Z")
                self.assertEqual(first["calibration_pick_utc"], "2000-01-01T00:00:00.400Z")
                self.assertEqual(second["original_pick_utc"], "2000-01-01T00:00:00.360Z")
                self.assertEqual(second["calibration_pick_utc"], second["original_pick_utc"])
                draft = paired_import.preview_paired_csv(self.output, self.catalog, self.history)
                for blow in draft.state.blows:
                    self.assertEqual(blow.pair_status, "ambiguous")
                    self.assertIsNone(blow.distance_original_m)
                    self.assertIsNone(blow.distance_calibration_m)
                self.history.cancel()

    def test_combined_rejects_invalid_rows_without_dropping_them(self) -> None:
        original, calibration = self.original.channel, self.calibration.channel
        for row, issue in (
            (ORIGINAL_TIME, "native"),
            (f"{ORIGINAL_TIME} 0 None", "trace"),
            (f"{ORIGINAL_TIME} 0 XX.OTHER..EHZ", "trace"),
            (f"{ORIGINAL_TIME} 0 XX.*..EHZ", "trace"),
            (f"{ORIGINAL_TIME} 0 {original},{calibration}", "trace"),
            (f"{ORIGINAL_TIME} 2000-01-01 00:00:00.390 0.03 0 {original}", "interval"),
            (f"event: {ORIGINAL_TIME} 0 12345 0 0 0 0 None test None", "event"),
            (f"phase: {ORIGINAL_TIME} 1 {original} None None None P 1 False nan", "uncertainty"),
            (f"2000-02-30 00:00:00.360 0 {original}", "timestamp"),
            (f"1999-12-31 16:00:00.360-08:00 0 {original}", "duplicate"),
        ):
            with self.subTest(issue=issue, row=row):
                with self.assertRaisesRegex(MarkerImportError, rf"original\.txt.*line 4.*{issue}"):
                    self.prepare_combined(
                        f"{ORIGINAL_TIME} 0 {original}", f"{CALIBRATION_TIME} 0 {calibration}", row,
                    )
        self.assertFalse(self.output.exists())
        self.assertIsNone(self.history.draft)

    def test_combined_requires_both_channels_and_explicit_clip_window_permission(self) -> None:
        original = f"{ORIGINAL_TIME} 0 {self.original.channel}"
        calibration = f"{CALIBRATION_TIME} 0 {self.calibration.channel}"
        outside = f"1999-12-31 00:00:00.500 0 {self.original.channel}"
        with self.assertRaisesRegex(MarkerImportError, "no point markers.*calibration"):
            self.prepare_combined(original, outside, allow_clip_window=True)
        with self.assertRaisesRegex(MarkerImportError, "same number"):
            self.prepare_combined(original, outside, calibration)
        plan = self.prepare_combined(original, outside, calibration, allow_clip_window=True)
        self.assertEqual(plan.pair_count, 1)
        self.assertEqual(plan.excluded_outside_window, (1, 0))
        row, = self.read_export(plan)
        self.assertEqual(row["original_pick_utc"], "2000-01-01T00:00:00.360Z")
        plan = self.prepare_combined(outside, calibration, allow_clip_window=True)
        self.assertEqual(plan.excluded_outside_window, (0, 0))
        row, = self.read_export(plan)
        self.assertEqual(row["original_pick_utc"], "1999-12-31T00:00:00.500Z")
        with self.assertRaisesRegex(MarkerImportError, "shared recording window"):
            self.prepare_combined(
                original, outside, f"1999-12-31 00:00:00.700 0 {self.calibration.channel}", allow_clip_window=True,
            )

    def test_combined_requires_supported_version_header(self) -> None:
        original = f"{ORIGINAL_TIME} 0 {self.original.channel}"
        self.original_path.write_text(original + "\n", encoding="utf-8")
        with self.assertRaisesRegex(MarkerImportError, "line 1.*version header"):
            prepare_combined_marker_import(self.original_path, self.catalog, self.history)
        with self.assertRaisesRegex(MarkerImportError, "line 1.*version"):
            self.prepare_combined(original, version="0.4")

    def test_combined_cannot_disambiguate_the_same_trace_id_across_sources(self) -> None:
        def rechannel(segment: Segment) -> Segment:
            return Segment(
                segment.source_hash, self.original.channel, segment.segment_id, segment.start_ns,
                segment.sampling_rate_hz, segment.data,
            )

        sources = tuple(
            replace(source, segments=tuple(rechannel(segment) for segment in source.segments))
            if source.sha256 == self.calibration.source_hash else source
            for source in self.catalog.sources
        )
        catalog = replace(self.catalog, sources=sources)
        calibration = replace(self.calibration, channel=self.original.channel)
        history = ReviewHistory(replace(self.history.current.state, receivers=(self.original, calibration)))
        with self.assertRaisesRegex(MarkerImportError, "distinct assigned trace IDs"):
            prepare_combined_marker_import(self.original_path, catalog, history)

    def test_native_unsupported_and_malformed_rows_report_the_input_line(self) -> None:
        trace = self.original.channel
        for row, issue in (
            (f"{ORIGINAL_TIME} 2000-01-01 00:00:00.390 0.03 0 {trace}", "interval"),
            (f"phase: {ORIGINAL_TIME} 2000-01-01 00:00:00.390 0.03 0 {trace} None None None P None False None",
             "interval"),
            (f"event: {ORIGINAL_TIME} 0 12345 0 0 0 0 None test None", "event"),
            (f"{ORIGINAL_TIME} 0 {self.calibration.channel}", "trace"),
            (f"{ORIGINAL_TIME} 0 {trace},{self.calibration.channel}", "trace"),
            (f"{ORIGINAL_TIME} 0 None", "trace"),
            (f"{ORIGINAL_TIME} 0 XX.*..EHZ", "trace"),
            (f"phase: {ORIGINAL_TIME} 0 {trace} None None None P None False", "phase"),
            (f"phase: {ORIGINAL_TIME} 0 {trace} None None None P None False bogus", "uncertainty"),
            (f"{ORIGINAL_TIME} bogus {trace}", "kind"),
        ):
            with self.subTest(issue=issue, row=row):
                self.original_path.write_text(f"# Snuffler Markers File Version 0.3\n\n{row}\n", encoding="utf-8")
                with self.assertRaisesRegex(MarkerImportError, rf"original\.txt.*[Ll]ine 3.*{issue}"):
                    self.prepare()
        self.assertFalse(self.output.exists())
        self.assertIsNone(self.history.draft)

    def test_bad_timestamp_duplicate_and_encoding_report_line(self) -> None:
        for tail, issue in (
            (b"2000-02-30 00:00:00.900", "timestamp"),
            (b"2000-01-01 00:00:00.390+03:99", "timestamp"),
            (b"1999-12-31T16:00:00.360-08:00", "duplicate"),
            (b"\x80", "UTF-8"),
        ):
            with self.subTest(issue=issue):
                self.original_path.write_bytes(codecs.BOM_UTF8 + ORIGINAL_TIME.encode("utf-8") + b"\r\n\r\n" + tail)
                with self.assertRaisesRegex(MarkerImportError, rf"original\.txt.*[Ll]ine 3.*{issue}"):
                    self.prepare()

    def test_incomplete_lists_leave_existing_csv_and_history_intact(self) -> None:
        self.output.write_bytes(b"prior export")
        self.calibration_path.write_text(CALIBRATION_TIME + "\n2000-01-01 00:00:00.800\n", encoding="utf-8")
        with self.assertRaisesRegex(MarkerImportError, "same number"):
            self.prepare()
        with self.assertRaisesRegex(MarkerImportError, "shared recording window.*original: 1, calibration: 2"):
            prepare_marker_import(
                self.original_path, self.calibration_path, self.catalog, self.history, allow_clip_window=True,
            )
        self.calibration_path.write_text("# Snuffler\n", encoding="utf-8")
        with self.assertRaisesRegex(MarkerImportError, "calibration.txt.*no point markers"):
            self.prepare()
        self.assertEqual(self.output.read_bytes(), b"prior export")
        self.assertIsNone(self.history.draft)

    def test_unsupported_versions_and_headerless_native_rows_fail(self) -> None:
        for header, message in (
            ("# Snuffler Markers File Version 0.4\n", "[Ll]ine 1.*version"),
            ("", "[Ll]ine 1.*header"),
        ):
            with self.subTest(header=header):
                self.original_path.write_text(
                    f"{header}{ORIGINAL_TIME} 0 {self.original.channel}\n", encoding="utf-8"
                )
                with self.assertRaisesRegex(MarkerImportError, message):
                    self.prepare()

    def test_source_alias_and_changed_source_are_detected(self) -> None:
        alias = self.folder / "source-alias.txt"
        os.link(self.original_path, alias)
        with self.assertRaisesRegex(MarkerImportError, "distinct"):
            prepare_marker_import(self.original_path, alias, self.catalog, self.history)
        plan = self.prepare()
        self.original_path.write_text("2000-01-01 00:00:00.370\n", encoding="utf-8")
        with self.assertRaisesRegex(MarkerImportError, "original.txt.*changed"):
            write_marker_import_csv(plan, self.output, self.catalog, self.history)
        self.assertFalse(self.output.exists())

    def test_distinct_marker_files_that_become_aliases_cannot_be_written(self) -> None:
        self.calibration_path.write_bytes(self.original_path.read_bytes())
        plan = self.prepare()
        self.calibration_path.unlink()
        os.link(self.original_path, self.calibration_path)
        with self.assertRaisesRegex(MarkerImportError, "distinct"):
            write_marker_import_csv(plan, self.output, self.catalog, self.history)
        self.assertFalse(self.output.exists())

    def test_combined_guards_changed_marker_input_and_destination(self) -> None:
        plan = self.prepare_combined(
            f"{ORIGINAL_TIME} 0 {self.original.channel}", f"{CALIBRATION_TIME} 0 {self.calibration.channel}",
        )
        self.check_protected_destinations(plan)
        self.output.write_bytes(b"prior export")
        self.original_path.write_text("# changed\n", encoding="utf-8")
        with self.assertRaisesRegex(MarkerImportError, "original.txt.*changed"):
            write_marker_import_csv(plan, self.output, self.catalog, self.history)
        self.assertEqual(self.output.read_bytes(), b"prior export")

    def test_writing_cannot_replace_marker_sources_session_or_recording(self) -> None:
        self.check_protected_destinations(self.prepare())

    def check_protected_destinations(self, plan: MarkerImportPlan) -> None:
        marker_alias = self.folder / "marker-alias.csv"
        os.link(self.original_path, marker_alias)
        marker_copy = self.folder / "marker-copy.csv"
        shutil.copyfile(self.original_path, marker_copy)
        session_path = self.folder / "review.json"
        save_session(session_path, self.catalog, self.history)
        recording_path = self.catalog.sources[0].path
        for path in (self.original_path, marker_alias, marker_copy, session_path, recording_path):
            with self.subTest(path=path.name):
                before = path.read_bytes()
                with self.assertRaises(ValueError):
                    write_marker_import_csv(plan, path, self.catalog, self.history, session_path=session_path)
                self.assertEqual(path.read_bytes(), before)

    def test_export_rechecks_review_eligibility_and_role_pins(self) -> None:
        plan = self.prepare()
        original = replace(self.calibration, role="original")
        calibration = replace(self.original, role="calibration")
        changed = ReviewHistory(replace(self.history.current.state, receivers=(original, calibration)))
        with self.assertRaisesRegex(MarkerImportError, "receiver.*changed"):
            write_marker_import_csv(plan, self.output, self.catalog, changed)
        self.history.preview(self.history.current.state, "Other draft")
        with self.assertRaisesRegex(MarkerImportError, "untouched paired review"):
            write_marker_import_csv(plan, self.output, self.catalog, self.history)
        self.assertFalse(self.output.exists())

    def test_unequal_imports_preserve_every_retained_timestamp_at_both_clip_sizes(self) -> None:
        def time(ms: int) -> str:
            return f"2000-01-01 00:00:{ms // 1_000:02d}.{ms % 1_000:03d}"

        for original_count in (76, 44):
            for combined in (True, False):
                with self.subTest(original_count=original_count, combined=combined):
                    original = [time(100 + index * 20) for index in range(original_count)]
                    calibration = [time(101 + index * 20) for index in range(original_count)] + [time(2700)]
                    plan = self.prepare_unequal(
                        original + [time(3100)], calibration + [time(3200), time(3300)], combined=combined,
                    )
                    self.assertTrue(plan.needs_reconciliation)
                    self.assertEqual(plan.retained_counts, (original_count, original_count + 1))
                    self.assertEqual(plan.excluded_outside_window, (1, 2))
                    with self.assertRaisesRegex(MarkerImportError, "before saving"):
                        write_marker_import_csv(plan, self.output, self.catalog, self.history)
                    candidates = suggest_marker_links(plan, parse_marker_lag_bound("1"))
                    reconciled = reconcile_marker_import(plan, candidates)
                    self.assertEqual(reconciled.pair_count, original_count)
                    self.assertFalse(reconciled.needs_reconciliation)
                    rows = self.read_export(reconciled)
                    for role, expected in (("original", original), ("calibration", calibration)):
                        values = [row[f"{role}_pick_utc"] for row in rows if row[f"{role}_pick_utc"]]
                        self.assertEqual(values, [stamp.replace(" ", "T") + "Z" for stamp in expected])
                    self.assertEqual(rows[-1]["pair_status"], "unmatched")
                    self.assertEqual(rows[-1]["requested_included"], "false")
                    self.assertIn("1 Original and 2 Calibration", rows[-1]["timing_note"])

    def test_proposals_require_mutual_uniqueness_and_include_exact_boundaries(self) -> None:
        original = [
            "2000-01-01T00:00:00.100Z", "2000-01-01T00:00:00.103Z", "2000-01-01T00:00:00.500Z",
            "2000-01-01T00:00:00.750Z", "1999-12-31T16:00:01.250-08:00", "2000-01-01T00:00:00Z",
        ]
        calibration = [
            "2000-01-01T00:00:02.999Z", "2000-01-01T00:00:00.101Z", "2000-01-01T00:00:00.498Z",
            "2000-01-01T00:00:00.100Z", "2000-01-01T00:00:00.752000001Z", "2000-01-01T00:00:01.252Z",
            "2000-01-01T00:00:02.999000001Z", "2000-01-01T00:00:02.100Z",
        ]
        plan = self.prepare_unequal(original, calibration)
        self.assertEqual(plan.retained_counts, (6, 7))
        self.assertEqual(plan.excluded_outside_window, (0, 1))
        bound = parse_marker_lag_bound("+2.000000")
        self.assertEqual(parse_marker_lag_bound(".000001"), 1)
        for invalid in ("", "0", "-2", "NaN", "inf", "two", "1.0000001"):
            with self.subTest(invalid=invalid), self.assertRaises(MarkerImportError):
                parse_marker_lag_bound(invalid)
        proposals = suggest_marker_links(plan, bound)
        self.assertEqual(proposals, (MarkerLink(3, 3, bound), MarkerLink(5, 6, bound)))
        with self.assertRaisesRegex(MarkerImportError, "mutually unique"):
            reconcile_marker_import(plan, (MarkerLink(2, 2, bound), MarkerLink(1, 4)))
        for invalid_links, expected in (
            ((MarkerLink(1, 1), MarkerLink(1, 2)), "only be linked once"),
            ((MarkerLink(1, 1), MarkerLink(2, 1)), "only be linked once"),
            ((MarkerLink(0, 1),), "outside the retained"),
            ((MarkerLink(1, 8),), "outside the retained"),
        ):
            with self.subTest(invalid_links=invalid_links), self.assertRaisesRegex(MarkerImportError, expected):
                reconcile_marker_import(plan, invalid_links)

    def test_one_side_can_have_no_retained_markers_and_export_keeps_the_other_side(self) -> None:
        for original, calibration, role in (
            (["2000-01-01 00:00:03.200", "2000-01-01 00:00:03.300"], [CALIBRATION_TIME], "calibration"),
            ([ORIGINAL_TIME], ["2000-01-01 00:00:03.200", "2000-01-01 00:00:03.300"], "original"),
        ):
            for combined in (True, False):
                with self.subTest(role=role, combined=combined):
                    plan = self.prepare_unequal(original, calibration, combined=combined)
                    self.assertEqual(suggest_marker_links(plan, 1_000_000_000), ())
                    row, = self.read_export(reconcile_marker_import(plan, ()))
                    self.assertEqual(row["pair_status"], "unmatched")
                    self.assertEqual(row["requested_included"], "false")
                    self.assertIn(role.capitalize(), row["inclusion_reason"])
                    self.assertTrue(row[f"{role}_pick_utc"])
                    opposite = "original" if role == "calibration" else "calibration"
                    self.assertEqual(row[f"{opposite}_pick_utc"], "")
        with self.assertRaisesRegex(MarkerImportError, "shared recording window"):
            self.prepare_unequal(["2000-01-01 00:00:03.500"], calibration)

    def test_reconciled_export_retains_provenance_and_exclusions_through_apply_reopen(self) -> None:
        plan = self.prepare_unequal(
            [ORIGINAL_TIME, "2000-01-01 00:00:00.800000001", "2000-01-01 00:00:01.100"],
            [CALIBRATION_TIME, "2000-01-01 00:00:00.800", "2000-01-01 00:00:01.200", "2000-01-01 00:00:03.100",
             "2000-01-01 00:00:01.300"],
        )
        bound = parse_marker_lag_bound(".000001")
        proposed, = suggest_marker_links(plan, bound)
        finalized = reconcile_marker_import(plan, (MarkerLink(1, 1), proposed))
        self.check_protected_destinations(finalized)
        before = [path.read_bytes() for path in (self.original_path, self.calibration_path)]
        manual, automatic, original_only, *calibration_only = self.read_export(finalized)
        self.assertIn("Manually linked", manual["pair_reason"])
        self.assertIn("Original minus Calibration -40 ms", manual["pair_reason"])
        self.assertIn("0.000001 ms", automatic["pair_reason"])
        self.assertIn("Original minus Calibration +0.000001 ms", automatic["pair_reason"])
        self.assertEqual(original_only["calibration_pick_utc"], "")
        self.assertTrue(all(row["original_pick_utc"] == "" for row in calibration_only))
        self.assertIsNone(self.history.draft)
        draft = paired_import.preview_paired_csv(self.output, self.catalog, self.history)
        self.assertEqual([blow.pair_status for blow in draft.state.blows], ["ambiguous"] * 2 + ["unmatched"] * 3)
        self.assertEqual([blow.included for blow in draft.state.blows], [True, True, False, False, False])
        self.assertTrue(all(blow.distance_original_m is None for blow in draft.state.blows))
        self.assertTrue(all(blow.distance_calibration_m is None for blow in draft.state.blows))
        self.assertEqual(draft.state.blows[1].original.imported_ns, utc_ns("2000-01-01T00:00:00.800000001Z"))
        self.assertIsNone(draft.state.blows[1].original.reviewed_ref)
        reviewed = analyze(self.catalog, self.history.current.state, draft.state).reviewed
        self.assertEqual(reviewed.blow_ids, ())
        self.assertIsNone(reviewed.slope_m_per_s)
        saved_path = self.folder / "reconciled.json"
        applied = self.history.apply()
        save_session(saved_path, self.catalog, self.history)
        _, reopened = load_session(saved_path)
        self.assertEqual(reopened.current, applied)
        self.assertEqual([path.read_bytes() for path in (self.original_path, self.calibration_path)], before)
