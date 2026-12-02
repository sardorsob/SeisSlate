import codecs
import csv
import io
import json
import os
import shutil
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from seisslate import paired_import, session
from seisslate.analysis import analyze
from seisslate.example import load_example
from seisslate.review import ReviewHistory, ReviewState, set_geometry
from seisslate.sources import Segment, SourceCatalog


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
HEADER = (
    "schema_version", "blow_id", "original_trace_id", "original_sha256", "original_pick_utc",
    "calibration_trace_id", "calibration_sha256", "calibration_pick_utc", "distance_original_m",
    "distance_calibration_m", "pair_status", "pair_reason", "requested_included", "inclusion_reason", "timing_note",
)


class PairedImportTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name) / "review é"
        shutil.copytree(FIXTURE, self.folder / "recordings")
        self.catalog, self.example = load_example(self.folder / "recordings")
        self.empty = replace(self.example.current.state, blows=())
        self.history = ReviewHistory(self.empty)
        self.csv_path = self.folder / "paired é.csv"
        self.session_path = self.folder / "review.json"

    def row(self, blow_id="B01", **changes):
        original, calibration = self.empty.receivers
        row = dict(zip(HEADER, (
            "1", blow_id, original.channel, original.source_hash, "2000-01-01T00:00:00.360000000Z",
            calibration.channel, calibration.source_hash, "1999-12-31T16:00:00.400-08:00",
            "13.1", "31.1", "confirmed", "", "true", "", "Clock claim\nfrom the source worksheet",
        ), strict=True))
        return row | changes

    def write_csv(self, *rows, header=HEADER):
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row[name] for name in header)
        contents = codecs.BOM_UTF8 + buffer.getvalue().encode("utf-8")
        self.csv_path.write_bytes(contents)
        return contents

    def preview(self):
        return paired_import.preview_paired_csv(self.csv_path, self.catalog, self.history)

    def test_import_stages_one_revision_and_preserves_empty_baseline(self):
        contents = self.write_csv(self.row(), self.row(
            "B02", original_pick_utc="2000-01-01T00:00:00.815Z",
            calibration_pick_utc="2000-01-01T00:00:00.800Z",
            distance_original_m="26.85", distance_calibration_m="17.35",
        ))
        draft = self.preview()
        self.assertIs(self.history.draft, draft)
        self.assertEqual(self.history.revisions[0].state, self.empty)
        self.assertEqual(draft.state.timing_evidence, self.empty.timing_evidence)
        evidence = draft.state.paired_import
        self.assertEqual(evidence.basename, self.csv_path.name)
        self.assertEqual(evidence.sha256, sha256(contents).hexdigest())
        self.assertEqual(evidence.timing_note, "Clock claim\nfrom the source worksheet")
        self.assertEqual([(row.blow_id, row.line) for row in evidence.rows], [("B01", 2), ("B02", 4)])

        self.history.cancel()
        self.assertEqual(len(self.history.revisions), 1)
        self.assertIsNone(self.history.draft)
        self.preview()
        applied = self.history.apply()
        self.assertEqual(applied.revision_id, 1)
        self.assertEqual(applied.state.blows[0].original.original_ref.sample_index, 360)
        self.assertEqual(applied.state.blows[0].calibration.original_ref.sample_index, 400)
        result = analyze(self.catalog, self.history.revisions[0].state, applied.state)
        self.assertEqual(result.baseline_all.blow_ids, ())
        self.assertEqual(result.baseline_strict.blow_ids, ())
        self.assertEqual(result.reviewed.blow_ids, ("B01", "B02"))
        self.assertAlmostEqual(result.reviewed.slope_m_per_s, 500)
        self.assertAlmostEqual(result.reviewed.intercept_m, 2)
        self.assertIsNone(result.field_velocity_m_per_s)
        self.assertEqual(self.history.undo().state, self.empty)
        self.assertFalse(paired_import.can_import_paired_csv(self.history))
        with self.assertRaises(ValueError):
            self.preview()
        self.assertEqual(self.history.redo(), applied)
        self.assertEqual(self.csv_path.read_bytes(), contents)

    def test_invalid_second_row_leaves_history_unmodified(self):
        for changes, message in (
            ({"blow_id": "B01"}, "unique"),
            ({"schema_version": "2"}, "schema"),
            ({"original_trace_id": "XX.OTHER..EHZ"}, "original"),
            ({"calibration_sha256": "0" * 64}, "calibration"),
            ({"original_pick_utc": "2000-01-01T00:00:00"}, "offset"),
            ({"original_pick_utc": "2000-01-01T00:00:00+03:99"}, "offset"),
            ({"distance_calibration_m": "nan"}, "distance"),
            ({"distance_original_m": "-1"}, "distance"),
            ({"requested_included": "yes"}, "true or false"),
            ({"requested_included": "false"}, "inclusion_reason"),
            ({"pair_status": ""}, "pair_status"),
            ({"pair_status": "ambiguous"}, "pair_reason"),
            ({"timing_note": "different"}, "timing_note"),
        ):
            with self.subTest(changes=changes):
                self.write_csv(self.row(), self.row(**({"blow_id": "B02"} | changes)))
                with self.assertRaisesRegex(ValueError, f"Line 4: .*{message}"):
                    self.preview()
                self.assertEqual(self.history.current.state, self.empty)
                self.assertIsNone(self.history.draft)

    def test_blank_gap_and_off_grid_picks_remain_unresolved(self):
        self.write_csv(
            self.row("gap", original_pick_utc="2000-01-01T00:00:02.165Z"),
            self.row("off-grid", original_pick_utc="2000-01-01T00:00:00.360000001Z"),
            self.row("missing", original_pick_utc="", distance_original_m="", pair_status="unmatched",
                     pair_reason="Only one receiver", requested_included="false", inclusion_reason="No pair"),
        )
        gap, off_grid, missing = self.preview().state.blows
        self.assertEqual(gap.original.imported_ns, 946684802165000000)
        self.assertEqual(off_grid.original.imported_ns, 946684800360000001)
        self.assertIsNone(missing.original.imported_ns)
        self.assertIsNone(missing.distance_original_m)
        for blow in (gap, off_grid, missing):
            self.assertIsNone(blow.original.original_ref)
            self.assertIsNone(blow.original.reviewed_ref)
        self.assertFalse(missing.included)
        self.assertEqual(missing.reason, "No pair")

    def test_overlap_keeps_a_matching_time_unresolved_without_selecting_a_segment(self):
        source, calibration = self.catalog.sources
        segment = source.segments[0]
        overlap = Segment(
            segment.source_hash, segment.channel, "overlap", segment.start_ns,
            segment.sampling_rate_hz, segment.data,
        )
        self.catalog = SourceCatalog((replace(source, segments=(*source.segments, overlap)), calibration))
        self.write_csv(self.row())
        pick = self.preview().state.blows[0].original
        self.assertEqual(pick.imported_ns, 946684800360000000)
        self.assertIsNone(pick.original_ref)
        self.assertIsNone(pick.reviewed_ref)

    def test_parser_hashes_the_same_bytes_it_parses(self):
        contents = self.write_csv(self.row())
        read = Path.read_bytes

        def replace_after_read(path):
            snapshot = read(path)
            path.write_bytes(b"edited after read")
            return snapshot

        with patch.object(Path, "read_bytes", replace_after_read):
            draft = self.preview()
        self.assertEqual(draft.state.paired_import.sha256, sha256(contents).hexdigest())
        self.assertEqual(draft.state.blows[0].blow_id, "B01")
        self.assertEqual(self.csv_path.read_bytes(), b"edited after read")

    def test_csv_header_width_and_encoding_are_validated(self):
        contents = self.write_csv(self.row())
        header = contents.splitlines(keepends=True)[0]
        shortened = b",".join(header.rstrip(b"\r\n").split(b",")[:-1]) + b"\r\n"
        for invalid, message in (
            (shortened, r"Line 1: .*columns"),
            (header, r"Line 2: .*at least one"),
            (header + b"1,nope\n", r"Line 2: .*fields"),
            (header + b'"bad\n', r"Line 2:"),
            (header + b"\xff", r"Line 2: .*UTF-8"),
        ):
            with self.subTest(invalid=invalid[-12:]):
                self.csv_path.write_bytes(invalid)
                with self.assertRaisesRegex(ValueError, message):
                    self.preview()

    def test_eligibility_excludes_demo_single_channel_and_existing_draft(self):
        self.assertTrue(paired_import.can_import_paired_csv(self.history))
        self.assertFalse(paired_import.can_import_paired_csv(self.example))
        self.assertFalse(paired_import.can_import_paired_csv(ReviewHistory(ReviewState(()))))
        receiver = self.empty.receivers[0]
        single = ReviewState.for_single_channel(receiver.source_hash, receiver.channel)
        self.assertFalse(paired_import.can_import_paired_csv(ReviewHistory(single)))
        draft = self.history.preview(self.empty, "Existing draft")
        self.write_csv(self.row())
        with self.assertRaises(ValueError):
            self.preview()
        self.assertIs(self.history.draft, draft)

    def test_session_v4_round_trips_relocated_recordings_with_cursor_in_redo(self):
        contents = self.write_csv(self.row())
        preview = self.preview()
        session.save_session(self.session_path, self.catalog, self.history)
        self.assertEqual(json.loads(self.session_path.read_bytes())["schema_version"], 3)
        self.assertNotIn(b"paired_import", self.session_path.read_bytes())

        applied = self.history.apply()
        self.assertEqual(applied, preview)
        self.history.undo()
        session.save_session(self.session_path, self.catalog, self.history)
        raw = json.loads(self.session_path.read_bytes())
        self.assertEqual(raw["schema_version"], 4)
        self.assertIsNone(raw["revisions"][0]["state"]["paired_import"])
        self.assertEqual(raw["revisions"][1]["state"]["paired_import"]["sha256"], sha256(contents).hexdigest())

        moved = self.folder.rename(self.folder.with_name("relocated é"))
        (moved / self.csv_path.name).unlink()
        catalog, reopened = session.load_session(moved / self.session_path.name)
        self.assertEqual(reopened.current.state, self.empty)
        self.assertEqual(reopened.redo(), applied)
        mapped = reopened.current.state.blows[0].calibration.original_ref
        self.assertEqual(catalog.time_ns(mapped), 946684800400000000)

    def test_reopen_rejects_tampered_import_provenance_and_pick_mapping(self):
        self.write_csv(self.row())
        self.preview()
        applied = self.history.apply()
        self.history.preview(set_geometry(applied.state, "B01", 12.0, 25.0), "Review distances")
        self.history.apply()
        session.save_session(self.session_path, self.catalog, self.history)
        contents = self.session_path.read_bytes()
        initial = ("revisions", 0, "state", "paired_import")
        imported = ("revisions", 1, "state", "paired_import")
        edited = ("revisions", 2, "state", "paired_import")
        pick = ("revisions", 1, "state", "blows", 0, "original")
        remove = object()
        for fields, value in (
            (initial, {}),
            (imported, remove),
            (imported + ("basename",), "../paired.csv"),
            (imported + ("basename",), "C:paired.csv"),
            (imported + ("sha256",), "unknown"),
            (imported + ("schema_version",), True),
            (imported + ("rows", 0, "line"), 1),
            (imported + ("rows", 0, "blow_id"), "not-in-table"),
            (imported + ("rows", 0, "extra"), True),
            (edited + ("timing_note",), "Something new"),
            (edited, None),
            (pick + ("reviewed_ref",), None),
        ):
            with self.subTest(fields=fields):
                raw = json.loads(contents)
                node = raw
                for field in fields[:-1]:
                    node = node[field]
                if value is remove:
                    del node[fields[-1]]
                else:
                    node[fields[-1]] = value
                self.session_path.write_text(json.dumps(raw), encoding="utf-8")
                with self.assertRaises(ValueError):
                    session.load_session(self.session_path)
        raw = json.loads(contents)
        for revision in raw["revisions"][1:]:
            edited_pick = revision["state"]["blows"][0]["original"]
            edited_pick["original_ref"] = edited_pick["reviewed_ref"] = None
        self.session_path.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exact .*mapping"):
            session.load_session(self.session_path)

    def test_protection_covers_draft_and_undo_retained_csv_bytes(self):
        contents = self.write_csv(self.row())
        self.preview()
        alias = self.folder / "renamed.csv"
        os.link(self.csv_path, alias)
        symlink = self.folder / "symbolic.csv"
        os.symlink(self.csv_path, symlink)

        def protected():
            for writer in (
                session.save_session, session.export_csv, session.export_evidence_csv,
                paired_import.write_paired_csv_template,
            ):
                for path in (self.csv_path, alias, symlink):
                    with self.subTest(writer=writer.__name__, path=path.name):
                        with self.assertRaisesRegex(ValueError, "paired CSV"):
                            writer(path, self.catalog, self.history)
                        self.assertEqual(path.read_bytes(), contents)

        protected()
        self.history.apply()
        self.history.undo()
        protected()
        session.save_session(self.session_path, self.catalog, self.history)
        _, self.history = session.load_session(self.session_path)
        protected()

    def test_atomic_template_rechecks_when_retained_csv_appears_at_destination(self):
        contents = self.write_csv(self.row())
        self.preview()
        alias = self.folder / "replacement.csv"

        def put_original_at_destination(descriptor):
            fsync(descriptor)
            os.link(self.csv_path, alias)

        fsync = os.fsync
        with patch("seisslate.session.os.fsync", side_effect=put_original_at_destination):
            with self.assertRaisesRegex(ValueError, "paired CSV"):
                paired_import.write_paired_csv_template(alias, self.catalog, self.history)
        self.assertEqual(alias.read_bytes(), contents)
        self.assertEqual(self.csv_path.read_bytes(), contents)
        self.assertEqual(list(self.folder.glob(".seisslate-*")), [])

    def test_template_pins_both_roles_and_protects_recordings_and_active_session(self):
        paired_import.write_paired_csv_template(self.csv_path, self.catalog, self.history)
        with self.csv_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            self.assertEqual(tuple(reader.fieldnames), HEADER)
            row = next(reader)
            self.assertEqual(list(reader), [])
        self.assertEqual(row["schema_version"], "1")
        for receiver in self.empty.receivers:
            self.assertEqual(row[f"{receiver.role}_trace_id"], receiver.channel)
            self.assertEqual(row[f"{receiver.role}_sha256"], receiver.source_hash)
            self.assertEqual(row[f"{receiver.role}_pick_utc"], "")
        session.save_session(self.session_path, self.catalog, self.history)
        before = self.session_path.read_bytes()
        with self.assertRaises(ValueError):
            paired_import.write_paired_csv_template(
                self.session_path, self.catalog, self.history, session_path=self.session_path,
            )
        self.assertEqual(self.session_path.read_bytes(), before)
        source = self.catalog.sources[0]
        before = source.path.read_bytes()
        with self.assertRaises(ValueError):
            paired_import.write_paired_csv_template(source.path, self.catalog, self.history)
        self.assertEqual(source.path.read_bytes(), before)
