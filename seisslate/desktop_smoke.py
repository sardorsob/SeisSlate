"""Drive the installed desktop Analyze flows with synthetic waveforms."""

import csv
from hashlib import sha256
from importlib.metadata import version
import json
from math import isclose
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic, sleep


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _wait_for(wb, ready, message):
    from PyQt5.QtWidgets import QApplication

    deadline = monotonic() + 30
    while not ready() and monotonic() < deadline:
        QApplication.processEvents()
        sleep(0.01)
    _require(ready(), f"{message} {wb.status.text()}")


def _receiver_ids(wb):
    return {role: (receiver.source_hash, receiver.channel) for role, receiver in wb.receivers.items()}


def _choose(action, status, *steps):
    """Click real modal buttons while the Analyze action runs its Qt event loops."""
    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication, QMessageBox

    seen = []
    failure = []

    def select():
        dialog = QApplication.activeModalWidget()
        if not isinstance(dialog, QMessageBox):
            return
        title = dialog.windowTitle()
        message = f"{dialog.text()}\n{dialog.informativeText()}"
        if len(seen) < len(steps):
            label, fragments = steps[len(seen)]
            button = (next((b for b in dialog.buttons() if b.text() == label), None)
                      if isinstance(label, str) else dialog.button(label))
            if button is not None and all(f in message for f in fragments):
                seen.append(message)
                button.click()
                return
        failure.append(f"Unexpected dialog {title!r}: {message}")
        dialog.reject()

    timer = QTimer()
    timer.timeout.connect(select)
    timer.start(25)
    try:
        action.trigger()
    finally:
        timer.stop()
    _require(not failure, "\n".join(failure))
    _require(len(seen) == len(steps), f"Expected {len(steps)} dialogs, saw {len(seen)}. {status.text()}")


def _write_pick_csv(fixture, target, sources, blow_ids):
    from .paired_import import PAIRED_CSV_FIELDS

    with (fixture / "baseline.csv").open(newline="", encoding="utf-8") as source:
        baseline = {row["blow_id"]: row for row in csv.DictReader(source)}
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PAIRED_CSV_FIELDS)
        writer.writeheader()
        for blow_id in blow_ids:
            row = baseline[blow_id]
            picks = {key: row[key] for key in (
                "blow_id", "distance_original_m", "distance_calibration_m", "original_pick_utc", "calibration_pick_utc",
            )}
            for role, entry in sources.items():
                picks[f"{role}_trace_id"] = entry["trace_id"]
                picks[f"{role}_sha256"] = entry["sha256"]
            writer.writerow(dict(picks, schema_version="1", pair_status="confirmed", requested_included="true"))


def _exercise_hammer(wb, report, workspace, selections):
    import numpy as np
    from obspy import Trace, UTCDateTime
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    report["stage"] = "open-hammer-pair"
    base = 1_700_000_000
    tracks = {}
    expected = {}
    for role, station, offset, onset in (("original", "ORIG", 0, 2600), ("calibration", "CALB", 0.1, 2507)):
        # Keep this waveform in sync with the real-picker regression in tests/test_hammer_ui.py.
        data = np.random.default_rng(7).normal(size=5000)
        data[onset:onset + 40] += 100 * np.cos(np.arange(40) * 0.4)
        trace = Trace(data, header={"network": "XX", "station": station, "channel": "EHZ",
                                    "starttime": UTCDateTime(base + offset), "sampling_rate": 1000})
        path = workspace / f"{role} hammer é.mseed"
        trace.write(str(path), format="MSEED")
        tracks[role] = path
        selections[f"Open {role} MiniSEED"] = path
        expected[role] = (sha256(path.read_bytes()).hexdigest(), trace.id, onset, "onset")
    review = workspace / "hammer review é.json"
    selections["Open review"] = review
    receivers = {role: details[:2] for role, details in expected.items()}
    wb.open_pair_action.trigger()
    _wait_for(wb, lambda: _receiver_ids(wb) == receivers, "The 1000 Hz hammer pair did not open.")

    def suggestions():
        _wait_for(wb, lambda: wb.hammer_review.panel is not None or not wb.hammer_review._running,
                  "The hammer scan did not finish.")
        panel = wb.hammer_review.panel
        _require(panel is not None and panel.isVisibleTo(wb.window),
                 f"The hammer suggestions panel did not open. {wb.status.text()}")
        found = {item.role: (item.ref.source_hash, item.ref.channel, item.ref.sample_index, item.status)
                 for item in panel.proposals}
        _require(panel.table.rowCount() == len(expected) == len(panel.proposals) and found == expected,
                 f"The suggestions did not match the expected waveform identities and onsets: {found!r}")
        return panel

    report["stage"] = "analyze-suggest-picks"
    QApplication.processEvents()
    wb.viewer.set_time_range(base + 0.5, base + 4.5)
    _choose(wb.analyze_action, wb.status, ("Suggest picks…", ("No observations", "visible overlap")))
    panel = suggestions()
    window = (panel.scan.start_ns, panel.scan.stop_ns)
    _require(window == (base * 10**9 + 500_000_000, base * 10**9 + 4_500_000_000),
             f"The hammer scan did not use the visible window: {window!r}")
    refs = {}
    for row, item in enumerate(panel.proposals):
        _require(panel.table.item(row, 1).text() == item.role.capitalize() and panel.table.item(row, 2).text() == "Onset",
                 "The suggestion table did not show the expected receiver and onset status.")
        panel.table.setCurrentCell(row, 1)
        _require(panel.raw.view.point == item.ref, f"The raw plot did not inspect the {item.role} onset.")
        panel.table.item(row, 0).setCheckState(Qt.Checked)
        refs[item.role] = item.ref

    report["stage"] = "apply-hammer-suggestions"
    initial = wb.history.current
    _require(panel.new_button.isEnabled(), "The two selected onsets did not enable the new-blow preview.")
    panel.new_button.click()
    draft = wb.history.draft
    _require(wb.history.current is initial and wb.table.rowCount() == 0 and draft is not None
             and wb.buttons["apply"].isEnabled(), "The hammer picks did not enter an unapplied preview.")
    blow, = draft.state.blows
    _require(blow.pair_status == "ambiguous" and not blow.included
             and (blow.original.reviewed_ref, blow.calibration.reviewed_ref) == (refs["original"], refs["calibration"])
             and blow.distance_original_m is None and blow.distance_calibration_m is None,
             "The preview did not preserve the selected samples as an excluded ambiguous pair.")
    _require(all(fragment in draft.reason for fragment in ("hammer_picker.pick", "UTC scan", "sample 2600", "sample 2507")),
             "The hammer preview did not record the detector, window and sample provenance.")
    wb.buttons["apply"].click()
    applied = wb.history.current
    _require(wb.history.draft is None and wb.table.rowCount() == 1 and wb.state().blows == (blow,)
             and not wb.result.reviewed.blow_ids, "The applied hammer pair did not remain excluded from the fit.")
    wb.buttons["undo"].click()
    _require(wb.history.current == initial and wb.table.rowCount() == 0, "Undo did not remove the hammer pair.")
    wb.buttons["redo"].click()
    _require(wb.history.current == applied and wb.table.rowCount() == 1, "Redo did not restore the hammer pair.")

    report["stage"] = "rescan-hammer-window"
    _require(wb.hammer_rescan_action.isEnabled(), "Rescan was unavailable after applying the hammer suggestions.")
    wb.hammer_rescan_action.trigger()
    rescanned = suggestions()
    _require((rescanned.scan.start_ns, rescanned.scan.stop_ns) == window and wb.history.current == applied
             and wb.history.draft is None, "Rescan did not preserve the last window and applied review.")

    report["stage"] = "compare-hammer-picks"
    rescanned.compare_button.click()
    QApplication.processEvents()
    comparison = rescanned.comparison_dialog
    _require(comparison is not None and comparison.isVisible(), "Compare picks did not open after the rescan.")
    matches = [tuple(comparison.table.item(row, column).text() for column in (2, 1, 3, 4))
               for row in range(comparison.table.rowCount())]
    _require(len(matches) == 2 and set(matches) == {
        ("Matched mark", role.capitalize(), blow.blow_id, "0 ms · current sample") for role in refs
    }, f"The current marks did not match both default picks exactly: {matches!r}")
    first, last = comparison.axes
    _require(comparison.canvas.isVisible() and first.get_shared_x_axes().joined(first, last)
             and all(axis.lines and len(axis.lines[0].get_xdata()) > 2 for axis in (first, last)),
             "Compare picks did not plot both raw waveforms on a shared time axis.")
    _require(wb.history.current is applied and wb.history.draft is None,
             "Opening Compare picks changed the applied review or staged a draft.")
    comparison.close()
    _require(rescanned.comparison_dialog is None and wb.history.current is applied and wb.history.draft is None,
             "Closing Compare picks did not preserve the applied review without a draft.")
    rescanned.close()

    report["stage"] = "reopen-hammer-review"
    history = wb.history
    wb.save_action.trigger()
    _require(wb.session_path == review and review.is_file(), f"The hammer review did not save. {wb.status.text()}")
    wb.open_session_action.trigger()
    _require(wb.history is not history and wb.history.current == applied and _receiver_ids(wb) == receivers,
             f"The hammer review did not reopen with the applied picks and identities. {wb.status.text()}")
    _require({role: sha256(path.read_bytes()).hexdigest() for role, path in tracks.items()}
             == {role: info[0] for role, info in expected.items()}, "The hammer waveforms changed during the smoke.")
    report["hammer"] = {
        "status": "passed", "picker_version": version("fluvial-hammer-picker"),
        "original_sample": refs["original"].sample_index, "calibration_sample": refs["calibration"].sample_index,
        "receivers": {role: {"sha256": ref.source_hash, "channel": ref.channel} for role, ref in refs.items()},
        "scan_window_utc_ns": list(window), "pair_status": blow.pair_status, "included": blow.included,
        "undo_and_redo": True, "rescanned": True, "saved_and_reopened": True,
    }


def _exercise_continuous(wb, report, workspace, selections):
    import numpy as np
    from obspy import Trace, UTCDateTime
    from obspy.core.inventory import Channel, Inventory, Network, Station
    from obspy.core.inventory.response import CoefficientsTypeResponseStage, InstrumentSensitivity, Response
    from PyQt5.QtWidgets import QFileDialog

    from .continuous import utc

    report["stage"] = "continuous-fixture"
    folder = workspace / "Continuous é"
    folder.mkdir()
    start = UTCDateTime(2000, 1, 1)
    # Four seconds each of a 10 Hz sine at 40 Hz. Doubling amplitude quadruples power.
    tone = np.tile(np.array([0, 1, 0, -1], dtype=np.int32), 40)
    trace = Trace(np.concatenate((tone, 2 * tone)), header={
        "network": "XX", "station": "TEST", "channel": "EHZ", "sampling_rate": 40, "starttime": start,
    })
    trace.write(str(folder / "tones.mseed"), format="MSEED")
    response = Response(
        instrument_sensitivity=InstrumentSensitivity(1, 1, "M/S", "COUNTS"),
        response_stages=[CoefficientsTypeResponseStage(
            1, 1, 1, "M/S", "COUNTS", "DIGITAL", numerator=[1], denominator=[])],
    )
    channel = Channel("EHZ", "", 0, 0, 0, 0, start_date=start, sample_rate=40, response=response)
    station = Station("TEST", 0, 0, 0, channels=[channel])
    xml = workspace / "station.xml"
    Inventory([Network("XX", stations=[station])], source="SeisSlate smoke", created=start).write(
        str(xml), format="STATIONXML")
    observations = workspace / "stage.csv"
    observations.write_text("utc,series,value,unit,method\n2000-01-01T00:00:01Z,stage,1,m,manual\n"
                            "2000-01-01T00:00:05Z,stage,2,m,manual\n", encoding="utf-8")
    saved = workspace / "comparison.json"
    exported = workspace / "measurements.csv"
    selections["Open StationXML"] = xml
    selections["Open observations with utc, series, value, unit, method"] = observations
    selections["Restore comparison for these inputs"] = saved
    selections["Save to a new file"] = saved

    history = wb.history
    revision = history.current
    wb.continuous_action.trigger()
    view = wb.continuous
    _require(view is not None and view.isVisible(), "Continuous Review did not open.")

    def run(button):
        button.click()
        _wait_for(view, lambda: not view.busy, "Continuous Review timed out.")
        _require(view.result is not None, view.status.text())
        return view.result

    report["stage"] = "continuous-open-folder"
    directory = QFileDialog.getExistingDirectory
    try:
        setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_: str(folder)))
        raw = run(view.folder_button)
    finally:
        setattr(QFileDialog, "getExistingDirectory", directory)
    _require(raw.ratio is None and all(w.power is not None for w in raw.pair),
             "Expected measured raw power and a withheld ratio before StationXML.")
    report["stage"] = "continuous-stationxml"
    verified = run(view.xml_button)
    _require(verified.ratio is not None and isclose(verified.ratio, 4), view.status.text())
    report["stage"] = "continuous-observations"
    result = run(view.csv_button)
    choice = view.choice
    axes = view.figure.axes
    _require(len(axes) == 7 and view.canvas.isVisible(), "Missing Continuous Review plots.")
    for i, (window, expected) in enumerate(zip(result.pair, (0.5, 2.0))):
        _require(window.power is not None and isclose(window.power, expected)
                 and np.array_equal(axes[i].lines[0].get_ydata(), trace.data[i*160:(i+1)*160])
                 and np.argmax(axes[i+2].images[0].get_array(), axis=0).tolist() == [20, 20, 20]
                 and axes[i+4].lines[0].get_ydata().tolist() == [i+1],
                 f"Incorrect power, waveform, spectrogram or observation in window {i}.")

    report["stage"] = "continuous-diagnostics"
    from .continuous_diagnostics import Diagnostics
    from .continuous_influence import influence, template

    diagnostic = Diagnostics(view, view.inputs, choice, result)
    diagnostic.show()
    _require(diagnostic.tabs.count() == 4, "Missing diagnostic tools.")
    mark = diagnostic.mask
    mark.reason.setText("Synthetic edge")
    mark.apply.click()
    _wait_for(mark, lambda: not mark.busy, "Could not apply the exclusion.")
    _require(mark.table.rowCount() == 3 and mark.state(), mark.status.text())
    calendar = diagnostic.daily
    calendar.zone.setCurrentText("Arctic/Longyearbyen")
    calendar.last.setDate(calendar.first.date())
    calendar.run.click()
    _wait_for(calendar, lambda: not calendar.busy, "Calendar check timed out.")
    _require(calendar.table.rowCount() == 1, calendar.status.text())
    detector = diagnostic.recovery
    detector.run.click()
    _wait_for(detector, lambda: not detector.busy, "Detector check timed out.")
    _require(detector.table.rowCount() == 12, detector.status.text())
    control = template(choice, result.pair[0], "stack").encode()
    diagnostic.influence.kind.setCurrentText("stack")
    diagnostic.influence._show(influence(control, choice, result.pair[0]))
    _require(diagnostic.influence.table.rowCount() == 3, diagnostic.influence.status.text())
    diagnostic.close()
    report["continuous_diagnostics"] = "passed"

    report["stage"] = "continuous-export"
    view.save_button.click()
    _require(saved.is_file(), view.status.text())
    selections["Save to a new file"] = exported
    view.export_button.click()
    _require(exported.is_file(), view.status.text())
    with exported.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    _require([row["window"] for row in rows] == ["A", "B"] and all(
        isclose(float(row["raw_band_power"]), expected) and isclose(float(row["ratio_b_a"]), 4)
        and row["observations"] == "1" for row, expected in zip(rows, (0.5, 2.0))),
        "Continuous export did not reproduce the two measurements.")

    report["stage"] = "continuous-gap"
    view.b.setText(utc((start + 5).ns))
    gap = run(view.compare_button)
    _require(gap.pair[0].power is not None and gap.pair[1].power is None and "1 s gap" in gap.pair[1].status
             and gap.ratio is None and "withheld" in view.status.text(), view.status.text())
    report["stage"] = "continuous-restore"
    restored = run(view.restore_button)
    _require(view.choice == choice and restored.ratio == result.ratio
             and all((a.power, a.observations) == (b.power, b.observations)
                     for a, b in zip(restored.pair, result.pair)), view.status.text())
    view.close()
    _require(wb.history is history and history.current == revision and history.draft is None,
             "Continuous Review changed the paired review.")
    report["continuous"] = {
        "status": "passed", "saved_and_reopened": True, "gap_withheld": True, "observations": True,
        "stationxml": True, "export": True, "power": [w.power for w in restored.pair], "ratio_b_a": restored.ratio,
    }


def _exercise_ui(wb, report, expected, receiver_ids, workspace, selections):
    from PyQt5.QtCore import qVersion
    from PyQt5.QtWidgets import QApplication, QMessageBox

    report.update(qt_backend=QApplication.platformName(), qt_version=qVersion(), stage="open-pair")

    def analyze(choice, *fragments, followup=()):
        _choose(wb.analyze_action, wb.status, (choice, fragments), *followup)

    analyze("Open pair…", "MiniSEED 2", "distinct channel IDs")
    _wait_for(wb, lambda: _receiver_ids(wb) == receiver_ids, "The synthetic fit pair did not open.")
    _require(wb.table.rowCount() == 0 and wb.import_paired_action.isEnabled(),
             f"A fresh MiniSEED pair did not open. {wb.status.text()}")

    report["stage"] = "preview-picks"
    blow_ids = expected["blow_ids"]
    analyze("Import picks CSV…", "No observations", "For a paired CSV", followup=(
        (QMessageBox.Ok, (f"{len(blow_ids)} observations", f"{len(blow_ids)} eligible for the fit")),
    ))
    draft = wb.history.draft
    _require(wb.table.rowCount() == 0 and draft is not None and wb.buttons["apply"].isEnabled(),
             f"Paired picks were not held in an unapplied preview. {wb.status.text()}")

    report["stage"] = "apply-picks"
    wb.buttons["apply"].click()
    fit = wb.result.reviewed
    table_ids = [wb.table.item(row, 0).text() for row in range(wb.table.rowCount())]
    _require(wb.history.draft is None and table_ids == blow_ids and list(fit.blow_ids) == blow_ids,
             f"Applied blow IDs did not match the fixture. {wb.status.text()}")
    _require(fit.slope_m_per_s is not None and isclose(fit.slope_m_per_s, expected["slope_m_per_s"], abs_tol=1e-8)
             and fit.intercept_m is not None and isclose(fit.intercept_m, expected["intercept_m"], abs_tol=1e-8),
             f"Incorrect paired fit: {fit.slope_m_per_s=}, {fit.intercept_m=}")
    _require(wb.result.field_velocity_m_per_s is None, "Unqualified field velocity after applying synthetic picks.")

    report["stage"] = "show-paired-fit"
    if wb.fit_toggle.isChecked():
        wb.fit_toggle.click()
    _require(wb.canvas.isHidden(), "Could not collapse the fit plot before testing Analyze.")
    analyze("Show paired review", "Numerical fit", "500.00 m/s", "Field velocity withheld")
    QApplication.processEvents()
    _require(wb.fit_toggle.isChecked() and wb.canvas.isVisibleTo(wb.window) and wb.table.isVisibleTo(wb.window),
             "Analyze did not show the paired blow table and fit plot.")
    line = next((artist for artist in wb.axes.lines if artist.get_label() == "Reviewed"), None)
    _require(line is not None and line.get_visible(), "The fit plot is missing the reviewed regression line.")
    lags = [float(value) for value in line.get_xdata()]
    distances = [float(value) for value in line.get_ydata()]
    _require(lags == [-40.0, 30.0] and len(distances) == 2
             and isclose(distances[0], -18.0) and isclose(distances[1], 17.0),
             f"Incorrect reviewed line endpoints: {lags=}, {distances=}")
    report["paired"] = {
        "preview_rows": len(blow_ids), "applied_blow_ids": table_ids, "slope_m_per_s": fit.slope_m_per_s,
        "intercept_m": fit.intercept_m, "field_status": wb.result.field_interpretation,
        "fit_plot": {"lag_ms": lags, "fitted_distance_m": distances},
    }

    report["stage"] = "reopen-paired-review"
    history = wb.history
    wb.save_action.trigger()
    _require(wb.session_path is not None and wb.session_path.is_file(),
             f"Could not save the synthetic paired review. {wb.status.text()}")
    wb.open_session_action.trigger()
    _require(wb.history is not history and wb.history.current == history.current,
             f"Paired review did not reopen with the applied revision. {wb.status.text()}")
    analyze("Show paired review", "500.00 m/s", "Field velocity withheld")
    report["paired"]["saved_and_reopened"] = True

    _exercise_hammer(wb, report, workspace, selections)
    _exercise_continuous(wb, report, workspace, selections)

    report["stage"] = "single-channel-rms"
    calibration_identity = receiver_ids["calibration"]
    wb.open_single_action.trigger()
    _wait_for(wb, wb.single_mode, "The single-channel recording did not open.")
    _require(wb.state().single_channel_identity == calibration_identity,
             f"The synthetic calibration channel did not open. {wb.status.text()}")
    analyze("Show Event / Background", "Missing window", "equal-length", "Preview windows")
    panel = wb.rms_panel
    applied = wb.history.current
    # The two fixture sample pairs are (748, 1061) and (5, -5). Demeaned RMS ratio = 313/10.
    panel.event.start.setText("400")
    panel.event.stop.setText("402")
    panel.background.start.setText("6")
    panel.background.stop.setText("8")
    panel.preview_button.click()
    _require(wb.history.current is applied and wb.history.draft is not None and wb.buttons["apply"].isEnabled(),
             f"Single-channel windows did not enter an unapplied preview. {wb.status.text()}")
    wb.buttons["apply"].click()
    analyze("Show Event / Background", "Contrast 31.3", "Epoch unknown", "raw units unknown")
    rms = wb.state().rms.baseline
    _require(rms is not None and rms.contrast is not None and isclose(rms.contrast, 31.3),
             f"Incorrect RMS contrast: {panel.applied.text()}")
    report["single_channel"] = {
        "channel": calibration_identity[1], "contrast": rms.contrast, "applied_summary": panel.applied.text(),
    }


def exercise(report):
    """Exercise the live Qt window, substituting only unattended file and timing selections."""
    with TemporaryDirectory(prefix="seisslate-smoke-") as directory:
        scratch = Path(directory)
        os.environ["PYROCKO_DIR"] = str(scratch / "pyrocko")
        os.environ["MPLCONFIGDIR"] = str(scratch / "matplotlib")

        from PyQt5.QtWidgets import QFileDialog, QInputDialog

        from .ui import launch_workbench

        report["stage"] = "prepare-fixture"
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
        manifest = json.loads((fixture / "expected.json").read_text(encoding="utf-8"))
        sources = manifest["sources"]
        expected = manifest["fits"]["strict"]
        workspace = scratch / "Review files é"
        workspace.mkdir()
        tracks = {}
        for role, entry in sources.items():
            tracks[role] = Path(copyfile(fixture / entry["path"], workspace / f"{role} receiver é.mseed"))
            _require(sha256(tracks[role].read_bytes()).hexdigest() == entry["sha256"],
                     f"Bundled synthetic {role} recording does not match its manifest.")

        picks = workspace / "paired picks é.csv"
        review = workspace / "paired review é.json"
        _write_pick_csv(fixture, picks, sources, expected["blow_ids"])
        selections = {
            "Open original MiniSEED": tracks["original"], "Open calibration MiniSEED": tracks["calibration"],
            "Import paired picks": picks, "Open review": review, "Open single-channel MiniSEED": tracks["calibration"],
        }
        receiver_ids = {role: (entry["sha256"], entry["trace_id"]) for role, entry in sources.items()}

        open_file, save_file, timing = QFileDialog.getOpenFileName, QFileDialog.getSaveFileName, QInputDialog.getMultiLineText
        try:
            setattr(QFileDialog, "getOpenFileName", staticmethod(lambda _parent, title, *_: (str(selections[title]), "")))
            setattr(QFileDialog, "getSaveFileName", staticmethod(
                lambda _parent, title, *_: (str(selections.get(title, selections["Open review"])), "")))
            setattr(QInputDialog, "getMultiLineText", staticmethod(lambda *_: ("", True)))
            launch_workbench(check=lambda wb: _exercise_ui(wb, report, expected, receiver_ids, workspace, selections))
        finally:
            setattr(QFileDialog, "getOpenFileName", open_file)
            setattr(QFileDialog, "getSaveFileName", save_file)
            setattr(QInputDialog, "getMultiLineText", timing)

        report["stage"] = "verify-source-hashes"
        hashes = {role: sha256(path.read_bytes()).hexdigest() for role, path in tracks.items()}
        _require(hashes == {role: entry["sha256"] for role, entry in sources.items()},
                 "A synthetic MiniSEED recording changed during the smoke.")
        report["unchanged_source_sha256"] = hashes
