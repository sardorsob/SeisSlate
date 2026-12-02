"""Drive the installed desktop Analyze flow with the bundled synthetic pair."""

import csv
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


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


def _exercise_ui(wb, report, expected, receiver_ids):
    from PyQt5.QtCore import qVersion
    from PyQt5.QtWidgets import QApplication, QMessageBox

    report.update(qt_backend=QApplication.platformName(), qt_version=qVersion(), stage="open-pair")

    def analyze(choice, *fragments, followup=()):
        _choose(wb.analyze_action, wb.status, (choice, fragments), *followup)

    analyze("Open pair…", "MiniSEED 2", "distinct channel IDs")
    opened_receivers = {role: (receiver.source_hash, receiver.channel) for role, receiver in wb.receivers.items()}
    _require(opened_receivers == receiver_ids and wb.table.rowCount() == 0 and wb.import_paired_action.isEnabled(),
             f"A fresh MiniSEED pair did not open. {wb.status.text()}")

    report["stage"] = "preview-picks"
    blow_ids = expected["blow_ids"]
    analyze("Import picks CSV…", "No observations", "Numerical fit unavailable", followup=(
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

    report["stage"] = "single-channel-rms"
    calibration_identity = receiver_ids["calibration"]
    wb.open_single_action.trigger()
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
            setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_: (str(review), "")))
            setattr(QInputDialog, "getMultiLineText", staticmethod(lambda *_: ("", True)))
            launch_workbench(check=lambda wb: _exercise_ui(wb, report, expected, receiver_ids))
        finally:
            setattr(QFileDialog, "getOpenFileName", open_file)
            setattr(QFileDialog, "getSaveFileName", save_file)
            setattr(QInputDialog, "getMultiLineText", timing)

        report["stage"] = "verify-source-hashes"
        hashes = {role: sha256(path.read_bytes()).hexdigest() for role, path in tracks.items()}
        _require(hashes == {role: entry["sha256"] for role, entry in sources.items()},
                 "A synthetic MiniSEED recording changed during the smoke.")
        report["unchanged_source_sha256"] = hashes
