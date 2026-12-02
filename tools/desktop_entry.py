"""Invoke the GUI or its synthetic acceptance smoke from a desktop bundle."""

from contextlib import ExitStack
import faulthandler
import json
import os
from pathlib import Path
import sys
import traceback


def _run_desktop():
    if sys.argv[1:2] == ["--smoke-analyze"]:
        if len(sys.argv) != 3:
            raise SystemExit("Usage: SeisSlate --smoke-analyze RESULT_JSON")
        result_path = Path(sys.argv[2]).resolve()
        report = {"status": "failed", "stage": "startup", "frozen": getattr(sys, "frozen", False)}
        try:
            from seisslate.desktop_smoke import exercise

            exercise(report)
        except Exception:
            report["traceback"] = traceback.format_exc()
        else:
            report.update(status="passed", stage="complete")
        result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return int(report["status"] != "passed")

    from seisslate.ui import main as gui_main

    gui_main()
    return 0


def main():
    with ExitStack() as cleanup:
        log = None
        if log_path := os.environ.get("SEISSLATE_STARTUP_LOG"):
            log = cleanup.enter_context(open(log_path, "w", encoding="utf-8", buffering=1))
            faulthandler.enable(file=log)
            cleanup.callback(faulthandler.disable)
            print("SeisSlate desktop entry started.", file=log)

        # PyInstaller's Windows GUI bootloader leaves these streams unset.
        # Pyrocko checks stdout.isatty() while importing its progress module.
        missing_streams = [name for name in ("stdout", "stderr") if getattr(sys, name) is None]
        if missing_streams:
            stream = log or cleanup.enter_context(open(os.devnull, "w", encoding="utf-8"))
            for name in missing_streams:
                setattr(sys, name, stream)
                cleanup.callback(setattr, sys, name, None)

        try:
            return _run_desktop()
        except BaseException:
            if log is not None:
                traceback.print_exc(file=log)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
