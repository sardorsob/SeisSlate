"""Invoke the GUI or its synthetic acceptance smoke from a desktop bundle."""

import json
from pathlib import Path
import sys
import traceback


def main():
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


if __name__ == "__main__":
    raise SystemExit(main())
