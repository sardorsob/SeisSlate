# ruff: noqa: F821
"""PyInstaller recipe for the portable Windows x64 app folder."""

from pathlib import Path
import sys
import sysconfig

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata


if sys.platform != "win32" or sysconfig.get_platform() != "win-amd64":
    raise SystemExit("Build the SeisSlate Windows app with x64 Python on Windows.")

root = Path(SPECPATH).parent
assets = root / "seisslate" / "assets"
synthetic = root / "fixtures" / "synthetic"
datas = [(str(assets / "seisslate.png"), "seisslate/assets")]
for filename in ("baseline.csv", "expected.json", "original.mseed", "calibration.mseed"):
    datas.append((str(synthetic / filename), "fixtures/synthetic"))
datas += collect_data_files("pyrocko")
datas += collect_data_files("obspy", includes=["RELEASE-VERSION"])
for distribution in ("seisslate", "obspy", "pyrocko", "PyQt5", "numpy", "matplotlib"):
    datas += copy_metadata(distribution)

# ObsPy loads MiniSEED through an entry point and an ABI-tagged ctypes library in obspy/lib.
mseed_libraries = collect_dynamic_libs("obspy", search_patterns=["mseed.*.pyd"])
if not mseed_libraries:
    raise SystemExit("ObsPy's Windows MiniSEED library is missing from the build environment.")

analysis = Analysis(
    [str(root / "tools" / "desktop_entry.py")],
    pathex=[str(root)],
    datas=datas,
    binaries=mseed_libraries,
    hiddenimports=["obspy.io.mseed.core"],
    # ObsPy finds RELEASE-VERSION using this module's on-disk source path.
    module_collection_mode={"obspy.core.util.version": "py"},
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz,
    analysis.scripts,
    exclude_binaries=True,
    name="SeisSlate",
    icon=str(assets / "seisslate.ico"),
    console=False,
    upx=False,
)
collect = COLLECT(exe, analysis.binaries, analysis.datas, name="SeisSlate", upx=False)
