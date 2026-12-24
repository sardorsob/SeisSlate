# ruff: noqa: F821
"""PyInstaller recipe for the locally built macOS app."""

from importlib.metadata import version
from pathlib import Path
import sys

from packaging.version import Version
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata


if sys.platform != "darwin":
    raise SystemExit("Build the SeisSlate macOS app on macOS.")

root = Path(SPECPATH).parent
assets = root / "seisslate" / "assets"
synthetic = root / "fixtures" / "synthetic"
datas = [(str(assets / "seisslate.png"), "seisslate/assets")]
# Match the module-relative lookup used by the source and frozen apps.
for filename in ("baseline.csv", "expected.json", "original.mseed", "calibration.mseed"):
    datas.append((str(synthetic / filename), "fixtures/synthetic"))
datas += collect_data_files("pyrocko")
datas += collect_data_files("obspy", includes=["RELEASE-VERSION", "io/stationxml/data/*.xsd"])
for distribution in ("seisslate", "obspy", "pyrocko", "PyQt5", "numpy", "matplotlib"):
    datas += copy_metadata(distribution)

analysis = Analysis(
    [str(root / "tools" / "desktop_entry.py")],
    pathex=[str(root)],
    datas=datas,
    # ObsPy discovers the MiniSEED plugin through entry points and its C library through ctypes.
    hiddenimports=["obspy.io.mseed.core", "obspy.io.stationxml.core"],
    binaries=collect_dynamic_libs("obspy", search_patterns=["mseed.*.so"]),
    # ObsPy finds RELEASE-VERSION using this module's on-disk source path.
    module_collection_mode={"obspy.core.util.version": "py"},
)
pyz = PYZ(analysis.pure)
exe = EXE(pyz, analysis.scripts, exclude_binaries=True, name="SeisSlate", console=False, upx=False)
collect = COLLECT(exe, analysis.binaries, analysis.datas, name="SeisSlate", upx=False)
app = BUNDLE(
    collect,
    name="SeisSlate.app",
    icon=str(assets / "seisslate.icns"),
    bundle_identifier="io.github.sardorsob.seisslate",
    version=Version(version("seisslate")).base_version,
)
