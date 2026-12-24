# ruff: noqa: F821
"""PyInstaller recipe for the portable Windows x64 app folder."""

from pathlib import Path
import sys
import sysconfig

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata


if sys.platform != "win32" or sysconfig.get_platform() != "win-amd64":
    raise SystemExit("Build the SeisSlate Windows app with x64 Python on Windows.")

root = Path(SPECPATH).parent
assets = root / "seisslate" / "assets"
synthetic = root / "fixtures" / "synthetic"
datas = [(str(assets / "seisslate.png"), "seisslate/assets")]
for filename in ("baseline.csv", "expected.json", "original.mseed", "calibration.mseed"):
    datas.append((str(synthetic / filename), "fixtures/synthetic"))
datas += collect_data_files("pyrocko")
datas += collect_data_files("tzdata")
datas += collect_data_files(
    "obspy",
    includes=[
        "RELEASE-VERSION",
        "io/stationxml/data/*.xsd",
        "imaging/data/pqlx.npz",
        "imaging/data/viridis.npz",
        "imaging/data/viridis_white.npy",
    ],
)
for distribution in ("seisslate", "obspy", "pyrocko", "PyQt5", "numpy", "matplotlib"):
    datas += copy_metadata(distribution)
datas += copy_metadata("fluvial-hammer-picker")

# ObsPy loads these libraries from obspy/lib via ctypes, including evresp when importing STA/LTA.
binaries = []
for library in ("mseed", "signal", "evresp"):
    matches = collect_dynamic_libs("obspy", search_patterns=[f"{library}.*.pyd", f"{library}.pyd"])
    if not matches:
        raise SystemExit(f"ObsPy's Windows {library} library is missing from the build environment.")
    binaries.extend(matches)

analysis = Analysis(
    [str(root / "tools" / "desktop_entry.py")],
    pathex=[str(root)],
    datas=datas,
    binaries=binaries,
    hiddenimports=[
        *collect_submodules("tzdata.zoneinfo"),
        "fluvial_seismology.scripts.processing.hammer_picker",
        # ObsPy resolves MiniSEED, bandpass, detrend and Hann taper through entry points.
        "obspy.io.mseed.core",
        "obspy.io.stationxml.core",
        "obspy.signal.filter",
        "scipy.signal",
        "scipy.signal.windows",
    ],
    # ObsPy locates RELEASE-VERSION, colormaps and StationXML schemas via inspect.getfile().
    module_collection_mode={
        "obspy.core.util.version": "py",
        "obspy.imaging.cm": "py",
        "obspy.io.stationxml.core": "py",
    },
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
