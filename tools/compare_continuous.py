"""Check the local Hansbreen and Eshtemoa trial inputs against independent readers.

Hansbreen uses the desktop environment. It compares the Snuffler source pile,
before display filters, with ObsPy and SeisSlate for four sixty-second windows.
Eshtemoa uses the two original Dietze TSVs and their long-form observation CSV.
"""

import argparse
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from obspy import read, UTCDateTime
from scipy import signal

from seisslate import continuous_index, continuous
from seisslate.continuous_review import Inputs, Selection, compare


def check_minute(viewer, index, files, station, stamp):
    start = UTCDateTime(stamp)
    end = start + 60
    channel = "XX." + station + "..Z"
    viewpile = viewer.get_pile()
    viewer.set_time_range(float(start), float(end))
    assert not viewer.grab().isNull()
    cut = viewpile.all(
        tmin=float(start),
        tmax=float(end),
        include_last=False,
        trace_selector=lambda tr: ".".join(tr.nslc_id) == channel,
    )
    cut.sort(key=lambda tr: tr.tmin)
    assert cut[0].tmin == float(start) and cut[-1].tmax == float(end) - 0.004
    assert all(tr.deltat == 0.004 for tr in cut)
    snuff = np.concatenate([tr.ydata for tr in cut])
    segments = []
    for file in files:
        if station in file.name:
            segments.extend(read(str(file), format="MSEED", starttime=start, endtime=end - 0.004))
    segments.sort(key=lambda tr: tr.stats.starttime)
    assert segments[0].stats.starttime == start and segments[-1].stats.endtime == end - 0.004
    assert all(tr.id == channel and tr.stats.sampling_rate == 250 for tr in segments)
    ref = np.concatenate([tr.data for tr in segments]).astype(float)
    clip = index.window(channel, start.ns, end.ns, 250)
    assert ref.size == 15000
    np.testing.assert_array_equal(snuff, ref)
    np.testing.assert_array_equal(clip, ref)
    result = continuous.spectrum(clip, 250, 2, 20)
    opts = dict(fs=250, window="hann", nperseg=500, noverlap=250, detrend="constant", scaling="density")
    freq, psd = signal.welch(ref, **opts)
    f, t, frames = signal.spectrogram(ref, mode="psd", **opts)
    np.testing.assert_array_equal(result.frequency, freq)
    np.testing.assert_array_equal(result.frequency, f)
    np.testing.assert_array_equal(result.centers, t)
    np.testing.assert_allclose(result.values, frames, rtol=1e-10, atol=1e-20)
    np.testing.assert_allclose(result.values.mean(axis=1), psd, rtol=1e-10, atol=1e-20)
    power = psd[(freq >= 2) & (freq <= 20)].sum() * 0.5
    np.testing.assert_allclose(result.power, power, rtol=1e-12)
    np.testing.assert_allclose(result.rms, np.linalg.norm(ref) / np.sqrt(ref.size), rtol=1e-12)
    return dict(
        channel=channel,
        start=str(start),
        stop_exclusive=str(end),
        samples=ref.size,
        snuffler_segments=len(cut),
        obspy_segments=len(segments),
        raw_mismatches=0,
        rms=result.rms,
        band_power=result.power,
        reference_power=float(power),
        frames=len(t),
        max_abs_frame_error=float(np.abs(result.values - frames).max()),
        max_abs_welch_error=float(np.abs(result.values.mean(axis=1) - psd).max()),
    )


def hansbreen(hans):
    import pyrocko
    from pyrocko import config, pile
    from pyrocko.gui.qt_compat import qc

    index = continuous_index.scan_folder(hans)
    if index.errors:
        raise ValueError(index.errors)
    files = [hans / name for name in index.hashes if name.endswith(".mseed")]
    if not files or len(index.hashes) != len(files):
        raise ValueError("Supply a folder containing only the selected .mseed recordings and metadata")
    source = pile.make_pile(list(map(str, files)), fileformat="mseed", show_progress=False)
    results = []
    exceptions = []
    controls = {}

    def launch(window):
        def check():
            try:
                viewer = window.get_view()
                controls.update(
                    demean=viewer.menuitem_demean.isChecked(),
                    degap=viewer.menuitem_degap.isChecked(),
                    highpass=viewer.highpass,
                    lowpass=viewer.lowpass,
                    gain=viewer.gain,
                    rotation=viewer.rotate,
                    fft=viewer.menuitem_fft_filtering.isChecked(),
                )
                for station, stamp in [
                    ("B11", "2021-07-27T23:59:30Z"),
                    ("B11", "2021-07-28T12:00:00Z"),
                    ("B12", "2021-07-28T00:00:00Z"),
                    ("B12", "2021-07-28T12:00:00Z"),
                ]:
                    results.append(check_minute(viewer, index, files, station, stamp))
            except Exception as exc:
                exceptions.append(exc)
            finally:
                window.close()

        qc.QTimer.singleShot(0, check)

    config.raw_config("snuffler").first_start = False
    pyrocko.snuffle(source, ntracks=2, controls=False, opengl=False, instant_close=True, launch_hook=launch)
    if exceptions:
        raise exceptions[0]
    assert len(results) == 4
    return dict(
        default_controls=controls,
        waveform=results,
        mseed_sha256=index.hashes,
        qt=qc.qVersion(),
        pyrocko=version("pyrocko"),
    )


def write_observations(path, gauges):
    """Keep the published clocks on the paper's UTC axis without shifting the :46 labels."""
    fields = [
        ("h_w", "Depth", "m", "Pressure transducer"),
        ("q_s_median", "Bedload", "kg/(m s)", "Three slot samplers (median)"),
        ("q_s_right", "Bedload right", "kg/(m s)", "Right slot sampler"),
        ("q_s_centre", "Bedload centre", "kg/(m s)", "Centre slot sampler"),
        ("q_s_left", "Bedload left", "kg/(m s)", "Left slot sampler"),
    ]
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["utc", "series", "value", "unit", "method"])
        for row in gauges:
            stamp = row["time"].replace(" ", "T") + "Z"
            for key, series, unit, method in fields:
                writer.writerow([stamp, series, row[key], unit, method])


def eshtemoa(esh, observations, create):
    report = {"published": []}
    (file,) = esh.glob("spectrogram*.txt")
    with file.open() as stream:
        reader = csv.reader(stream, delimiter="\t")
        times = np.array(list(map(int, next(reader))))
        rows = np.array([list(map(float, row)) for row in reader])
    grid = continuous.read_grid(file)
    np.testing.assert_array_equal(times, np.arange(grid.start_ns // 10**9, grid.stop_ns // 10**9, grid.step))
    np.testing.assert_array_equal(rows[:, 0], grid.frequency)
    np.testing.assert_array_equal(rows[:, 1:], grid.values)
    (data,) = esh.glob("data*.txt")
    with data.open() as stream:
        r = csv.reader(stream, delimiter="\t")
        names = next(r)
        gauges = [dict(zip(names, row[1:], strict=True)) for row in r]
    if create:
        write_observations(observations, gauges)
    tracks = continuous.read_tracks(observations)
    for key, series in zip(
        ("h_w", "q_s_median", "q_s_right", "q_s_centre", "q_s_left"),
        ("Depth", "Bedload", "Bedload right", "Bedload centre", "Bedload left"),
        strict=True,
    ):
        assert len(tracks.series[series]) == len(gauges)
        for row, obs in zip(gauges, tracks.series[series], strict=True):
            assert UTCDateTime(row["time"]).ns == obs.start_ns and float(row[key]) == obs.value
    report["grid_shape"] = list(grid.values.shape)
    report["environment_rows"] = len(gauges) * 5
    inputs = Inputs(grid, tracks=tracks)
    selection = Selection(
        "", 0, UTCDateTime("2016-02-22T05:35Z").ns, UTCDateTime("2016-02-22T08:35Z").ns, 3600, 2, 20, "Depth"
    )
    review = compare(inputs, selection)
    assert review.ratio is None
    for prefix, window in zip(["05:35", "08:35"], review.pair, strict=True):
        start = UTCDateTime("2016-02-22T" + prefix + ":00Z")
        end = start + 3600
        ix = (times >= int(start.timestamp)) & (times < int(end.timestamp))
        gauge = [r for r in gauges if start <= UTCDateTime(r["time"]) < end]
        assert ix.sum() == 360 and len(gauge) == 60
        np.testing.assert_array_equal(rows[:, 1:][:, ix], window.db)
        np.testing.assert_array_equal(times[ix], window.centers + int(start.timestamp))
        assert [p.start_ns for p in window.observations] == [UTCDateTime(g["time"]).ns for g in gauge]
        assert [p.value for p in window.observations] == [float(g["h_w"]) for g in gauge]
        exact = np.intersect1d(times[ix] * 10**9, [p.start_ns for p in window.observations])
        report["published"].append(
            dict(
                start=str(start),
                stop_exclusive=str(end),
                columns=int(ix.sum()),
                depth_count=len(gauge),
                first_time=gauge[0]["time"],
                first_depth=float(gauge[0]["h_w"]),
                first_bedload=float(gauge[0]["q_s_median"]),
                first_db_0Hz=float(rows[0, 1:][ix][0]),
                depth_mean=float(np.mean([float(g["h_w"]) for g in gauge])),
                bedload_mean=float(np.mean([float(g["q_s_median"]) for g in gauge])),
                exact_timestamp_matches=int(exact.size),
            )
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hansbreen", type=Path, help="Folder with selected B11 and B12 .mseed files")
    parser.add_argument("--eshtemoa", type=Path, help="Folder with the original spectrogram and gauge TSVs")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument(
        "--write-observations",
        type=Path,
        help="Create a new CSV using the study's UTC convention, preserving original gauge clocks",
    )
    choice.add_argument("--observations", type=Path, help="Converted long-form Eshtemoa CSV")
    parser.add_argument("--output", type=Path, help="New JSON file (default: stdout)")
    args = parser.parse_args()
    observations = args.observations or args.write_observations
    if bool(args.eshtemoa) != bool(observations):
        parser.error("--eshtemoa requires --observations or --write-observations and vice versa")
    if args.write_observations and args.output and args.output.resolve() == args.write_observations.resolve():
        parser.error("Specify different paths for CSV and JSON")
    if not (args.hansbreen or args.eshtemoa):
        parser.error("Supply at least one dataset")
    for path in (args.output, args.write_observations):
        if path and path.exists():
            parser.error(f"Output already exists: {path}")
    if not __debug__:
        parser.error("Run without -O to enable reference assertions")
    report = {"versions": {x: version(x) for x in ("numpy", "scipy", "obspy")}}
    if args.eshtemoa:
        report.update(eshtemoa(args.eshtemoa, observations, args.write_observations is not None))
    if args.hansbreen:
        with TemporaryDirectory() as tmp:
            os.environ.update(
                QT_QPA_PLATFORM="offscreen", PYROCKO_DIR=tmp, MPLCONFIGDIR=tmp, XDG_CONFIG_HOME=tmp
            )
            report.update(hansbreen(args.hansbreen))
    content = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as stream:
            print(content, file=stream)
    else:
        print(content)


if __name__ == "__main__":
    main()
