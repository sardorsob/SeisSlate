"""Reproduce the fixed continuous diagnostics checks on local public inputs."""

import argparse
import csv
import io
from datetime import date, time
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.signal import spectrogram

from seisslate.continuous import NS, read_grid, read_tracks, utc
from seisslate.continuous_daily import daily
from seisslate.continuous_index import Index, scan_folder
from seisslate.continuous_influence import FIELDS, influence, template
from seisslate.continuous_mask import Mark, sensitivity
from seisslate.continuous_metadata import read_metadata
from seisslate.continuous_recovery import recovery
from seisslate.continuous_review import Inputs, Selection, Result, compare
from seisslate.sources import utc_ns


def load_hansbreen(folder: Path) -> tuple[Inputs, Selection, Result]:
    source = scan_folder(folder)
    assert not source.errors
    inputs = Inputs(source, read_metadata(folder / "inventory_hans_2021.xml"))
    choice = Selection("XX.B11..Z", 250, utc_ns("2021-07-27T23:59:30Z"),
                       utc_ns("2021-07-28T12:00:00Z"), 60, 2, 20, "")
    return inputs, choice, compare(inputs, choice)


def load_grid(grid: Path, tracks: Path) -> tuple[Inputs, Selection, Result]:
    inputs = Inputs(read_grid(grid), tracks=read_tracks(tracks))
    choice = Selection("", 0, utc_ns("2016-02-22T05:35:00Z"),
                       utc_ns("2016-02-22T08:35:00Z"), 3600, 2, 20, "Depth")
    return inputs, choice, compare(inputs, choice)


def reference_psd(samples):
    hz, centers, density = spectrogram(samples.astype(float), fs=250, window="hann",
                                        nperseg=500, noverlap=250, detrend="constant")
    band = (hz >= 2) & (hz <= 20)
    return hz[band], centers - 1, density[band]


def grid_slice(grid, start):
    times = grid.start_ns + np.arange(grid.values.shape[1]) * grid.step * NS
    band = (grid.frequency >= 2) & (grid.frequency <= 20)
    selected = (times >= start) & (times < start + 3600 * NS)
    return grid.frequency[band], (times[selected] - start) / NS, grid.values[np.ix_(band, selected)]


def check_mask(inputs, choice, result):
    window = result.pair[0]
    raw = window.samples is not None
    target, control = ((38, 42), (10, 14)) if raw else ((0, 600), (1800, 2400))
    marks = (Mark(*target, "Illustrative targeted exclusion"),)
    summaries = sensitivity(window, choice, marks, control[0])
    if raw:
        _, times, values = reference_psd(window.samples)
    else:
        _, times, values = grid_slice(inputs.source, choice.a)
    report = {"target_s": target, "declared_quiet_s": control, "units": "raw²" if raw else "published dB"}
    for name, interval, actual in zip(("before", "after", "control"), (None, target, control), summaries, strict=True):
        keep = np.isfinite(values).all(axis=0)
        if interval:
            left, right = interval
            before = times + 2 <= left if raw else times < left
            keep &= before | (times >= right)
        assert actual.frames == np.count_nonzero(keep)
        if raw:
            covered = {int(t) + shift for t in times[keep] for shift in (0, 1)}
            expected = np.mean(values[:, keep].sum(axis=0)) / 2
            assert actual.seconds == len(covered)
        else:
            expected = values[:, keep].mean()
            assert actual.seconds is None and not actual.matched
        np.testing.assert_allclose(actual.value, expected, rtol=1e-10)
        report[name] = dict(frames=actual.frames, seconds=actual.seconds, value=actual.value)
    assert summaries[2].matched == raw
    return report


def check_daily(inputs, choice):
    if choice.rate:
        rows = daily(inputs, choice, date(2021, 7, 27), date(2021, 7, 28), time(14),
                     "Arctic/Longyearbyen", "XX.B12..Z")
        for row, stamp in zip(rows, ("2021-07-27T12:00:00Z", "2021-07-28T12:00:00Z"), strict=True):
            assert row.start == utc_ns(stamp) and row.offset == "+02:00"
            for channel, count, line, power in (
                (choice.channel, row.valid, row.line, row.level),
                ("XX.B12..Z", row.neighbor_valid, row.neighbor_line, row.neighbor_level),
            ):
                samples = inputs.source.window(channel, row.start, row.start + 60*NS, 250)
                hz, _, density = reference_psd(samples)
                usable = np.isfinite(density).all(axis=0)
                assert count == usable.sum()
                if usable.all():
                    assert line == hz[density.mean(axis=1).argmax()]
                    np.testing.assert_allclose(power, density.sum(axis=0).mean()/2, rtol=1e-10)
                else:
                    assert power is None
            assert row.common == (59 if row.start == choice.b else 0)
    else:
        rows = daily(inputs, choice, date(2016, 2, 22), date(2016, 2, 23), time(5, 35), "UTC")
        for row, start in zip(rows, (choice.a, choice.a + 86400*NS), strict=True):
            assert row.start == start
            hz, times, values = grid_slice(inputs.source, start)
            assert row.valid == len(times) == (360 if start == choice.a else 0)
            if len(times):
                levels = np.median(values, axis=1)
                assert row.line == hz[levels.argmax()] and row.level == levels.max()
    return [dict(utc=utc(r.start), valid=r.valid, peak_hz=r.line, level=r.level, common=r.common,
                 neighbor_hz=r.neighbor_line, neighbor_power=r.neighbor_level) for r in rows]


def check_recovery(inputs, choice, result):
    score = recovery(inputs, choice, result)
    if not choice.rate:
        assert not score.rows and score.support_s == 0
        return {"withheld": score.notes}
    blocks = np.stack([w.samples for w in result.pair]).reshape(2, 30, 2, 250)
    reference, probe = blocks[:, :, 0], blocks[:, :, 1]
    sd = reference.std(axis=-1)
    scale = np.median(sd)
    residual = probe - reference.mean(axis=-1, keepdims=True)
    sham = (np.abs(residual) >= 5 * sd[..., None]).any(axis=-1)
    assert score.support_s == 120 and score.scale == scale and score.sham_hits == sham.sum()
    expected = set(product("AB", ("Lower", "Higher"), ("Impulse", "Triangle"), (2, 4, 8)))
    assert len(score.rows) == len(expected)
    assert {(r.window, r.noise, r.shape, r.peak / scale) for r in score.rows} == expected
    gains = {}
    for row in score.rows:
        index = "AB".index(row.window)
        group = sd[index] <= scale if row.noise == "Lower" else sd[index] > scale
        pulse = np.zeros(250)
        pulse[125] = 1
        if row.shape == "Triangle":
            pulse = np.interp(np.arange(250), [93.75, 125, 156.25], [0, 1, 0])
        hit = (np.abs(residual[index] + pulse * row.peak) >= 5 * sd[index, :, None]).any(axis=1)
        eligible = group & ~sham[index]
        assert row.trials == group.sum() and row.eligible == eligible.sum()
        assert row.gains == (hit & eligible).sum() and row.hits == (hit & group).sum()
        key = f"{row.shape} {row.peak / scale:g}x"
        gains[key] = gains.get(key, 0) + row.gains
    return dict(support_s=score.support_s, sham_hits=score.sham_hits, scale=score.scale, gains=gains)


def influence_control(inputs, choice, result):
    """Construct known alternatives or three measured B11/B12 correlations, never published fits."""
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(FIELDS)
    expected = []
    if isinstance(inputs.source, Index):
        partner = "XX.B12..Z"
        start, end = choice.b, choice.b + choice.seconds * NS
        other = inputs.source.window(partner, start, end, choice.rate)
        contrasts = []
        for index, (a, b) in enumerate(zip(result.pair[1].samples.reshape(3, -1), other.reshape(3, -1))):
            a, b = a - a.mean(), b - b.mean()
            corr = np.correlate(b, a, "full") / (np.linalg.norm(a) * np.linalg.norm(b))
            center = len(a) - 1
            for k in range(-10, 11):
                if k:
                    writer.writerow(("stack", choice.channel, partner, utc(start), utc(end),
                                     "demeaned, full L2, positive lag B12 later", "correlation",
                                     f"{20*index}–{20*(index+1)} s", "", k / choice.rate, "", corr[center+k]))
            contrasts.append(corr[center+1:center+11].mean() - corr[center-10:center].mean())
        expected = [np.mean(contrasts)] + [np.mean(np.delete(contrasts, i)) for i in range(3)]
        return stream.getvalue().encode(), "stack", 1, expected

    hz, _, db = grid_slice(inputs.source, choice.a)
    obs = 10 * np.log10((10 ** (db / 10)).mean(axis=1))
    lower = hz < 10
    method = "published grid linear mean"
    for label, bias in (("illustrative low bias", np.where(lower, 3., 0.)),
                        ("illustrative high bias", np.where(lower, 0., 2.))):
        for x, y, delta in zip(hz, obs, bias, strict=True):
            writer.writerow(("model", "published-grid", "", utc(choice.a), utc(choice.a + choice.seconds * NS),
                             method, "published dB", label, "lower" if x < 10 else "upper", x, y, y + delta))
        expected.extend(np.sqrt(np.mean(v ** 2)) for v in (bias, bias[~lower], bias[lower]))
    return stream.getvalue().encode(), "model", 0, expected


def check_influence(inputs, choice, result):
    payload, kind, side, expected = influence_control(inputs, choice, result)
    window = result.pair[side]
    report = influence(payload, choice, window, kind)
    scores = [r.score for r in report.rows]
    np.testing.assert_allclose(scores, expected, atol=1e-10)
    assert influence(payload, choice, result.pair[1-side], kind).rows[0].score is None
    example = template(choice, window, kind)
    assert influence(example.encode(), choice, window, kind).rows[0].score is not None
    return dict(kind=kind, sha256=report.digest, control="derived", scores=scores)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all reference assertions are active")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hansbreen", "grid", "tracks"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for site, (inputs, choice, result) in (("hansbreen", load_hansbreen(args.hansbreen)),
                                           ("eshtemoa", load_grid(args.grid, args.tracks))):
        report[site] = dict(sources=inputs.fingerprints(), mask=check_mask(inputs, choice, result),
                            daily=check_daily(inputs, choice), recovery=check_recovery(inputs, choice, result),
                            influence=check_influence(inputs, choice, result))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
