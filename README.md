# SeisSlate — MiniSEED waveform viewer and seismic arrival picker

![SeisSlate’s masked-interval icon beside two synthetic seismic traces, with the same hammer blow marked on each.](docs/assets/seisslate-header.png)

SeisSlate is a Windows and macOS desktop app for reviewing MiniSEED 2 recordings. Pick the same hammer strike on two receivers, or compare how seismic power changes over time on one channel. You can revise a pick, exclude a burst and export the results while keeping the original files intact.

[Install SeisSlate](#install-the-desktop-pilot) · [Illustrated user guide](https://sardorsob.github.io/SeisSlate/) · [Save and share](#save-and-share-a-review)

| What do you have? | Where to start |
| --- | --- |
| A folder of recordings or a published spectrogram | [Compare continuous recordings](#compare-continuous-recordings) with optional gauge readings or a detector log. |
| Two receivers recording the same strikes | [Open a pair](#open-miniseed-waveforms), [import picks](#import-pyrocko-snuffler-markers-or-csv-picks) or [review hammer suggestions](#detect-hammer-strikes-and-compare-picks). |
| One trace with an event | [Compare the event with its background](docs/pilot-validation.md#single-channel-rms-review). |
| No data yet | [Move a pick in the built-in example](#try-the-synthetic-example) or [try Continuous Review with sample files](https://sardorsob.github.io/SeisSlate/continuous-review.html). |

![SeisSlate showing two synthetic waveforms, the selected B01 arrival pair and the fitted line.](docs/assets/workbench.png)

**Paired review.** The blue marks show where the same strike reaches each receiver. In the [synthetic example](https://sardorsob.github.io/SeisSlate/#example), Original arrives 40 ms before Calibration. The selected row and the circled point on the plot represent that pair.

## Install the desktop pilot

**Windows portable app.** If you have the **SeisSlate-Windows-x64** ZIP from a [successful Windows build](https://github.com/sardorsob/SeisSlate/actions/workflows/windows-build.yml), extract the entire archive and double-click `SeisSlate.exe`. Keep the `_internal` folder beside it. This unsigned build includes Python and the hammer detector. [Build and check the Windows app](docs/pilot-validation.md#build-a-portable-windows-app)

**Install from source.** Install Git and Python 3.13, then open PowerShell on Windows or Terminal on macOS. If you already have a copy, open its folder and skip the clone.

```sh
git clone https://github.com/sardorsob/SeisSlate.git
cd SeisSlate
```

### Windows

Use the x64 build of Python 3.13. Run these commands from the SeisSlate folder. The install command adds the app and its desktop dependencies to a local virtual environment.

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e ".[desktop]"
& .\.venv\Scripts\seisslate.exe
```

After setup, you can also open `.venv\Scripts\seisslate.exe` from File Explorer. If installation reports that a dependency has no matching wheel, check that `py -3.13` selects x64 Python. [Pyrocko release files](https://pypi.org/project/pyrocko/2026.11.5/#files)

### macOS

Run these commands from the SeisSlate folder.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -e '.[desktop]'
.venv/bin/seisslate
```

For Finder launch, build the local macOS app from the checkout. [Build SeisSlate.app](docs/pilot-validation.md#build-a-local-macos-app)

The [Windows x64 build check](https://github.com/sardorsob/SeisSlate/actions/runs/51687873141) opened and closed the packaged app and exercised all four Continuous Review diagnostics with synthetic inputs. The [public glacier and river checks](docs/pilot-validation.md#repeat-the-field-checks) used offscreen Qt on Apple Silicon macOS. Manual [Windows workstation checks](docs/pilot-validation.md#windows-workstation) remain open.

### Optional hammer detector

To suggest arrival picks from two 1,000 Hz recordings, install the [classical hammer picker](https://github.com/sardorsob/Mora-Fluvial-Analysis/blob/6693c27b6a030e07ce996c784b253f12b4fc3a36/fluvial_seismology/scripts/processing/hammer_picker.py) in the same environment. Close SeisSlate and run the command for your system from the checkout. Git downloads the pinned version during setup. The detector runs locally.

**Windows PowerShell**

```powershell
& .\.venv\Scripts\python.exe -m pip install -e ".[desktop,hammer]"
```

**macOS Terminal**

```sh
.venv/bin/python -m pip install -e '.[desktop,hammer]'
```

Relaunch SeisSlate from that environment. You can still import markers, load a CSV, or pick arrivals manually with the desktop installation alone.

## Try the synthetic example

1. Open SeisSlate and click **Synthetic example** in the toolbar. The example loads two receiver recordings and their starting picks and fits.
2. Select blow **B01** and its **Original** receiver. Click **+1 sample** to preview the shift, then **Apply**. The signed lag changes from −40 ms to −39 ms and the reviewed fit updates. The imported reference fits remain available for comparison.
3. Use **Undo** and **Redo** to move between applied revisions. Click **Save review…** to write a session, then **Open review…** to load it again.

The example also includes a missing arrival at a recording gap. Use the full walkthrough to try masking, restoring, and excluding a blow from the fit. [Synthetic walkthrough](docs/pilot-validation.md#synthetic-review)

## Choose a review workflow

### Open MiniSEED waveforms

Choose **Open pair…** and select two recordings with distinct trace IDs. Check that segments within each selected track do not overlap. Choose **Analyze…** to see what the review needs. To pick arrivals manually, choose **Add blow…** and mark the same strike on both receivers. Apply each edit you want to keep.

For a single recording, choose **Open single channel…** to [compare event and background amplitudes](docs/pilot-validation.md#single-channel-rms-review).

### Compare continuous recordings

[Follow the illustrated walkthrough](https://sardorsob.github.io/SeisSlate/continuous-review.html) or [download the synthetic example (ZIP, 25 KB)](https://sardorsob.github.io/SeisSlate/assets/continuous-example.zip). Extract the five files into one folder.

Choose **File → Continuous Review… → Open folder…** to inspect MiniSEED 2 files by channel and UTC day. You can start without picks or a hammer detector. For a tab-separated spectrogram, choose **Published grid…** instead. A published grid supports comparisons of the supplied dB values. Raw band power and pulse tests require waveforms.

1. Select a day and use **Intervals…** to jump to a gap or overlap. Load **StationXML…** if you have the instrument metadata.
2. Select a channel and day, enter two start times, choose a duration and frequency band, then click **Compare**. Zoom either spectrogram to inspect the same elapsed time in both windows.
3. Use **Observations CSV…** to put river depth, bedload or another series below the plots. **Details…** shows the original observation times, units and measurement methods.
4. Click **Diagnostics…** below the plots to [check what changes the result](docs/pilot-validation.md#check-what-changes-the-result). Drag across a burst to preview its effect, compare the same local hour across dates, test synthetic pulses against the recorded noise, or inspect which band or stack member matters most.

![Continuous Review showing a short burst in A, a steady 12 Hz signal in B and synthetic depth readings below both spectrograms.](docs/assets/continuous-review.png)

**In the example**, A has the tallest peak. B has about 48% more power across the full minute in the 2–20 Hz band. [Preview a four-second exclusion](https://sardorsob.github.io/SeisSlate/continuous-review.html#bursts) to see how much the burst contributes.

You can also [check event counts against detector uptime](docs/pilot-validation.md#count-detections-during-known-detector-uptime) with a catalogue and run log. The [Continuous Review guide](docs/pilot-validation.md#continuous-review) explains the CSV columns, missing results, and how to repeat the Hansbreen glacier and Eshtemoa river checks.

### Detect hammer strikes and compare picks

If you have saved picks, [import them first](#import-pyrocko-snuffler-markers-or-csv-picks). The [optional hammer detector](#optional-hammer-detector) needs two aligned 1,000 Hz recordings. Zoom to a shared interval of continuous, unmasked samples longer than one second and no longer than one hour.

1. Choose **Analyze… → Suggest picks…**, then **Compare picks…** in **Hammer suggestions** to see both waveforms.
2. Use **Weak candidates** to inspect quieter arrivals with a nearby detection on the other receiver. With imported picks, use **Missed marks** or **Matches over 30 ms** to find disagreements.
3. Check up to one onset per receiver. Preview a new blow or an update to the selected blow, then choose **Apply**. New blows start outside the fit. [Review suggested hammer picks](docs/pilot-validation.md#review-suggested-hammer-picks)

![Compare hammer picks with the reference times and detector onsets overlaid on two raw traces.](docs/assets/compare.png)

**Compare picks.** In this separate synthetic test, the two arrivals are 7 ms apart. Both offsets read 0 ms because the second scan found each arrival at its previous pick. [Read the comparison display](https://sardorsob.github.io/SeisSlate/#hammer)

### Import Pyrocko Snuffler markers or CSV picks

Start with a fresh paired review and choose **Analyze…**. Select the import that matches your files.

| What you have | What to choose |
| --- | --- |
| One Snuffler file for both receivers | **Import combined markers…** uses the trace IDs to separate the picks. |
| One file per receiver | **Import marker text…** accepts Snuffler point markers or timestamps. Select Original first, then Calibration. |
| A spreadsheet of paired arrivals | Use **File → Save picks template…** to get the [required CSV columns](docs/pilot-validation.md#import-paired-picks-from-a-csv), then choose **Import picks CSV…**. |

For marker files, [check which picks belong to the same strike](docs/pilot-validation.md#import-existing-marker-text) and save the generated CSV separately. If the pick counts differ, leave uncertain matches unlinked. Check the preview and choose **Apply** to populate the table.

### Why is the fit plot empty?

The [synthetic example](#try-the-synthetic-example) includes picks and distances. Your MiniSEED files supply waveforms and sample times. To see the table and plot, choose **Analyze… → Show paired review**.

A fitted line needs at least two included, confirmed pairs with picks on recorded samples, distances to both receivers and distinct arrival time differences (Original minus Calibration).

- Use **Analyze… → Review next issue** to find incomplete observations requested for the fit.
- Verify the strike with **Pair status…** and enter both source-to-receiver distances in metres under **Distances…**. Apply each change.
- Use **Toggle fit inclusion** to include a reviewed blow. Check strike pairing, receiver timing and geometry before interpreting the slope as a field velocity. [Walk through a paired review](docs/pilot-validation.md#analyze-your-own-miniseed)

### Other review tasks

| To do this | Where to start |
| --- | --- |
| **Work through a hammer log** | In **Hammer groups**, choose **Import group CSV…** to load approximate UTC windows. Select a group to zoom to its interval and inspect receiver coverage and channel IDs. Use **Next unresolved** to work through outstanding groups. Create individual blow observations after inspecting a window. [Example CSV](fixtures/hammer-groups.csv) · [Group review guide](docs/pilot-validation.md#hammer-group-review) |
| **Document the evidence for a pick** | Select a blow and receiver, then choose **Review now**. Inspect the original samples, record the earliest and latest plausible onset, and save an accepted or unresolved decision with a reason. [Raw pick evidence guide](docs/pilot-validation.md#raw-pick-evidence) |
| **Compare an event to its background** | Choose **Open single channel…** and select two complete, equal-length windows on one channel. SeisSlate subtracts the mean within each window and computes the root mean square (RMS) of the demeaned samples. It reports event RMS divided by background RMS. A gap, a mask inside either window, or zero background RMS can make the ratio unavailable. [Single-channel review guide](docs/pilot-validation.md#single-channel-rms-review) |

### Landslide duration pilot

The separate Ellsworth Glacier worksheet lets you mark the visible start and end of a signal by channel and frequency band. It keeps partial and ambiguous picks visible and reports elapsed time when both ordered boundaries share one uninterrupted stretch of processed data. The pilot guide explains how to retrieve the public data, launch the worksheet, and repeat the review with Snuffler and ObsPy. [Ellsworth Glacier pilot](docs/pilot-validation.md#review-signal-boundaries-at-ellsworth-glacier)

## Save and share a review

**Continuous Review** has its own **Save…** and **Restore…** controls. The JSON keeps the comparison settings and applied exclusions. Reopen the same inputs before restoring it. Use **Export CSV…** for the original A and B measurements or **Export table…** inside a diagnostic tab for its results.

### Picks and single-channel reviews

- Use **Save review…** to save a reopenable JSON session with the applied picks, decisions, masks, and edit history. Keep the referenced MiniSEED recordings alongside it. If a file moves, **Open review…** can relink it to a copy whose bytes match the original.
- After **Apply**, use **Export picks CSV…** for a spreadsheet of picks, lags, distances, fit inclusion and fit results. The **File** menu also has **Export evidence CSV…** for pick evidence and **Export RMS review CSV…** for single-channel results.
- For a collaborator who needs to verify the session and its source files, create a handoff manifest. [Portable review guide](docs/pilot-validation.md#relocate-a-review)

## Run the fixture checks

Run the pilot checker from the checkout after installing the desktop dependencies. It checks the synthetic fixtures, the app and its Qt interactions, and a Snuffler marker edit.

On Windows, use PowerShell.

```powershell
& .\.venv\Scripts\python.exe -B tools\check_pilot.py
```

On macOS, use Terminal.

```sh
.venv/bin/python -B tools/check_pilot.py
```

See the validation guide for native workstation checks and numerical reference cases. [Pilot validation guide](docs/pilot-validation.md)

## Related work

SeisSlate reads MiniSEED with [ObsPy](https://docs.obspy.org/) and uses Pyrocko Snuffler for waveform navigation. Its picking controls draw on workflows in PyRefra and Refrapy. [Snuffler](https://pyrocko.org/docs/current/apps/snuffler/manual.html) · [PyRefra](https://github.com/HZeyen/PyRefra) · [Refrapy](https://github.com/viictorjs/Refrapy)
