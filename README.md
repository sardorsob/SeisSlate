# SeisSlate

![SeisSlate’s masked-interval icon beside two synthetic seismic traces, with the same hammer blow marked on each.](docs/assets/seisslate-header.png)

SeisSlate is a desktop app for reviewing seismic recordings in MiniSEED 2. It puts waveforms, picks, and calculated results side by side. Move an arrival pick, mask a noisy interval, or change which observations contribute to a fit. SeisSlate preserves the original recordings and saves your applied decisions so a colleague can reopen the review.

[Install and launch](#install-the-desktop-pilot) · [Try the example](#try-the-synthetic-example) · [Choose a workflow](#choose-a-review-workflow) · [Save and share](#save-and-share-a-review)

## Install the desktop pilot

Install Git and Python 3.13, then open PowerShell on Windows or Terminal on macOS. Get the project with the commands below. If you already have a copy, open its folder and skip the clone.

```sh
git clone https://github.com/sardorsob/SeisSlate.git
cd SeisSlate
```

### Windows

If you downloaded **SeisSlate-Windows-x64** from a successful Windows desktop build, extract the entire ZIP and double-click `SeisSlate.exe`. Keep the `_internal` folder beside it. This unsigned portable build includes the hammer detector. [Build and check the Windows app](docs/pilot-validation.md#build-a-portable-windows-app)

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

Automated desktop checks passed on Apple Silicon macOS with offscreen Qt. Native Windows workstation and field validation are pending. [Pilot validation](docs/pilot-validation.md)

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

Choose **Open pair…** to load two receiver recordings, then **Analyze…**. MiniSEED supplies the waveforms. The synthetic example also includes picks and distances, which is why it can show a fit immediately.

- **Starting with waveforms only?** With the [optional detector](#optional-hammer-detector) installed, zoom to a shared interval and choose **Analyze… → Suggest picks…**. Select **Compare picks…** in **Hammer suggestions** to see both waveforms. Use **Weak candidates** to inspect quieter arrivals supported by the other receiver. Check up to one onset per receiver, preview a new excluded blow, and click **Apply**. [Review suggested picks](docs/pilot-validation.md#review-suggested-hammer-picks)
- **Already have picks?** For one Snuffler file containing both receivers, choose **Import combined markers…**. For one file per receiver, choose **Import marker text…**. If the shared interval still has unequal counts, [review the links](docs/pilot-validation.md#import-existing-marker-text) and keep unmatched arrivals. Use **Import picks CSV…** for a paired spreadsheet or **Add blow…** for manual entry. Apply the import, then run **Suggest picks… → Compare picks…**. Start with **Missed marks** or **Matches over 30 ms** to find disagreements.
- Check the preview and click **Apply** to populate the table. **Analyze… → Review next issue** takes you to the first incomplete blow requested for the fit. Apply each edit you want to keep. Manually added blows start outside the fit. Use **Toggle fit inclusion** when you’re ready to include one.
- Choose **Analyze… → Show paired review** to see the table and plot. A fitted line needs at least two included, confirmed pairs with resolved samples, distances and distinct arrival time differences. [Walk through a paired review](docs/pilot-validation.md#analyze-your-own-miniseed)

| To do this | Where to start |
| --- | --- |
| **Review arrivals across two receivers** | Choose **Open pair…** and select two MiniSEED recordings with distinct trace IDs and no overlapping segments within either selected track. Use **Add blow…** to start a new observation, then pick the arrival on each receiver for the same strike. Move picks, mask samples, and change fit inclusion as separate edits. The app recomputes signed arrival differences and can fit distance differences against them when the required geometry is available. Interpreting the slope as a field velocity requires evidence for strike pairing, receiver timing, and geometry. [Paired review walkthrough](docs/pilot-validation.md#synthetic-review) |
| **Work through a hammer log** | In **Hammer groups**, choose **Import group CSV…** to load approximate UTC windows. Select a group to zoom to its interval and inspect receiver coverage and channel IDs. Use **Next unresolved** to work through outstanding groups. Create individual blow observations after inspecting a window. [Example CSV](fixtures/hammer-groups.csv) · [Group review guide](docs/pilot-validation.md#hammer-group-review) |
| **Document the evidence for a pick** | Select a blow and receiver, then choose **Review now**. Inspect the original samples, record the earliest and latest plausible onset, and save an accepted or unresolved decision with a reason. [Raw pick evidence guide](docs/pilot-validation.md#raw-pick-evidence) |
| **Compare an event to its background** | Choose **Open single channel…** and select two complete, equal-length windows on one channel. SeisSlate subtracts the mean within each window and computes the root mean square (RMS) of the demeaned samples. It reports event RMS divided by background RMS. A gap, a mask inside either window, or zero background RMS can make the ratio unavailable. [Single-channel review guide](docs/pilot-validation.md#single-channel-rms-review) |

### Landslide duration pilot

The separate Ellsworth Glacier worksheet lets you mark the visible start and end of a signal by channel and frequency band. It keeps partial and ambiguous picks visible and reports elapsed time when both ordered boundaries share one uninterrupted stretch of processed data. The pilot guide explains how to retrieve the public data, launch the worksheet, and repeat the review with Snuffler and ObsPy. [Ellsworth Glacier pilot](docs/pilot-validation.md#review-signal-boundaries-at-ellsworth-glacier)

## Save and share a review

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

The workbench uses Pyrocko Snuffler for waveform navigation and draws on picking workflows in PyRefra and Refrapy. [Snuffler](https://pyrocko.org/docs/current/apps/snuffler/manual.html) · [PyRefra](https://github.com/HZeyen/PyRefra) · [Refrapy](https://github.com/viictorjs/Refrapy)
