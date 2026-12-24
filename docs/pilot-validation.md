# SeisSlate pilot validation for MiniSEED waveforms and arrival picks

After you [install SeisSlate](../README.md#install-the-desktop-pilot), use these examples to check arrival picks, fitted lines, spectral measurements and detection counts against known inputs.

- **Two receivers** — [Analyze MiniSEED recordings](#analyze-your-own-miniseed), [review hammer detections](#review-suggested-hammer-picks) or [check the evidence for a pick](#raw-pick-evidence).
- **Existing picks** — [Import Pyrocko Snuffler markers](#import-existing-marker-text) or [load paired arrivals from CSV](#import-paired-picks-from-a-csv).
- **Continuous recordings** — [Inspect coverage and compare spectra](#continuous-review), [try the four diagnostics](#check-what-changes-the-result) or [repeat the field checks](#repeat-the-field-checks).
- **One channel** — [Compare event and background RMS](#single-channel-rms-review) and [check the calculation independently](#independent-rms-reference).

For paired arrivals, use the built-in synthetic recordings first. Their [manifest](../fixtures/synthetic/expected.json) specifies the arrivals, source hashes and reference fits. Record the SeisSlate commit, Python and dependency versions, operating system, run date, sample count, and the outcome of each check.

## Synthetic review

1. Select **Synthetic example**. Confirm that the original receiver has a recording gap at B07 and that its calibration arrival is still visible. Confirm that the all-pair fit uses seven blows and the strict imported fit uses B01, B02, B03 and B08.
2. Select B01 and **Original**, then use **+1 sample**. Cancel the preview and confirm that the applied lag stays at −40 ms. Repeat and select **Apply**. Check that the lag is −39 ms, the calibration pick and imported reference fits are unchanged, and the reviewed slope is approximately 507.67918 m/s.
3. Double-click the original receiver's waveform, then drag across a short interval that covers the revised B01 arrival. Enter a reason, then select **Mask interval** and **Apply**. Check that the calibration pick remains, the lag becomes unavailable, and requested fit inclusion is retained. Mark the interval again, enter a reason, select **Restore interval**, and apply. Check that the lag returns. Enter a reason and use **Toggle fit inclusion** separately and check that its lag stays visible.
4. Select **Save review…** and **Export picks CSV…**. Quit, launch a fresh process, and reopen the review. Compare the picks, masks, fit membership and coefficients with the prior export. Undo and redo the last edit. Check that a moved source with matching bytes can be relinked and that a different recording is rejected.

## Raw pick evidence

1. Select B01 and **Original**, then select **Review now**. The raw dock identifies the selected blow and receiver. If the selection changes before you confirm, open the dock again for the new target. Use the sample control to read the original sample index, UTC, raw value and dtype. Snuffler can still filter its navigation view. The raw dock always reads the saved recording samples.
2. Edit the first sample and exclusive stop to inspect a different span. For onset bounds, enter both inclusive sample indices. Equal endpoints state a zero-width bracket. Select **Show raw span** after editing those fields. Choose **Accepted** or **Unresolved**, enter a reviewer label and reason, and select **Confirm review**. Select **Apply** to keep the decision and the confirmed raw evidence in one revision. **Cancel preview** discards the draft.
3. Mask and restore an interval that intersects the captured span. Reopen the raw review and check that the historical decision is still visible. The attestation is stale after both edits, even when replay finds the original data and restores the view. Confirm and apply a new review to renew the attestation. Test **Undo** and **Redo** with the evidence dock open.
4. Save and reopen the review. Check that the source, point, bounds and recorded raw span agree. Keep the review file and its referenced recordings. Compare the fit export with **File → Export evidence CSV…**, which includes the applied per-receiver decisions and replay status. File export checks recorded settings and sample identity. View restoration is checked in the desktop window.

For a missing arrival such as B07 Original, choose **Mark unresolved**. Enter the intended UTC and a reason, select **Show raw span**, then select **Confirm review** and **Apply**. Enter a reviewer label when you inspect available samples. A gap can retain the decision with evidence unavailable. Human decisions and attestation status appear separately from numerical fit inclusion and the observed lag.

## Hammer-group review

Open **Synthetic example**, select the **Hammer groups** tab, and use **Import group CSV…** with [the example file](../fixtures/hammer-groups.csv). Preview the windows, then select **Apply** to add them to the review or **Cancel preview** to discard the import. Select a group to zoom the waveforms to its UTC window. Use **Next unresolved** to step through the group queue. Choose **Blows** in the navigation filter to visit unresolved calculations and receivers that need current pick review.

The evidence panel compares each declared receiver channel with the embedded channel and reports recorded coverage in the group window. The example includes a recording gap and a channel conflict. A timing or geometry note is a claim to review. **Mark reviewed** records that you inspected the window. **Add blow to group…** starts an individual observation linked to that group. Confirm the association and the arrivals separately.

The CSV uses UTF-8 and requires `group_id` and `start_utc`. Give each row either `end_utc` or `duration_s`, in seconds. Windows include their start and exclude their end. Enter ISO 8601 times with `Z` or `+00:00`. Optional columns are `time_basis`, `source_position_id`, `original_channel`, `calibration_channel`, `timing_note`, and `geometry_note`. Use the receiver columns for the exact expected channel IDs. The review stores each row's source filename, SHA-256 and row number.

Check that applying the import creates zero picks and leaves the existing fit unchanged. Undo, redo, and reopen the session. Verify that the group windows and evidence survive and that a CSV with an invalid or duplicate row produces a line-level error without changing the review. Keep the source log and write the reviewed CSV to a separate file. Version 1 sessions reopen with their existing history and an empty group queue. Version 2 sessions retain their groups and links. Saving a paired review writes version 3, or version 4 when its history contains a paired picks CSV import. Reopen it with a SeisSlate build that supports the saved version.

## Analyze your own MiniSEED

Use **Analyze…** after opening a recording. In a paired review it shows the applied observation and fit status and explains how to add the evidence needed for a fit. In single-channel mode it takes you to **Event / Background**. Finish or cancel any active preview before starting a new analysis decision. You can cancel a large MiniSEED load while the previous review stays open.

Two receiver recordings supply waveforms and sample times. SeisSlate adjusts the waveform display limit for wider views. When a view spans more samples than the largest display setting can draw, zoom in from the coverage overview. For a paired fit, supply same-blow picks, source-to-receiver distances in metres, and which observations to include. A numerical slope and a field velocity interpretation have separate requirements.

### Review suggested hammer picks

Install the [optional hammer detector](../README.md#optional-hammer-detector). If you also have saved markers, import those first into a fresh review. You can then compare suggestions with an existing blow.

1. Choose **Open pair…** and zoom to the interval of interest. Choose **Analyze… → Suggest picks…**. The scan uses the visible interval where both recordings overlap. It needs more than one second and at most one hour of continuous, unmasked, finite samples on aligned 1,000 Hz grids. It uses the original samples independently for each receiver. Snuffler display filters have no effect.
2. Select **Compare picks…** in **Hammer suggestions**. Choose a receiver or search by UTC. Select a row to center both raw traces on the same instant. Zoom from ±400 ms to ±10 ms to separate close arrivals. Each trace has its own amplitude scale.
3. Select a candidate and click **Check onset in suggestions** to return it to the dock. You can check one onset on each receiver. **Reject row** removes a suggestion for this scan. **Dismiss** closes the list without changing your review.
4. Preview a new excluded blow or update the selected blow. For an update, select the intended blow in **Paired review** before checking onsets. Changing the target clears your checks. Confirm the blow ID, receiver and time, then click **Apply** or **Cancel preview**. An update preserves the imported time. One arrival leaves a blow unmatched. Two arrivals require a new same-strike decision. Verify **Pair status…**, distances and fit inclusion separately.
5. Choose **Analyze… → Rescan last hammer window** to rerun the detector after inspecting a close-up. A new scan can bring back rejected suggestions. Changing the interval can change the background estimate and the samples available near each edge.

#### Which results should I review?

| Filter | What to look for |
| --- | --- |
| **Opposite-receiver support** | A default onset on the other receiver lies within 100 ms. Use this as a starting point when you have no saved marks. Check the other rows too. A nearby signal alone cannot confirm a shared strike. |
| **Missed marks** | The default detector has no onset assigned to this reference. Look for a nearby weak candidate, an alternative or several marks close together. |
| **Matches over 30 ms** | The detector found a nearby signal but chose a different time. Check whether the pick lands on the intended arrival. |
| **Unmatched onsets** | A default onset has no assigned mark. Check for unmarked activity and unrelated signals. Without reference marks, every default onset is unmatched. |
| **Weak candidates** | The trigger has lower contrast and a nearby default onset on the other receiver. Verify the waveform before using it. |
| **Suppressed alternatives** | The detector kept a higher-priority result within one second. Compare the discarded onset with the retained time. |

The [classical picker](https://github.com/sardorsob/Mora-Fluvial-Analysis/blob/6693c27b6a030e07ce996c784b253f12b4fc3a36/fluvial_seismology/scripts/processing/hammer_picker.py) supplies the default results. A trigger is the detector’s initial signal. An onset estimates when motion began. Edge, flat-reference and unresolved triggers have no selectable onset. Contrast measures amplitude relative to the local background. It does not estimate the probability of a strike.

**How marks are matched.** Each receiver is compared separately over the scan window. Each mark and default onset can appear in at most one match within ±100 ms. SeisSlate finds the most matches, then minimizes the sum of absolute timing differences. Positive offsets mean the onset came later than the reference. The reference is the current sample or the original UTC for an untouched import between samples. A cleared or masked pick is excluded. Filters, zoom and additional candidates leave the default assignments unchanged.

**How weak candidates are selected.** SeisSlate checks triggers with contrast from 10 up to, but excluding, the default threshold of 14. A candidate needs a default onset within 100 ms on the other receiver. Both must be at least three seconds inside the scan. The candidate must be more than one second from every default result on its receiver. The picker applies its spacing rule again to the remaining candidates. A scan shorter than six seconds cannot supply these candidates.

**Possible clipping.** A flat peak or trough with at least three identical nonzero samples can trigger a warning. Check the recording and acquisition settings. Quantization can also produce plateaus. The warning leaves the samples and picks unchanged.

Save the review to keep applied edits. The comparison list is temporary.

### Import existing marker text

Open both MiniSEED recordings and choose **Analyze…**. Pick the import option that matches how you saved the arrivals.

| What you have | What to choose |
| --- | --- |
| One Snuffler file with both receivers | **Import combined markers…**. Each point must name exactly one of the two trace IDs shown in the review. SeisSlate separates the points by trace ID and keeps the file order within each receiver. |
| One file per receiver | **Import marker text…**. Select Original first, then Calibration. Each file can contain Snuffler points or a list of timestamps, one per line. For plain timestamps, check the receiver assignment carefully because the file has no trace IDs. |

SeisSlate reads [Snuffler 0.2 and 0.3 point markers](https://pyrocko.org/docs/current/formats/snuffler_markers.html), including phase picks. The combined file chooser shows **All files** by default, so files without extensions are visible. Keep the source files. Phase labels, event links and uncertainty stay in them. The review records the generated CSV’s fingerprint and row numbers.

1. **Check the recordings.** Verify the channel IDs and confirm that times without an offset are UTC. Each receiver must have at least one input mark. When counts differ, SeisSlate keeps marks within the recordings’ shared time span and shows how many it omitted. Picks in gaps inside that span stay unresolved.
2. **Review the links.** With equal counts, confirm row order only if both receivers list the same strikes in the same order. With unequal retained counts, select one mark per receiver and choose **Link selected picks**. The signed lag is Original minus Calibration. If you have a defensible maximum absolute lag, enter it in milliseconds and choose **Propose links**. Each pick must have exactly one possible counterpart within that bound across the full retained lists. Use **Split selected link** to undo a link, then **Continue to save CSV…**. Linked pairs start as ambiguous with blank distances. Every unlinked mark stays in its own excluded row.
3. **Save the generated CSV** separately from the inputs. Inspect the marker overlays on the waveforms, then choose **Apply** to populate the table. To add geometry in bulk, cancel the preview, edit the generated CSV and import it into the fresh review.
4. **Choose Analyze… → Review next issue** to jump to a blow that needs attention. Verify a shared strike with **Pair status…**. For a pick between samples, mark a point on the receiver track and choose **Use point**. Inspect any proposed snap before accepting it. Enter both **Distances…** in metres. Apply each change.
5. **Choose Analyze… → Show paired review** to see the table and fit plot. The line requires at least two eligible pairs with distinct signed arrival time differences. A numerical fit alone does not establish field velocity.

### Import paired picks from a CSV

1. Open two distinct MiniSEED 2 recordings and choose the two receiver channels. Start with a fresh paired review.
2. Choose **File → Save picks template…**. The starter row contains the schema version, trace IDs, and fingerprints for the assigned receivers.
3. Add one row per blow. Keep the assigned receiver IDs and hashes. Enter pick times with an explicit UTC offset, distances in metres, pair status, and requested fit inclusion. Use `confirmed`, `ambiguous` or `unmatched` for pair status and `true` or `false` for inclusion. Give a reason for an unconfirmed or excluded row. A timing note is optional and must agree across rows.
4. Choose **Import picks CSV…** from **Analyze…** or **File**. Check the preview and its row details. Click **Apply** to keep the imported observations. A blank pick or a well-formed time that cannot be mapped to an exact recorded sample stays unresolved. Malformed or mismatched inputs are rejected before a preview is created.
5. Save the review. Reopening verifies the original waveform files. The saved import record includes the CSV filename, checksum, schema version and source row numbers. Undo returns a fresh paired review to its original empty state and Redo restores the import.

The reviewed fit uses eligible imported observations after Apply. The synthetic example’s reference curves are specific to its original observations.

### Save a review or export picks

Choose **Apply** before saving or exporting a change you intend to keep.

- **Save review…** makes a JSON session for **Open review…**. It stores receiver assignments, pick times and exact sample references, distances, pairing and inclusion decisions, masks, recorded pick evidence, and the undo and redo history. It records each source path, byte size and SHA-256 for verification. Keep the MiniSEED recordings with the session so SeisSlate can reload the waveform samples.
- **Export picks CSV…** makes a spreadsheet for the applied revision. Each row records a blow ID, imported and reviewed UTC times in integer nanoseconds, source and sample references where resolved, both distances, the signed lag, fit inclusion and fit results. Results that cannot be calculated are blank. Use **Export evidence CSV…** for reviewer notes, onset bounds and the evidence replay status for each receiver.

## Continuous Review

Use **File → Continuous Review…** to compare two equal-length windows on one channel. To follow a flood or a change in glacier noise, start with a window of interest and a quieter window from the same instrument. The comparison leaves the original files and the current pick review unchanged.

### Try a two-minute comparison

[Download the synthetic example](https://sardorsob.github.io/SeisSlate/assets/continuous-example.zip) or extract `docs/assets/continuous-example.zip` from your checkout. The [illustrated walkthrough](https://sardorsob.github.io/SeisSlate/continuous-review.html) shows the expected plots. The example uses invented stations and observations.

1. Choose **Open folder…** and select the extracted folder. Select `XX.R01..EHZ` on January 1, 2024. Load `stations.xml` with **StationXML…** and `observations.csv` with **Observations CSV…**.
2. Choose **Depth**. Compare 60 seconds starting at `2024-01-01T12:00:00Z` and `2024-01-01T12:01:00Z` over 2–20 Hz. Expect 59 frames per window, band powers of about 1,184.6 and 1,757.5 raw units squared, and a B/A ratio of 1.4837.
3. Select **Events** and click **Compare** again. The log gives one eligible detection in 30 live seconds for A and one in 60 live seconds for B. The two rates differ even though the counts match.
4. Return to **Depth** and click **Compare → Diagnostics… → Exclude bursts**. In A, preview seconds 38–42 with a reason and a quiet start of 10 seconds. Both alternatives retain 54 frames and 56 usable seconds. Expect 533.7 raw units squared after excluding the burst and 1,245.9 after excluding the quiet interval instead.

### Inspect the recording folder

**Open folder…** scans subfolders, reads MiniSEED 2 headers and fingerprints the files. It recognizes common MiniSEED extensions, extensionless files and daily SDS names ending in `.D.YYYY.DDD`. Review **Scan issues** before interpreting partial results. Hover over a recorded row to see its files.

Each row covers a UTC calendar day. **Recorded** counts each covered second once. **Overlap** is the portion with multiple records. **Gap** includes time before the first and after the last recording on that day. It can include time outside the deployment. Adjacent files on the same sample grid can span midnight. Select a recorded day and click **Intervals…** to see exact boundaries and files. Choose a gap, overlap or recording and click **Start A here** or **Start B here** to inspect it.

Load **StationXML…** to check channel identity, sampling rate, date coverage and response information. **Inventory only** means the local folder has no records for that channel. The station might have recorded elsewhere. **Missing epochs** means the metadata cannot establish when the instrument response applied.

### Compare two windows

Select a row, choose the sample rate if several are available, and set the A and B start times. Use ISO times such as `2021-07-27T23:59:30Z`. Each window includes its start and excludes its end. Choose a whole number of seconds from 2 to 86,400, with at most 2 million samples per window. The index requires whole nanoseconds per sample. Spectra require whole-number rates in Hz.

Click **Compare**. Use the plot toolbar to zoom, pan or return home. Zoom changes only the view. The two spectrograms share one color scale, recalculated for each comparison. White breaks indicate missing spectral support. Zero power uses the lowest color. Dashed lines mark your band. The displayed waveform retains the extrema of short sample groups at large scales.

- **RMS** uses the original samples, including the mean. The [single-channel RMS workflow](#single-channel-rms-review) subtracts the window mean and answers a different question.
- **Power** uses two-second frames with a one-second step. Each frame has its mean removed and a periodic Hann taper applied. SeisSlate averages one-sided power spectral densities in linear units and sums the positive bin centers inside the band, including both edges, times the 0.5 Hz spacing. The plot uses dB relative to one raw unit squared per Hz. Integrated power has units of raw amplitude squared.
- **Band power B/A** requires two positive powers, complete sample coverage, a clean scan and a shared response epoch. A gap, overlap, sample-grid conflict or rate change can withhold one measurement while leaving the other visible. The app neither removes instrument response nor estimates physical discharge or ice motion.

**Save…** records settings and source fingerprints in JSON. Reopen the same recording folder or grid and any StationXML and observations, then use **Restore…**. Keep the relative recording names and file contents unchanged. Reopen inputs after editing them on disk. **Export CSV…** writes a summary row per window, including any reason for withholding the ratio. Choose a new filename for each output.

### Add environmental observations

Use **Observations CSV…** to import UTF-8 text with a header. Each row needs an explicit UTC offset, series name, unit and method. This example includes a point observation, an interval total and a missing measurement.

```csv
utc,series,value,unit,method,end_utc
2021-07-28T12:00:03Z,Depth,0.58,m,Pressure transducer,
2021-07-28T12:00:00Z,Rain,0.6,mm,Gauge total,2021-07-28T12:05:00Z
2021-07-28T12:01:03Z,Depth,,m,Pressure transducer,
```

Omit `end_utc` for a file of points. An interval uses its recorded start and end. Keep one unit per series and one observation per series and start time. Choose a series, click **Compare** and open **Details…** to inspect the timestamps and methods. Double-click a row in **Details…** to mark its time or interval on the selected window’s plots. Missing values stay missing. The app aligns times as supplied without interpolating values or adjusting clock offsets.

### Count detections during known detector uptime

For an existing event catalogue, combine the detections and the run log in one observations CSV. Reserve the unit `detections` for this format. Begin the method with the exact channel ID, a space, then the detector name, version and station rule. Use consistent methods. The following rows are synthetic.

```csv
utc,series,value,unit,method,end_utc
2021-07-28T00:00:00Z,Test,0,detections,XX.B12..Z test-v1 single,2021-07-28T00:01:00Z
2021-07-28T00:00:15Z,Test,1,detections,XX.B12..Z test-v1 single,
2021-07-28T00:00:30Z,Test,,detections,XX.B12..Z test-v1 single,2021-07-28T00:01:00Z
```

An interval with value `0` declares that the detector ran and its catalogue is complete for that time. A point with value `1` marks a detection. A blank interval excludes time such as a known wind mask or outage. A point may share its start time with an interval. Never infer detector uptime from the mere presence of waveforms.

On a complete minute of samples, this example leaves one eligible detection in 30 live seconds. The rate scales that count to one hour. A detector that ran with no triggers can report zero. Missing run history, incompatible sample grids and zero usable time leave the rate blank. The calculation counts overlapping uptime only once and excludes missing or ambiguous samples. It describes the imported detector output. It cannot establish how many icequakes occurred. These checks used synthetic logs because the selected Hansbreen files lacked a verified catalogue and run history.

### Check what changes the result

Click **Compare**, then **Diagnostics…** on the plot toolbar. Each tab starts from the original comparison. Applied exclusions affect only the burst check. Use **Export table…** in each tab to keep its results, settings and source fingerprint. The main **Export CSV…** still describes the original A and B windows.

#### Exclude bursts

Choose A or B. Drag across the waveform or enter the start and end in seconds from the left edge. Give the interval a reason. Set **Quiet start** in a separate stretch you judge quiet. **Preview** compares the original, the marked exclusion and an alternative exclusion of the same length. The hatched span shows the quiet control. **Apply** keeps the mark. To add another, drag over a disjoint span in the same window. The control grows to match their combined length.

A two-second frame drops out if it overlaps an excluded interval. A frame ending exactly where the exclusion starts stays in the calculation. Neighboring frames overlap. Check **Unique s** and scroll right to see how much coverage each UTC hour lost. The raw control needs the same number of retained frames and usable seconds as the marked result. Equal coverage still cannot establish what caused the burst. On a published grid, the table reports the mean of the supplied dB values across selected bins and retained timestamps. Raw sample durations remain unknown.

Use **Undo** for the last applied change or **Restore all** to clear exclusions and switch windows. Close the dialog and choose **Save…** to keep applied marks, reasons and the control with the comparison. Previews stay temporary. Save before replacing any input file.

#### Compare local times

Set the first and last dates, local start time and zone. For example, use `Arctic/Longyearbyen` for the glacier check below. A fixed offset such as `+02:00` stays fixed through clock changes. Choose a neighboring channel at the same sample rate if available, then click **Compare dates**.

Each row covers the selected elapsed duration. A skipped clock time has no UTC start. A repeated time gets two rows but counts as one date. Check **Common frames** before comparing channels. Each peak uses its own available frames. The app identifies the strongest mean spectral density bin on raw recordings or the strongest median dB bin on published grids. Scroll right for exact UTC limits, quality notes and observations. A daily pattern alone cannot identify a source. The check accepts up to 31 dates and 10 million raw samples in total.

#### Test detection

Select **Run paired injections** to test a fixed trigger on copies of the unfiltered samples. In each distinct two-second block, the first second supplies a mean and standard deviation. The trigger looks for a departure of at least five standard deviations during the second half. A sham runs that same check on the untouched block.

Read **Gains** against **Sham negatives**. A block that already triggered gets no credit for a new detection. Compare the impulse and triangular pulse at the same peak amplitude. The three amplitudes are two, four and eight times the median reference standard deviation. The same blocks appear in each condition, so adding rows across conditions would count time repeatedly. This test measures sensitivity to those pulses. Measuring missed natural events, false alarms or reviewer workload requires independent labels or review records.

#### Inspect models and stacks

Choose the window and **model** or **stack**. Click **Save example…** for a UTF-8 CSV with that window’s identifiers and illustrative values. Replace the examples with your own rows, keep the header and use **Load CSV…**. Keep the input file alongside your export so you can repeat the check.

- **Model** compares at least two predictions over the same bins and at least two bands. Keep the observed values, method and units. For each model name, supply one predicted dB value per frequency in Hz and use consistent band labels. Observed dB comes from the linear mean across frames. The table reports root mean square error in dB before and after omitting each band.
- **Stack** takes at least two named correlation curves for one ordered channel pair and method. Enter the partner, method, member name, lag in seconds and coefficient. Give each member the same positive and negative lag pairs. Omit zero and keep every lag shorter than the window. The score averages the positive-lag coefficient minus its negative-lag counterpart over lag pairs and members, with equal weights. Verify orientation and processing against your own records.

**Change** subtracts the full score from the score after omission. A sign reversal means one member can change the direction of the contrast. These are sensitivity checks on supplied results. They cannot establish calibration, fit a physical model or estimate velocity.

### Repeat the field checks

The checks below use public files that you supply locally. Run the commands from the repository root with the desktop environment active. Use a new output path when generating a CSV.

**Hansbreen.** From [Gajek, Harcourt and Pearce’s 2021 on-ice dataset](https://doi.org/10.5281/zenodo.17093616), place `inventory_hans_2021.xml` and these three members of `mseed.zip` in `data/continuous/hansbreen`. Keep their basenames and append `.mseed` for the reference tool.

- `XX.B11..Z.D.2021.208`
- `XX.B11..Z.D.2021.209`
- `XX.B12..Z.D.2021.209`

```sh
python tools/compare_continuous.py --hansbreen data/continuous/hansbreen
```

For B11, compare 60 seconds starting at `2021-07-27T23:59:30Z` and `2021-07-28T12:00:00Z` in the 2–20 Hz band. For B12 use midnight and noon on July 28. Each daily file contained 21,600,000 samples at 250 Hz. The provided XML lacked epoch dates, so the app withheld both ratios.

In the macOS offscreen Qt check, all 60,000 selected samples matched ObsPy and the raw data behind Snuffler before its display processing. Across 236 frames, the largest absolute difference from SciPy’s spectral density was below 5.43 × 10⁻²⁰ raw units squared per Hz. This checks the selected samples and calculation. It does not measure analyst speed or validate the instrument calibration.

**Nahal Eshtemoa.** Extract the two text tables from [Dietze and colleagues’ supplement](https://osf.io/fc3xp/) into `data/continuous/eshtemoa`. Run the converter and reference check.

```sh
python tools/compare_continuous.py --eshtemoa data/continuous/eshtemoa --write-observations observations.csv
```

Choose **Published grid…** and open `spectrogram_nahal_eshtemoa_2016-02-22.txt`. This tab-separated format has evenly spaced Unix seconds on the first line and a frequency in Hz followed by dB values on each subsequent line. Add `observations.csv`, select **Depth** or **Bedload**, and compare 3,600 seconds from `2016-02-22T05:35:00Z` and `2016-02-22T08:35:00Z`.

All 500 × 2,164 spectral cells and 5,110 observations matched the supplied tables. Each selected hour has 360 spectral timestamps and 60 readings per series. The gauge table lacks time-zone labels. The converter uses the [study’s UTC convention](https://eartharxiv.org/repository/view/764/) and preserves the readings at 46 seconds past the minute. The relative clock offset remains unknown. The supplement supplied a published spectrogram, so this test covers import and time alignment only. Raw waveform and band-power checks remain open for this river.

#### Repeat the four diagnostics

After preparing both datasets and the observation file above, run this command from the repository root.

```sh
python tools/check_continuous_diagnostics.py --hansbreen data/continuous/hansbreen --grid data/continuous/eshtemoa/spectrogram_nahal_eshtemoa_2016-02-22.txt --tracks observations.csv
```

The script checks the 2–20 Hz results against separate calculations and prints JSON. For the Hansbreen B11 minute across midnight, excluding seconds 38–42 around a visible burst reduced power by 91%. Excluding seconds 10–14 instead raised it by 9%. Both retained 54 frames spanning 56 usable seconds. These intervals were selected for illustration. The missing response dates limit comparison of raw amplitudes.

At 14:00 local time on July 27 and 28, B11 peaked at 16 and 17.5 Hz. The B12 files supplied overlapping data only on July 28. Of 60 unchanged two-second blocks across A and B, 17 already triggered. At four times the median reference standard deviation, impulses triggered 9 of the remaining 43 blocks and triangles triggered 23.

For the stack check, the script derives three 20-second correlations from the two stations at noon UTC on July 28. Removing the first member changed the mean lag contrast from −0.02979 to +0.01625. The river check adds known errors to the published spectrum to test band omission. Both controls are constructed for this check. The files used here contain no fitted alternatives or published stacks.

## Single-channel RMS review

1. Select **File → Open single channel…** and open [the integer reference recording](../fixtures/rms-comparison/integer.mseed). Choose a recorded channel if the file contains more than one.
2. In **Event / Background**, enter event indices `[0, 2)` and background indices `[2, 4)` in the first segment. The stop index is exclusive. You can also double-click the navigation track, drag an interval, and use **Use waveform interval for E** or **Use waveform interval for B**. Read the preview to confirm any snap to the sample grid.
3. Set **Accepted**, enter a reviewer and reason, then select **Preview windows**. Check the exact sample indices and UTC endpoints, two samples per window, RMS values of `2` and `1`, and a contrast of `2`. The fixture has unknown raw units. **Apply** records the decision and calculation. **Cancel preview** leaves the applied result in place.
4. Choose unequal lengths and check that the contrast is unavailable. Cancel. Mark an interval that intersects an applied window, enter a reason, and apply a mask. Check that the previous acceptance no longer applies and the affected result is unavailable. Undo, redo, then save and reopen the review. Use **File → Export RMS review CSV…** to inspect the applied review and replay.

The result is a dimensionless ratio of separately demeaned RMS values over two equal-length, complete windows on one channel. The selected event window can contain background noise. Acquisition epoch and raw units appear independently from the analyst’s review decision and numerical replay.

## Independent RMS reference

Install the desktop extra. Create the ignored `outputs` directory if needed and choose a new output directory for each run.

```sh
python -B tools/compare_measurements.py fixtures/rms-comparison/manifest.json --output-dir outputs/rms-reference
```

The reference reads MiniSEED with Pyrocko and checks the source and sample fingerprints, channel and grid. This reference profile accepts integral sample rates in Hz and retains exact rational sample periods, including at 3 Hz. It computes demeaned population RMS and the event/background ratio independently of the app. Read `sample-manifest.json` for the checked sample support and `reference.csv` for numerical and unavailable outcomes. A manifest case without an expected result produces an unassessed reference. A numerical tolerance in the report checks the implementation. Scientific uncertainty remains separate.

To compare a saved Snuffler marker file, use the named, channel-bound E and B intervals from the included example. Add `--confirm-grid-intent` when both marker intervals were intended to follow exact sample boundaries. Successful matches require unambiguous precision, consistent durations, supported marker fields and exact sample support.

```sh
python -B tools/compare_measurements.py fixtures/rms-comparison/manifest.json --case rational-three-hz --markers fixtures/rms-comparison/snuffler.markers --confirm-grid-intent --output-dir outputs/rms-marker-reference
```

## Relocate a review

Arrange the saved review and its recordings under a common folder. Keep their relative layout, and save a new copy of the session after relinking any recordings that moved. If a retained log is appropriate to share, place it in the same folder tree and identify it explicitly with `--log`. The log has to match a fingerprint already recorded in the review.

```sh
python -m seisslate.handoff create share/handoff.json share/reviews/review.json
python -m seisslate.handoff verify share/handoff.json
```

The manifest lists the session, source recordings, and any supplied logs with relative paths and SHA-256 fingerprints. Move or copy the selected folder to a new location. Run `verify` in a fresh process against the moved manifest, then open the saved review and compare its applied CSV with the original. Missing or changed files produce an error. A verified log fingerprint establishes that the retained bytes match. Its scientific interpretation and the current RMS epoch and units qualification remain separate checks.

## Measure pilot performance

From a Git checkout that contains commit `0f76033`, use the same installed desktop environment as the pilot check. Create the ignored `outputs` directory if needed, then choose a new run directory.

```sh
python -B tools/benchmark_review.py --output-dir outputs/review-benchmark
```

The benchmark records a fresh-process observation and 20 warm observations per measured operation. The workloads include the hammer fixture, one and 24 hours of synthetic waveform data, two one-million-sample windows, and a 1,000-revision review. The current report records the host and Qt backend, dataset preparation, individual timings, process peak memory, session sizes, failures, and a comparison against the pre-RMS hammer workbench. Report results from a native Windows host, Windows emulation, and macOS offscreen as distinct measurements.

## Build a local macOS app

From the checkout on Apple Silicon with Python 3.13, create a separate build environment and run the pinned bundle recipe.

```sh
python3.13 -m venv build/macos/venv
build/macos/venv/bin/python -m pip install --only-binary=:all: -r tools/macos-build-requirements.txt
build/macos/venv/bin/python -m pip install --no-build-isolation --no-deps .
build/macos/venv/bin/python -m PyInstaller --noconfirm --workpath build/macos/work --distpath dist tools/macos_app.spec
```

Open `dist/SeisSlate.app` from Finder. The bundle includes the synthetic example and its expected source checksums. Try **Synthetic example**, confirm that the waveforms, table, and fit load, then save and reopen a review. Repeat after copying the app to a folder outside the checkout. Build and use this bundle locally. Downloadable distribution has a separate signing and verification process. [Apple distribution guidance](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution)

## Build a portable Windows app

Use Git and x64 Python 3.13 on Windows. Run these commands in PowerShell from the SeisSlate checkout.

```powershell
py -3.13 -m venv build\windows\venv
$python = '.\build\windows\venv\Scripts\python.exe'
& $python -m pip install --only-binary=:all: -r tools/windows-build-requirements.txt
& $python -m pip install --no-build-isolation -c tools/windows-build-requirements.txt ".[desktop,hammer]"
& $python -m pip check
& $python -m PyInstaller --noconfirm --workpath build/windows/work --distpath dist tools/windows_app.spec
```

Double-click `dist\SeisSlate\SeisSlate.exe`. Keep the entire folder together when moving it. The app includes the detector and runs without a separate Python installation.

The **Windows desktop build** workflow launches the executable from a different folder, checks that it opens and closes, then drives **Analyze…** using synthetic MiniSEED recordings. The **windows-analyze-report** artifact contains the results. A successful build also provides the **SeisSlate-Windows-x64** ZIP. To repeat the packaged analysis check locally, run the following commands.

```powershell
$report = Join-Path $env:TEMP ('seisslate-analyze-' + [guid]::NewGuid() + '.json')
$check = Start-Process .\dist\SeisSlate\SeisSlate.exe -ArgumentList "--smoke-analyze `"$report`"" -Wait -PassThru
Get-Content -LiteralPath $report
$check.ExitCode
```

Expect exit code `0`, a `passed` result, the `windows` Qt backend, `continuous_diagnostics` set to `passed`, and hammer onsets at sample 2600 on Original and 2507 on Calibration. Those indices belong to different recording start times. They check the software on known inputs. Field accuracy requires a separate comparison with reviewed recordings.

The [Windows x64 run](https://github.com/sardorsob/SeisSlate/actions/runs/51687873141) checked that the packaged app opened and closed normally. Its synthetic comparison applied an exclusion, checked a local date, ran paired injections and displayed a stack example. The separate Windows test suite also checked model imports. The [public glacier and river checks](#repeat-the-field-checks) ran locally on macOS.

## Windows workstation

Install the [desktop pilot](../README.md#install-the-desktop-pilot) from the checkout. Use x64 CPython 3.13. If the guest is Windows 11 Arm, select the x64 Python installer and check that the environment reports `win-amd64`. This exercises the packaged x64 dependencies through Windows emulation. Record VM results separately from results on the intended workstation. [Windows on Arm emulation](https://learn.microsoft.com/en-us/windows/arm/apps-on-arm-x86-emulation) · [Pyrocko release wheels](https://pypi.org/project/pyrocko/2026.11.5/#files)

```powershell
& .\.venv\Scripts\python.exe -c "import sysconfig; print(sysconfig.get_platform())"
& .\.venv\Scripts\python.exe -B tools\check_pilot.py
```

The runner checks the synthetic fixture, the application tests including Qt interactions, and the Snuffler sample-nudge probe. Use the default Qt backend on Windows. The runner reports the actual backend, so you can label a headless run correctly. It uses temporary Pyrocko and Matplotlib settings. Snuffler still uses its standard user plugin directory. Record the runner output, then open `.venv\Scripts\seisslate.exe` from File Explorer and complete the [synthetic review](#synthetic-review).

Run the synthetic review on the intended Windows workstation. Record the installation method, whether administrator rights were needed during setup, and how the analyst launched the workbench from the desktop. Check native file dialogs, resize and 100% and 150% scaling. Repeat the save and reopen in a folder whose name contains spaces and non-ASCII characters. For a recovery check, work on a disposable copy and verify that a failed save leaves a complete readable review. Record the time from applying an edit to seeing the consistent waveform, table and fit. Include the data size and machine details with latency results.

### Snuffler interaction probe

From the checkout on Windows x64, set up the isolated probe with Python 3.13.

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --only-binary=:all: "pyrocko==2026.11.5" "PyQt5==5.15.11"
& .\.venv\Scripts\python.exe -B tools\snuffler_probe.py --check
```

Run again without `--check` to exercise the visible window. Select B01's earlier Original pick at 00:00:00.360 UTC in the Markers table. Click **Nudge +1 sample** and verify that the pick moves to 00:00:00.361 UTC and the calibration marker stays at 00:00:00.400 UTC. Snuffler may create its standard user plugin directory at first launch. Pyrocko provides a wheel for Windows x64 and CPython 3.13. [Pyrocko 2026.11.5 files](https://pypi.org/project/pyrocko/2026.11.5/#files)

The automated interaction passed on Apple Silicon macOS with offscreen Qt. The native Windows run is pending.

## Independent analyst and field cases

Have a second analyst repeat the synthetic review without the developer operating the interface. Ask the analyst to explain the changed and unchanged observations and reopen the saved review independently. Compare completion time and errors with the existing viewer and notebook workflow using the same set of review decisions.

Only use approved field recordings. Record the embedded channel IDs, receiver roles, clock-alignment evidence, geometry sources and units, and the evidence that each pair is from the same blow. Include one clear group and one ambiguous case. Record numerical reproduction, Windows usability, and the basis for any field interpretation as separate outcomes.

## Check a paper result against its inputs

Open the [example worksheet](../fixtures/paper-review.csv) in a spreadsheet or text editor. Use one row per check. Record the paper and figure or table, the input locator and SHA-256, the channel and exact sample or time interval, the method and units, the reference and its provenance, the observed result, and the first unresolved dependency. When the row refers to an applied SeisSlate result, record the session file digest and revision ID together. A revision number can recur in another session. Record a numerical tolerance only for comparable values and write down how it was chosen.

These worked examples exercise different steps in a paper. They can be used for practice before a comparison with an independent analyst.

| Example | Check | Result and scope |
| --- | --- | --- |
| **Hengill**, Figure 3 and Table 4 | Request network `2C`, station `BIT06`, and `2019-01-01T21:41:14Z` through `21:41:34Z` from ETH DataSelect. Select `2C.BIT06..HHZ`. The returned file may contain samples outside the query bounds because MiniSEED uses records. Check the decoded grid before selecting an interval. | The verified HHZ component starts at `21:41:13.395Z`, at 200 Hz, with 4,148 samples. To practice raw recomputation, use `[21:41:19Z, 21:41:24Z)` and `[21:41:25Z, 21:41:30Z)`, or sample indices `[1121, 2121)` and `[2321, 3321)` on this file. The worked example gives a demeaned RMS contrast of approximately `0.9601152792032215` from analyst-selected raw windows. The paper illustrates a separate 2–50 Hz filtering comparison. [Article](https://doi.org/10.1038/s41597-022-01339-w) · [Network](https://doi.org/10.12686/sed/networks/2c) · [ETH DataSelect](https://eida.ethz.ch/fdsnws/dataselect/1/) |
| **Global quieting**, Figure 2 and Figure S1 companion notebook | Use `PaperZero_RMS/BE.UCC..HHZ.csv`, the `4.0-14.0` column, and the Brussels time zone in `Supplementary Files/Table S1 - Lockdown stations.csv`. Check the daily median on March 29, 2020, before the notebook's normalization and clipping. | The local-day bin contains 92 observations and has a median of `6.109579592165e-10` in the CSV's input units. Grouping by UTC day instead gives 96 observations and a median of `6.033481540705e-10`. This checks one step using supplied derived data. [Paper](https://doi.org/10.1126/science.abd2438) · [Companion files](https://github.com/ThomasLecocq/2020_Science_GlobalQuieting) |

For a new review, keep the author’s reference, the result of a fresh raw calculation, and the scientific interpretation in separate fields. If an input is unavailable, an instrument response is unverified, or a paper omits a setting needed for comparison, record that condition in the worksheet. A fresh analyst can then resume at the missing step. Use separate held-out cases to evaluate whether linking the worksheet to the waveform helps an analyst find the issue faster.

## Review signal boundaries at Ellsworth Glacier

The landslide exercise reviews the observable start and end of a signal on one channel in one frequency band. The 2022 Ellsworth Glacier event comes from the USGS authors’ software example. Its reference table contains manual annotations for 1–5 Hz and 20–100 s. The event spans shown in the paper and example help locate data. Each annotation belongs to its station and band. A missing row does not establish observation, coverage, or absence of a signal. [USGS software release](https://doi.org/10.5066/P13NSNIZ) · [Companion data catalog](https://doi.org/10.5066/P13FCYQO)

### Prepare the waveform sources

The [Ellsworth case manifest](../fixtures/ellsworth-landslide.json) records three waveform checksums, the source queries, and the inspected channel epochs. Download the three MiniSEED files from their DataSelect URLs in the manifest and save them under `data/ellsworth/` with the listed names. The waveform files and generated review packets live in local ignored folders. The original downloads are single 50 Hz traces with at least 613 seconds beyond either end of the review interval. The exercise withholds `AK.Q23K..BHZ` as an explicit unavailable-data control. Its archived waveform exists, so the omitted trace does not say anything about whether the event was observed there. [Alaska Geophysical Network](https://doi.org/10.7914/SN/AK) · [EarthScope DataSelect](https://service.earthscope.org/fdsnws/dataselect/1/)

A coordinator can download the [pinned author CSV](https://code.usgs.gov/api/v4/projects/18158/repository/files/EXAMPLE.csv/raw?ref=400ff9d6c9ac94363b3be1412c6d2fd6f210d8ed) and retain it separately until review is complete. The author CSV checksum in the case manifest matches the software release at tag `1.0.0`. This case uses the software example. The separate global ScienceBase attachment could not be retrieved for this run.

### Run both review paths

From the checkout, use the installed desktop environment and an existing `outputs` directory. Preparation writes a new packet with checksummed copies of the original files, a blank review table, and MiniSEED traces for stock Snuffler. Both paths use the same 450-second review interval.

```sh
python -m tools.landslide_pilot prepare fixtures/ellsworth-landslide.json outputs/ellsworth-pack
python -m tools.landslide_pilot worksheet outputs/ellsworth-pack outputs/ellsworth-worksheet.json
python -m tools.landslide_pilot snuffle outputs/ellsworth-pack outputs/ellsworth-review.markers
```

In the worksheet, select a channel and band, choose Onset or End, and click in the corresponding waveform to preview a pick. Use **−1 sample** or **+1 sample** to refine the preview, then enter a reason and choose **Apply**. For an unresolved boundary, choose its review status and give a reason. Use **Undo** to recover the earlier applied decision and save the result.

For the comparator, copy `outputs/ellsworth-pack/review.csv` to `outputs/ellsworth-table.csv`. In Snuffler, double-click the named band trace to enter picking mode and place a plain point marker. Select the marker and press **1** for onset or **2** for end. Use one marker for each `identifiable` boundary. Leave markers off unresolved boundaries and record their choices and reasons in the table. Keep the prepared `unavailable` and `insufficient_support` states. Keep the supplied waveform processing settings. Close Snuffler to export its markers, then score the completed table with the reference calculation. [Snuffler picking controls](https://pyrocko.org/docs/current/apps/snuffler/manual.html#keystrokes)

```sh
python -m tools.landslide_pilot score outputs/ellsworth-pack outputs/ellsworth-table.csv outputs/ellsworth-review.markers outputs/ellsworth-baseline.json
python -m tools.landslide_pilot reopen outputs/ellsworth-pack outputs/ellsworth-baseline.json
python -m tools.landslide_pilot reopen outputs/ellsworth-pack outputs/ellsworth-worksheet.json
```

Supply the held-back CSV only after saving each reviewer’s first pass. The reveal records the original author values separately, including their timestamp precision.

```sh
python -m tools.landslide_pilot reveal outputs/ellsworth-pack outputs/ellsworth-worksheet.json data/ellsworth/EXAMPLE.csv outputs/ellsworth-author-reference.json
```

The pilot filters original recording units with a four-corner ObsPy Butterworth bandpass, forward and backward with zero initial states. It applies no response correction, taper or extra padding. The support rule withholds the first and last 2 seconds of each uninterrupted filter input for the high-frequency band and 200 seconds for the long-period band. Those guards define where a pick is eligible. The filtered samples still depend on the entire uninterrupted input. The packet records the filter, source and output fingerprints and the versions used for exact replay.

### Compare with Snuffler and ObsPy

Give both paths the same raw sources, analysis span, processed waveform samples and status choices. Start each independent reviewer with a fresh worksheet and keep their first saved files for comparison. Keep the authors’ annotations outside the first-pass packet. Use different matched cases and balance which interface each analyst uses first. Give both paths equivalent instructions, practice, and a prepared handoff workflow.

1. Identify a clear signal and mark each visible boundary. Review another row where one boundary is uncertain. Preserve the visible boundary and give a reason for the other decision. Exercise a gap or unsupported edge as a separate control.
2. Change an applied boundary, verify the change in the observed duration and save the reviewed state. Have a second analyst reopen the result and recover the channel and band, original sample indices, review reasons and measurement eligibility. Reveal the authors’ annotations afterward. Record differences in picks separately from failures to recover the measurements.
3. Time preparation, review, correction and independent reopening. Count all assigned cases, critical errors, false-ready outcomes, missed eligible results and timeouts. One case can demonstrate feasibility. Use fresh, counterbalanced cases before estimating a repeatable time benefit. The exploratory target is at least 20% lower median within-reviewer total time with no increase in consequential errors. A go decision requires zero critical channel, band, sample, duration, review state or provenance errors.

Use the worksheet duration only when two ordered boundaries have support in the same uninterrupted processed segment. A conclusion of no identifiable signal requires complete eligible support through the requested review interval. An unresolved boundary leaves duration unavailable. The exercise measures the visible signal at that channel and band. The USGS study uses high-frequency duration and long-period maximum amplitude as different features. Technical replay does not reproduce the authors’ processing or measure source duration, volume, or detection accuracy. [Author picking and processing example](https://code.usgs.gov/ghsc/lhp/reference/landslide-volume-estimation/-/tree/1.0.0)

### Ellsworth technical result

In a scripted comparison on macOS with offscreen Qt, stock Snuffler loaded nine traces from the three channels. Pyrocko read back the same samples supplied to the worksheet for all six filtered traces. The two review paths agreed on all eight channel-and-band rows, including two unavailable rows and two one-sided decisions. Moving a scripted onset forward by one sample at 50 Hz shortened its interval by 0.02 s. Both reviews reopened from the relocated packet and the original waveform fingerprints still matched. The results establish technical agreement for the scripted decisions. The independent analyst comparison and native Windows exercise remain pending.
