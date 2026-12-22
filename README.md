# Lateral Flow Reader

Quantitative reader for lateral flow tests (hCG pregnancy tests and
similar cassettes), built on a Raspberry Pi with Picamera2 and OpenCV.

Rather than just calling a test positive or negative, it watches the cassette
for the whole development period and measures how the test line *develops*.

## What it measures

| | |
|---|---|
| **Time to positivity** | when the test line first became reliably visible |
| **Band density** | how much dye ended up on the test line, as a viral load proxy |
| **Rate of change** | how fast the line darkened, from first detection to plateau |

Density is reported as integrated band area in raw LAB `a*` units, and as a
**T/C area ratio** — normalising the test line by the control absorbs
run-to-run variation in sample volume and flow rate, so that ratio is the
figure to compare between cassettes.

## How it works

```
camera frame
  -> locate the results window
       calibrated fixed rig:  warp the marked window quad          (default)
       or full-cassette:      Canny + largest convex quad -> warp
  -> slice the strip ROI (fixed fractions of the warped window)
  -> LAB a* channel, Gaussian background subtraction, vertical median
     -> 1-D redness profile
  -> peak detection, band-width filtering, T/C assignment by expected position
  -> SNR gating, then temporal voting across frames
```

There are two ways to locate the strip, and they feed identical downstream
analysis:

- **Fixed rig (recommended):** calibrate the results window once (see below).
  Every frame warps that fixed region — no per-frame detection, so it works
  even when most of the cassette is out of frame, and there is no detection
  jitter in the measurement.
- **Full-cassette detection:** used when there is no calibration. Finds the
  whole cassette as a convex quad, which requires the entire cassette in frame
  against a contrasting background.

Working in a canonical warped space means every region of interest is a
fraction rather than a pixel count.

Two properties are load-bearing and worth knowing before changing anything:

- **Detection and density use different profiles.** Detection runs on a
  noise-normalised profile, where SNR thresholds are meaningful. Density is
  measured on the raw `a*` profile, because the normalising divisor grows
  with the band itself and compresses the dose response. Storing the scale
  factor keeps both recoverable from one recording.
- **Rendering never touches measured data.** `strip.analyze()` returns
  measurements; `viz.render()` draws on copies. Overlays previously bled into
  the pixels being measured and inflated SNR by roughly 45%.

## Layout

| file | role |
|---|---|
| `main.py` | preview, inline calibration, capture loop, run lifecycle |
| `camera.py` | camera setup: exposure/white-balance/focus locking, flicker avoidance |
| `flicker_diag.py` | on the Pi: measures flicker across exposure times and names the cause |
| `strip.py` | cassette geometry and all signal analysis (no camera, no display) |
| `viz.py` | display overlays (draws only on copies) |
| `recorder.py` | per-run capture of profiles and decimated frames |
| `analysis.py` | offline analysis of a recorded run |
| `plot.py` | plot a run's kinetics (matplotlib PNG) |
| `plot_svg.py` | same plot as SVG, standard library only |
| `calibration.py` | load/save calibration and learn band positions |
| `tests/` | pytest suite, runs on a workstation |

`strip.py`, `viz.py`, `recorder.py`, `analysis.py` and `calibration.py` import
nothing Pi-specific, so everything except the capture loop can be developed and
tested on a laptop.

## Install

On Raspberry Pi OS, **picamera2 comes from apt, not pip** — it needs libcamera
bindings pip cannot supply. It is preinstalled on Bookworm; otherwise:

```sh
sudo apt install -y python3-picamera2
```

Then the rest:

```sh
pip install -r requirements.txt
```

If you prefer a virtualenv, create it with `--system-site-packages` or the
apt-installed picamera2 will not be visible inside it:

```sh
python3 -m venv --system-site-packages .venv
```

## Running a test

Everything is one command — calibration, preview, and the run:

```sh
python3 main.py
```

It opens in a **live preview** (not recording), showing the bands overlaid on
the camera view:

- **`g`** — start the 5-minute recording run. Press it the moment you apply
  the sample, so time-to-positivity is measured from the true start.
- **`c`** — calibrate (see below). Only needed at first setup or if the rig moves.
- **`a`** — refocus on the results window and re-lock exposure and white
  balance. Press it after placing a new cassette, before `g`.
- **`[` / `]`** — nudge focus farther / nearer by hand if the sweep picks
  the wrong spot. The lens position is printed in the terminal.
- **`q`** — quit without recording.

At startup (and on `a`) the camera **locks** focus, exposure and white
balance, using the area around the calibrated results window. Left on
automatic, they keep adjusting during a run and shift the measured `a*` with
no change on the strip.

- **Focus:** the lens sweeps its range and parks where the cassette is
  sharpest, measured on the frames themselves.
- **Exposure:** auto exposure settles for a couple of seconds, then the
  exposure is snapped to whole periods of the mains lighting flicker
  (`MAINS_HZ` in `camera.py`: 60 in North America, 50 elsewhere), so flicker
  averages out within each frame.
- **White balance:** the colour gains are set so the white cassette comes out
  neutral, rather than trusting auto white balance.

The terminal prints the focus position, exposure, colour gains and a measured
frame-to-frame flicker percentage (under 1% is good).

A run stops automatically after `RUN_DURATION_S` (5 minutes, the read time pregnancy tests are designed for) so runs are
comparable and the plateau is well defined; `q` during a run stops it early.

### Calibration (one time per rig)

Calibration is a **setup step, not per-test** — once the camera and cassette
position are fixed, the saved calibration is reused for every test of that
cassette design. Press `c` in the preview with a reference cassette showing
**both** lines (a used positive works well), then click the four corners of the
results window — the bright membrane rectangle containing the C and T lines.

The tool finds the two band positions from the cassette itself and labels them
from the control side, so **either cassette orientation works** (C-left/T-right
or the reverse) with no hand-tuned constants. Press `f` to flip which side is
the control if the labels land wrong; a preview shows the strip and profile with
the bands marked and reports the control SNR. Press `s` to save, `q` to cancel.

This writes `calibration.json` (rig-specific, git-ignored): the window corners
plus the learned control and test positions, loaded automatically on the next
run. With no calibration, `g` records using full-cassette detection instead
(needs the whole cassette in frame).

Each run writes to its own timestamped directory — restarting the reader never
overwrites previous data:

```
runs/20260722-113353/
    signal_log.csv    per-frame measurements
    profiles.npz      per-frame 1-D profiles and band readings
    frames/           warped cassette images, every 2 s
```

## Analysing a run

```sh
python3 analysis.py                        # newest run under runs/
python3 analysis.py runs/20260722-113353
python3 analysis.py --test-snr 8 --json
```

```
Time to positivity
  onset      180.0 s
  confirmed  180.6 s  (7 of 10 frames)

Band density (raw a* units, plateau = median of run tail)
  T area          200.00 a*.px
  T peak          17.39 a*
  T/C area ratio  1.0000   <- compare across runs

Rate of change (onset -> plateau)
  interval        180.0 -> 582.5 s  (402.5 s)
  T area rate     0.4762 a*.px/s   (linear fit R^2 1.000)
  endpoint rate   0.4747 a*.px/s
  T/C ratio rate  0.002381 /s   (R^2 1.000)
```

Detection is re-derived from the stored SNRs rather than the recorded verdict,
so `--test-snr` and `--control-snr` re-score a finished run at new thresholds.
A cassette is one-shot, so tuning happens against recordings, not fresh tests.

Two reported figures are worth reading carefully. `onset` is back-dated to the
first detection in the window that satisfied the vote threshold, since the
latch necessarily fires later than the line appears — `confirmed` is when it
latched. And the rate comes with an R²: a low value means a single slope is a
poor description of the rise, which is normal for a saturating curve.

### Plotting a run

```sh
python3 plot.py                        # newest run -> writes plot.png into it
python3 plot.py runs/20260812-113353
python3 plot.py --show                 # open a window too
python3 plot.py --test-snr 8           # re-score threshold before plotting
```

Two stacked panels over a shared time axis: **band density** (test and control
in a* area) with time-to-positivity and plateau marked and the fitted rate
annotated, and **detection SNR** with the threshold lines. Needs matplotlib
(`pip install -r requirements-dev.txt`); it saves a PNG so it works headless
over SSH, and can run off-Pi on a copied run directory.

For a Pi with no room to install matplotlib, `plot_svg.py` produces the same
two panels as an SVG using only the standard library — nothing to install.
Open the resulting `plot.svg` in a browser.

```sh
python3 plot_svg.py            # newest run -> plot.svg in it
```

## Validity

A test line is only reported when the control line is also present, and a band
at the test position is never accepted as the control. A cassette whose
control never developed is reported as **invalid** rather than as a negative —
failing toward "unreadable" instead of toward a false negative.

## Tuning

Detection constants live at the top of `strip.py`:

| constant | meaning |
|---|---|
| `EXPECTED_T_FRAC`, `EXPECTED_C_FRAC` | where the bands sit along the strip |
| `SEARCH_RADIUS_FRAC` | how far from there to look |
| `MIN_BAND_WIDTH`, `MAX_BAND_WIDTH` | plausible band widths, in profile samples |
| `TEST_SNR_THRESHOLD`, `CONTROL_SNR_THRESHOLD` | detection thresholds |
| `STABILITY_WINDOW`, `STABILITY_VOTES` | how many frames a detection must hold for |

Geometry (`WINDOW_*`, `STRIP_*`) is expressed as fractions of the canonical
warp and will need adjusting for a cassette of a different shape.

## Tests

```sh
pip install -r requirements-dev.txt
pytest
```

The suite stubs picamera2 and libcamera, so it needs no Pi and no display. It
works on synthetic cassettes whose kinetics are known by construction, which
is how the analysis figures are checked against ground truth.

## Status

Validated end-to-end against synthetic data. Detection thresholds still need
calibrating against real cassettes — record a run, then sweep thresholds
offline with `analysis.py --test-snr`.

The fixed-rig calibration path holds the strip location constant, which removes
the per-frame ROI jitter that the full-cassette detection path would otherwise
introduce into the rate-of-change measurement.
