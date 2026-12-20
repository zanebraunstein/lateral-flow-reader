"""
Flicker diagnostic. Run on the Pi with the cassette and light in place:

    python3 flicker_diag.py

It locks the camera exactly as main.py does, then records frames at a range
of exposure times and reports, for each:

  flicker   frame-to-frame change in brightness (what makes the image pulse)
  drift     slow change across the whole capture
  banding   horizontal bands moving through the image (rolling shutter)

A light that flickers at a fixed rate stops flickering at exposures that are
whole multiples of its period, so the pattern across exposures says where
the flicker comes from. It also checks that no camera setting is still
changing on its own, and writes flicker_diag.png: a picture of any moving
bands over time.
"""

import cv2 as cv
import numpy as np

import calibration as calib
import camera


FRAMES_PER_TEST = 60

# Frame duration during the exposure sweep: 20 fps, long enough for 40 ms.
SWEEP_FRAME_US = 50000

# Multiples of 1/120 s (60 Hz mains), of 1/100 s (50 Hz), and neither.
SWEEP_US = [
    5000,
    8333, 16667, 25000, 33333,
    10000, 20000, 30000, 40000,
    12500, 22500,
]

WATCHED = ("ExposureTime", "AnalogueGain", "DigitalGain", "ColourGains", "LensPosition")


# ---------------------------------------------------------------- analysis

def brightness_stats(means):
    """
    (flicker %, drift %) of a series of frame brightnesses. Flicker is the
    frame-to-frame part (std of successive differences / sqrt 2); drift is
    the overall spread, which also includes slow changes.
    """
    means = np.asarray(means, dtype=np.float64)
    level = max(means.mean(), 1e-6)
    flicker = np.std(np.diff(means)) / np.sqrt(2) / level * 100
    drift = means.std() / level * 100
    return float(flicker), float(drift)


def banding_stats(row_profiles):
    """
    Moving horizontal bands, in %. row_profiles is (frames, rows): each frame's
    mean brightness per row. The scene's own row structure is the same in
    every frame, so it is removed by subtracting the per-row average; what is
    left is bands that move or pulse.
    """
    rows = np.asarray(row_profiles, dtype=np.float64)
    rows = rows / np.maximum(rows.mean(axis=1, keepdims=True), 1e-6)
    residual = rows - rows.mean(axis=0, keepdims=True)
    return float(residual.std() * 100), residual


def classify(results, steady=1.0):
    """
    A one-paragraph verdict from [(exposure_us, flicker, drift, banding)].

    Each exposure is scored by its worst symptom. Banding matters most: with
    a rolling shutter, light flicker shows up as stripes long before it shows
    as whole-frame pulsing, so frame-to-frame flicker alone can look small.
    """
    flick = {e: max(f, d, b) for e, f, d, b in results}

    worst = max(flick.values())
    if worst < steady:
        return ("The camera image is steady at every exposure. The flicker you see "
                "is not coming from the camera or the light: look at the display "
                "(frame rate, screen tearing) or the overlays (detection toggling).")

    def group(period):
        return [e for e in flick if abs(e / period - round(e / period)) < 0.02
                and round(e / period) >= 1]

    groups = {"60 Hz mains (multiples of 8.3 ms)": group(1e6 / 120),
              "50 Hz mains (multiples of 10 ms)": group(1e6 / 100)}
    # Mains flicker is cancelled only at its own multiples: every one of them
    # must be steady and clearly better than every other exposure. (A fast
    # PWM light also calms down at long exposures, but not selectively.)
    for name, exposures in groups.items():
        others = [e for e in flick if e not in exposures]
        if not exposures or not others:
            continue
        level = max(flick[e] for e in exposures)
        if level < steady and min(flick[e] for e in others) > 3 * max(level, 0.1):
            hz = 50 if "50" in name else 60
            return (f"The light flickers at {name}: those exposures are steady and "
                    f"the others are not. Set MAINS_HZ = {hz} in camera.py.")

    best = min(flick, key=flick.get)
    longest = max(flick)
    # (scores below are the worst of flicker / drift / banding)
    if flick[longest] < 0.5 * np.median(list(flick.values())):
        return (f"Flicker falls as exposure gets longer and does not line up with "
                f"mains: the light most likely has its own fast flicker (PWM "
                f"dimming, common in USB / battery / dimmable LEDs). Run the light "
                f"at full brightness or use a steady DC light; longest exposure "
                f"helps meanwhile (best here: {best} us).")

    return (f"Flicker is present at every exposure and does not line up with "
            f"mains (best: {best} us at {flick[best]:.2f}%). Likely a light with "
            f"irregular or slow flicker, or a light that is still warming up. "
            f"Try a different light to confirm.")


# ---------------------------------------------------------------- capture

def record(picam2, box, n=FRAMES_PER_TEST):
    """Capture n frames: box brightness, row profiles, watched metadata, times."""
    x0, y0, x1, y1 = box
    means, rows, metas, stamps = [], [], [], []

    for _ in range(n):
        request = picam2.capture_request()
        try:
            frame = request.make_array("main")
            meta = request.get_metadata()
        finally:
            request.release()

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        means.append(float(gray[y0:y1, x0:x1].mean()))
        rows.append(gray.mean(axis=1))
        metas.append({k: meta.get(k) for k in WATCHED})
        stamps.append(meta.get("SensorTimestamp"))

    return means, rows, metas, stamps


def setting_changes(metas):
    """Watched settings that changed during a capture, as {name: (min, max)}."""
    changed = {}
    for key in WATCHED:
        values = [m[key] for m in metas if m.get(key) is not None]
        if not values:
            continue
        flat = np.asarray(values, dtype=np.float64).reshape(len(values), -1)
        lo, hi = flat.min(axis=0), flat.max(axis=0)
        if np.any(hi - lo > 0.01 * np.maximum(np.abs(hi), 1e-3)):
            changed[key] = (lo.round(3).tolist(), hi.round(3).tolist())
    return changed


def frame_rate(stamps):
    stamps = [s for s in stamps if s is not None]
    if len(stamps) < 2:
        return None, 0
    gaps = np.diff(stamps) / 1e9
    typical = np.median(gaps)
    dropped = int(np.sum(gaps > 1.5 * typical))
    return 1.0 / typical, dropped


def save_banding_image(residual, path="flicker_diag.png"):
    """Rows down, frames across; moving bands show up as diagonal stripes."""
    scale = max(np.abs(residual).max(), 1e-6)
    img = np.clip(128 + 127 * residual.T / scale, 0, 255).astype(np.uint8)
    img = cv.resize(img, (max(600, img.shape[1] * 8), 540), interpolation=cv.INTER_NEAREST)
    cv.imwrite(path, img)


def main():
    cal = calib.load()
    picam2 = camera.start()

    try:
        print("Locking the camera as main.py does...")
        if cal is not None:
            camera.lock(picam2, cal.window_quad, cal.frame_size)
        else:
            camera.lock(picam2)

        probe = picam2.capture_array()
        box = camera.roi_box(probe.shape,
                             cal.window_quad if cal else None,
                             cal.frame_size if cal else None)

        meta = picam2.capture_metadata()
        locked_exposure = meta["ExposureTime"]
        brightness = locked_exposure * meta.get("AnalogueGain", 1.0)

        # 1. As main.py runs it
        print(f"\n1. As locked by main.py ({locked_exposure} us, 30 fps), "
              f"{FRAMES_PER_TEST} frames...")
        means, rows, metas, stamps = record(picam2, box)
        flicker, drift = brightness_stats(means)
        banding, residual = banding_stats(rows)
        fps, dropped = frame_rate(stamps)
        save_banding_image(residual)

        print(f"   flicker {flicker:.2f}%   drift {drift:.2f}%   banding {banding:.2f}%   "
              f"brightness {np.mean(means):.0f}/255")
        if fps:
            print(f"   camera delivering {fps:.1f} fps, {dropped} dropped frames")
        changed = setting_changes(metas)
        if changed:
            print("   SETTINGS STILL CHANGING (should be locked):")
            for key, (lo, hi) in changed.items():
                print(f"     {key}: {lo} .. {hi}")
        else:
            print("   all camera settings stayed fixed")

        # 2. Exposure sweep
        print(f"\n2. Exposure sweep at 20 fps (same brightness via gain):")
        print("   exposure   flicker   drift   banding   note")
        camera._try_set(picam2, {"FrameDurationLimits": (SWEEP_FRAME_US, SWEEP_FRAME_US)},
                        "Frame duration")

        results = []
        for exposure in SWEEP_US:
            gain = float(np.clip(brightness / exposure, 1.0, camera.MAX_ANALOGUE_GAIN))
            camera._try_set(picam2, {"AeEnable": False, "ExposureTime": exposure,
                                     "AnalogueGain": gain}, "Exposure")
            camera._capture_applied(picam2, {"ExposureTime": exposure})

            means, rows, metas, _ = record(picam2, box)
            flicker, drift = brightness_stats(means)
            banding, _ = banding_stats(rows)
            results.append((exposure, flicker, drift, banding))

            notes = []
            if abs(exposure / 8333.3 - round(exposure / 8333.3)) < 0.02:
                notes.append("60Hz-safe")
            if abs(exposure / 10000 - round(exposure / 10000)) < 0.02:
                notes.append("50Hz-safe")
            if gain in (1.0, camera.MAX_ANALOGUE_GAIN) and abs(gain - brightness / exposure) > 0.05:
                notes.append("brighter" if gain == 1.0 else "darker")
            print(f"   {exposure:6d} us  {flicker:6.2f}%  {drift:6.2f}%  {banding:6.2f}%   "
                  f"{' '.join(notes)}")

        print("\nVerdict:")
        print("  " + classify(results))
        print("\nSaved flicker_diag.png (moving bands appear as diagonal stripes).")
        print("Paste everything above back to Claude.")

    finally:
        picam2.stop()


if __name__ == "__main__":
    main()
