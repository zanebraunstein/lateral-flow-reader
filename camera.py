"""
Camera setup for a fixed measurement rig.

Auto exposure, auto white balance and autofocus all keep adjusting while a run
is recording. Every adjustment shifts the measured a* values, and none of it
has anything to do with the strip, so this module sets them once and locks
them:

  - focus: a sweep of the lens that measures sharpness on the cassette and
    parks the lens at the sharpest position (the camera's own AF is easily
    fooled by a nearly featureless white cassette)
  - exposure: snapped to whole periods of the mains lighting flicker, so the
    flicker averages out within each frame instead of strobing between frames
  - white balance: set from the cassette itself, which is white, rather than
    from the camera's auto white balance, which can be far off under LED light

Press 'a' in the preview to redo this once the cassette is in place.
"""

import time

import cv2 as cv
import numpy as np
from libcamera import controls
from picamera2 import Picamera2


# Mains frequency of the light: lights flicker at twice this. Usually 60 in
# North America and 50 elsewhere, but go by measurement, not location: this
# rig's light measured steady only at multiples of 10 ms (100 Hz flicker), so
# 50. Run flicker_diag.py to check after changing the light.
MAINS_HZ = 50

# Auto-exposure bias, in stops. The a* (redness) signal collapses when the
# strip is over-exposed toward white, so bias exposure down. More negative =
# darker. Tune with diagnose.py until strip brightness is ~130-150.
EXPOSURE_VALUE = -1.0

# Fixed 30 fps. This also caps the exposure at 33.3 ms (4 flicker periods
# at 60 Hz).
FRAME_DURATION_US = 33333

# How long auto exposure gets to converge before its values are frozen.
SETTLE_S = 2.0

# Picamera2's maximum analogue gain on most sensors.
MAX_ANALOGUE_GAIN = 16.0

# Focus sweep: coarse pass over the whole lens range, then a fine pass around
# the best coarse position. Lens positions are in dioptres (1 / metres).
FOCUS_COARSE_STEP = 1.0
FOCUS_FINE_STEP = 0.2

# Extra frames after the metadata confirms a lens move, for the lens to
# physically stop moving.
FOCUS_SETTLE_FRAMES = 2

# Give up waiting for a control to take effect after this many frames.
MAX_APPLY_FRAMES = 15

# Manual focus nudge for the '[' / ']' keys, in dioptres.
FOCUS_NUDGE = 0.25

# White balance from the cassette: iterations and the gain limits.
WB_ITERATIONS = 4
WB_GAIN_RANGE = (0.3, 8.0)


def flicker_period_us():
    return int(round(1e6 / (2 * MAINS_HZ)))


def _try_set(picam2, ctrls, what):
    try:
        picam2.set_controls(ctrls)
        return True
    except Exception as e:
        print(f"{what} unavailable: {e}")
        return False


def _frames(picam2, n, show=None, text=""):
    """
    Capture n frames, handing each to show() so the preview keeps moving while
    controls take effect. Returns the last frame.
    """
    frame = None
    for _ in range(max(1, n)):
        frame = picam2.capture_array()
        if show is not None:
            show(frame, text)
    return frame


def _matches(meta, expect):
    """Whether a frame's metadata shows the expected control values."""
    for key, want in expect.items():
        got = meta.get(key)
        if got is None:
            return False
        if isinstance(want, (tuple, list)):
            if any(abs(g - w) > max(0.02 * abs(w), 0.05) for g, w in zip(got, want)):
                return False
        elif abs(got - want) > max(0.03 * abs(want), 0.05):
            return False
    return True


def _capture_applied(picam2, expect, show=None, text=""):
    """
    Capture until a frame's own metadata shows the expected control values,
    and return that frame. Controls reach the sensor several frames after
    set_controls(), so measuring the next frame measures the old settings.
    """
    frame = None
    for _ in range(MAX_APPLY_FRAMES):
        request = picam2.capture_request()
        try:
            frame = request.make_array("main")
            meta = request.get_metadata()
        finally:
            request.release()

        if show is not None:
            show(frame, text)

        if _matches(meta, expect):
            return frame

    print(f"  (camera did not confirm {sorted(expect)} after {MAX_APPLY_FRAMES} frames)")
    return frame


def has_autofocus(picam2):
    return "LensPosition" in picam2.camera_controls


def start(size=(1920, 1080)):
    picam2 = Picamera2()

    config = picam2.create_video_configuration(
        # RGB888 is stored as [B, G, R] per pixel, which is already OpenCV's
        # BGR order, so frames need no conversion.
        main={"size": size, "format": "RGB888"},
        controls={"FrameDurationLimits": (FRAME_DURATION_US, FRAME_DURATION_US)},
    )

    picam2.configure(config)
    picam2.start()

    return picam2


def roi_box(frame_shape, window_quad=None, frame_size=None):
    """
    The part of the frame used to focus and white-balance: the calibrated
    results window padded out to take in the surrounding cassette (the strip
    alone is nearly featureless), or the middle of the frame if uncalibrated.
    Returns (x0, y0, x1, y1) in pixels of the current frame.
    """
    h, w = frame_shape[:2]

    if window_quad is None:
        return (w // 4, h // 4, 3 * w // 4, 3 * h // 4)

    sx, sy = (1.0, 1.0)
    if frame_size is not None:
        sx, sy = w / frame_size[0], h / frame_size[1]

    xs = [p[0] * sx for p in window_quad]
    ys = [p[1] * sy for p in window_quad]

    pad_x = 0.25 * (max(xs) - min(xs))
    pad_y = 0.75 * (max(ys) - min(ys))

    x0 = int(max(0, min(xs) - pad_x))
    x1 = int(min(w, max(xs) + pad_x))
    y0 = int(max(0, min(ys) - pad_y))
    y1 = int(min(h, max(ys) + pad_y))

    if x1 - x0 < 8 or y1 - y0 < 8:
        return (w // 4, h // 4, 3 * w // 4, 3 * h // 4)

    return (x0, y0, x1, y1)


def sharpness(frame, box):
    """Variance of the Laplacian over the box: higher is sharper."""
    x0, y0, x1, y1 = box
    gray = cv.cvtColor(frame[y0:y1, x0:x1], cv.COLOR_BGR2GRAY)
    return float(cv.Laplacian(gray, cv.CV_64F).var())


def lens_range(picam2):
    lo, hi, _ = picam2.camera_controls["LensPosition"]
    return float(lo), float(hi)


def set_lens(picam2, position):
    lo, hi = lens_range(picam2)
    position = float(min(hi, max(lo, position)))
    _try_set(picam2, {
        "AfMode": controls.AfModeEnum.Manual,
        "LensPosition": position,
    }, "Manual focus")
    return position


def nudge_focus(picam2, delta):
    """Move the lens by delta dioptres (positive = nearer). Returns the new position."""
    if not has_autofocus(picam2):
        return None
    current = picam2.capture_metadata().get("LensPosition", 0.0)
    position = set_lens(picam2, current + delta)
    print(f"Lens position {position:.2f}")
    return position


def focus(picam2, box, show=None):
    """
    Sweep the lens and park it where the box is sharpest. Measured on the
    actual frames, so it does not depend on the camera's AF statistics, and
    the lens is left in manual so it cannot drift during a run. Returns the
    lens position, or None if the camera has no focus motor.
    """
    if not has_autofocus(picam2):
        return None

    lo, hi = lens_range(picam2)

    def measure(positions, label):
        scores = []
        for p in positions:
            p = set_lens(picam2, p)
            text = f"Focusing ({label})... lens {p:.1f}"
            _capture_applied(picam2, {"LensPosition": p}, show, text)
            frame = _frames(picam2, FOCUS_SETTLE_FRAMES, show, text)
            scores.append(sharpness(frame, box))
        return scores

    coarse = list(np.arange(lo, hi + 1e-6, FOCUS_COARSE_STEP))
    coarse_scores = measure(coarse, "coarse")
    best = coarse[int(np.argmax(coarse_scores))]

    fine = list(np.arange(max(lo, best - FOCUS_COARSE_STEP),
                          min(hi, best + FOCUS_COARSE_STEP) + 1e-6,
                          FOCUS_FINE_STEP))
    fine_scores = measure(fine, "fine")
    best = fine[int(np.argmax(fine_scores))]

    best = set_lens(picam2, best)
    _capture_applied(picam2, {"LensPosition": best}, show, "Focused")

    # A flat score curve means there was nothing to focus on.
    peak, floor = max(fine_scores), float(np.median(coarse_scores))
    contrast = peak / floor if floor > 0 else float("inf")
    note = "" if contrast > 1.3 else (
        "  (weak - little detail in view; check the cassette is in the box, "
        "or the camera may be closer than its minimum focus distance)"
    )
    distance = f"{100 / best:.0f} cm" if best > 0 else "infinity"
    print(f"Focus: lens {best:.2f} (~{distance}), sharpness x{contrast:.1f} over background{note}")

    return float(best)


def _lock_exposure(picam2):
    """
    Freeze the auto-exposure result, snapped to whole flicker periods. The
    snap moves the difference into gain to keep the same brightness, except
    when the exposure is shorter than one period: then gain cannot go below
    1.0, so the image gets brighter. Flicker-free wins, because flicker is
    noise in every frame while a slightly brighter image is a constant.
    """
    meta = picam2.capture_metadata()
    exposure = meta.get("ExposureTime")
    gain = meta.get("AnalogueGain", 1.0)

    if exposure is None:
        print("No exposure metadata; leaving auto exposure on")
        return

    period = flicker_period_us()
    max_periods = max(1, FRAME_DURATION_US // period)
    snapped = min(max_periods, max(1, round(exposure / period))) * period

    brightness = exposure * gain
    gain = min(MAX_ANALOGUE_GAIN, max(1.0, brightness / snapped))
    gain_factor = snapped * gain / brightness

    if gain_factor > 1.15:
        print(f"Light is bright: auto exposure wanted {exposure} us, shorter than one "
              f"flicker period ({period} us). Using {snapped} us, {gain_factor:.1f}x "
              f"brighter. If the strip clips, dim or diffuse the light.")

    if _try_set(picam2, {
        "AeEnable": False,
        "ExposureTime": int(snapped),
        "AnalogueGain": float(gain),
    }, "Exposure lock"):
        _capture_applied(picam2, {"ExposureTime": int(snapped)})
        print(f"Exposure locked: {snapped} us, gain {gain:.2f}")


def _white_balance(picam2, box, show=None):
    """
    Set the colour gains so the cassette comes out neutral. Uses the brighter
    half of the box (the white plastic and membrane) and drops the very top
    to skip specular highlights and clipped pixels.
    """
    gains = picam2.capture_metadata().get("ColourGains") or (1.0, 1.0)
    red, blue = float(gains[0]), float(gains[1])
    lo, hi = WB_GAIN_RANGE

    def apply_and_measure():
        _try_set(picam2, {"AwbEnable": False, "ColourGains": (red, blue)},
                 "White balance")
        frame = _capture_applied(picam2, {"ColourGains": (red, blue)},
                                 show, "White balancing...")
        x0, y0, x1, y1 = box
        pixels = frame[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        lum = pixels.mean(axis=1)
        keep = (lum >= np.percentile(lum, 50)) & (lum <= np.percentile(lum, 95))
        return pixels[keep].mean(axis=0) if keep.any() else pixels.mean(axis=0)

    for _ in range(WB_ITERATIONS):
        b, g, r = apply_and_measure()
        if abs(r - g) < 0.02 * g and abs(b - g) < 0.02 * g:
            break
        red = float(np.clip(red * g / max(r, 1.0), lo, hi))
        blue = float(np.clip(blue * g / max(b, 1.0), lo, hi))

    b, g, r = apply_and_measure()
    print(f"White balance: colour gains red {red:.2f}, blue {blue:.2f} "
          f"-> cassette B/G/R {b:.0f}/{g:.0f}/{r:.0f}")

    if red in WB_GAIN_RANGE or blue in WB_GAIN_RANGE:
        print("  White balance hit its limit: the light is strongly coloured, "
              "or the box is not on the white cassette.")


def measure_flicker(picam2, box, n=30, show=None):
    """Frame-to-frame brightness variation over the box, in percent."""
    x0, y0, x1, y1 = box
    means = []
    for _ in range(n):
        frame = _frames(picam2, 1, show, "Checking flicker...")
        means.append(float(frame[y0:y1, x0:x1].mean()))
    means = np.asarray(means)
    return 100.0 * means.std() / max(means.mean(), 1e-6), float(means.mean())


def lock(picam2, window_quad=None, frame_size=None, show=None):
    """
    With the cassette in view: let auto exposure settle, focus, then freeze
    exposure and white balance so every frame of a run is comparable.
    show(frame, text), if given, is called with live frames throughout.
    """
    _try_set(picam2, {
        "AeEnable": True,
        "AwbEnable": True,
        "ExposureValue": EXPOSURE_VALUE,
    }, "Auto exposure")

    # Newer libcamera can steer AE away from flicker itself while converging.
    if "AeFlickerMode" in picam2.camera_controls:
        _try_set(picam2, {
            "AeFlickerMode": controls.AeFlickerModeEnum.Manual,
            "AeFlickerPeriod": flicker_period_us(),
        }, "Flicker avoidance")

    end = time.time() + SETTLE_S
    frame = _frames(picam2, 1, show, "Settling exposure...")
    while time.time() < end:
        frame = _frames(picam2, 1, show, "Settling exposure...")

    box = roi_box(frame.shape, window_quad, frame_size)

    focus(picam2, box, show)
    _lock_exposure(picam2)
    _white_balance(picam2, box, show)

    flicker, level = measure_flicker(picam2, box, show=show)
    verdict = "ok" if flicker < 1.0 else (
        "HIGH - run flicker_diag.py to find the light's flicker rate"
    )
    print(f"Flicker: {flicker:.2f}% frame-to-frame (brightness {level:.0f}/255) {verdict}")
