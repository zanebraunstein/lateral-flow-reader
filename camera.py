"""
Camera setup for a fixed measurement rig.

Auto exposure, auto white balance and continuous autofocus all keep adjusting
while a run is recording. Every adjustment shifts the measured a* values, and
none of it has anything to do with the strip, so this module lets them settle
once and then locks them:

  - exposure time is snapped to a multiple of the mains lighting period, so
    LED/fluorescent flicker averages out instead of strobing frame to frame
  - analogue gain and white-balance gains are frozen
  - autofocus runs a single cycle aimed at the results window, then holds

Press 'a' in the preview to redo this once the cassette is in place.
"""

import time

from libcamera import controls
from picamera2 import Picamera2


# Mains frequency where the rig is used: 60 in North America, 50 in most of
# the rest of the world. Lights flicker at twice this.
MAINS_HZ = 60

# Auto-exposure bias, in stops. The a* (redness) signal collapses when the
# strip is over-exposed toward white, so bias exposure down. More negative =
# darker. Tune with diagnose.py until strip brightness is ~130-150.
EXPOSURE_VALUE = -1.0

# Fixed 30 fps. This also caps the exposure at 33.3 ms (4 flicker periods
# at 60 Hz).
FRAME_DURATION_US = 33333

# How long AE/AWB get to converge before their values are frozen.
SETTLE_S = 2.0

# Picamera2's maximum analogue gain on most sensors.
MAX_ANALOGUE_GAIN = 16.0


def flicker_period_us():
    return int(round(1e6 / (2 * MAINS_HZ)))


def _try_set(picam2, ctrls, what):
    try:
        picam2.set_controls(ctrls)
        return True
    except Exception as e:
        print(f"{what} unavailable: {e}")
        return False


def _wait_frames(picam2, n):
    """Controls take a few frames to apply; let them through."""
    for _ in range(n):
        picam2.capture_metadata()


def has_autofocus(picam2):
    return "AfMode" in picam2.camera_controls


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


def unlock(picam2):
    """Return to automatic exposure / white balance (with flicker avoidance)."""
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


def _af_window(picam2, window_quad, frame_size):
    """
    The calibrated results window as an AfWindows rectangle. AfWindows is in
    sensor coordinates relative to the current ScalerCrop, so map the window's
    bounding box from frame pixels into that crop.
    """
    crop = picam2.capture_metadata().get("ScalerCrop")
    if crop is None or window_quad is None:
        return None

    cx, cy, cw, ch = crop
    fw, fh = frame_size

    xs = [p[0] for p in window_quad]
    ys = [p[1] for p in window_quad]

    # Pad so the window edges (and some cassette texture) are in the metering
    # area: the strip itself is nearly featureless until lines develop.
    pad_x = 0.25 * (max(xs) - min(xs))
    pad_y = 0.5 * (max(ys) - min(ys))
    x0 = max(0.0, min(xs) - pad_x)
    x1 = min(fw, max(xs) + pad_x)
    y0 = max(0.0, min(ys) - pad_y)
    y1 = min(fh, max(ys) + pad_y)

    return (
        int(cx + x0 / fw * cw),
        int(cy + y0 / fh * ch),
        max(1, int((x1 - x0) / fw * cw)),
        max(1, int((y1 - y0) / fh * ch)),
    )


def focus(picam2, window_quad=None, frame_size=None):
    """
    One autofocus cycle, then hold. Continuous AF hunts as the strip wets and
    the lines appear, which shows up as blur-driven swings in the signal.
    Returns the lens position, or None if the camera has no autofocus.
    """
    if not has_autofocus(picam2):
        return None

    ctrls = {
        "AfMode": controls.AfModeEnum.Auto,
        "AfRange": controls.AfRangeEnum.Full,
        "AfSpeed": controls.AfSpeedEnum.Normal,
    }

    window = None
    if window_quad is not None and frame_size is not None:
        window = _af_window(picam2, window_quad, frame_size)

    if window is not None:
        ctrls["AfMetering"] = controls.AfMeteringEnum.Windows
        ctrls["AfWindows"] = [window]
    else:
        ctrls["AfMetering"] = controls.AfMeteringEnum.Auto

    if not _try_set(picam2, ctrls, "Autofocus"):
        return None

    ok = picam2.autofocus_cycle()
    lens = picam2.capture_metadata().get("LensPosition")

    where = "results window" if window is not None else "frame centre"
    status = "ok" if ok else "FAILED - check the cassette is in view"
    print(f"Autofocus on {where}: {status} (lens position {lens})")

    return lens


def lock(picam2, window_quad=None, frame_size=None):
    """
    Let AE/AWB settle with the cassette in view, focus once, then freeze
    exposure, gain and white balance so every frame of a run is comparable.
    """
    unlock(picam2)
    time.sleep(SETTLE_S)

    focus(picam2, window_quad, frame_size)

    meta = picam2.capture_metadata()
    exposure = meta.get("ExposureTime")
    gain = meta.get("AnalogueGain", 1.0)
    colour_gains = meta.get("ColourGains")

    if exposure is None:
        print("No exposure metadata; leaving auto exposure on")
        return

    # Snap the exposure to whole flicker periods and move the difference into
    # gain, keeping the same brightness. Below one period there is no
    # flicker-safe exposure that isn't brighter, so keep it as-is.
    period = flicker_period_us()
    max_periods = max(1, FRAME_DURATION_US // period)
    if exposure >= period:
        snapped = min(max_periods, max(1, round(exposure / period))) * period
        gain = gain * exposure / snapped
        exposure = snapped
    else:
        print(f"Exposure {exposure} us is shorter than one flicker period "
              f"({period} us): the light is very bright, flicker may show. "
              f"Dim the light or lower EXPOSURE_VALUE.")

    gain = min(MAX_ANALOGUE_GAIN, max(1.0, gain))

    ctrls = {
        "AeEnable": False,
        "ExposureTime": int(exposure),
        "AnalogueGain": float(gain),
    }
    if colour_gains is not None:
        ctrls["AwbEnable"] = False
        ctrls["ColourGains"] = tuple(colour_gains)

    if _try_set(picam2, ctrls, "Exposure lock"):
        _wait_frames(picam2, 6)
        print(f"Locked: exposure {int(exposure)} us, gain {gain:.2f}, "
              f"colour gains {colour_gains}")
