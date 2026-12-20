"""
Camera locking: focus sweep, exposure snapped to the lighting flicker period,
and white balance set from the (white) cassette.
"""

import cv2 as cv
import numpy as np
import pytest

import camera
from conftest import FakeCamera


TRUE_FOCUS = 6.4                    # lens position (dioptres) where the scene is sharp
SCENE_TINT = (1.7, 1.0, 0.45)       # raw B, G, R response: a strong blue cast
H, W = 270, 480                     # small frames keep the sweep fast


class SimCamera(FakeCamera):
    """
    A camera whose frames respond to the controls: blur grows with distance
    from TRUE_FOCUS, colour follows the colour gains, and the metadata
    reports what was set.
    """

    camera_controls = {"LensPosition": (0.0, 15.0, 1.0)}

    def __init__(self, exposure=20000, gain=2.0):
        super().__init__()
        self.state = {
            "ExposureTime": exposure,
            "AnalogueGain": gain,
            "ColourGains": (1.0, 1.0),
            "LensPosition": 1.0,
        }

        rng = np.random.default_rng(0)
        texture = rng.integers(0, 2, (27, 48)).astype(np.float32)
        self.scene = cv.resize(texture, (W, H), interpolation=cv.INTER_NEAREST)
        self.scene = 140 + 40 * self.scene      # white-ish cassette with detail

    def set_controls(self, ctrls):
        super().set_controls(ctrls)
        for key in ("ExposureTime", "AnalogueGain", "ColourGains", "LensPosition"):
            if key in ctrls:
                self.state[key] = ctrls[key]

    def capture_metadata(self):
        return dict(self.state)

    def capture_array(self):
        blur = min(8.0, 0.5 + 3.0 * abs(self.state["LensPosition"] - TRUE_FOCUS))
        gray = cv.GaussianBlur(self.scene, (0, 0), blur)
        red_gain, blue_gain = self.state["ColourGains"]
        b, g, r = SCENE_TINT
        frame = np.stack([gray * b * blue_gain, gray * g, gray * r * red_gain], axis=2)
        return np.clip(frame, 0, 255).astype(np.uint8)


@pytest.fixture
def cam(monkeypatch):
    monkeypatch.setattr(camera, "FOCUS_SETTLE_FRAMES", 1)
    return SimCamera()


def test_focus_sweep_finds_the_sharpest_lens_position(cam):
    box = camera.roi_box((H, W))

    best = camera.focus(cam, box)

    assert abs(best - TRUE_FOCUS) <= camera.FOCUS_FINE_STEP
    assert cam.controls["AfMode"] == "manual"   # parked, cannot drift in a run


def test_focus_is_skipped_without_a_focus_motor():
    plain = FakeCamera()

    assert camera.focus(plain, (0, 0, 10, 10)) is None
    assert "AfMode" not in plain.controls


def test_focus_shows_live_frames(cam):
    shown = []

    camera.focus(cam, camera.roi_box((H, W)), show=lambda f, t: shown.append(t))

    assert shown and all(isinstance(t, str) for t in shown)


def test_white_balance_neutralises_a_coloured_cast(cam):
    box = camera.roi_box((H, W))

    camera._white_balance(cam, box)

    x0, y0, x1, y1 = box
    b, g, r = cam.capture_array()[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
    assert abs(b - g) / g < 0.05 and abs(r - g) / g < 0.05
    assert cam.controls["AwbEnable"] is False


def test_lock_freezes_exposure_and_white_balance(cam):
    camera.lock(cam)

    assert cam.controls["AeEnable"] is False
    assert cam.controls["AwbEnable"] is False


def test_exposure_snaps_to_flicker_period_keeping_brightness(monkeypatch):
    monkeypatch.setattr(camera, "MAINS_HZ", 60)
    cam = SimCamera(exposure=20000, gain=2.0)

    camera._lock_exposure(cam)

    exposure = cam.controls["ExposureTime"]
    assert exposure % camera.flicker_period_us() == 0
    assert np.isclose(exposure * cam.controls["AnalogueGain"], 20000 * 2.0, rtol=1e-3)


def test_exposure_never_exceeds_the_frame():
    cam = SimCamera(exposure=33000, gain=1.0)

    camera._lock_exposure(cam)

    assert cam.controls["ExposureTime"] <= camera.FRAME_DURATION_US


def test_short_exposure_is_raised_to_one_flicker_period(capsys):
    cam = SimCamera(exposure=2000, gain=1.0)

    camera._lock_exposure(cam)

    assert cam.controls["ExposureTime"] == camera.flicker_period_us()
    assert cam.controls["AnalogueGain"] == 1.0
    assert "bright" in capsys.readouterr().out.lower()


def test_roi_box_pads_the_calibrated_window():
    quad = np.array([[800, 500], [1100, 500], [1100, 560], [800, 560]], np.float32)

    x0, y0, x1, y1 = camera.roi_box((1080, 1920), quad, (1920, 1080))

    assert x0 < 800 and x1 > 1100 and y0 < 500 and y1 > 560


def test_roi_box_scales_to_the_current_frame():
    quad = np.array([[800, 500], [1100, 500], [1100, 560], [800, 560]], np.float32)

    x0, _, x1, _ = camera.roi_box((540, 960), quad, (1920, 1080))

    assert x0 < 400 and 550 < x1 <= 600


def test_flicker_measurement_of_a_steady_image_is_zero(cam):
    flicker, _ = camera.measure_flicker(cam, camera.roi_box((H, W)), n=5)

    assert flicker < 0.01
