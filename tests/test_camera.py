"""
Camera locking: exposure snapped to the lighting flicker period, gain and
white balance frozen, autofocus aimed at the results window.
"""

import numpy as np

import camera
from conftest import FakeCamera


def make_camera(monkeypatch, **metadata):
    monkeypatch.setattr(FakeCamera, "metadata", {**FakeCamera.metadata, **metadata})
    return FakeCamera()


def test_lock_freezes_exposure_gain_and_white_balance(monkeypatch):
    cam = make_camera(monkeypatch)

    camera.lock(cam)

    assert cam.controls["AeEnable"] is False
    assert cam.controls["AwbEnable"] is False
    assert cam.controls["ColourGains"] == (1.8, 1.5)


def test_exposure_snaps_to_flicker_period_keeping_brightness(monkeypatch):
    monkeypatch.setattr(camera, "MAINS_HZ", 60)
    cam = make_camera(monkeypatch, ExposureTime=20000, AnalogueGain=2.0)

    camera.lock(cam)

    period = camera.flicker_period_us()
    exposure = cam.controls["ExposureTime"]
    assert exposure % period == 0
    # exposure x gain (brightness) is unchanged by the snap
    assert np.isclose(exposure * cam.controls["AnalogueGain"], 20000 * 2.0, rtol=1e-3)


def test_exposure_never_exceeds_the_frame(monkeypatch):
    cam = make_camera(monkeypatch, ExposureTime=33000, AnalogueGain=1.0)

    camera.lock(cam)

    assert cam.controls["ExposureTime"] <= camera.FRAME_DURATION_US


def test_short_exposure_is_left_alone(monkeypatch):
    cam = make_camera(monkeypatch, ExposureTime=2000, AnalogueGain=1.0)

    camera.lock(cam)

    assert cam.controls["ExposureTime"] == 2000


def test_focus_is_skipped_without_autofocus(monkeypatch):
    cam = make_camera(monkeypatch)

    assert camera.focus(cam) is None
    assert "AfMode" not in cam.controls


def test_focus_meters_on_the_results_window(monkeypatch):
    monkeypatch.setattr(FakeCamera, "camera_controls", {"AfMode": None})
    cam = make_camera(monkeypatch, ScalerCrop=(0, 0, 3840, 2160), LensPosition=7.5)

    quad = np.array([[800, 500], [1100, 500], [1100, 560], [800, 560]], np.float32)
    lens = camera.focus(cam, quad, (1920, 1080))

    assert lens == 7.5
    assert cam.controls["AfMode"] == "auto"     # one-shot, not continuous
    (x, y, w, h), = cam.controls["AfWindows"]
    # crop is 2x the frame: the window (padded) maps to twice its pixel coords
    assert 2 * 700 <= x <= 2 * 800 and 2 * 1100 <= x + w <= 2 * 1200
    assert y <= 2 * 500 and y + h >= 2 * 560
