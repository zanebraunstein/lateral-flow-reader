"""
Test setup.

`main` imports picamera2 and libcamera, which only exist on the Pi. Stub
modules are installed into sys.modules so the capture loop can be exercised
on a workstation; everything else in the project is already Pi-free.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class FakeCamera:
    """
    Stands in for Picamera2. Replays a fixed list of frames (BGR, as RGB888
    delivers them), repeating the last one once exhausted so a timed loop
    always has something to capture.
    """

    frames = []

    # No autofocus or flicker controls unless a test adds them
    camera_controls = {}

    metadata = {
        "ExposureTime": 20000,
        "AnalogueGain": 2.0,
        "ColourGains": (1.8, 1.5),
        "ScalerCrop": (0, 0, 4608, 2592),
    }

    def __init__(self):
        self.index = 0
        self.stopped = False
        self.controls = {}

    def create_video_configuration(self, **kwargs):
        return {}

    def configure(self, config):
        pass

    def start(self):
        pass

    def set_controls(self, controls):
        self.controls.update(controls)

    def capture_metadata(self):
        return dict(FakeCamera.metadata)

    def autofocus_cycle(self):
        return True

    def capture_request(self):
        return FakeRequest(self.capture_array(), self.capture_metadata())

    def stop(self):
        self.stopped = True

    def capture_array(self):
        if not FakeCamera.frames:
            return np.zeros((1080, 1920, 3), np.uint8)

        frame = FakeCamera.frames[min(self.index, len(FakeCamera.frames) - 1)]
        self.index += 1

        return frame


class FakeRequest:
    """A completed request: one frame and the metadata it was captured with."""

    def __init__(self, frame, metadata):
        self._frame = frame
        self._metadata = metadata

    def make_array(self, name):
        return self._frame

    def get_metadata(self):
        return dict(self._metadata)

    def release(self):
        pass


def _install_stubs():
    if "picamera2" not in sys.modules:
        module = types.ModuleType("picamera2")
        module.Picamera2 = FakeCamera
        sys.modules["picamera2"] = module

    if "libcamera" not in sys.modules:
        module = types.ModuleType("libcamera")

        def enum(name, *values):
            return type(name, (), {v: v.lower() for v in values})

        module.controls = type("controls", (), {
            "AfModeEnum": enum("AfModeEnum", "Auto", "Continuous", "Manual"),
            "AfRangeEnum": enum("AfRangeEnum", "Normal", "Macro", "Full"),
            "AfSpeedEnum": enum("AfSpeedEnum", "Normal", "Fast"),
            "AfMeteringEnum": enum("AfMeteringEnum", "Auto", "Windows"),
            "AeFlickerModeEnum": enum("AeFlickerModeEnum", "Off", "Manual"),
        })

        sys.modules["libcamera"] = module


_install_stubs()


@pytest.fixture(autouse=True)
def fast_camera_lock(request, monkeypatch):
    """
    Skip the real-time settling wait in camera.lock. Outside test_camera.py,
    skip locking entirely: it captures frames, which would eat the replayed
    frames a pipeline test depends on.
    """
    import camera

    monkeypatch.setattr(camera, "SETTLE_S", 0.0)

    if request.module.__name__ != "test_camera":
        monkeypatch.setattr(camera, "lock", lambda *args, **kwargs: None)


@pytest.fixture
def fake_camera():
    """Reset the stub camera and hand back the class for frame loading."""
    FakeCamera.frames = []

    return FakeCamera


@pytest.fixture
def headless(monkeypatch):
    """
    Silence the display so the capture loop runs without a window server.
    Returns a dict recording which windows were drawn.
    """
    import cv2 as cv

    shown = {}

    monkeypatch.setattr(cv, "imshow", lambda name, image: shown.setdefault(name, image.shape))
    monkeypatch.setattr(cv, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv, "namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(cv, "resizeWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(cv, "waitKey", lambda delay: 0xFF)

    return shown
