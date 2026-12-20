"""
The flicker diagnostic's analysis: separating flicker from drift and banding,
and naming the cause from how flicker varies with exposure.
"""

import os

import numpy as np

import flicker_diag as fd


def simulate(exposure_us, light_hz, frames=60, fps=20, depth=0.3, seed=0):
    """
    Frame brightness under a light that is sinusoidally modulated at light_hz,
    integrated over the exposure, with a random phase per frame.
    """
    rng = np.random.default_rng(seed)
    t0 = np.arange(frames) / fps + rng.uniform(0, 1, frames) * 0.01
    t = t0[:, None] + np.linspace(0, exposure_us / 1e6, 400)[None, :]
    light = 1 + depth * np.sin(2 * np.pi * light_hz * t)
    return 150 * light.mean(axis=1)


def sweep(light_hz, depth=0.3):
    results = []
    for e in fd.SWEEP_US:
        flicker, drift = fd.brightness_stats(simulate(e, light_hz, depth=depth))
        results.append((e, flicker, drift, 0.0))
    return results


def test_steady_light_has_no_flicker():
    flicker, drift = fd.brightness_stats(np.full(60, 150.0))
    assert flicker == 0 and drift == 0


def test_slow_drift_is_not_counted_as_flicker():
    flicker, drift = fd.brightness_stats(np.linspace(140, 160, 60))
    assert flicker < 0.1 and drift > 3


def test_banding_ignores_the_static_scene():
    scene = np.linspace(50, 200, 1080)
    banding, _ = fd.banding_stats(np.tile(scene, (30, 1)))
    assert banding < 1e-6


def test_moving_bands_are_detected():
    rows = np.arange(1080)
    frames = [150 * (1 + 0.1 * np.sin(rows / 40 + k)) for k in range(30)]
    banding, _ = fd.banding_stats(frames)
    assert banding > 3


def test_identifies_60hz_mains():
    assert "60 Hz" in fd.classify(sweep(120))


def test_identifies_50hz_mains():
    assert "50 Hz" in fd.classify(sweep(100))


# The first real run on the rig (100 Hz light): (exposure, flicker, drift, banding)
RIG_RUN = [
    (5000, 1.57, 18.37, 70.60),
    (8333, 0.43, 4.28, 17.49),
    (16667, 0.35, 3.66, 14.70),
    (25000, 0.26, 2.73, 10.67),
    (33333, 0.18, 1.69, 6.95),
    (10000, 0.01, 0.08, 0.38),
    (20000, 0.01, 0.11, 0.82),
    (30000, 0.01, 0.09, 0.23),
    (40000, 0.01, 0.09, 0.21),
    (12500, 0.09, 2.05, 7.94),
    (22500, 0.15, 2.25, 8.23),
]


def test_identifies_50hz_from_banding_when_frame_flicker_is_small():
    """
    On the rig, whole-frame flicker was under 0.5% everywhere but banding
    was 15% at the 60 Hz exposures: the verdict must go by banding.
    """
    verdict = fd.classify(RIG_RUN)
    assert "50 Hz" in verdict and "MAINS_HZ = 50" in verdict


def test_steady_camera_points_away_from_the_light():
    results = [(e, 0.1, 0.1, 0.1) for e in fd.SWEEP_US]
    assert "not coming from the camera" in fd.classify(results)


def test_fast_pwm_light_is_not_mistaken_for_mains():
    verdict = fd.classify(sweep(347))
    assert "50 Hz" not in verdict and "60 Hz" not in verdict


def test_settings_changes_are_reported():
    metas = [{"ExposureTime": 16666, "AnalogueGain": g, "DigitalGain": 1.0,
              "ColourGains": (2.0, 1.5), "LensPosition": 5.0} for g in (2.0, 2.0, 3.1)]
    assert list(fd.setting_changes(metas)) == ["AnalogueGain"]


def test_full_run_smoke(monkeypatch, tmp_path, fake_camera, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fd, "FRAMES_PER_TEST", 5)
    monkeypatch.setattr(fd, "SWEEP_US", [8333, 10000])

    fd.main()

    out = capsys.readouterr().out
    assert "Verdict" in out
    assert os.path.exists("flicker_diag.png")
