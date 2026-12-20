import csv
import errno
import os
import time

import cv2 as cv
import numpy as np
import calibration as calib
import camera
import recorder
import strip
import viz


CSV_NAME = "signal_log.csv"

FONT = cv.FONT_HERSHEY_SIMPLEX
CALIBRATE_WINDOW = "Calibrate - click 4 corners of the results window"

MAIN_WINDOW = "Lateral Flow Reader"

# On-screen size of the main and calibration windows. Display only: frames
# are still captured and measured at the camera's full resolution (camera.py).
MAIN_WINDOW_SIZE = (800, 480)

# Which of viz.render()'s views to put on screen. The others (Results Window,
# Strip ROI, Warped Cassette) are still built, just not shown.
SHOWN_WINDOWS = (MAIN_WINDOW, "Signal Profile")

# A lateral flow result is read at a fixed time point; stopping on a keypress
# makes runs incomparable and leaves the plateau undefined.
RUN_DURATION_S = 5 * 60

CSV_HEADER = [
    "time_seconds",
    "test_strength",
    "control_strength",
    "tc_ratio",
    "test_snr",
    "control_snr",
    "test_present",
    "control_present",
    "stable_test",
    "stable_control",
    # Density, in raw a* units
    "test_area",
    "control_area",
    "tc_area_ratio",
    "test_peak_a",
    "control_peak_a",
    "profile_scale",
    # Test line colour at its darkest pixels (-1 if no band that frame)
    "test_r",
    "test_g",
    "test_b"
]


def start_camera(calibration=None):
    """Start the camera, then settle, focus on the results window and lock."""
    picam2 = camera.start()
    relock(picam2, calibration)
    return picam2


def show_status(frame, text):
    """Live view while the camera focuses and locks, so it doesn't look frozen."""
    disp = frame.copy()
    cv.putText(disp, text, (20, 40), FONT, 1.0, viz.COLOR_CANDIDATE, 2)
    cv.imshow(MAIN_WINDOW, disp)
    cv.waitKey(1)


def relock(picam2, calibration):
    """Refocus on the results window and re-lock exposure and white balance."""
    if calibration is None:
        camera.lock(picam2, show=show_status)
    else:
        camera.lock(picam2, calibration.window_quad, calibration.frame_size,
                    show=show_status)


def csv_row(elapsed, result, stability):
    return [
        f"{elapsed:.2f}",
        f"{result.test.strength:.3f}",
        f"{result.control.strength:.3f}",
        f"{result.tc_ratio:.3f}",
        f"{result.test.snr:.3f}",
        f"{result.control.snr:.3f}",
        int(result.test.present),
        int(result.control.present),
        int(stability.stable_test),
        int(stability.stable_control),
        f"{result.test.area:.4f}",
        f"{result.control.area:.4f}",
        f"{result.tc_area_ratio:.4f}",
        f"{result.test.peak_a:.4f}",
        f"{result.control.peak_a:.4f}",
        f"{result.scale:.4f}",
        *(result.test.rgb or (-1, -1, -1))
    ]


def grab_frame(picam2):
    # RGB888 frames are already in OpenCV's BGR byte order. Converting them
    # "RGB2BGR" swapped red and blue, which is what tinted everything red.
    return picam2.capture_array()


def run_calibration_ui(picam2):
    """
    Interactive corner clicking on the live camera. Returns a Calibration, or
    None if cancelled. Band positions are learned from the cassette and
    labelled by the control side; press 'f' to flip it.
    """
    points = []
    control_side = "left"

    def on_mouse(event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    # Clicks land in full-resolution frame coordinates even though the window
    # is scaled: OpenCV maps them back to the image.
    open_scaled_window(CALIBRATE_WINDOW)
    cv.setMouseCallback(CALIBRATE_WINDOW, on_mouse)

    try:
        while True:
            frame = grab_frame(picam2)
            disp = frame.copy()

            for i, point in enumerate(points):
                cv.circle(disp, point, 6, viz.COLOR_CONTROL, -1)
                cv.putText(disp, str(i + 1), (point[0] + 8, point[1] - 8),
                           FONT, 0.7, viz.COLOR_CONTROL, 2)

            if len(points) >= 2:
                cv.polylines(disp, [np.array(points, np.int32)],
                             len(points) == 4, viz.COLOR_CANDIDATE, 2)

            cv.putText(
                disp,
                f"Corners {len(points)}/4   control={control_side}   "
                f"f=flip  s=save  r=reset  q=cancel",
                (20, 30), FONT, 0.65, viz.COLOR_TEXT, 2
            )

            control_frac = test_frac = None

            if len(points) == 4:
                quad = strip.order_points(np.array(points, dtype=np.float32))
                probe = strip.analyze(frame, window_quad=quad)

                if probe is not None:
                    control_frac, test_frac = calib.learn_bands(
                        probe.profile, control_side
                    )

                    result = strip.analyze(
                        frame, window_quad=quad, bands=(test_frac, control_frac)
                    )
                    previews = viz.render(frame, result)
                    cv.imshow("Profile preview", previews["Signal Profile"])

                    ok = (
                        control_frac is not None
                        and result.control.snr >= strip.CONTROL_SNR_THRESHOLD
                    )
                    if control_frac is None:
                        note = "no bands found - check corners/lighting"
                    elif test_frac is None:
                        note = "only one line - calibrate with both lines showing"
                    else:
                        note = f"control SNR {result.control.snr:.1f} {'OK' if ok else 'LOW'}"

                    cv.putText(disp, note, (20, 60), FONT, 0.7,
                               viz.COLOR_CONTROL if ok else viz.COLOR_SEARCHING, 2)

            cv.imshow(CALIBRATE_WINDOW, disp)

            key = cv.waitKey(1) & 0xFF

            if key == ord("q"):
                return None
            elif key == ord("r"):
                points = []
            elif key == ord("f"):
                control_side = "right" if control_side == "left" else "left"
            elif key == ord("s") and len(points) == 4:
                if control_frac is None or test_frac is None:
                    print("Both bands must be found before saving "
                          "(use a cassette showing both lines).")
                    continue

                h, w = frame.shape[:2]
                calibration = calib.from_points(
                    points, (w, h),
                    control_frac=control_frac, test_frac=test_frac
                )
                print(f"Calibrated: control@{control_frac:.2f} test@{test_frac:.2f} "
                      f"(control on {control_side})")
                return calibration

    finally:
        cv.destroyWindow(CALIBRATE_WINDOW)
        try:
            cv.destroyWindow("Profile preview")
        except cv.error:
            pass


def preview_loop(picam2, calibration):
    """
    Live preview before recording. The user starts the run with 'g' (so the
    clock starts when the sample is applied), calibrates with 'c', refocuses
    and re-locks exposure with 'a', nudges focus with '[' / ']', or quits
    with 'q'. Returns (calibration, start) where start is True to record.
    """
    while True:
        frame = grab_frame(picam2)

        window_quad = calibration.window_quad if calibration else None
        bands = calibration.bands if calibration else None

        result = strip.analyze(frame, window_quad, bands)
        windows = viz.render(frame, result)

        disp = windows[MAIN_WINDOW]
        state = "calibrated" if calibration else "NO calibration (press c)"
        cv.putText(disp, f"PREVIEW [{state}]   g=start  c=calibrate  a=focus/lock  q=quit",
                   (20, 210), FONT, 0.7, viz.COLOR_TEXT, 2)
        cv.putText(disp, "[ / ] = focus farther / nearer",
                   (20, 240), FONT, 0.7, viz.COLOR_TEXT, 2)

        show_windows(windows)

        key = cv.waitKey(1) & 0xFF

        if key == ord("q"):
            return calibration, False
        elif key == ord("g"):
            return calibration, True
        elif key == ord("c"):
            new = run_calibration_ui(picam2)
            if new is not None:
                new.save()
                calibration = new
                print("Saved calibration to", calib.CALIBRATION_PATH)
                relock(picam2, calibration)
        elif key == ord("a"):
            relock(picam2, calibration)
        elif key == ord("["):
            camera.nudge_focus(picam2, -camera.FOCUS_NUDGE)
        elif key == ord("]"):
            camera.nudge_focus(picam2, camera.FOCUS_NUDGE)


def record_run(picam2, run_dir, window_quad, bands):
    """
    The timed recording run. Stops after RUN_DURATION_S or on 'q'.
    """
    start_time = time.time()

    csv_file = open(os.path.join(run_dir, CSV_NAME), "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(CSV_HEADER)

    stability = strip.StabilityTracker()
    run = recorder.RunRecorder(run_dir)

    # Hysteresis on each band's SNR so a faint line stays detected once seen.
    hf = strip.SNR_HYSTERESIS_FRAC
    control_gate = strip.Hysteresis(strip.CONTROL_SNR_THRESHOLD,
                                    strip.CONTROL_SNR_THRESHOLD * hf)
    test_gate = strip.Hysteresis(strip.TEST_SNR_THRESHOLD,
                                 strip.TEST_SNR_THRESHOLD * hf)

    stopped = "interrupted"

    try:
        while True:
            elapsed = time.time() - start_time

            if elapsed >= RUN_DURATION_S:
                stopped = f"completed ({RUN_DURATION_S / 60:.0f} min)"
                break

            frame = grab_frame(picam2)

            result = strip.analyze(frame, window_quad, bands)

            if result is not None:
                # Sticky detection (hysteresis) so faint lines don't flicker.
                # The overlay reflects the true detection so the operator gets
                # live confirmation the T line is seen; the test also needs a
                # valid control. The warmup (ignoring the initial flow front as
                # a false onset) is applied in offline analysis, which re-derives
                # detection from the recorded SNR series -- so it must NOT blank
                # the live marker here, or a genuine T line looks undetected.
                control_present = control_gate.update(result.control.snr)
                test_present = test_gate.update(result.test.snr) and control_present
                result.control.present = control_present
                result.test.present = test_present

                stability.update(result)

                try:
                    writer.writerow(csv_row(elapsed, result, stability))
                    # A run lasts minutes; never lose it to an unclean exit
                    csv_file.flush()
                except OSError as e:
                    reason = "disk full" if e.errno == errno.ENOSPC else f"write error ({e})"
                    stopped = f"stopped: {reason} at {elapsed / 60:.1f} min"
                    print("\n" + "!" * 56)
                    print(f"  RECORDING STOPPED - {reason}")
                    print(f"  Data saved up to {elapsed / 60:.1f} min.")
                    if e.errno == errno.ENOSPC:
                        print("  Free space: 'df -h /', delete old runs/, then re-run.")
                    print("!" * 56 + "\n")
                    break

                run.add(elapsed, result)

            windows = viz.render(
                frame,
                result,
                stability.stable_test,
                stability.stable_control
            )

            viz.draw_timer(windows[MAIN_WINDOW], elapsed, RUN_DURATION_S)

            show_windows(windows)

            if cv.waitKey(1) & 0xFF == ord("q"):
                stopped = f"stopped early at {elapsed / 60:.1f} min"
                break

    finally:
        # A failed save must not stop the camera from being released
        try:
            run.save()
        except Exception as e:
            print("Failed to write profiles.npz:", e)

        csv_file.close()

        print(f"Run {stopped}: {run.summary()}")


def open_scaled_window(name, size=MAIN_WINDOW_SIZE):
    """
    Create a window that scales its image to `size`. Must happen before
    anything is shown in it: imshow on a new window makes it fixed-size.
    """
    cv.namedWindow(name, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
    cv.resizeWindow(name, *size)


def show_windows(windows):
    """Show the views listed in SHOWN_WINDOWS."""
    for name in SHOWN_WINDOWS:
        if name in windows:
            cv.imshow(name, windows[name])


def main():
    calibration = calib.load()
    open_scaled_window(MAIN_WINDOW)
    picam2 = start_camera(calibration)

    try:
        if calibration is not None:
            print("Loaded calibration from", calib.CALIBRATION_PATH)
        else:
            print("No calibration yet -- press 'c' in the preview to calibrate, "
                  "or 'g' to run with full-cassette detection.")

        calibration, start = preview_loop(picam2, calibration)

        if not start:
            print("Quit before starting a run.")
            return

        window_quad = calibration.window_quad if calibration else None
        bands = calibration.bands if calibration else None

        run_dir = recorder.create_run_dir()
        print("Recording run to", run_dir)

        record_run(picam2, run_dir, window_quad, bands)

    finally:
        cv.destroyAllWindows()
        picam2.stop()


if __name__ == "__main__":
    main()
