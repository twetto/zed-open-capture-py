"""Live stereo + depth + IMU overlay.

Mirrors the original `stereo_imu_demo.py` we built before packaging, but uses
the installed `zed_open_capture` library:

  * `zed_open_capture.sensors.open_sensors / imu_stream`   - native IMU bindings
  * `zed_open_capture.stereo.build_pipeline / open_v4l2`   - OpenCV stereo math
  * `zed_open_capture.calib`                                - implicitly used

Run after `pip install -e .` and `sudo zoc-install-udev`:

    python examples/stereo_imu.py            # HD, 1280x720 per eye
    python examples/stereo_imu.py VGA        # faster

Controls:
    q   quit
    s   save rectified left + colorized disparity + depth_mm.npy under ./snapshots/
    hover the disparity window for live depth-at-cursor
"""

from __future__ import annotations

import math
import pathlib
import sys
import threading
import time
from collections import deque

import cv2

from zed_open_capture import sensors, stereo
from zed_open_capture.calib import MODES

SNAPSHOT_DIR = pathlib.Path(__file__).resolve().parent.parent / "snapshots"


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "HD"
    if mode not in MODES:
        print(f"unknown mode {mode!r}; choose from {list(MODES)}")
        return 2

    s = sensors.open_sensors()
    print(f"[zed] sensor sn={s.serial_number} fw={s.firmware_version}")

    cfg = stereo.StereoConfig(mode=mode, snapshot_dir=SNAPSHOT_DIR)
    p = stereo.build_pipeline(cfg)
    print(f"[zed] eye {p.eye_w}x{p.eye_h} @ {p.fps} fps, baseline {p.baseline_mm:.3f} mm")
    print(f"[sgbm] numDisp={p.num_disp}  min_depth={p.z_min_actual_mm/1000:.3f} m")

    # IMU background thread keeps a "latest sample" + small ts history for Hz.
    latest = {"have": False, "a": (0.0, 0.0, 0.0), "g": (0.0, 0.0, 0.0)}
    recent_ts: deque[int] = deque(maxlen=200)
    lock = threading.Lock()
    stop = threading.Event()

    def pump_imu():
        for sample in sensors.imu_stream(s, timeout_us=2000):
            if stop.is_set():
                return
            with lock:
                latest["have"] = True
                latest["a"] = (sample.ax, sample.ay, sample.az)
                latest["g"] = (sample.gx, sample.gy, sample.gz)
                recent_ts.append(sample.timestamp)

    threading.Thread(target=pump_imu, daemon=True).start()

    cap = stereo.open_v4l2(cfg.device, p.eye_w * 2, p.eye_h, p.fps)
    cursor = [p.eye_w // 2, p.eye_h // 2]

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_MOUSEMOVE:
            cursor[0], cursor[1] = x, y

    cv2.namedWindow("disparity", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("disparity", on_mouse)
    cv2.namedWindow("rectified-left", cv2.WINDOW_NORMAL)

    t_last, frames, fps_disp = time.time(), 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[capture] frame read failed")
                break
            left_raw, right_raw = stereo.split_lr(frame, p.eye_w)
            left = cv2.remap(left_raw, p.m1x, p.m1y, cv2.INTER_LINEAR)
            right = cv2.remap(right_raw, p.m2x, p.m2y, cv2.INTER_LINEAR)

            disp, depth_mm, valid = stereo.compute_disparity_depth(p, left, right)
            disp_color = stereo.colorize_disparity(disp, p.num_disp, valid)

            # Depth-at-cursor crosshair + label.
            x, y = cursor
            if 0 <= y < p.eye_h and 0 <= x < p.eye_w and valid[y, x]:
                z = float(depth_mm[y, x])
                depth_label = f"depth @({x},{y}) = {z/1000:.2f} m"
            else:
                depth_label = "depth = ?"
            cv2.drawMarker(disp_color, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
            cv2.putText(disp_color, depth_label, (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(disp_color, f"{fps_disp:5.1f} fps  {mode}",
                        (10, p.eye_h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)

            # IMU overlay box top-right.
            with lock:
                have = latest["have"]
                a, g = latest["a"], latest["g"]
                ts_list = list(recent_ts)
            hz = 0.0
            if len(ts_list) >= 2:
                span_s = (ts_list[-1] - ts_list[0]) * 1e-9
                if span_s > 0:
                    hz = (len(ts_list) - 1) / span_s
            if have:
                a_mag = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
                lines = [
                    f"IMU {hz:5.1f} Hz   |a|={a_mag:5.2f} m/s^2",
                    f"  a x={a[0]:+7.3f} y={a[1]:+7.3f} z={a[2]:+7.3f}",
                    f"  g x={g[0]:+7.2f} y={g[1]:+7.2f} z={g[2]:+7.2f}",
                ]
            else:
                lines = ["IMU: waiting..."]
            box_w, line_h, pad = 360, 22, 8
            box_h = pad * 2 + line_h * len(lines)
            overlay = disp_color.copy()
            cv2.rectangle(overlay, (p.eye_w - box_w - 10, 10),
                          (p.eye_w - 10, 10 + box_h), (0, 0, 0), -1)
            disp_color = cv2.addWeighted(overlay, 0.55, disp_color, 0.45, 0)
            for i, txt in enumerate(lines):
                cv2.putText(disp_color, txt,
                            (p.eye_w - box_w - 10 + pad,
                             10 + pad + (i + 1) * line_h - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("rectified-left", left)
            cv2.imshow("disparity", disp_color)

            frames += 1
            now = time.time()
            if now - t_last >= 0.5:
                fps_disp = frames / (now - t_last)
                frames, t_last = 0, now

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                import numpy as np
                cfg.snapshot_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                cv2.imwrite(str(cfg.snapshot_dir / f"{stamp}_left.png"), left)
                cv2.imwrite(str(cfg.snapshot_dir / f"{stamp}_disp.png"), disp_color)
                np.save(cfg.snapshot_dir / f"{stamp}_depth_mm.npy", depth_mm)
                with lock:
                    if latest["have"]:
                        (cfg.snapshot_dir / f"{stamp}_imu.txt").write_text(
                            f"a_mps2 {a[0]} {a[1]} {a[2]}\n"
                            f"g_dps  {g[0]} {g[1]} {g[2]}\n"
                            f"hz     {hz}\n"
                        )
                print(f"[snap] wrote {stamp}_*")
    finally:
        stop.set()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
