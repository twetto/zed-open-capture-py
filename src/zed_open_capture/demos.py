"""CLI entry points: zoc-stereo, zoc-sensors, zoc-stereo-imu."""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

from . import calib, stereo, sensors
from ._native import SampleStatus


def stereo_main() -> int:
    ap = argparse.ArgumentParser(prog="zoc-stereo",
                                 description="Live stereo + depth (no IMU).")
    ap.add_argument("mode", nargs="?", default="HD", choices=list(calib.MODES))
    ap.add_argument("--device", default=stereo.DEFAULT_DEVICE)
    ap.add_argument("--min-depth-mm", type=float, default=stereo.DEFAULT_MIN_DEPTH_MM)
    ap.add_argument("--block-size", type=int, default=stereo.DEFAULT_BLOCK_SIZE)
    args = ap.parse_args()
    cfg = stereo.StereoConfig(
        mode=args.mode, device=args.device,
        min_depth_mm=args.min_depth_mm, block_size=args.block_size,
    )
    return stereo.run_demo(cfg)


def sensors_main() -> int:
    """Print IMU + mag + env + temperature samples until interrupted."""
    ap = argparse.ArgumentParser(prog="zoc-sensors",
                                 description="Print live ZED sensor readings.")
    ap.add_argument("--imu-only", action="store_true",
                    help="Only print IMU samples (suppresses mag/env/temp).")
    args = ap.parse_args()

    s = sensors.open_sensors()
    print(f"[zed] sensor sn={s.serial_number} fw={s.firmware_version}")
    last_imu = 0
    last_mag = 0
    last_env = 0
    last_tmp = 0
    try:
        while True:
            imu = s.get_imu(2000)
            if imu.valid == SampleStatus.NEW_VAL and imu.timestamp != last_imu:
                last_imu = imu.timestamp
                a_mag = math.sqrt(imu.ax**2 + imu.ay**2 + imu.az**2)
                print(f"IMU  ts={imu.timestamp}  "
                      f"a=({imu.ax:+7.3f},{imu.ay:+7.3f},{imu.az:+7.3f})  |a|={a_mag:5.2f}  "
                      f"g=({imu.gx:+7.2f},{imu.gy:+7.2f},{imu.gz:+7.2f})  "
                      f"T={imu.temp:.1f}C sync={int(imu.sync)}")

            if args.imu_only:
                continue

            mag = s.get_magnetometer(100)
            if mag.valid == SampleStatus.NEW_VAL and mag.timestamp != last_mag:
                last_mag = mag.timestamp
                print(f"MAG  ts={mag.timestamp}  "
                      f"({mag.mx:+8.2f},{mag.my:+8.2f},{mag.mz:+8.2f}) uT")

            env = s.get_environment(100)
            if env.valid == SampleStatus.NEW_VAL and env.timestamp != last_env:
                last_env = env.timestamp
                print(f"ENV  ts={env.timestamp}  "
                      f"T={env.temp:.2f}C  p={env.pressure:.2f}hPa  rh={env.humidity:.1f}%")

            tmp = s.get_camera_temperature(100)
            if tmp.valid == SampleStatus.NEW_VAL and tmp.timestamp != last_tmp:
                last_tmp = tmp.timestamp
                print(f"CAMT ts={tmp.timestamp}  "
                      f"left={tmp.temp_left:.2f}C  right={tmp.temp_right:.2f}C")
    except KeyboardInterrupt:
        return 0


def stereo_imu_main() -> int:
    """Stereo + disparity windows with live IMU overlay."""
    ap = argparse.ArgumentParser(prog="zoc-stereo-imu",
                                 description="Stereo + disparity + IMU overlay.")
    ap.add_argument("mode", nargs="?", default="HD", choices=list(calib.MODES))
    ap.add_argument("--device", default=stereo.DEFAULT_DEVICE)
    ap.add_argument("--min-depth-mm", type=float, default=stereo.DEFAULT_MIN_DEPTH_MM)
    ap.add_argument("--block-size", type=int, default=stereo.DEFAULT_BLOCK_SIZE)
    args = ap.parse_args()
    cfg = stereo.StereoConfig(
        mode=args.mode, device=args.device,
        min_depth_mm=args.min_depth_mm, block_size=args.block_size,
    )

    s = sensors.open_sensors()
    p = stereo.build_pipeline(cfg)
    print(f"[zed] sensor sn={s.serial_number} fw={s.firmware_version}")
    print(f"[zed] eye {p.eye_w}x{p.eye_h} @ {p.fps} fps, baseline {p.baseline_mm:.3f} mm")
    print(f"[sgbm] numDisp={p.num_disp}  min_depth={p.z_min_actual_mm/1000:.3f} m")

    # Background thread to keep "latest IMU" fresh.
    state = {"have": False, "ts": 0, "a": (0.0, 0.0, 0.0), "g": (0.0, 0.0, 0.0),
             "recent_ts": deque(maxlen=200)}
    lock = threading.Lock()
    stop = threading.Event()

    def imu_loop():
        for sample in sensors.imu_stream(s, timeout_us=2000):
            if stop.is_set():
                break
            with lock:
                state["have"] = True
                state["ts"] = sample.timestamp
                state["a"] = (sample.ax, sample.ay, sample.az)
                state["g"] = (sample.gx, sample.gy, sample.gz)
                state["recent_ts"].append(sample.timestamp)

    t = threading.Thread(target=imu_loop, daemon=True)
    t.start()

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

            x, y = cursor
            if 0 <= y < p.eye_h and 0 <= x < p.eye_w and valid[y, x]:
                z = float(depth_mm[y, x])
                depth_label = f"depth @({x},{y}) = {z/1000:.2f} m"
            else:
                depth_label = "depth = ?"
            cv2.drawMarker(disp_color, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
            cv2.putText(disp_color, depth_label, (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(disp_color, f"{fps_disp:5.1f} fps  {cfg.mode}",
                        (10, p.eye_h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)

            # IMU overlay top-right.
            with lock:
                have = state["have"]
                a = state["a"]
                g = state["g"]
                recent = list(state["recent_ts"])
            hz = 0.0
            if len(recent) >= 2:
                span_s = (recent[-1] - recent[0]) * 1e-9
                if span_s > 0:
                    hz = (len(recent) - 1) / span_s
            if have:
                a_mag = math.sqrt(a[0]**2 + a[1]**2 + a[2]**2)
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
    finally:
        stop.set()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(stereo_main())
