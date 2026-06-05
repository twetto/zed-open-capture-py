#!/usr/bin/env python3
"""Record rectified ZED stereo + IMU to a ROS2 MCAP rosbag.

The recorded streams are intended for Kalibr/debugging the live VIO pipeline:

  /cam0/image_raw  sensor_msgs/msg/Image  mono8, rectified left
  /cam1/image_raw  sensor_msgs/msg/Image  mono8, rectified right
  /imu0            sensor_msgs/msg/Imu    gyro rad/s, accel m/s^2

Run after `pip install -e .`, `pip install rosbags mcap`, and udev setup:

    python examples/record_ros2_mcap.py bags/zed2i_calib
    python examples/record_ros2_mcap.py bags/zed2i_calib --duration 120

The preview shows raw left/right frames so target visibility is not hidden by
rectification crop. By default the MCAP records rectified mono images; pass
--raw to record raw mono images for camera distortion calibration.
The default warmup lets the camera/sensor sync offset settle before writing.
Press q or Esc in the preview window to stop recording.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

from zed_open_capture import FPS, Resolution, sensors, stereo, video


NS_PER_MS = 1_000_000


RESOLUTIONS = {
    "HD2K": Resolution.HD2K,
    "HD1080": Resolution.HD1080,
    "HD720": Resolution.HD720,
    "VGA": Resolution.VGA,
}

FPS_VALUES = {
    15: FPS.FPS_15,
    30: FPS.FPS_30,
    60: FPS.FPS_60,
    100: FPS.FPS_100,
}

RECTIFY_MODES = {
    "HD2K": "2K",
    "HD1080": "FHD",
    "HD720": "HD",
    "VGA": "VGA",
}

STARTUP_CONSECUTIVE_FRAMES = 15
MAX_IMU_LEAD_NS = 100_000_000


class GapStats:
    def __init__(self, nominal_ns: int):
        self.nominal_ns = nominal_ns
        self.last_ts: int | None = None
        self.count = 0
        self.nonpositive = 0
        self.single_gaps = 0
        self.double_gaps = 0
        self.max_dt_ns = 0

    def add(self, timestamp_ns: int) -> None:
        if self.last_ts is None:
            self.last_ts = timestamp_ns
            self.count += 1
            return
        dt = timestamp_ns - self.last_ts
        self.last_ts = timestamp_ns
        self.count += 1
        self.max_dt_ns = max(self.max_dt_ns, dt)
        if dt <= 0:
            self.nonpositive += 1
            return
        if dt > 2.5 * self.nominal_ns:
            self.double_gaps += 1
        elif dt > 1.5 * self.nominal_ns:
            self.single_gaps += 1

    @property
    def dropped_estimate(self) -> int:
        return self.single_gaps + 2 * self.double_gaps

    def reset(self) -> None:
        self.last_ts = None
        self.count = 0
        self.nonpositive = 0
        self.single_gaps = 0
        self.double_gaps = 0
        self.max_dt_ns = 0


def ros_time(timestamp_ns: int, time_cls):
    return time_cls(sec=timestamp_ns // 1_000_000_000, nanosec=timestamp_ns % 1_000_000_000)


def make_header(timestamp_ns: int, frame_id: str, header_cls, time_cls):
    return header_cls(stamp=ros_time(timestamp_ns, time_cls), frame_id=frame_id)


def make_image(gray: np.ndarray, timestamp_ns: int, frame_id: str, classes):
    image_cls, header_cls, time_cls = classes
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError(f"expected mono8 image, got shape={gray.shape} dtype={gray.dtype}")
    h, w = gray.shape
    return image_cls(
        header=make_header(timestamp_ns, frame_id, header_cls, time_cls),
        height=h,
        width=w,
        encoding="mono8",
        is_bigendian=0,
        step=w,
        data=np.ascontiguousarray(gray).reshape(-1),
    )


def make_imu(sample, frame_id: str, classes):
    imu_cls, header_cls, time_cls, quat_cls, vec3_cls = classes
    return imu_cls(
        header=make_header(sample.timestamp, frame_id, header_cls, time_cls),
        orientation=quat_cls(x=0.0, y=0.0, z=0.0, w=1.0),
        orientation_covariance=np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        angular_velocity=vec3_cls(
            x=math.radians(sample.gx),
            y=math.radians(sample.gy),
            z=math.radians(sample.gz),
        ),
        angular_velocity_covariance=np.zeros(9, dtype=np.float64),
        linear_acceleration=vec3_cls(x=sample.ax, y=sample.ay, z=sample.az),
        linear_acceleration_covariance=np.zeros(9, dtype=np.float64),
    )


def make_imu_from_values(timestamp_ns: int, gx: float, gy: float, gz: float, ax: float, ay: float, az: float, frame_id: str, classes):
    imu_cls, header_cls, time_cls, quat_cls, vec3_cls = classes
    return imu_cls(
        header=make_header(timestamp_ns, frame_id, header_cls, time_cls),
        orientation=quat_cls(x=0.0, y=0.0, z=0.0, w=1.0),
        orientation_covariance=np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        angular_velocity=vec3_cls(x=gx, y=gy, z=gz),
        angular_velocity_covariance=np.zeros(9, dtype=np.float64),
        linear_acceleration=vec3_cls(x=ax, y=ay, z=az),
        linear_acceleration_covariance=np.zeros(9, dtype=np.float64),
    )


def draw_preview(left_bgr: np.ndarray, right_bgr: np.ndarray, text: str) -> np.ndarray:
    left_vis = left_bgr.copy()
    right_vis = right_bgr.copy()
    vis = np.hstack([left_vis, right_vis])
    h, w = left_bgr.shape[:2]
    cv2.line(vis, (w, 0), (w, h - 1), (0, 255, 255), 1)
    cv2.putText(
        vis,
        text,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        "cam0",
        (12, h - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        "cam1",
        (w + 12, h - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis


def main() -> int:
    parser = argparse.ArgumentParser(description="Record rectified ZED stereo + IMU to ROS2 MCAP")
    parser.add_argument("output", type=Path, help="Output rosbag2 directory")
    parser.add_argument("--resolution", choices=list(RESOLUTIONS), default="HD720")
    parser.add_argument("--fps", type=int, choices=list(FPS_VALUES), default=60)
    parser.add_argument("--dev-id", type=int, default=-1)
    parser.add_argument("--duration", type=float, help="Stop after this many seconds")
    parser.add_argument("--max-frames", type=int, help="Stop after this many stereo frames")
    parser.add_argument("--overwrite", action="store_true", help="Remove existing output first")
    parser.add_argument("--no-preview", action="store_true", help="Disable live OpenCV preview")
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Record raw mono left/right images instead of rectified mono images",
    )
    parser.add_argument(
        "--warmup",
        type=float,
        default=5.0,
        help="Preview but do not write data for this many seconds after enabling sync",
    )
    args = parser.parse_args()

    if args.output.exists():
        if not args.overwrite:
            print(f"{args.output} exists; use --overwrite", file=sys.stderr)
            return 2
        shutil.rmtree(args.output)

    video_capture = video.open_video(
        resolution=RESOLUTIONS[args.resolution],
        fps=FPS_VALUES[args.fps],
        dev_id=args.dev_id,
    )
    sensor_capture = sensors.open_sensors(sn=video_capture.serial_number)

    rectify_cfg = stereo.StereoConfig(mode=RECTIFY_MODES[args.resolution])
    rectify = stereo.build_pipeline(rectify_cfg)
    typestore = get_typestore(Stores.ROS2_JAZZY)
    image_cls = typestore.types["sensor_msgs/msg/Image"]
    imu_cls = typestore.types["sensor_msgs/msg/Imu"]
    header_cls = typestore.types["std_msgs/msg/Header"]
    time_cls = typestore.types["builtin_interfaces/msg/Time"]
    quat_cls = typestore.types["geometry_msgs/msg/Quaternion"]
    vec3_cls = typestore.types["geometry_msgs/msg/Vector3"]
    image_classes = (image_cls, header_cls, time_cls)
    imu_classes = (imu_cls, header_cls, time_cls, quat_cls, vec3_cls)

    imu_queue: deque = deque()
    stop = threading.Event()
    lock = threading.Lock()
    imu_count = 0
    imu_sync_count = 0
    imu_stats = GapStats(round(2.5 * NS_PER_MS))
    cam_stats = GapStats(round((1000 / args.fps) * NS_PER_MS))

    def pump_imu():
        nonlocal imu_count, imu_sync_count
        for sample in sensors.imu_stream(sensor_capture, timeout_us=2000):
            if stop.is_set():
                return
            with lock:
                imu_queue.append(sample)
                imu_count += 1
                imu_stats.add(sample.timestamp)
                if sample.sync:
                    imu_sync_count += 1

    threading.Thread(target=pump_imu, daemon=True).start()
    sync_enabled = video_capture.enable_sensor_sync(sensor_capture)

    print(
        f"[zed] video sn={video_capture.serial_number} dev={video_capture.device_name} "
        f"sensor sn={sensor_capture.serial_number} sync_enabled={sync_enabled}"
    )
    print(
        f"[rectify] mode={rectify_cfg.mode} eye={rectify.eye_w}x{rectify.eye_h} "
        f"baseline={rectify.baseline_mm / 1000:.4f}m"
    )
    print(f"[record] image_mode={'raw' if args.raw else 'rectified'}")

    frames = 0
    last_frame_ts = 0
    candidate_t0_ns = None
    startup_consecutive = 0
    t0_ns = None
    duplicate_frames = 0
    start_wall = time.time()
    last_report = start_wall
    preview = not args.no_preview
    if preview:
        cv2.namedWindow("record_ros2_mcap: raw stereo preview", cv2.WINDOW_NORMAL)

    try:
        with Writer(args.output, version=9, storage_plugin=StoragePlugin.MCAP) as writer:
            cam0_conn = writer.add_connection(
                "/cam0/image_raw", "sensor_msgs/msg/Image", typestore=typestore
            )
            cam1_conn = writer.add_connection(
                "/cam1/image_raw", "sensor_msgs/msg/Image", typestore=typestore
            )
            imu_conn = writer.add_connection("/imu0", "sensor_msgs/msg/Imu", typestore=typestore)

            while True:
                now = time.time()
                frame = video_capture.get_frame(100)
                if frame.timestamp == 0:
                    continue
                if frame.timestamp == last_frame_ts:
                    duplicate_frames += 1
                    continue
                last_frame_ts = frame.timestamp
                cam_stats.add(frame.timestamp)
                bgr = video.frame_to_bgr(frame)
                left_raw, right_raw = video.split_lr(bgr)

                if now - start_wall < args.warmup:
                    if preview:
                        with lock:
                            total_imu = imu_count
                            total_sync = imu_sync_count
                            imu_drops = imu_stats.dropped_estimate
                        text = (
                            f"WARMUP {args.warmup - (now - start_wall):4.1f}s  "
                            f"imu={total_imu} imu_drop~{imu_drops} sync={total_sync}"
                        )
                        cv2.imshow(
                            "record_ros2_mcap: raw stereo preview",
                            draw_preview(left_raw, right_raw, text),
                        )
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q") or key == 27:
                            break
                    with lock:
                        while len(imu_queue) > 1000:
                            imu_queue.popleft()
                    candidate_t0_ns = None
                    startup_consecutive = 0
                    continue

                if t0_ns is None:
                    if candidate_t0_ns is None:
                        candidate_t0_ns = frame.timestamp
                        startup_consecutive = 0
                        continue
                    frame_dt = frame.timestamp - candidate_t0_ns
                    expected_dt = round((1_000_000_000 / args.fps))
                    if not (0.5 * expected_dt <= frame_dt <= 1.5 * expected_dt):
                        candidate_t0_ns = frame.timestamp
                        startup_consecutive = 0
                        continue
                    startup_consecutive += 1
                    candidate_t0_ns = frame.timestamp
                    if startup_consecutive < STARTUP_CONSECUTIVE_FRAMES:
                        continue
                    t0_ns = frame.timestamp
                    with lock:
                        imu_queue.clear()
                        imu_stats.reset()
                    cam_stats.reset()
                    cam_stats.add(t0_ns)
                    start_wall = now
                    last_report = now
                    print(
                        f"[record] sync warmup complete; t0={t0_ns} ns "
                        f"stable_frames={startup_consecutive + 1}"
                    )
                    continue
                frame_stamp = frame.timestamp - t0_ns

                with lock:
                    ready = list(imu_queue)
                    imu_queue.clear()
                for sample in ready:
                    if sample.timestamp < t0_ns or sample.timestamp > frame.timestamp + MAX_IMU_LEAD_NS:
                        continue
                    imu_stamp = max(0, sample.timestamp - t0_ns)
                    imu_msg = make_imu_from_values(
                        imu_stamp,
                        math.radians(sample.gx),
                        math.radians(sample.gy),
                        math.radians(sample.gz),
                        sample.ax,
                        sample.ay,
                        sample.az,
                        "imu0",
                        imu_classes,
                    )
                    writer.write(
                        imu_conn,
                        imu_stamp,
                        typestore.serialize_cdr(imu_msg, "sensor_msgs/msg/Imu"),
                    )

                if args.raw:
                    left_gray = cv2.cvtColor(left_raw, cv2.COLOR_BGR2GRAY)
                    right_gray = cv2.cvtColor(right_raw, cv2.COLOR_BGR2GRAY)
                else:
                    left = cv2.remap(left_raw, rectify.m1x, rectify.m1y, cv2.INTER_LINEAR)
                    right = cv2.remap(right_raw, rectify.m2x, rectify.m2y, cv2.INTER_LINEAR)
                    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
                    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

                cam0_msg = make_image(left_gray, frame_stamp, "cam0", image_classes)
                cam1_msg = make_image(right_gray, frame_stamp, "cam1", image_classes)
                writer.write(
                    cam0_conn,
                    frame_stamp,
                    typestore.serialize_cdr(cam0_msg, "sensor_msgs/msg/Image"),
                )
                writer.write(
                    cam1_conn,
                    frame_stamp,
                    typestore.serialize_cdr(cam1_msg, "sensor_msgs/msg/Image"),
                )
                frames += 1

                now = time.time()
                elapsed = now - start_wall
                if preview:
                    with lock:
                        total_imu = imu_count
                        total_sync = imu_sync_count
                        imu_drops = imu_stats.dropped_estimate
                        cam_drops = cam_stats.dropped_estimate
                    preview_text = (
                        f"REC {elapsed:5.1f}s  frames={frames}  "
                        f"video={frames / elapsed:.1f}Hz  imu={total_imu / elapsed:.1f}Hz "
                        f"drop~ c{cam_drops}/i{imu_drops} sync={total_sync}"
                    )
                    cv2.imshow(
                        "record_ros2_mcap: raw stereo preview",
                        draw_preview(left_raw, right_raw, preview_text),
                    )
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        break

                if now - last_report >= 1.0:
                    with lock:
                        queued_imu = len(imu_queue)
                        total_imu = imu_count
                        total_sync = imu_sync_count
                        imu_drops = imu_stats.dropped_estimate
                        imu_max_ms = imu_stats.max_dt_ns / NS_PER_MS
                        cam_drops = cam_stats.dropped_estimate
                        cam_max_ms = cam_stats.max_dt_ns / NS_PER_MS
                        cam_nonpos = cam_stats.nonpositive
                    print(
                        f"[rec] {frames} stereo frames ({frames / elapsed:.1f} Hz), "
                        f"{total_imu} imu ({total_imu / elapsed:.1f} Hz), "
                        f"sync_pulses={total_sync}, imu_queue={queued_imu}, "
                        f"drop~ cam={cam_drops} imu={imu_drops}, "
                        f"max_dt_ms cam={cam_max_ms:.2f} imu={imu_max_ms:.2f}, "
                        f"dup_frames={duplicate_frames}, nonpos_cam={cam_nonpos}"
                    )
                    last_report = now

                if args.duration is not None and now - start_wall >= args.duration:
                    break
                if args.max_frames is not None and frames >= args.max_frames:
                    break
    finally:
        stop.set()
        if preview:
            cv2.destroyAllWindows()

    elapsed = time.time() - start_wall
    print(
        f"Done: {frames} stereo frames, {imu_count} imu samples, "
        f"{imu_sync_count} sync pulses in {elapsed:.1f}s -> "
        f"{args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
