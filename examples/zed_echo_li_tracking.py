#!/usr/bin/env python3
"""Live ZED tracking demo using echo-li's Rudolf-V frontend.

This mirrors echo-li's EuRoC tracking example, but replaces the EuRoC CSV/image
loader with live ZED video and IMU capture from zed_open_capture.

Run after `pip install -e .`, `pip install echo-li`, and `sudo zoc-install-udev`:

    python examples/zed_echo_li_tracking.py
    python examples/zed_echo_li_tracking.py --config /path/to/echo_li_vio.yaml
    python examples/zed_echo_li_tracking.py --no-display

The default calibration is the Kalibr camchain in configs/kalibr_my_zed2i.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml

import echo_li
from zed_open_capture import FPS, Resolution, sensors, stereo as zed_stereo, video


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CAMCHAIN = ROOT / "configs" / "kalibr_my_zed2i" / "camchain-imucam.yaml"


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


def as_matrix(rows) -> np.ndarray:
    return np.array(rows, dtype=np.float64).reshape(4, 4)


def load_camera_config(path: Path, cam: str = "cam0"):
    """Read a Kalibr camchain or EuRoC sensor.yaml.

    Kalibr uses:
      - T_cam_imu: point in IMU/body coordinates -> point in camera coordinates
      - distortion_coeffs

    EuRoC sensor.yaml uses:
      - T_BS: point in body/IMU coordinates -> point in sensor/camera coordinates
      - distortion_coefficients

    For echo_li.VIOFilter.set_camera_extrinsics(), both T_cam_imu and T_BS are
    the same direction, so no inversion is applied.
    """
    with open(path) as f:
        cfg = yaml.safe_load(f)

    if cam in cfg:
        ccfg = cfg[cam]
        w, h = ccfg["resolution"]
        fx, fy, cx, cy = ccfg["intrinsics"]
        dist_model = ccfg.get("distortion_model")
        dist_coeffs = ccfg.get("distortion_coeffs", [])
        t_cam_imu = as_matrix(ccfg["T_cam_imu"]) if "T_cam_imu" in ccfg else None
        return w, h, fx, fy, cx, cy, dist_model, dist_coeffs, t_cam_imu

    w, h = cfg["resolution"]
    fx, fy, cx, cy = cfg["intrinsics"]
    dist_model = cfg.get("distortion_model")
    dist_coeffs = cfg.get("distortion_coefficients", [])
    t_bs = None
    if "T_BS" in cfg and "data" in cfg["T_BS"]:
        t_bs = np.array(cfg["T_BS"]["data"], dtype=np.float64).reshape(4, 4)
    return w, h, fx, fy, cx, cy, dist_model, dist_coeffs, t_bs


def stereo_enabled(config_path: str | None) -> bool:
    if not config_path:
        return False
    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}
    stereo_cfg = cfg.get("Stereo") or {}
    return bool(stereo_cfg.get("enabled", False))


def euroc_sensor_text(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    t_sensor_body: np.ndarray,
) -> str:
    """Build the line-oriented EuRoC sensor.yaml text Rudolf's stereo parser expects."""
    intrinsics = ", ".join(f"{v:.12g}" for v in (fx, fy, cx, cy))
    resolution = f"{width}, {height}"
    t_data = ", ".join(f"{v:.12g}" for v in t_sensor_body.reshape(-1))
    return "\n".join(
        [
            "camera_model: pinhole",
            f"intrinsics: [{intrinsics}]",
            "distortion_model: radtan",
            "distortion_coefficients: [0, 0, 0, 0]",
            f"resolution: [{resolution}]",
            "T_BS:",
            "  cols: 4",
            "  rows: 4",
            f"  data: [{t_data}]",
            "",
        ]
    )


def write_rectified_stereo_yamls(
    tmp_dir: Path,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    baseline_m: float,
) -> tuple[Path, Path]:
    cam0_yaml = tmp_dir / "cam0_sensor.yaml"
    cam1_yaml = tmp_dir / "cam1_sensor.yaml"
    t_body_cam0 = np.eye(4, dtype=np.float64)
    t_body_cam1 = np.eye(4, dtype=np.float64)
    t_body_cam1[0, 3] = baseline_m
    cam0_yaml.write_text(euroc_sensor_text(width, height, fx, fy, cx, cy, t_body_cam0))
    cam1_yaml.write_text(euroc_sensor_text(width, height, fx, fy, cx, cy, t_body_cam1))
    return cam0_yaml, cam1_yaml


def make_echo_camera(fx, fy, cx, cy, dist_model, dist_coeffs):
    if dist_model and "rad" in dist_model.lower() and len(dist_coeffs) >= 4:
        return echo_li.RadTanCamera(fx, fy, cx, cy, *dist_coeffs[:4])
    return echo_li.PinholeCamera(fx, fy, cx, cy)


def draw_features(gray: np.ndarray, features, frame_count: int, stats, fps: float) -> np.ndarray:
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for f in features:
        x, y = int(f["x"]), int(f["y"])
        cv2.circle(vis, (x, y), 3, (0, 255, 255), -1)
        cv2.putText(
            vis,
            str(f["id"] % 1000),
            (x + 4, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (0, 200, 200),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        vis,
        f"frame {frame_count}  tracked {stats['tracked']}  total {stats['total']}  "
        f"{stats['timing_ms']:.1f}ms  {fps:.1f} fps",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    return vis


def main() -> int:
    parser = argparse.ArgumentParser(description="Live ZED echo-li tracking demo")
    parser.add_argument("--camera-yaml", type=Path, default=DEFAULT_CAMCHAIN)
    parser.add_argument("--camera", default="cam0", help="Camera key in a Kalibr camchain")
    parser.add_argument("--config", help="Optional echo-li YAML config for VIOFilter")
    parser.add_argument("--max-features", type=int, default=200)
    parser.add_argument("--resolution", choices=list(RESOLUTIONS), default="HD720")
    parser.add_argument("--fps", type=int, choices=list(FPS_VALUES), default=60)
    parser.add_argument("--dev-id", type=int, default=-1)
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV window")
    parser.add_argument(
        "--trajectory",
        action="store_true",
        help="Show live VIO trajectory and landmarks with PyQtGraph (requires --config)",
    )
    args = parser.parse_args()

    calib_w, calib_h, _, _, _, _, _, _, t_cam_imu = load_camera_config(
        args.camera_yaml, args.camera
    )
    rectify_cfg = zed_stereo.StereoConfig(mode=RECTIFY_MODES[args.resolution])
    rectify = zed_stereo.build_pipeline(rectify_cfg)
    w, h = rectify.eye_w, rectify.eye_h
    fx = fy = float(rectify.Q[2, 3])
    cx = float(-rectify.Q[0, 3])
    cy = float(-rectify.Q[1, 3])
    dist_model = "radtan"
    dist_coeffs = [0.0, 0.0, 0.0, 0.0]
    if (calib_w, calib_h) != (w, h):
        raise RuntimeError(
            f"{args.camera_yaml} expects {calib_w}x{calib_h} per eye, but "
            f"{args.resolution} rectifies to {w}x{h}"
        )
    print(f"Rectified camera: {w}x{h}  fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")
    print("Distortion: rectified pinhole [0, 0, 0, 0]")
    if t_cam_imu is not None:
        print("Camera extrinsics loaded as Kalibr T_cam_imu")

    if args.config:
        frontend_config = echo_li.FrontendConfig.from_yaml(args.config)
    else:
        frontend_config = echo_li.FrontendConfig(max_features=args.max_features)
    frontend_config.set_camera(fx, fy, cx, cy, w, h, dist_coeffs if dist_coeffs else [])
    tracker = echo_li.Frontend(frontend_config, w, h)
    print(f"Frontend: {tracker}")

    vio = None
    stereo = None
    stereo_tmp = None
    visualiser = None
    use_stereo = stereo_enabled(args.config)
    print("Preview: displaying Rudolf-V preprocessed frames")
    if args.config:
        camera = make_echo_camera(fx, fy, cx, cy, dist_model, dist_coeffs)
        vio = echo_li.VIOFilter(args.config, camera)
        if t_cam_imu is not None:
            # echo-li's camera_offset is composed as T_world_cam = T_world_imu * T_imu_cam.
            # Kalibr T_cam_imu maps IMU/body -> camera, so invert it for VIO.
            vio.set_camera_extrinsics(np.linalg.inv(t_cam_imu))
            print("VIO camera offset set as T_imu_cam = inv(T_cam_imu)")
        print(f"VIO filter loaded from {args.config}")
        if use_stereo:
            stereo_tmp = tempfile.TemporaryDirectory(prefix="zoc-echo-li-stereo-")
            cam0_yaml, cam1_yaml = write_rectified_stereo_yamls(
                Path(stereo_tmp.name),
                w,
                h,
                fx,
                fy,
                cx,
                cy,
                rectify.baseline_mm / 1000.0,
            )
            stereo = echo_li.Stereo.from_euroc(
                str(cam0_yaml),
                str(cam1_yaml),
                w,
                h,
                args.config,
            )
            print(f"Stereo: {stereo}")

    if args.trajectory:
        if vio is None:
            print("--trajectory requires --config")
        else:
            from visualiser import TrajectoryVisualiser

            visualiser = TrajectoryVisualiser()

    sensor_capture = sensors.open_sensors()
    video_capture = video.open_video(
        resolution=RESOLUTIONS[args.resolution],
        fps=FPS_VALUES[args.fps],
        dev_id=args.dev_id,
    )
    video_capture.enable_sensor_sync(sensor_capture)
    print(
        f"[zed] video sn={video_capture.serial_number} dev={video_capture.device_name} "
        f"sensor sn={sensor_capture.serial_number}"
    )
    print(
        f"[rectify] mode={rectify_cfg.mode} eye={rectify.eye_w}x{rectify.eye_h} "
        f"baseline={rectify.baseline_mm / 1000:.4f}m"
    )

    imu_queue: deque = deque()
    recent_imu_ts: deque[int] = deque(maxlen=200)
    latest_imu = {"have": False, "a": (0.0, 0.0, 0.0), "g": (0.0, 0.0, 0.0)}
    lock = threading.Lock()
    stop = threading.Event()

    def pump_imu():
        for sample in sensors.imu_stream(sensor_capture, timeout_us=2000):
            if stop.is_set():
                return
            stamp = sample.timestamp * 1e-9
            with lock:
                imu_queue.append((stamp, sample))
                recent_imu_ts.append(sample.timestamp)
                latest_imu["have"] = True
                latest_imu["a"] = (sample.ax, sample.ay, sample.az)
                latest_imu["g"] = (sample.gx, sample.gy, sample.gz)

    threading.Thread(target=pump_imu, daemon=True).start()

    show = not args.no_display
    if show:
        cv2.namedWindow("ECHO-LI ZED Tracking", cv2.WINDOW_NORMAL)

    frame_count = 0
    t_start = time.time()
    fps_disp = 0.0
    last_frame_ts = 0

    try:
        while True:
            frame = video_capture.get_frame(100)
            if frame.timestamp == 0 or frame.timestamp == last_frame_ts:
                continue
            last_frame_ts = frame.timestamp
            stamp = frame.timestamp * 1e-9

            if vio:
                with lock:
                    ready = []
                    while imu_queue and imu_queue[0][0] <= stamp:
                        ready.append(imu_queue.popleft())
                for imu_stamp, imu in ready:
                    vio.process_imu(
                        imu_stamp,
                        [math.radians(imu.gx), math.radians(imu.gy), math.radians(imu.gz)],
                        [imu.ax, imu.ay, imu.az],
                    )
            else:
                with lock:
                    while len(imu_queue) > 1000:
                        imu_queue.popleft()

            bgr = video.frame_to_bgr(frame)
            left_raw, right_raw = video.split_lr(bgr)
            left = cv2.remap(left_raw, rectify.m1x, rectify.m1y, cv2.INTER_LINEAR)
            right = cv2.remap(right_raw, rectify.m2x, rectify.m2y, cv2.INTER_LINEAR)
            if left.shape[1] != w or left.shape[0] != h:
                raise RuntimeError(
                    f"calibration expects {w}x{h} per eye, got {left.shape[1]}x{left.shape[0]}; "
                    "choose a matching --resolution or --camera-yaml"
                )
            gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY) if stereo else None

            features, stats = tracker.process(gray)
            preview_gray = tracker.preprocessed_image()
            if preview_gray is None:
                preview_gray = gray
            else:
                preview_gray = np.asarray(preview_gray)
            frame_count += 1

            priors = None
            if vio and vio.is_initialized:
                feature_uvs = {f["id"]: (f["x"], f["y"]) for f in features}
                if stereo is not None and right_gray is not None:
                    priors = dict(stereo.range_priors(right_gray, tracker))
                if priors:
                    vio.process_vision_with_depth_priors(stamp, feature_uvs, priors)
                else:
                    vio.process_vision(stamp, feature_uvs)
                if visualiser:
                    pos, _ = vio.get_pose()
                    landmarks = vio.get_landmarks()
                    landmark_dict = {int(k): np.array(v) for k, v in landmarks.items()}
                    visualiser.update(stamp, np.array(pos), landmark_dict)

            elapsed = time.time() - t_start
            if elapsed > 0:
                fps_disp = frame_count / elapsed

            if frame_count % 50 == 0:
                msg = (
                    f"[{frame_count:4d}] t={stamp:.3f}  tracked={stats['tracked']}  "
                    f"total={stats['total']}  {fps_disp:.1f} fps"
                )
                if vio and vio.is_initialized:
                    pos, _ = vio.get_pose()
                    msg += (
                        f"  vio=init vision={vio.vision_count} "
                        f"pos=({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:+.2f})"
                    )
                    if stereo is not None and priors is not None:
                        msg += f"  stereo_priors={len(priors)}"
                elif vio:
                    msg += "  vio=initializing"
                with lock:
                    recent = list(recent_imu_ts)
                    have_imu = latest_imu["have"]
                    a = latest_imu["a"]
                if have_imu and len(recent) >= 2:
                    span_s = (recent[-1] - recent[0]) * 1e-9
                    imu_hz = (len(recent) - 1) / span_s if span_s > 0 else 0.0
                    a_mag = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
                    msg += f"  imu={imu_hz:.1f}Hz |a|={a_mag:.2f}"
                print(msg)

            if show:
                vis = draw_features(preview_gray, features, frame_count, stats, fps_disp)
                cv2.imshow("ECHO-LI ZED Tracking", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
    finally:
        stop.set()
        if show:
            cv2.destroyAllWindows()
        if stereo_tmp is not None:
            stereo_tmp.cleanup()

    elapsed = time.time() - t_start
    fps = frame_count / elapsed if elapsed > 0 else 0.0
    print(f"\nDone: {frame_count} frames in {elapsed:.1f}s ({fps:.1f} fps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
