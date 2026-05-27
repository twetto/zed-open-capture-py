"""Stereo capture + rectification + StereoSGBM disparity / depth.

This module does not depend on the native bindings; it pulls frames from
/dev/video* via OpenCV and uses calibration parsed by `calib`. If you'd rather
get frames through the native VideoCapture, see `zed_open_capture.video`.
"""

from __future__ import annotations

import math
import pathlib
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .calib import CALIB_KEY, MODES, fetch_calibration, find_zed_serial, intrinsics, stereo_extrinsics

DEFAULT_DEVICE = "/dev/video4"
DEFAULT_MIN_DEPTH_MM = 500.0
DEFAULT_BLOCK_SIZE = 9


@dataclass
class StereoConfig:
    mode: str = "HD"
    device: str = DEFAULT_DEVICE
    min_depth_mm: float = DEFAULT_MIN_DEPTH_MM
    block_size: int = DEFAULT_BLOCK_SIZE
    snapshot_dir: pathlib.Path = field(default_factory=lambda: pathlib.Path.cwd() / "snapshots")


@dataclass
class StereoPipeline:
    eye_w: int
    eye_h: int
    fps: int
    m1x: np.ndarray
    m1y: np.ndarray
    m2x: np.ndarray
    m2y: np.ndarray
    Q: np.ndarray
    sgbm: "cv2.StereoSGBM"
    num_disp: int
    z_min_actual_mm: float
    baseline_mm: float
    f_rect: float


def build_pipeline(cfg: StereoConfig) -> StereoPipeline:
    if cfg.mode not in MODES:
        raise ValueError(f"unknown mode {cfg.mode!r}; choose from {list(MODES)}")
    full_w, full_h, fps = MODES[cfg.mode]
    eye_w, eye_h = full_w // 2, full_h

    serial = find_zed_serial()
    cp = fetch_calibration(serial)
    key = CALIB_KEY[cfg.mode]
    K1, D1 = intrinsics(cp, "LEFT", key)
    K2, D2 = intrinsics(cp, "RIGHT", key)
    R, T, baseline_mm = stereo_extrinsics(cp, key)

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, (eye_w, eye_h), R, T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
    )
    m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (eye_w, eye_h), cv2.CV_16SC2)
    m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (eye_w, eye_h), cv2.CV_16SC2)

    f_rect = float(P1[0, 0])
    num_disp = max(16, int(math.ceil(f_rect * baseline_mm / cfg.min_depth_mm / 16.0)) * 16)
    z_min_actual_mm = f_rect * baseline_mm / num_disp

    block = cfg.block_size
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disp, blockSize=block,
        P1=8 * 3 * block * block, P2=32 * 3 * block * block,
        disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2, preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return StereoPipeline(
        eye_w=eye_w, eye_h=eye_h, fps=fps,
        m1x=m1x, m1y=m1y, m2x=m2x, m2y=m2y, Q=Q,
        sgbm=sgbm, num_disp=num_disp,
        z_min_actual_mm=z_min_actual_mm, baseline_mm=baseline_mm, f_rect=f_rect,
    )


def open_v4l2(dev: str, w: int, h: int, fps: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {dev}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 1.0)
    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (aw, ah) != (w, h):
        raise RuntimeError(f"requested {w}x{h}, got {aw}x{ah}")
    return cap


def split_lr(frame: np.ndarray, eye_w: int) -> tuple[np.ndarray, np.ndarray]:
    return frame[:, :eye_w], frame[:, eye_w:]


def compute_disparity_depth(p: StereoPipeline, left: np.ndarray, right: np.ndarray):
    gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    disp = p.sgbm.compute(gl, gr).astype(np.float32) / 16.0
    valid = disp > 0
    xyz = cv2.reprojectImageTo3D(disp, p.Q, handleMissingValues=True)
    return disp, xyz[..., 2], valid


def colorize_disparity(disp: np.ndarray, num_disp: int, valid: np.ndarray) -> np.ndarray:
    d_norm = np.clip(disp / num_disp * 255, 0, 255).astype(np.uint8)
    out = cv2.applyColorMap(d_norm, cv2.COLORMAP_TURBO)
    out[~valid] = 0
    return out


def run_demo(cfg: StereoConfig) -> int:
    p = build_pipeline(cfg)
    print(f"[zed] eye {p.eye_w}x{p.eye_h} @ {p.fps} fps, baseline {p.baseline_mm:.3f} mm")
    print(f"[sgbm] f_rect={p.f_rect:.2f} numDisp={p.num_disp} "
          f"min_depth={p.z_min_actual_mm/1000:.3f} m")

    cap = open_v4l2(cfg.device, p.eye_w * 2, p.eye_h, p.fps)
    cursor = [p.eye_w // 2, p.eye_h // 2]

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_MOUSEMOVE:
            cursor[0], cursor[1] = x, y

    cv2.namedWindow("disparity", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("disparity", on_mouse)
    cv2.namedWindow("rectified-left", cv2.WINDOW_NORMAL)

    t_last, frames, fps_disp = time.time(), 0, 0.0
    depth_mm = np.zeros((p.eye_h, p.eye_w), dtype=np.float32)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[capture] frame read failed")
                break
            left_raw, right_raw = split_lr(frame, p.eye_w)
            left = cv2.remap(left_raw, p.m1x, p.m1y, cv2.INTER_LINEAR)
            right = cv2.remap(right_raw, p.m2x, p.m2y, cv2.INTER_LINEAR)

            disp, depth_mm, valid = compute_disparity_depth(p, left, right)
            disp_color = colorize_disparity(disp, p.num_disp, valid)

            x, y = cursor
            if 0 <= y < p.eye_h and 0 <= x < p.eye_w and valid[y, x]:
                z = float(depth_mm[y, x])
                label = f"depth @({x},{y}) = {z/1000:.2f} m"
            else:
                label = "depth = ?"
            cv2.drawMarker(disp_color, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
            cv2.putText(disp_color, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(disp_color, f"{fps_disp:5.1f} fps  {cfg.mode}",
                        (10, p.eye_h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)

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
                cfg.snapshot_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                cv2.imwrite(str(cfg.snapshot_dir / f"{stamp}_left.png"), left)
                cv2.imwrite(str(cfg.snapshot_dir / f"{stamp}_disp.png"), disp_color)
                np.save(cfg.snapshot_dir / f"{stamp}_depth_mm.npy", depth_mm)
                print(f"[snap] wrote {stamp}_*")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0
