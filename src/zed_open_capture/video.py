"""High-level helpers around the native VideoCapture class.

Note on frame buffer ownership: get_frame() returns a numpy view that points
INTO the C++ side's internal buffer. The buffer is recycled on the next call.
If you need to keep the data, copy it (e.g. `np.asarray(frame.data).copy()`).
"""

from __future__ import annotations

import cv2
import numpy as np

from ._native import (
    FPS,
    Frame,
    Resolution,
    VideoCapture,
    VideoParams,
    Verbosity,
)


def open_video(
    resolution: Resolution = Resolution.HD720,
    fps: FPS = FPS.FPS_60,
    verbose: Verbosity = Verbosity.ERROR,
    dev_id: int = -1,
) -> VideoCapture:
    """Open a ZED video stream with the given resolution / fps.

    Raises RuntimeError if initialization fails (camera not present, busy, etc.).
    """
    p = VideoParams()
    p.resolution = resolution
    p.fps = fps
    p.verbose = verbose
    vc = VideoCapture(p)
    if not vc.initialize(dev_id):
        raise RuntimeError(f"VideoCapture.initialize({dev_id}) failed")
    return vc


def frame_to_bgr(frame: Frame) -> np.ndarray:
    """Convert a YUV422-packed Frame to a side-by-side BGR numpy array (copy)."""
    yuv = np.asarray(frame.data)            # (H, W, 2), view into C++ buffer
    if yuv.size == 0:
        raise RuntimeError("empty frame")
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_YUYV)


def split_lr(bgr_side_by_side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a ZED side-by-side BGR frame into (left, right)."""
    w = bgr_side_by_side.shape[1] // 2
    return bgr_side_by_side[:, :w], bgr_side_by_side[:, w:]


__all__ = [
    "FPS", "Frame", "Resolution", "VideoCapture", "VideoParams", "Verbosity",
    "open_video", "frame_to_bgr", "split_lr",
]
