"""Python bindings for Stereolabs zed-open-capture (CPU-only).

The C++ classes are accessible directly from the native module:

    from zed_open_capture import SensorCapture, VideoCapture, VideoParams
    from zed_open_capture import Verbosity, Resolution, FPS, CamSide

Higher-level Python helpers:

    from zed_open_capture import calib, stereo, sensors, video
"""

from __future__ import annotations

from ._native import (  # noqa: F401
    CamSide,
    EnvSample,
    FPS,
    Frame,
    ImuSample,
    MagSample,
    Resolution,
    SampleStatus,
    SensorCapture,
    TempSample,
    Verbosity,
    VideoCapture,
    VideoParams,
)

from . import calib, sensors, stereo, video  # noqa: F401

__all__ = [
    # Native module re-exports
    "CamSide", "EnvSample", "FPS", "Frame", "ImuSample", "MagSample",
    "Resolution", "SampleStatus", "SensorCapture", "TempSample",
    "Verbosity", "VideoCapture", "VideoParams",
    # Python-side helpers
    "calib", "sensors", "stereo", "video",
]
