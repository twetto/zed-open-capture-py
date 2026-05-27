"""High-level helpers around the native SensorCapture class."""

from __future__ import annotations

from typing import Iterator

from ._native import (
    EnvSample,
    ImuSample,
    MagSample,
    SampleStatus,
    SensorCapture,
    TempSample,
    Verbosity,
)


def open_sensors(sn: int = -1, verbose: Verbosity = Verbosity.ERROR) -> SensorCapture:
    """Open the first available (or specified) ZED sensor stream.

    Raises RuntimeError if no device is found or initialization fails.
    """
    s = SensorCapture(verbose)
    devs = s.device_list()
    if not devs:
        raise RuntimeError("no ZED HID device found (vendor 2b03)")
    if not s.initialize(sn):
        raise RuntimeError(f"SensorCapture.initialize({sn}) failed")
    return s


def imu_stream(s: SensorCapture, timeout_us: int = 2000) -> Iterator[ImuSample]:
    """Yield each new IMU sample as it arrives. Iterates forever; break to stop."""
    last_ts = 0
    while True:
        sample = s.get_imu(timeout_us)
        if sample.valid == SampleStatus.NEW_VAL and sample.timestamp != last_ts:
            last_ts = sample.timestamp
            yield sample


__all__ = [
    "EnvSample", "ImuSample", "MagSample", "TempSample",
    "SampleStatus", "SensorCapture", "Verbosity",
    "open_sensors", "imu_stream",
]
