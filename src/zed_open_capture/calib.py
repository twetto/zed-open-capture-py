"""ZED camera calibration: serial lookup + Stereolabs server fetch + parsing.

This module is pure Python and does not require the native bindings; it works
offline once the per-serial calibration has been cached.
"""

from __future__ import annotations

import configparser
import math
import pathlib
import subprocess
import urllib.request

import numpy as np

CALIB_CACHE_DEFAULT = pathlib.Path.home() / ".cache" / "zed_open_capture"

# /dev/video* side-by-side modes for ZED 2 / 2i (full WxH @ fps; per-eye is W/2).
MODES: dict[str, tuple[int, int, int]] = {
    "VGA": (1344, 376, 100),
    "HD":  (2560, 720, 60),
    "FHD": (3840, 1080, 30),
    "2K":  (4416, 1242, 15),
}
CALIB_KEY: dict[str, str] = {"VGA": "VGA", "HD": "HD", "FHD": "FHD", "2K": "2K"}


def find_zed_serial() -> str:
    """Return the ZED serial number from the HID interface via udev."""
    out = subprocess.check_output(["udevadm", "info", "--export-db"], text=True)
    block: list[str] = []
    for line in out.splitlines() + [""]:
        if line == "":
            joined = "\n".join(block)
            if "ID_VENDOR_ID=2b03" in joined and (
                "ID_MODEL_ID=f881" in joined or "ID_MODEL_ID=f681" in joined
            ):
                for b in block:
                    if b.startswith("E: ID_SERIAL_SHORT="):
                        return b.split("=", 1)[1]
            block = []
        else:
            block.append(line)
    raise RuntimeError(
        "ZED HID interface not found in udev db "
        "(checked vendor 2b03, products f881/f681)"
    )


def fetch_calibration(
    serial: str,
    cache_dir: pathlib.Path | None = None,
) -> configparser.ConfigParser:
    """Download (and cache) the per-serial calibration file from Stereolabs."""
    cache_dir = cache_dir or CALIB_CACHE_DEFAULT
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"SN{serial}.conf"
    if not path.exists():
        url = f"https://www.stereolabs.com/developers/calib/?SN={serial}"
        with urllib.request.urlopen(url, timeout=10) as r:
            path.write_bytes(r.read())
    cp = configparser.ConfigParser()
    cp.read(path)
    return cp


def intrinsics(cp: configparser.ConfigParser, side: str, key: str):
    """Return (K, D) for side in {LEFT, RIGHT} at resolution key in {VGA,HD,FHD,2K}."""
    s = cp[f"{side}_CAM_{key}"]
    fx, fy, cx, cy = (float(s[k]) for k in ("fx", "fy", "cx", "cy"))
    k1, k2, p1, p2, k3 = (float(s[k]) for k in ("k1", "k2", "p1", "p2", "k3"))
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    D = np.array([k1, k2, p1, p2, k3], dtype=np.float64)
    return K, D


def stereo_extrinsics(cp: configparser.ConfigParser, key: str):
    """Return (R, T, baseline_mm) for the stereo pair.

    R: rotation of right camera relative to left, built from RX/CV/RZ as Rz*Ry*Rx.
    T: translation in millimetres (matches the .conf convention).
    """
    st = cp["STEREO"]
    baseline_mm = float(st["Baseline"])
    ty = float(st["TY"])
    tz = float(st["TZ"])
    rx = float(st[f"RX_{key}"])
    ry = float(st[f"CV_{key}"])
    rz = float(st[f"RZ_{key}"])
    cx_, sx_ = math.cos(rx), math.sin(rx)
    cy_, sy_ = math.cos(ry), math.sin(ry)
    cz_, sz_ = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx_, -sx_], [0, sx_, cx_]])
    Ry = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
    Rz = np.array([[cz_, -sz_, 0], [sz_, cz_, 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    T = np.array([-baseline_mm, ty, tz], dtype=np.float64)
    return R, T, baseline_mm
