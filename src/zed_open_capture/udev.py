"""Helper to install the ZED udev rule (`sudo zoc-install-udev`)."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
from importlib.resources import files

UDEV_DIR = pathlib.Path("/etc/udev/rules.d")
RULE_NAME = "99-zed.rules"


def install_main() -> int:
    if os.geteuid() != 0:
        # Re-exec under sudo for convenience.
        print("zoc-install-udev requires root; re-running under sudo.")
        return subprocess.call(["sudo", sys.executable, "-m", "zed_open_capture.udev"])

    src = files("zed_open_capture._resources").joinpath(RULE_NAME)
    dst = UDEV_DIR / RULE_NAME
    UDEV_DIR.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())
    print(f"wrote {dst}")
    subprocess.check_call(["udevadm", "control", "--reload"])
    subprocess.check_call(["udevadm", "trigger"])
    print("udev reloaded; unplug & replug the ZED USB cable to take effect.")
    return 0


if __name__ == "__main__":
    sys.exit(install_main())
