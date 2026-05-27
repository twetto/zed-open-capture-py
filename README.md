# zed-open-capture-py

Python bindings for Stereolabs' [`zed-open-capture`](https://github.com/stereolabs/zed-open-capture) — read images and sensors from ZED 2 / 2i / Mini / X cameras **without CUDA or the ZED SDK**. Pure CPU, works on AMD laptops, Jetson, Raspberry Pi, etc.

## What's wrapped

| Component | Module | Status |
|---|---|---|
| `SensorCapture` (IMU, magnetometer, environment, camera-temp) | `zed_open_capture.SensorCapture` | ✓ |
| `VideoCapture` (raw YUV422 frames + sensor sync) | `zed_open_capture.VideoCapture` | ✓ |
| Camera controls (brightness/contrast/gain/exposure/white-balance/AEC-AGC/LED/gamma/hue/saturation/sharpness) | `VideoCapture.set_*/get_*` | ✓ |
| Stereo rectification + StereoSGBM disparity / depth | `zed_open_capture.stereo` (OpenCV-based, no CUDA) | ✓ |
| Stereolabs calibration server fetch + parsing | `zed_open_capture.calib` | ✓ |
| ROI for AEC/AGC, ISP register dumps, low-level GPIO/register access | — | not v1 |

## Install

System packages (Arch shown; equivalents on apt/dnf):
```
sudo pacman -S cmake libusb hidapi opencv
```

Then:
```
git clone --recursive <repo-url> zed-open-capture-py
cd zed-open-capture-py
pip install .
sudo zoc-install-udev    # one-time: writes /etc/udev/rules.d/99-zed.rules
# unplug & replug ZED USB
```

## Quick start

```python
from zed_open_capture import SensorCapture, Verbosity, SampleStatus

s = SensorCapture(Verbosity.ERROR)
serials = s.device_list()
s.initialize()
while True:
    imu = s.get_imu(2000)
    if imu.valid == SampleStatus.NEW_VAL:
        print(imu.ax, imu.ay, imu.az, imu.gx, imu.gy, imu.gz)
```

```python
from zed_open_capture import VideoCapture, VideoParams, Resolution, FPS
from zed_open_capture.video import frame_to_bgr, split_lr

p = VideoParams(); p.resolution = Resolution.HD720; p.fps = FPS.FPS_60
vc = VideoCapture(p); vc.initialize()
f = vc.get_frame(100)
bgr = frame_to_bgr(f)
left, right = split_lr(bgr)
```

## Console scripts

| Command | What it does |
|---|---|
| `zoc-stereo`        | Rectified stereo + StereoSGBM disparity / depth (OpenCV via `/dev/video*`). |
| `zoc-sensors`       | Print live IMU + mag + env + temp samples. |
| `zoc-stereo-imu`    | `zoc-stereo` with a live IMU overlay on the disparity window. |
| `zoc-install-udev`  | Write the ZED udev rule and reload udev. Requires sudo. |

## Used as a git submodule

```
cd <your-project>
git submodule add <repo-url> third_party/zed-open-capture-py
git submodule update --init --recursive
pip install -e ./third_party/zed-open-capture-py
```

After install, `import zed_open_capture` works from anywhere in your project.
