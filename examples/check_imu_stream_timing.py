#!/usr/bin/env python3
"""Poll the ZED IMU only and report timestamp gaps."""

from __future__ import annotations

import argparse
import time
from statistics import mean, median, pstdev

from zed_open_capture import sensors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--timeout-us", type=int, default=2000)
    parser.add_argument("--imu-hz", type=float, default=400.0)
    parser.add_argument("--report-every", type=float, default=1.0)
    args = parser.parse_args()

    capture = sensors.open_sensors()
    nominal_ns = int(round(1_000_000_000 / args.imu_hz))
    timestamps: list[int] = []
    sync_count = 0
    start = time.monotonic()
    last_report = start

    for sample in sensors.imu_stream(capture, timeout_us=args.timeout_us):
        now = time.monotonic()
        timestamps.append(sample.timestamp)
        if sample.sync:
            sync_count += 1

        if now - last_report >= args.report_every and len(timestamps) >= 2:
            dts = [b - a for a, b in zip(timestamps, timestamps[1:])]
            single = sum(1 for dt in dts if 1.5 * nominal_ns < dt <= 2.5 * nominal_ns)
            double = sum(1 for dt in dts if dt > 2.5 * nominal_ns)
            elapsed = now - start
            print(
                f"[imu] {len(timestamps)} samples ({len(timestamps) / elapsed:.1f} Hz), "
                f"sync={sync_count}, drop~={single + 2 * double}, "
                f"max_dt={max(dts) / 1e6:.3f} ms"
            )
            last_report = now

        if now - start >= args.duration:
            break

    if len(timestamps) < 2:
        print(f"Only collected {len(timestamps)} samples")
        return 1

    dts = [b - a for a, b in zip(timestamps, timestamps[1:])]
    dts_ms = [dt / 1e6 for dt in dts]
    single = sum(1 for dt in dts if 1.5 * nominal_ns < dt <= 2.5 * nominal_ns)
    double = sum(1 for dt in dts if dt > 2.5 * nominal_ns)
    print("\nsummary:")
    print(f"  samples: {len(timestamps)}")
    print(f"  duration: {(timestamps[-1] - timestamps[0]) / 1e9:.6f} s")
    print(f"  sync pulses: {sync_count}")
    print(
        "  dt ms: "
        f"mean={mean(dts_ms):.6f} median={median(dts_ms):.6f} "
        f"std={pstdev(dts_ms):.6f} min={min(dts_ms):.6f} max={max(dts_ms):.6f}"
    )
    print(f"  gap estimate: single={single} double_or_more={double} dropped~={single + 2 * double}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
