#!/usr/bin/env python3
"""Report camera and IMU timestamp irregularities in a ROS1/ROS2 bag."""

from __future__ import annotations

import argparse
import bisect
from collections import Counter
from pathlib import Path
from statistics import mean, median, pstdev

from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


TOPICS = ("/cam0/image_raw", "/cam1/image_raw", "/imu0")


def stamp_ns(msg) -> int:
    stamp = msg.header.stamp
    nsec = getattr(stamp, "nanosec", getattr(stamp, "nsec", 0))
    return int(stamp.sec) * 1_000_000_000 + int(nsec)


def summarize(topic: str, times: list[int], nominal_ms: float | None) -> None:
    print(f"\n{topic}: count={len(times)}")
    if len(times) < 2:
        return

    dts = [b - a for a, b in zip(times, times[1:])]
    dts_ms = [dt / 1_000_000 for dt in dts]
    med_ns = median(dts)
    print(f"  duration: {(times[-1] - times[0]) / 1e9:.6f} s")
    print(
        "  dt ms: "
        f"mean={mean(dts_ms):.6f} median={median(dts_ms):.6f} "
        f"std={pstdev(dts_ms):.6f} min={min(dts_ms):.6f} max={max(dts_ms):.6f}"
    )
    print(f"  nonpositive dt: {sum(1 for dt in dts if dt <= 0)}")

    ref_ns = int(round((nominal_ms or (med_ns / 1e6)) * 1_000_000))
    single = sum(1 for dt in dts if 1.5 * ref_ns < dt <= 2.5 * ref_ns)
    double = sum(1 for dt in dts if dt > 2.5 * ref_ns)
    print(f"  gap estimate: single={single} double_or_more={double} dropped~={single + 2 * double}")

    bins = Counter(round(dt / 1_000_000, 1) for dt in dts)
    common = ", ".join(f"{k:.1f}ms:{v}" for k, v in sorted(bins.items()) if v)
    print(f"  dt histogram: {common}")

    largest = sorted(enumerate(dts), key=lambda item: item[1], reverse=True)[:10]
    print("  largest gaps:")
    for idx, dt in largest:
        print(f"    {idx}->{idx + 1}: {dt / 1e6:.3f} ms at {times[idx] / 1e9:.6f} s")


def report_pair_offsets(cam0: list[int], cam1: list[int]) -> None:
    n = min(len(cam0), len(cam1))
    if not n:
        return
    offsets = [(cam1[i] - cam0[i]) / 1e6 for i in range(n)]
    print("\ncam1 - cam0 by index:")
    print(
        f"  n={n} mean={mean(offsets):.6f} ms median={median(offsets):.6f} ms "
        f"std={pstdev(offsets):.6f} ms min={min(offsets):.6f} ms max={max(offsets):.6f} ms"
    )


def report_nearest_imu(cam0: list[int], imu: list[int]) -> None:
    if not cam0 or not imu:
        return
    offsets = []
    for timestamp in cam0:
        idx = bisect.bisect_left(imu, timestamp)
        choices = []
        if idx < len(imu):
            choices.append(imu[idx] - timestamp)
        if idx:
            choices.append(imu[idx - 1] - timestamp)
        offsets.append(min(choices, key=abs) / 1e6)
    print("\nnearest IMU to cam0:")
    print(
        f"  mean={mean(offsets):.6f} ms median={median(offsets):.6f} ms "
        f"std={pstdev(offsets):.6f} ms min={min(offsets):.6f} ms max={max(offsets):.6f} ms"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--cam-fps", type=float, default=30.0)
    parser.add_argument("--imu-hz", type=float, default=400.0)
    parser.add_argument(
        "--store",
        choices=["auto", "ros1_noetic", "ros2_jazzy"],
        default="auto",
        help="Typestore to use when reading the bag.",
    )
    args = parser.parse_args()

    if not args.bag.exists():
        parser.error(f"{args.bag} does not exist")

    store = args.store
    if store == "auto":
        store = "ros1_noetic" if args.bag.suffix == ".bag" else "ros2_jazzy"
    typestore = get_typestore(Stores.ROS1_NOETIC if store == "ros1_noetic" else Stores.ROS2_JAZZY)

    data: dict[str, list[int]] = {topic: [] for topic in TOPICS}
    bag_times: dict[str, list[int]] = {topic: [] for topic in TOPICS}
    with AnyReader([args.bag], default_typestore=typestore) as reader:
        conns = [conn for conn in reader.connections if conn.topic in TOPICS]
        print("connections:")
        for conn in conns:
            print(f"  {conn.topic} {conn.msgtype} count={conn.msgcount}")
        for conn, ts, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            data[conn.topic].append(stamp_ns(msg))
            bag_times[conn.topic].append(ts)

    cam_nominal_ms = 1000.0 / args.cam_fps
    imu_nominal_ms = 1000.0 / args.imu_hz
    summarize("/cam0/image_raw header", data["/cam0/image_raw"], cam_nominal_ms)
    summarize("/cam1/image_raw header", data["/cam1/image_raw"], cam_nominal_ms)
    summarize("/imu0 header", data["/imu0"], imu_nominal_ms)
    report_pair_offsets(data["/cam0/image_raw"], data["/cam1/image_raw"])
    report_nearest_imu(data["/cam0/image_raw"], data["/imu0"])

    print("\nbag timestamp sanity:")
    for topic in TOPICS:
        if data[topic] and bag_times[topic]:
            diffs = [(bag - hdr) / 1e6 for bag, hdr in zip(bag_times[topic], data[topic])]
            print(
                f"  {topic}: bag-header median={median(diffs):.6f} ms "
                f"min={min(diffs):.6f} max={max(diffs):.6f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
