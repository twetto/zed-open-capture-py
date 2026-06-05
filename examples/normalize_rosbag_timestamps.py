#!/usr/bin/env python3
"""Rewrite a rosbag with timestamps shifted so the first message is near zero.

This is useful for Kalibr, whose spline implementation can run into numerical
or buffer-margin issues with large epoch timestamps.

Examples:
    python examples/normalize_rosbag_timestamps.py in.bag out_zero.bag
    python examples/normalize_rosbag_timestamps.py in_ros2_dir out_zero_dir --dst-storage mcap
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from rosbags.highlevel import AnyReader
from rosbags.rosbag1 import Writer as Writer1
from rosbags.rosbag2 import StoragePlugin, Writer as Writer2
from rosbags.typesys import Stores, get_typestore


IMAGE = "sensor_msgs/msg/Image"
IMU = "sensor_msgs/msg/Imu"


def shift_stamp(msg, delta_ns: int):
    stamp = msg.header.stamp
    src_ns = int(stamp.sec) * 1_000_000_000 + int(getattr(stamp, "nanosec", getattr(stamp, "nsec", 0)))
    dst_ns = max(0, src_ns - delta_ns)
    stamp.sec = dst_ns // 1_000_000_000
    if hasattr(stamp, "nanosec"):
        stamp.nanosec = dst_ns % 1_000_000_000
    else:
        stamp.nsec = dst_ns % 1_000_000_000
    return msg


def serialize(typestore, msg, msgtype: str, ros1: bool) -> bytes:
    if ros1:
        return typestore.serialize_ros1(msg, msgtype)
    return typestore.serialize_cdr(msg, msgtype)


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize rosbag timestamps to start near zero")
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--src-typestore",
        choices=["ros1_noetic", "ros2_jazzy"],
        help="Override source typestore; defaults from source extension",
    )
    parser.add_argument(
        "--dst-storage",
        choices=["ros1", "sqlite3", "mcap"],
        help="Destination storage; defaults to ros1 for .bag outputs, otherwise mcap",
    )
    args = parser.parse_args()

    if not args.src.exists():
        print(f"{args.src} does not exist", file=sys.stderr)
        return 2
    if args.dst.exists():
        if not args.overwrite:
            print(f"{args.dst} exists; use --overwrite", file=sys.stderr)
            return 2
        if args.dst.is_dir():
            shutil.rmtree(args.dst)
        else:
            args.dst.unlink()

    src_is_ros1 = args.src.suffix == ".bag"
    src_store = args.src_typestore or ("ros1_noetic" if src_is_ros1 else "ros2_jazzy")
    typestore = get_typestore(Stores.ROS1_NOETIC if src_store == "ros1_noetic" else Stores.ROS2_JAZZY)

    dst_storage = args.dst_storage or ("ros1" if args.dst.suffix == ".bag" else "mcap")
    dst_is_ros1 = dst_storage == "ros1"

    with AnyReader([args.src], default_typestore=typestore) as reader:
        first_ts = min(ts for _, ts, _ in reader.messages())
        print(f"source first timestamp: {first_ts} ns")

    def copy_connections(reader, writer):
        mapping = {}
        for conn in reader.connections:
            mapping[conn.id] = writer.add_connection(conn.topic, conn.msgtype, typestore=typestore)
        return mapping

    with AnyReader([args.src], default_typestore=typestore) as reader:
        if dst_is_ros1:
            with Writer1(args.dst) as writer:
                conns = copy_connections(reader, writer)
                for conn, ts, raw in reader.messages():
                    out_ts = max(0, ts - first_ts)
                    if conn.msgtype in (IMAGE, IMU):
                        msg = reader.deserialize(raw, conn.msgtype)
                        msg = shift_stamp(msg, first_ts)
                        raw = serialize(typestore, msg, conn.msgtype, ros1=True)
                    writer.write(conns[conn.id], out_ts, raw)
        else:
            plugin = StoragePlugin.MCAP if dst_storage == "mcap" else StoragePlugin.SQLITE3
            with Writer2(args.dst, version=9, storage_plugin=plugin) as writer:
                conns = copy_connections(reader, writer)
                for conn, ts, raw in reader.messages():
                    out_ts = max(0, ts - first_ts)
                    if conn.msgtype in (IMAGE, IMU):
                        msg = reader.deserialize(raw, conn.msgtype)
                        msg = shift_stamp(msg, first_ts)
                        raw = serialize(typestore, msg, conn.msgtype, ros1=False)
                    writer.write(conns[conn.id], out_ts, raw)

    print(f"wrote {args.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
