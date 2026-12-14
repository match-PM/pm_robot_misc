"""ROS image stream recording and metadata persistence."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import statistics
import tempfile
import threading
import time
from typing import Any, Callable, Optional

from cv_bridge import CvBridge
import cv2
import numpy as np
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
from rclpy.qos import ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image


SUPPORTED_IMAGE_TYPES = {
    "sensor_msgs/msg/Image": Image,
    "sensor_msgs/msg/CompressedImage": CompressedImage,
}


def iso_utc(timestamp_ns: int) -> str:
    """Return a nanosecond timestamp as an ISO-8601 UTC string."""
    seconds, nanoseconds = divmod(timestamp_ns, 1_000_000_000)
    value = datetime.fromtimestamp(seconds, tz=timezone.utc)
    return f"{value:%Y-%m-%dT%H:%M:%S}.{nanoseconds:09d}Z"



def safe_topic_name(topic: str) -> str:
    """Convert a ROS topic name into a portable file stem."""
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", topic.strip("/"))
    return stem.strip("._") or "image"


def message_stamp_ns(message: Any) -> Optional[int]:
    """Read the standard message header timestamp when it is present."""
    try:
        stamp = message.header.stamp
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    except (AttributeError, TypeError, ValueError):
        return None


def frame_count_for_duration(duration_ns: int, timing_fps: float) -> int:
    """Return the cumulative encoded-frame target for a timeline duration."""
    return max(0, round(duration_ns * timing_fps / 1_000_000_000))


@dataclass
class StreamState:
    """Mutable state for one recorded image topic."""

    topic: str
    message_type: str
    file_stem: str
    video_path: Path
    timestamps_path: Path
    subscription: Any = None
    writer: Any = None
    csv_file: Any = None
    csv_writer: Any = None
    frame_count: int = 0
    encoded_frame_count: int = 0
    timeline_duration_ns: int = 0
    dropped_frames: int = 0
    width: Optional[int] = None
    height: Optional[int] = None
    encoded_width: Optional[int] = None
    encoded_height: Optional[int] = None
    source_encoding: Optional[str] = None
    first_header_stamp_ns: Optional[int] = None
    last_header_stamp_ns: Optional[int] = None
    first_received_system_ns: Optional[int] = None
    last_received_system_ns: Optional[int] = None
    pending_frame: Any = field(default=None, repr=False)
    pending_header_stamp_ns: Optional[int] = None
    pending_received_system_ns: Optional[int] = None
    frame_intervals_ns: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    lock: Any = field(default_factory=threading.RLock, repr=False)


class RecordingSession:
    """Record several ROS image topics into one synchronized session."""

    def __init__(
            self,
            node: Node,
            topics: list[tuple[str, str]],
            nominal_fps: float,
            update_callback: Optional[Callable[[str, int, str], None]] = None,
            draw_crosshair: bool = False,

        ) -> None:
        self.node = node
        self.nominal_fps = nominal_fps
        self.update_callback = update_callback
        self.draw_crosshair = draw_crosshair
        self.bridge = CvBridge()
        self.callback_group = ReentrantCallbackGroup()
        self.lock = threading.RLock()
        self.active = False
        self.finalized = False
        self.saved_path: Optional[Path] = None
        self.started_system_ns: Optional[int] = None
        self.started_ros_ns: Optional[int] = None
        self.stopped_system_ns: Optional[int] = None
        self.stopped_ros_ns: Optional[int] = None
        self.temp_path = Path(tempfile.mkdtemp(prefix="pm_video_recorder_"))

        used_stems: set[str] = set()
        self.streams: dict[str, StreamState] = {}
        for topic, message_type in topics:
            base_stem = safe_topic_name(topic)
            stem = base_stem
            suffix = 2
            while stem in used_stems:
                stem = f"{base_stem}_{suffix}"
                suffix += 1
            used_stems.add(stem)
            self.streams[topic] = StreamState(
                topic=topic,
                message_type=message_type,
                file_stem=stem,
                video_path=self.temp_path / f"{stem}.mp4",
                timestamps_path=self.temp_path / f"{stem}_timestamps.csv",
            )

    def _subscription_qos(self, topic: str) -> QoSProfile:
        """Reliable QoS when every publisher is reliable, otherwise best effort.

        Large images are split into many network fragments. A best-effort
        subscription drops the whole frame when one fragment is lost, so a
        reliable subscription is used whenever the publishers allow it. A
        reliable subscription would not connect to a best-effort publisher.
        """
        publishers = self.node.get_publishers_info_by_topic(topic)
        reliable = all(
            info.qos_profile.reliability == ReliabilityPolicy.RELIABLE
            for info in publishers
        )
        return QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=(
                ReliabilityPolicy.RELIABLE if reliable
                else ReliabilityPolicy.BEST_EFFORT
            ),
            durability=DurabilityPolicy.VOLATILE,
        )

    def start(self) -> None:
        """Create subscriptions and start accepting frames."""
        with self.lock:
            self.started_system_ns = time.time_ns()
            self.started_ros_ns = self.node.get_clock().now().nanoseconds
            self.active = True

        try:
            for stream in self.streams.values():
                stream.csv_file = stream.timestamps_path.open(
                    "w", newline="", encoding="utf-8"
                )
                stream.csv_writer = csv.writer(stream.csv_file)
                stream.csv_writer.writerow(
                    [
                        "frame_index",
                        "header_stamp_ns",
                        "header_frame_id",
                        "received_ros_time_ns",
                        "received_system_time_ns",
                        "received_system_time_utc",
                    ]
                )
                message_class = SUPPORTED_IMAGE_TYPES[stream.message_type]
                stream.subscription = self.node.create_subscription(
                    message_class,
                    stream.topic,
                    lambda message, topic=stream.topic: self._on_image(
                        topic, message
                    ),
                    self._subscription_qos(stream.topic),
                    callback_group=self.callback_group,
                )
        except Exception:
            with self.lock:
                self.active = False
            self._close_streams()
            raise

    def stop(self) -> None:
        """Stop accepting frames and finalize all temporary files."""
        with self.lock:
            if self.finalized:
                return
            self.active = False
            self.stopped_system_ns = time.time_ns()
            self.stopped_ros_ns = self.node.get_clock().now().nanoseconds
        self._close_streams()
        with self.lock:
            self._write_manifest()
            self.finalized = True

    def save(self, parent_directory: Path) -> Path:
        """Move the finalized session under *parent_directory*."""
        self.stop()
        parent_directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.fromtimestamp(
            (self.started_system_ns or time.time_ns()) / 1_000_000_000
        ).strftime("%Y%m%d_%H%M%S_%f")[:-3]
        base_name = f"pm_video_{timestamp}"
        destination = parent_directory / base_name
        suffix = 2
        while destination.exists():
            destination = parent_directory / f"{base_name}_{suffix}"
            suffix += 1
        shutil.move(str(self.temp_path), str(destination))
        self.saved_path = destination
        return destination

    def discard(self) -> None:
        """Delete this session's temporary files."""
        self.stop()
        if not self.saved_path:
            shutil.rmtree(self.temp_path, ignore_errors=True)

    def _close_streams(self) -> None:
        for stream in self.streams.values():
            if stream.subscription is not None:
                try:
                    self.node.destroy_subscription(stream.subscription)
                except Exception as error:  # Keep every other stream closable.
                    stream.errors.append(f"subscription cleanup: {error}")
                stream.subscription = None
            with stream.lock:
                self._flush_final_frame(stream)
                if stream.writer is not None:
                    stream.writer.release()
                    stream.writer = None
                if stream.csv_file is not None:
                    stream.csv_file.flush()
                    stream.csv_file.close()
                    stream.csv_file = None
                    stream.csv_writer = None

    def _on_image(self, topic: str, message: Any) -> None:
        received_system_ns = time.time_ns()
        received_ros_ns = self.node.get_clock().now().nanoseconds
        header_stamp = message_stamp_ns(message)

        with self.lock:
            if not self.active:
                return
        try:
            frame = self._to_bgr(message)

            if self.draw_crosshair:
                self._draw_crosshair(frame)

        except Exception as error:
            self._record_error(topic, f"image conversion: {error}")
            return


        stream = self.streams[topic]
        with stream.lock:
            with self.lock:
                if not self.active:
                    return
            try:
                self._ensure_writer(stream, frame, message)
                dimensions_changed = (
                    frame.shape[1] != stream.width
                    or frame.shape[0] != stream.height
                )
                if dimensions_changed:
                    raise ValueError(
                        "image dimensions changed from "
                        f"{stream.width}x{stream.height} to "
                        f"{frame.shape[1]}x{frame.shape[0]}"
                    )
                encoded_frame = frame
                if (
                    stream.encoded_width != stream.width
                    or stream.encoded_height != stream.height
                ):
                    encoded_frame = cv2.copyMakeBorder(
                        frame,
                        0,
                        stream.encoded_height - stream.height,
                        0,
                        stream.encoded_width - stream.width,
                        cv2.BORDER_CONSTANT,
                    )
                self._flush_previous_frame(
                    stream, header_stamp, received_system_ns
                )
                stream.pending_frame = encoded_frame.copy()
                stream.pending_header_stamp_ns = header_stamp
                stream.pending_received_system_ns = received_system_ns
                frame_index = stream.frame_count
                stream.csv_writer.writerow(
                    [
                        frame_index,
                        "" if header_stamp is None else header_stamp,
                        getattr(
                            getattr(message, "header", None), "frame_id", ""
                        ),
                        received_ros_ns,
                        received_system_ns,
                        iso_utc(received_system_ns),
                    ]
                )
                stream.frame_count += 1
                if stream.first_received_system_ns is None:
                    stream.first_received_system_ns = received_system_ns
                    stream.first_header_stamp_ns = header_stamp
                stream.last_received_system_ns = received_system_ns
                stream.last_header_stamp_ns = header_stamp
                self._notify(topic, stream.frame_count, "Recording")
            except Exception as error:
                stream.dropped_frames += 1
                self._append_error(stream, str(error))
                self._notify(topic, stream.frame_count, f"Error: {error}")

    def _ensure_writer(
        self, stream: StreamState, frame: np.ndarray, message: Any
    ) -> None:
        if stream.writer is not None:
            return
        stream.height, stream.width = frame.shape[:2]
        stream.encoded_width = stream.width + stream.width % 2
        stream.encoded_height = stream.height + stream.height % 2
        stream.source_encoding = getattr(
            message, "encoding", getattr(message, "format", None)
        )
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(stream.video_path),
            fourcc,
            self.nominal_fps,
            (stream.encoded_width, stream.encoded_height),
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError("OpenCV could not open the MP4 video writer")
        stream.writer = writer

    def _flush_previous_frame(
        self,
        stream: StreamState,
        header_stamp_ns: Optional[int],
        received_system_ns: int,
    ) -> None:
        if stream.pending_frame is None:
            return
        duration_ns = received_system_ns - stream.pending_received_system_ns
        if (
            header_stamp_ns is not None
            and stream.pending_header_stamp_ns is not None
            and header_stamp_ns > stream.pending_header_stamp_ns
        ):
            duration_ns = header_stamp_ns - stream.pending_header_stamp_ns
        duration_ns = max(duration_ns, 1)
        stream.frame_intervals_ns.append(duration_ns)
        self._write_repeated_frame(stream, duration_ns)

    def _flush_final_frame(self, stream: StreamState) -> None:
        if stream.pending_frame is None or stream.writer is None:
            return
        if stream.frame_intervals_ns:
            duration_ns = int(statistics.median(stream.frame_intervals_ns))
        else:
            observed_ns = (
                (self.stopped_system_ns or time.time_ns())
                - stream.pending_received_system_ns
            )
            duration_ns = max(observed_ns, self._frame_period_ns())
        self._write_repeated_frame(stream, duration_ns)

    def _write_repeated_frame(
        self, stream: StreamState, duration_ns: int
    ) -> None:
        stream.timeline_duration_ns += duration_ns
        target_frame_count = frame_count_for_duration(
            stream.timeline_duration_ns, self.nominal_fps
        )
        if target_frame_count == 0 and stream.frame_count == 1:
            target_frame_count = 1
        repeats = max(0, target_frame_count - stream.encoded_frame_count)
        for _index in range(repeats):
            stream.writer.write(stream.pending_frame)
        stream.encoded_frame_count += repeats
        stream.pending_frame = None
        stream.pending_header_stamp_ns = None
        stream.pending_received_system_ns = None

    def _frame_period_ns(self) -> int:
        return max(1, round(1_000_000_000 / self.nominal_fps))

    def _to_bgr(self, message: Any) -> np.ndarray:
        if isinstance(message, CompressedImage):
            frame = self.bridge.compressed_imgmsg_to_cv2(
                message, desired_encoding="bgr8"
            )
        else:
            frame = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        if frame.dtype != np.uint8:
            frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX)
            frame = frame.astype(np.uint8)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        return np.ascontiguousarray(frame)

    def _record_error(self, topic: str, error: str) -> None:
        stream = self.streams[topic]
        with stream.lock:
            with self.lock:
                if not self.active:
                    return
            stream.dropped_frames += 1
            self._append_error(stream, error)
            self._notify(topic, stream.frame_count, f"Error: {error}")


    @staticmethod
    def _draw_crosshair(frame: np.ndarray) -> None:
        """Draw a 3 px crosshair through the image center.

        Horizontal line: red
        Vertical line: blue
        """
        height, width = frame.shape[:2]

        center_x = width // 2
        center_y = height // 2

        # OpenCV uses BGR color ordering.
        red = (0, 0, 255)
        blue = (255, 0, 0)

        cv2.line(
            frame,
            (0, center_y),
            (width - 1, center_y),
            red,
            thickness=3,
        )

        cv2.line(
            frame,
            (center_x, 0),
            (center_x, height - 1),
            blue,
            thickness=3,
        )


    @staticmethod
    def _append_error(stream: StreamState, error: str) -> None:
        if error not in stream.errors and len(stream.errors) < 20:
            stream.errors.append(error)

    def _notify(self, topic: str, frames: int, status: str) -> None:
        if self.update_callback is not None:
            self.update_callback(topic, frames, status)

    def _write_manifest(self) -> None:
        manifest = {
            "format_version": 1,
            "session": {
                "started_system_time_ns": self.started_system_ns,
                "started_system_time_utc": iso_utc(self.started_system_ns),
                "stopped_system_time_ns": self.stopped_system_ns,
                "stopped_system_time_utc": iso_utc(self.stopped_system_ns),
                "started_ros_time_ns": self.started_ros_ns,
                "stopped_ros_time_ns": self.stopped_ros_ns,
                "video_timing_resolution_fps": self.nominal_fps,
            },
            "streams": [],
        }
        for stream in self.streams.values():
            manifest["streams"].append(
                {
                    "topic": stream.topic,
                    "message_type": stream.message_type,
                    "video_file": (
                        stream.video_path.name
                        if stream.video_path.exists()
                        else None
                    ),
                    "timestamps_file": stream.timestamps_path.name,
                    "frame_count": stream.frame_count,
                    "encoded_frame_count": stream.encoded_frame_count,
                    "measured_timeline_duration_ns": (
                        stream.timeline_duration_ns
                    ),
                    "video_duration_ns": round(
                        stream.encoded_frame_count
                        * 1_000_000_000
                        / self.nominal_fps
                    ),
                    "final_frame_duration_method": (
                        "median_previous_interval"
                        if stream.frame_intervals_ns
                        else "stop_time_or_one_video_frame"
                    ),
                    "dropped_frames": stream.dropped_frames,
                    "source_encoding": stream.source_encoding,
                    "source_width": stream.width,
                    "source_height": stream.height,
                    "encoded_width": stream.encoded_width,
                    "encoded_height": stream.encoded_height,
                    "first_header_stamp_ns": stream.first_header_stamp_ns,
                    "last_header_stamp_ns": stream.last_header_stamp_ns,
                    "first_received_system_time_ns": (
                        stream.first_received_system_ns
                    ),
                    "last_received_system_time_ns": (
                        stream.last_received_system_ns
                    ),
                    "errors": stream.errors,
                }
            )
        path = self.temp_path / "metadata.json"
        with path.open("w", encoding="utf-8") as output:
            json.dump(manifest, output, indent=2)
            output.write("\n")
