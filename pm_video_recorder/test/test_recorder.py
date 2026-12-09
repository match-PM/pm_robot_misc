"""Unit tests for recorder metadata helpers."""

from pm_video_recorder.recorder import frame_count_for_duration
from pm_video_recorder.recorder import iso_utc, safe_topic_name


def test_safe_topic_name() -> None:
    name = safe_topic_name("/camera/front/image_raw")
    assert name == "camera_front_image_raw"
    assert safe_topic_name("/") == "image"


def test_iso_utc_preserves_nanoseconds() -> None:
    assert iso_utc(1_234_567_890) == "1970-01-01T00:00:01.234567890Z"


def test_five_one_hz_images_produce_five_seconds_at_30_fps() -> None:
    encoded_frames = frame_count_for_duration(5_000_000_000, 30.0)
    assert encoded_frames == 150
    assert encoded_frames / 30.0 == 5.0
