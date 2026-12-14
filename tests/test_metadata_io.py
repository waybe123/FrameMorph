"""Tests for video metadata extraction, streaming reading/writing, and corrupted input handling."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.conftest import write_test_video

from framemorph.exceptions import SecurityLimitError, UnsupportedFormatError, VideoDecodeError
from framemorph.video import VideoReader, inspect_video, validate_video_output


@pytest.mark.parametrize("ext", [".mp4", ".mov", ".mkv", ".avi", ".webm"])
def test_supported_containers_metadata_and_decode(tmp_path: Path, ext: str) -> None:
    vid = write_test_video(tmp_path / f"sample{ext}", width=128, height=96, fps=24, num_frames=10)
    meta = inspect_video(vid)
    assert meta.width == 128
    assert meta.height == 96
    assert meta.frame_count == 10
    assert len(meta.frame_timestamps) == 10
    assert meta.duration > 0.25

    reader = VideoReader(vid)
    frames = list(reader.iter_frames())
    assert len(frames) == 10
    assert frames[0].image.shape == (96, 128, 3)
    assert all(frames[i].timestamp < frames[i + 1].timestamp for i in range(len(frames) - 1))


def test_audio_and_vfr_metadata(sample_mp4: Path, sample_vfr_mp4: Path) -> None:
    meta_audio = inspect_video(sample_mp4)
    assert meta_audio.audio_stream is not None
    assert meta_audio.audio_stream.sample_rate == 44100
    assert meta_audio.audio_stream.channels >= 1

    meta_vfr = inspect_video(sample_vfr_mp4)
    assert meta_vfr.is_vfr is True
    assert len(meta_vfr.frame_timestamps) == 14


def test_corrupted_and_unsupported_inputs(tmp_path: Path) -> None:
    bad_ext = tmp_path / "bad.txt"
    bad_ext.write_text("not a video", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        inspect_video(bad_ext)

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"0000garbage-not-a-valid-mp4-container")
    with pytest.raises(VideoDecodeError):
        inspect_video(corrupt_mp4)

    with pytest.raises(VideoDecodeError):
        inspect_video(tmp_path / "missing.mp4")


def test_security_limits_enforced(sample_mp4: Path) -> None:
    with pytest.raises(SecurityLimitError):
        inspect_video(sample_mp4, max_width=64)
    with pytest.raises(SecurityLimitError):
        inspect_video(sample_mp4, max_file_size_mb=0.0001)


def test_validate_output_on_real_video(sample_mp4: Path) -> None:
    report = validate_video_output(
        sample_mp4,
        expected_width=160,
        expected_height=128,
        expected_fps=24.0,
        expected_min_frames=12,
        expect_audio=True,
    )
    assert report.valid is True
    assert report.timestamps_monotonic is True
    assert report.has_audio is True
