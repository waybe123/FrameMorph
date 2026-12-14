"""Post-encoding output video verification by full re-decoding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from framemorph.exceptions import VideoValidationError
from framemorph.video.reader import VideoReader


@dataclass(frozen=True, slots=True)
class VideoValidationReport:
    """Summary of verified output video properties obtained via re-decoding."""

    path: str
    valid: bool
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    timestamps_monotonic: bool
    has_audio: bool
    audio_duration: float | None
    audio_sync_delta_sec: float | None
    errors: tuple[str, ...]


def validate_video_output(
    output_path: str | Path,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_fps: float | None = None,
    expected_min_frames: int = 1,
    expected_duration: float | None = None,
    duration_tolerance_sec: float = 0.35,
    fps_tolerance_ratio: float = 0.08,
    expect_audio: bool = False,
    check_audio_sync: bool = True,
) -> VideoValidationReport:
    """Re-decode an encoded output video to verify dimensions, timestamps, duration, and audio."""
    errors: list[str] = []
    reader = VideoReader(output_path, max_file_size_mb=None, max_width=None, max_height=None)
    meta = reader.metadata

    decoded_timestamps: list[float] = []
    decoded_count = 0
    for frame in reader.iter_frames():
        if frame.image.shape[0] != meta.height or frame.image.shape[1] != meta.width:
            errors.append(
                f"Decoded frame {frame.index} shape {frame.image.shape[:2]} != metadata {meta.height}x{meta.width}."
            )
            break
        decoded_timestamps.append(frame.timestamp)
        decoded_count += 1

    monotonic = all(
        decoded_timestamps[i] < decoded_timestamps[i + 1]
        for i in range(len(decoded_timestamps) - 1)
    )
    if not monotonic:
        errors.append("Decoded frame timestamps are not strictly monotonic.")

    if decoded_count < expected_min_frames:
        errors.append(
            f"Decoded frame count {decoded_count} < expected minimum {expected_min_frames}."
        )

    if expected_width is not None:
        even_w = expected_width if expected_width % 2 == 0 else expected_width - 1
        if meta.width not in {expected_width, even_w}:
            errors.append(f"Output width {meta.width} != expected {expected_width}.")
    if expected_height is not None:
        even_h = expected_height if expected_height % 2 == 0 else expected_height - 1
        if meta.height not in {expected_height, even_h}:
            errors.append(f"Output height {meta.height} != expected {expected_height}.")

    if expected_fps is not None and expected_fps > 0:
        rel_err = abs(meta.fps - expected_fps) / expected_fps
        if rel_err > fps_tolerance_ratio:
            errors.append(
                f"Output effective FPS {meta.fps:.3f} deviates from expected {expected_fps:.3f} by {rel_err:.1%}."
            )

    if expected_duration is not None and expected_duration > 0:
        dur_err = abs(meta.duration - expected_duration)
        if dur_err > max(duration_tolerance_sec, expected_duration * 0.1):
            errors.append(
                f"Output duration {meta.duration:.3f}s deviates from expected {expected_duration:.3f}s."
            )

    has_audio = meta.audio_stream is not None
    audio_dur = meta.audio_stream.duration if meta.audio_stream is not None else None
    sync_delta: float | None = None
    if expect_audio and not has_audio:
        errors.append("Expected preserved audio stream, but none was found.")
    if has_audio and audio_dur is not None:
        sync_delta = round(abs(meta.duration - audio_dur), 4)
        if check_audio_sync and sync_delta > max(0.5, meta.duration * 0.15):
            errors.append(
                f"Audio/video duration mismatch: video={meta.duration:.3f}s, audio={audio_dur:.3f}s."
            )

    report = VideoValidationReport(
        path=str(output_path),
        valid=len(errors) == 0,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        frame_count=decoded_count,
        duration=meta.duration,
        timestamps_monotonic=monotonic,
        has_audio=has_audio,
        audio_duration=audio_dur,
        audio_sync_delta_sec=sync_delta,
        errors=tuple(errors),
    )
    if not report.valid:
        raise VideoValidationError(
            f"Video output validation failed for '{output_path}': {'; '.join(errors)}"
        )
    return report
