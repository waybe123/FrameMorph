"""Video metadata and timestamp extraction using PyAV without loading frames into RAM."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import av

from framemorph.exceptions import SecurityLimitError, UnsupportedFormatError, VideoDecodeError

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


@dataclass(frozen=True, slots=True)
class AudioStreamInfo:
    """Metadata describing the primary audio stream of a video file."""

    codec: str
    sample_rate: int
    channels: int
    duration: float | None
    bit_rate: int | None
    layout: str | None


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Comprehensive video stream metadata including true per-frame timestamps."""

    path: str
    container: str
    width: int
    height: int
    duration: float
    fps: float
    nominal_fps: float
    frame_count: int
    codec: str
    pixel_format: str
    is_vfr: bool
    frame_timestamps: tuple[float, ...] = field(default_factory=tuple)
    audio_stream: AudioStreamInfo | None = None
    file_size_bytes: int = 0


def validate_input_video_path(
    path: str | Path,
    max_file_size_mb: float | None = None,
) -> Path:
    """Validate that a video path exists, is a regular file, and meets format/size limits."""
    video_path = Path(path)
    if not video_path.exists():
        raise VideoDecodeError(f"Video file does not exist: {video_path}")
    if not video_path.is_file():
        raise VideoDecodeError(f"Video path is not a regular file: {video_path}")
    ext = video_path.suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported video container '{ext}'. Supported formats: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}."
        )
    if max_file_size_mb is not None:
        size_mb = video_path.stat().st_size / (1024.0 * 1024.0)
        if size_mb > max_file_size_mb:
            raise SecurityLimitError(
                f"Input file size {size_mb:.2f} MB exceeds configured limit of {max_file_size_mb:.2f} MB."
            )
    return video_path


def _extract_packet_timestamps(
    container: av.container.InputContainer,
    video_stream: av.video.stream.VideoStream,
) -> list[float]:
    """Extract sorted presentation timestamps (seconds) from packets without decoding frames."""
    time_base = (
        float(video_stream.time_base) if video_stream.time_base is not None else 1.0 / 1000.0
    )
    timestamps: list[float] = []
    for packet in container.demux(video_stream):
        if packet.dts is None and packet.pts is None:
            continue
        pts = packet.pts if packet.pts is not None else packet.dts
        if pts is not None:
            timestamps.append(float(pts) * time_base)
    timestamps.sort()
    return timestamps


def inspect_video(
    path: str | Path,
    *,
    max_file_size_mb: float | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
    scan_packets: bool = True,
) -> VideoMetadata:
    """Inspect a video file and extract metadata, audio info, and per-frame timestamps.

    This reads container headers and optionally demuxes compressed packets without
    decoding pixel buffers into RAM.
    """
    video_path = validate_input_video_path(path, max_file_size_mb=max_file_size_mb)
    file_size_bytes = video_path.stat().st_size

    try:
        with av.open(str(video_path), mode="r") as container:
            if not container.streams.video:
                raise VideoDecodeError(f"No video stream found in '{video_path}'.")
            vstream = container.streams.video[0]
            width = int(vstream.codec_context.width or 0)
            height = int(vstream.codec_context.height or 0)
            if width <= 0 or height <= 0:
                raise VideoDecodeError(
                    f"Invalid video dimensions {width}x{height} in '{video_path}'."
                )
            if max_width is not None and width > max_width:
                raise SecurityLimitError(f"Video width {width} exceeds max_width={max_width}.")
            if max_height is not None and height > max_height:
                raise SecurityLimitError(f"Video height {height} exceeds max_height={max_height}.")

            codec_name = str(vstream.codec_context.name or "unknown")
            pix_fmt = str(vstream.codec_context.pix_fmt or "unknown")
            nominal_fps = float(vstream.average_rate or vstream.base_rate or 30.0)

            audio_info: AudioStreamInfo | None = None
            if container.streams.audio:
                astream = container.streams.audio[0]
                a_tb = float(astream.time_base) if astream.time_base is not None else None
                a_dur = (
                    float(astream.duration) * a_tb
                    if astream.duration is not None and a_tb is not None
                    else None
                )
                layout_name = (
                    str(astream.cctx.layout.name) if getattr(astream.cctx, "layout", None) else None
                )
                audio_info = AudioStreamInfo(
                    codec=str(astream.codec_context.name or "unknown"),
                    sample_rate=int(astream.codec_context.sample_rate or 0),
                    channels=int(astream.codec_context.channels or 0),
                    duration=a_dur,
                    bit_rate=int(astream.cctx.bit_rate)
                    if getattr(astream.cctx, "bit_rate", None)
                    else None,
                    layout=layout_name,
                )

            timestamps: list[float] = []
            if scan_packets:
                timestamps = _extract_packet_timestamps(container, vstream)

            # Normalize timestamps so the first frame starts at >= 0 if container has offset
            if timestamps and timestamps[0] != 0.0:
                t0 = timestamps[0]
                timestamps = [max(0.0, t - t0) for t in timestamps]

            frame_count = len(timestamps) if timestamps else int(vstream.frames or 0)

            # Compute duration carefully
            v_tb = float(vstream.time_base) if vstream.time_base is not None else 1.0 / 1000.0
            stream_duration = (
                float(vstream.duration) * v_tb if vstream.duration is not None else None
            )
            container_duration = (
                float(container.duration) / float(av.time_base)
                if container.duration is not None
                else None
            )

            is_vfr = False
            if len(timestamps) >= 3:
                deltas = [timestamps[i + 1] - timestamps[i] for i in range(len(timestamps) - 1)]
                pos_deltas = [d for d in deltas if d > 1e-6]
                if pos_deltas:
                    mean_dt = sum(pos_deltas) / len(pos_deltas)
                    max_dev = max(abs(d - mean_dt) for d in pos_deltas)
                    is_vfr = (max_dev / max(mean_dt, 1e-6)) > 0.05
                    last_dt = pos_deltas[-1]
                else:
                    last_dt = 1.0 / max(nominal_fps, 1.0)
                ts_duration = timestamps[-1] + last_dt
            elif frame_count > 0 and nominal_fps > 0:
                ts_duration = frame_count / nominal_fps
            else:
                ts_duration = 0.0

            duration = (
                ts_duration if ts_duration > 0 else (stream_duration or container_duration or 0.0)
            )
            if stream_duration and stream_duration > duration and len(timestamps) <= 1:
                duration = stream_duration

            effective_fps = (
                (frame_count / duration) if (frame_count > 0 and duration > 1e-6) else nominal_fps
            )

            return VideoMetadata(
                path=str(video_path),
                container=str(container.format.name or video_path.suffix.lstrip(".")),
                width=width,
                height=height,
                duration=round(duration, 6),
                fps=round(effective_fps, 6),
                nominal_fps=round(nominal_fps, 6),
                frame_count=frame_count,
                codec=codec_name,
                pixel_format=pix_fmt,
                is_vfr=is_vfr,
                frame_timestamps=tuple(round(t, 6) for t in timestamps),
                audio_stream=audio_info,
                file_size_bytes=file_size_bytes,
            )
    except (SecurityLimitError, UnsupportedFormatError, VideoDecodeError):
        raise
    except Exception as exc:
        raise VideoDecodeError(f"Failed to inspect video '{video_path}': {exc}") from exc
