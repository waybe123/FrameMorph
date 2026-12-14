"""Streaming video encoder and audio stream handling using PyAV."""

from __future__ import annotations

import logging
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from framemorph.config import AudioPolicy
from framemorph.exceptions import UnsupportedFormatError, VideoEncodeError
from framemorph.video.metadata import SUPPORTED_VIDEO_EXTENSIONS

logger = logging.getLogger(__name__)

_DEFAULT_VIDEO_CODECS: dict[str, str] = {
    ".mp4": "libx264",
    ".mov": "libx264",
    ".mkv": "libx264",
    ".avi": "mpeg4",
    ".webm": "libvpx-vp9",
}

_DEFAULT_AUDIO_CODECS: dict[str, str] = {
    ".mp4": "aac",
    ".mov": "aac",
    ".mkv": "aac",
    ".avi": "libmp3lame",
    ".webm": "libopus",
}


def _build_atempo_filter_chain(speed_factor: float) -> str:
    """Construct an FFmpeg ``atempo`` filter chain for any positive speed factor.

    FFmpeg's ``atempo`` filter accepts values in ``[0.5, 2.0]`` per stage, so
    extreme slowdown/speedup factors are decomposed into chained stages.
    """
    if speed_factor <= 0:
        raise ValueError("speed_factor must be > 0.")
    stages: list[str] = []
    remaining = float(speed_factor)
    while remaining < 0.5:
        stages.append("atempo=0.5")
        remaining /= 0.5
    while remaining > 2.0:
        stages.append("atempo=2.0")
        remaining /= 2.0
    stages.append(f"atempo={remaining:.6f}")
    return ",".join(stages)


def ensure_distinct_output_path(input_path: str | Path, output_path: str | Path) -> Path:
    """Verify that output_path does not overwrite input_path."""
    in_resolved = Path(input_path).resolve()
    out_path = Path(output_path)
    out_resolved = out_path.resolve()
    if in_resolved == out_resolved:
        raise VideoEncodeError(
            f"Refusing to overwrite input video '{in_resolved}'. Specify a separate output path."
        )
    ext = out_path.suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported output container '{ext}'. Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


class VideoWriter:
    """Incremental PyAV video encoder supporting constant-rate output timestamps."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float,
        *,
        codec: str | None = None,
        crf: int = 18,
    ) -> None:
        self.output_path = Path(output_path)
        ext = self.output_path.suffix.lower()
        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            raise UnsupportedFormatError(
                f"Unsupported output container '{ext}'. Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}."
            )
        if width < 2 or height < 2:
            raise VideoEncodeError(f"Invalid output dimensions {width}x{height}.")
        if fps <= 0:
            raise VideoEncodeError(f"Output fps must be > 0, got {fps}.")

        # Ensure even dimensions for yuv420p compatibility
        self.requested_width = width
        self.requested_height = height
        self.width = width if width % 2 == 0 else width - 1
        self.height = height if height % 2 == 0 else height - 1
        self.fps = float(fps)
        self.codec = codec or _DEFAULT_VIDEO_CODECS[ext]
        self.crf = int(crf)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._container: av.container.OutputContainer | None = None
        self._stream: av.video.stream.VideoStream | None = None
        self._frames_written = 0
        self._time_base = Fraction(1, 90000)

    def __enter__(self) -> VideoWriter:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def open(self) -> None:
        """Open the output container and configure the video encoder."""
        try:
            self._container = av.open(str(self.output_path), mode="w")
            rate = Fraction(self.fps).limit_denominator(100000)
            self._stream = self._container.add_stream(self.codec, rate=rate)
            v_ctx = getattr(self._stream, "cctx", self._stream.codec_context)
            v_ctx.width = self.width
            v_ctx.height = self.height
            v_ctx.pix_fmt = "yuv420p"
            self._stream.time_base = self._time_base
            if self.codec in {"libx264", "libx265", "libvpx-vp9"}:
                v_ctx.options = {"crf": str(self.crf)}
                if self.codec == "libx264":
                    v_ctx.options["preset"] = "medium"
            elif self.codec == "mpeg4":
                v_ctx.bit_rate = max(2_000_000, self.width * self.height * 6)
        except Exception as exc:
            raise VideoEncodeError(
                f"Failed to open output video '{self.output_path}': {exc}"
            ) from exc

    def write_frame(self, frame_rgb: np.ndarray, timestamp: float | None = None) -> None:
        """Encode a single RGB uint8 frame at the given timestamp (seconds)."""
        if self._container is None or self._stream is None:
            raise VideoEncodeError("VideoWriter is not open.")
        img = np.asarray(frame_rgb)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.shape[0] != self.height or img.shape[1] != self.width:
            img = img[: self.height, : self.width]

        av_frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        pts_sec = self._frames_written / self.fps if timestamp is None else float(timestamp)
        pts = int(round(pts_sec * float(self._time_base.denominator)))
        av_frame.pts = max(self._frames_written, pts) if self._frames_written > 0 else max(0, pts)
        av_frame.time_base = self._time_base

        for packet in self._stream.encode(av_frame):
            self._container.mux(packet)
        self._frames_written += 1

    def close(self) -> None:
        """Flush encoder buffers and finalize container."""
        if self._container is not None:
            try:
                if self._stream is not None:
                    for packet in self._stream.encode(None):
                        self._container.mux(packet)
            finally:
                self._container.close()
                self._container = None
                self._stream = None

    @property
    def frames_written(self) -> int:
        return self._frames_written


def attach_audio_track(
    source_video: str | Path,
    encoded_video_no_audio: str | Path,
    final_output: str | Path,
    *,
    policy: AudioPolicy = "preserve",
    tempo_factor: float = 1.0,
) -> tuple[bool, list[str]]:
    """Attach or time-stretch the audio stream from source_video onto encoded_video_no_audio.

    Returns:
        Tuple of ``(audio_included, warnings_list)``.
    """
    warnings_out: list[str] = []
    src_path = Path(source_video)
    vid_path = Path(encoded_video_no_audio)
    out_path = Path(final_output)

    if policy == "remove":
        if vid_path.resolve() != out_path.resolve():
            shutil.move(str(vid_path), str(out_path))
        return False, warnings_out

    # Check whether source actually has an audio stream
    has_audio = False
    with av.open(str(src_path), mode="r") as src_c:
        has_audio = len(src_c.streams.audio) > 0

    if not has_audio:
        if vid_path.resolve() != out_path.resolve():
            shutil.move(str(vid_path), str(out_path))
        return False, warnings_out

    if policy == "stretch" and abs(tempo_factor - 1.0) > 1e-4:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            ext = out_path.suffix.lower()
            acodec = _DEFAULT_AUDIO_CODECS.get(ext, "aac")
            filter_expr = _build_atempo_filter_chain(tempo_factor)
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(vid_path),
                "-i",
                str(src_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-filter:a",
                filter_expr,
                "-c:a",
                acodec,
                "-shortest",
                str(out_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and out_path.exists():
                if vid_path.exists() and vid_path.resolve() != out_path.resolve():
                    vid_path.unlink()
                return True, warnings_out
            warnings_out.append(
                f"FFmpeg audio time-stretching failed (code {proc.returncode}); falling back to video without stretched audio."
            )
        else:
            warnings_out.append(
                "FFmpeg CLI not found on PATH; audio time-stretching skipped and audio removed to preserve sync."
            )
        if vid_path.resolve() != out_path.resolve():
            shutil.move(str(vid_path), str(out_path))
        return False, warnings_out

    # Preserve original audio via PyAV remuxing/transcoding (no shell=True)
    ext = out_path.suffix.lower()
    target_acodec = _DEFAULT_AUDIO_CODECS.get(ext, "aac")
    try:
        with (
            av.open(str(vid_path), mode="r") as v_in,
            av.open(str(src_path), mode="r") as a_in,
            av.open(str(out_path), mode="w") as out_c,
        ):
            in_v = v_in.streams.video[0]
            in_a = a_in.streams.audio[0]
            out_v = out_c.add_stream_from_template(in_v)
            sample_rate = int(in_a.codec_context.sample_rate or 44100)
            out_a = out_c.add_stream(target_acodec, rate=sample_rate)
            a_ctx = getattr(in_a, "cctx", in_a.codec_context)
            in_layout = a_ctx.layout.name if getattr(a_ctx, "layout", None) else "stereo"
            resampler = av.AudioResampler(
                format="fltp",
                layout=in_layout,
                rate=sample_rate,
            )

            for packet in v_in.demux(in_v):
                if packet.dts is None:
                    continue
                packet.stream = out_v
                out_c.mux(packet)

            for frame in a_in.decode(in_a):
                for resampled in resampler.resample(frame):
                    for apkt in out_a.encode(resampled):
                        out_c.mux(apkt)
            for apkt in out_a.encode(None):
                out_c.mux(apkt)

        if vid_path.exists() and vid_path.resolve() != out_path.resolve():
            vid_path.unlink()
        return True, warnings_out
    except Exception as exc:
        logger.warning("PyAV audio preservation failed (%s); keeping video-only output.", exc)
        warnings_out.append(f"Audio preservation failed ({exc}); output saved without audio.")
        if vid_path.resolve() != out_path.resolve():
            shutil.move(str(vid_path), str(out_path))
        return False, warnings_out
