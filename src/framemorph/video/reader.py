"""Memory-bounded streaming video reader using PyAV."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from framemorph.exceptions import SecurityLimitError, VideoDecodeError
from framemorph.video.metadata import VideoMetadata, inspect_video, validate_input_video_path


@dataclass(slots=True)
class DecodedFrame:
    """Single decoded video frame with its presentation timestamp in seconds."""

    index: int
    timestamp: float
    image: np.ndarray  # RGB uint8 (H, W, 3)


class VideoReader:
    """Sequential streaming video decoder backed by PyAV.

    Frames are yielded one by one so the full video is never materialized in RAM.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        max_file_size_mb: float | None = 4096.0,
        max_width: int | None = 3840,
        max_height: int | None = 2160,
    ) -> None:
        self.path = validate_input_video_path(path, max_file_size_mb=max_file_size_mb)
        self.max_width = max_width
        self.max_height = max_height
        self._metadata = inspect_video(
            self.path,
            max_file_size_mb=max_file_size_mb,
            max_width=max_width,
            max_height=max_height,
            scan_packets=True,
        )

    @property
    def metadata(self) -> VideoMetadata:
        """Return inspected video metadata."""
        return self._metadata

    def iter_frames(self) -> Iterator[DecodedFrame]:
        """Stream decoded RGB uint8 frames with true relative presentation timestamps."""
        try:
            with av.open(str(self.path), mode="r") as container:
                if not container.streams.video:
                    raise VideoDecodeError(f"No video stream in '{self.path}'.")
                stream = container.streams.video[0]
                if hasattr(stream, "codec_context"):
                    stream.codec_context.thread_type = "AUTO"
                time_base = (
                    float(stream.time_base) if stream.time_base is not None else 1.0 / 1000.0
                )
                nominal_dt = 1.0 / max(self._metadata.nominal_fps, 1.0)
                first_ts: float | None = None
                prev_ts = -1.0

                for idx, frame in enumerate(container.decode(stream)):
                    if self.max_width is not None and frame.width > self.max_width:
                        raise SecurityLimitError(
                            f"Decoded frame width {frame.width} exceeds max_width={self.max_width}."
                        )
                    if self.max_height is not None and frame.height > self.max_height:
                        raise SecurityLimitError(
                            f"Decoded frame height {frame.height} exceeds max_height={self.max_height}."
                        )
                    if frame.pts is not None:
                        raw_ts = float(frame.pts) * time_base
                    elif idx < len(self._metadata.frame_timestamps):
                        raw_ts = self._metadata.frame_timestamps[idx]
                    else:
                        raw_ts = idx * nominal_dt

                    if first_ts is None:
                        first_ts = raw_ts
                        rel_ts = 0.0
                    else:
                        rel_ts = max(0.0, raw_ts - first_ts)

                    # Guard against non-monotonic container glitches
                    if rel_ts <= prev_ts and idx > 0:
                        rel_ts = prev_ts + 1e-6
                    prev_ts = rel_ts

                    rgb = frame.to_ndarray(format="rgb24")
                    yield DecodedFrame(index=idx, timestamp=rel_ts, image=rgb)
        except (SecurityLimitError, VideoDecodeError):
            raise
        except Exception as exc:
            raise VideoDecodeError(f"Error decoding '{self.path}': {exc}") from exc
