"""Memory-bounded streaming video interpolation pipeline."""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from framemorph.config import AudioPolicy, InterpolationConfig
from framemorph.exceptions import (
    PipelineCancelledError,
    PipelineTimeoutError,
    VideoDecodeError,
)
from framemorph.hardware import MemoryTracker
from framemorph.interpolators.base import BaseInterpolator
from framemorph.interpolators.optical_flow import OpticalFlowInterpolator
from framemorph.pipeline.scene import SceneChangeDetector
from framemorph.video.metadata import VideoMetadata
from framemorph.video.reader import DecodedFrame, VideoReader
from framemorph.video.validator import VideoValidationReport, validate_video_output
from framemorph.video.writer import VideoWriter, attach_audio_track, ensure_distinct_output_path

logger = logging.getLogger(__name__)


class CancellationToken:
    """Thread-safe cancellation signal for streaming video jobs."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        """Request cancellation of the active job."""
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


@dataclass(frozen=True, slots=True)
class StreamingPipelineStats:
    """Measured runtime, throughput, and resource metrics for a streaming video job."""

    input_path: str
    output_path: str
    input_frames: int
    output_frames: int
    interpolated_frames: int
    scene_cuts_bypassed: int
    input_fps: float
    output_fps: float
    input_duration_sec: float
    output_duration_sec: float
    elapsed_sec: float
    end_to_end_fps: float
    peak_ram_mb: float
    peak_vram_mb: float
    audio_included: bool
    warnings: tuple[str, ...]
    validation: VideoValidationReport | None


def _check_limits(
    cancel_token: CancellationToken | None,
    start_time: float,
    timeout_seconds: float | None,
) -> None:
    if cancel_token is not None and cancel_token.is_cancelled:
        raise PipelineCancelledError("Streaming video pipeline was cancelled.")
    if timeout_seconds is not None and (time.perf_counter() - start_time) > timeout_seconds:
        raise PipelineTimeoutError(
            f"Streaming video pipeline exceeded timeout of {timeout_seconds:.2f}s."
        )


def run_streaming_pipeline(
    *,
    input_path: str | Path,
    output_path: str | Path,
    output_fps: float,
    time_scale: float,
    config: InterpolationConfig,
    interpolator: BaseInterpolator,
    audio_policy: AudioPolicy = "preserve",
    cancel_token: CancellationToken | None = None,
    progress_callback: Callable[[int, int | None], None] | None = None,
) -> StreamingPipelineStats:
    """Execute memory-bounded streaming frame interpolation and encoding.

    Args:
        input_path: Source video file.
        output_path: Distinct destination video file.
        output_fps: Target constant frame rate of output video.
        time_scale: ``1.0`` for FPS conversion (preserves duration); ``> 1.0`` for
            slow motion (scales output duration by ``time_scale``).
        config: Interpolation configuration and resource/security limits.
        interpolator: Concrete interpolator instance.
        audio_policy: ``"preserve"``, ``"remove"``, or ``"stretch"``.
        cancel_token: Optional cancellation handle.
        progress_callback: Optional ``(written_frames, total_target_frames)`` callback.
    """
    out_path = ensure_distinct_output_path(input_path, output_path)
    if output_fps <= 0:
        raise ValueError("output_fps must be > 0.")
    if time_scale <= 0:
        raise ValueError("time_scale must be > 0.")

    reader = VideoReader(
        input_path,
        max_file_size_mb=config.max_file_size_mb,
        max_width=config.max_width,
        max_height=config.max_height,
    )
    meta: VideoMetadata = reader.metadata
    if meta.frame_count < 1:
        raise VideoDecodeError(f"Video '{input_path}' contains no frames.")

    source_duration = max(meta.duration, 1.0 / max(meta.fps, 1.0))
    target_duration = source_duration * time_scale
    num_output_frames = max(2, int(round(target_duration * output_fps)))
    output_timestamps = [i / output_fps for i in range(num_output_frames)]

    scene_detector = (
        SceneChangeDetector(threshold=config.scene_threshold, metric=config.scene_metric)
        if config.scene_detection
        else None
    )

    t_start = time.perf_counter()
    interpolated_count = 0
    scene_cuts = 0
    input_frames_seen = 0
    warnings_list: list[str] = []

    if time_scale > 1.0 and audio_policy == "preserve" and meta.audio_stream is not None:
        warnings_list.append(
            "Slow-motion video duration is extended, while audio_policy='preserve' keeps original "
            "audio duration; audio will end early unless audio_policy='stretch' or 'remove' is used."
        )

    # Encode video stream to a sibling temp file first so audio muxing cannot corrupt output
    import os

    tmp_video_fd, tmp_video_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".framemorph_{out_path.stem}_",
        suffix=out_path.suffix,
    )
    os.close(tmp_video_fd)
    tmp_video_path = Path(tmp_video_name)
    tmp_video_path.unlink(missing_ok=True)

    tracker = MemoryTracker(track_cuda=(config.device != "cpu"))
    try:
        with tracker:
            frame_iter = reader.iter_frames()
            try:
                curr_a: DecodedFrame = next(frame_iter)
                input_frames_seen += 1
            except StopIteration as exc:
                raise VideoDecodeError(f"Failed to decode first frame of '{input_path}'.") from exc

            curr_b: DecodedFrame | None = next(frame_iter, None)
            if curr_b is not None:
                input_frames_seen += 1

            # Per-pair caches so high FPS upsampling (e.g. 30->120) reuses flow/scene results
            cached_pair_indices: tuple[int, int] | None = None
            cached_flow = None
            cached_scene_cut = False

            with VideoWriter(
                tmp_video_path,
                width=meta.width,
                height=meta.height,
                fps=output_fps,
            ) as writer:
                for out_idx, out_ts in enumerate(output_timestamps):
                    _check_limits(cancel_token, t_start, config.timeout_seconds)
                    src_t = out_ts / time_scale

                    while curr_b is not None and src_t > curr_b.timestamp + 1e-6:
                        nxt = next(frame_iter, None)
                        if nxt is None:
                            curr_a = curr_b
                            curr_b = None
                            break
                        curr_a = curr_b
                        curr_b = nxt
                        input_frames_seen += 1
                        cached_pair_indices = None
                        cached_flow = None
                        cached_scene_cut = False

                    if curr_b is None or src_t <= curr_a.timestamp + 1e-6:
                        out_frame = curr_a.image
                    else:
                        dt = curr_b.timestamp - curr_a.timestamp
                        alpha = float(np.clip((src_t - curr_a.timestamp) / max(dt, 1e-9), 0.0, 1.0))

                        pair_key = (curr_a.index, curr_b.index)
                        if cached_pair_indices != pair_key:
                            cached_pair_indices = pair_key
                            cached_flow = None
                            if scene_detector is not None:
                                cached_scene_cut = scene_detector.detect(
                                    curr_a.image, curr_b.image
                                ).is_scene_change
                            else:
                                cached_scene_cut = False
                            if cached_scene_cut:
                                scene_cuts += 1

                        if cached_scene_cut:
                            out_frame = curr_a.image if alpha < 0.5 else curr_b.image
                        elif alpha <= 1e-5:
                            out_frame = curr_a.image
                        elif alpha >= 1.0 - 1e-5:
                            out_frame = curr_b.image
                        else:
                            if isinstance(interpolator, OpticalFlowInterpolator):
                                res, cached_flow, _occ = interpolator.interpolate_detailed(
                                    curr_a.image,
                                    curr_b.image,
                                    time=alpha,
                                    flow_cache=cached_flow,
                                )
                                out_frame = res.frame
                            else:
                                out_frame = interpolator.interpolate(
                                    curr_a.image,
                                    curr_b.image,
                                    time=alpha,
                                )
                            interpolated_count += 1

                    writer.write_frame(out_frame, timestamp=out_ts)
                    if out_idx % 8 == 0:
                        tracker.sample()
                    if progress_callback is not None:
                        progress_callback(out_idx + 1, num_output_frames)

            # Drain remaining input frames count if any (rare if source ended early)
            tracker.sample()

        audio_included, audio_warnings = attach_audio_track(
            input_path,
            tmp_video_path,
            out_path,
            policy=audio_policy,
            tempo_factor=(1.0 / time_scale) if audio_policy == "stretch" else 1.0,
        )
        warnings_list.extend(audio_warnings)

        validation_report: VideoValidationReport | None = None
        if config.validate_output:
            validation_report = validate_video_output(
                out_path,
                expected_width=meta.width,
                expected_height=meta.height,
                expected_fps=output_fps,
                expected_min_frames=max(1, num_output_frames - 2),
                expected_duration=target_duration,
                expect_audio=audio_included,
                check_audio_sync=(abs(time_scale - 1.0) < 1e-4 or audio_policy == "stretch"),
            )

        elapsed = max(1e-6, time.perf_counter() - t_start)
        actual_out_frames = (
            validation_report.frame_count if validation_report else num_output_frames
        )
        actual_out_dur = validation_report.duration if validation_report else target_duration
        actual_out_fps = validation_report.fps if validation_report else output_fps

        return StreamingPipelineStats(
            input_path=str(input_path),
            output_path=str(out_path),
            input_frames=meta.frame_count or input_frames_seen,
            output_frames=actual_out_frames,
            interpolated_frames=interpolated_count,
            scene_cuts_bypassed=scene_cuts,
            input_fps=meta.fps,
            output_fps=actual_out_fps,
            input_duration_sec=meta.duration,
            output_duration_sec=actual_out_dur,
            elapsed_sec=round(elapsed, 4),
            end_to_end_fps=round(actual_out_frames / elapsed, 3),
            peak_ram_mb=round(tracker.peak_ram_mb, 2),
            peak_vram_mb=round(tracker.peak_vram_mb, 2),
            audio_included=audio_included,
            warnings=tuple(warnings_list),
            validation=validation_report,
        )
    finally:
        if tmp_video_path.exists():
            tmp_video_path.unlink(missing_ok=True)
        if config.unload_after_run:
            interpolator.unload()
