"""Slow-motion video generation pipeline distinct from frame rate conversion."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from framemorph.config import AudioPolicy, InterpolationConfig
from framemorph.interpolators.base import BaseInterpolator
from framemorph.interpolators.factory import create_interpolator
from framemorph.pipeline.streaming import (
    CancellationToken,
    StreamingPipelineStats,
    run_streaming_pipeline,
)
from framemorph.video.metadata import inspect_video


@dataclass(frozen=True, slots=True)
class SlowMotionResult:
    """Result summary for a slow-motion generation job."""

    stats: StreamingPipelineStats
    slowdown_factor: float
    method: str


class SlowMotionGenerator:
    """Generate slow-motion videos (2x, 4x, or custom slowdown factor).

    Unlike :class:`VideoConverter`, slow-motion scales the output duration by
    ``slowdown_factor`` while maintaining smooth playback at the target FPS.
    """

    def __init__(
        self,
        config: InterpolationConfig | None = None,
        interpolator: BaseInterpolator | None = None,
    ) -> None:
        self.config = config or InterpolationConfig()
        self._interpolator = interpolator or create_interpolator(self.config)

    def generate(
        self,
        input_path: str | Path,
        output_path: str | Path,
        slowdown_factor: float = 2.0,
        *,
        target_fps: float | None = None,
        audio_policy: AudioPolicy = "remove",
        cancel_token: CancellationToken | None = None,
        progress_callback: Callable[[int, int | None], None] | None = None,
    ) -> SlowMotionResult:
        """Create a slow-motion version of ``input_path`` slowed by ``slowdown_factor``."""
        if slowdown_factor <= 1.0:
            raise ValueError(
                f"slowdown_factor must be > 1.0 for slow motion, got {slowdown_factor}."
            )
        meta = inspect_video(
            input_path,
            max_file_size_mb=self.config.max_file_size_mb,
            max_width=self.config.max_width,
            max_height=self.config.max_height,
            scan_packets=False,
        )
        out_fps = (
            float(target_fps) if target_fps is not None else float(meta.nominal_fps or meta.fps)
        )
        stats = run_streaming_pipeline(
            input_path=input_path,
            output_path=output_path,
            output_fps=out_fps,
            time_scale=float(slowdown_factor),
            config=self.config,
            interpolator=self._interpolator,
            audio_policy=audio_policy,
            cancel_token=cancel_token,
            progress_callback=progress_callback,
        )
        return SlowMotionResult(
            stats=stats,
            slowdown_factor=float(slowdown_factor),
            method=self._interpolator.method_name,
        )
