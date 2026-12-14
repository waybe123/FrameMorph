"""Frame rate conversion pipeline preserving source video duration."""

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


@dataclass(frozen=True, slots=True)
class VideoConversionResult:
    """Result summary for a frame rate conversion job."""

    stats: StreamingPipelineStats
    target_fps: float
    method: str


class VideoConverter:
    """Convert video files to a higher or arbitrary target FPS while preserving duration.

    Supports standard conversions (24->48, 25->50, 30->60, 30->120) and any
    configurable positive ``target_fps`` using true source frame timestamps.
    """

    def __init__(
        self,
        config: InterpolationConfig | None = None,
        interpolator: BaseInterpolator | None = None,
    ) -> None:
        self.config = config or InterpolationConfig()
        self._interpolator = interpolator or create_interpolator(self.config)

    def convert(
        self,
        input_path: str | Path,
        output_path: str | Path,
        target_fps: float,
        *,
        audio_policy: AudioPolicy = "preserve",
        cancel_token: CancellationToken | None = None,
        progress_callback: Callable[[int, int | None], None] | None = None,
    ) -> VideoConversionResult:
        """Convert ``input_path`` to ``target_fps`` and write to ``output_path``."""
        if target_fps <= 0:
            raise ValueError(f"target_fps must be > 0, got {target_fps}.")
        stats = run_streaming_pipeline(
            input_path=input_path,
            output_path=output_path,
            output_fps=float(target_fps),
            time_scale=1.0,
            config=self.config,
            interpolator=self._interpolator,
            audio_policy=audio_policy,
            cancel_token=cancel_token,
            progress_callback=progress_callback,
        )
        return VideoConversionResult(
            stats=stats,
            target_fps=float(target_fps),
            method=self._interpolator.method_name,
        )
