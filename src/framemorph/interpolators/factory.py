"""Unified FrameInterpolator public facade."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from framemorph.config import InterpolationConfig
from framemorph.exceptions import ConfigurationError
from framemorph.hardware import resolve_device
from framemorph.interpolators.base import BaseInterpolator, InterpolationResult
from framemorph.interpolators.baselines import DuplicateInterpolator, LinearBlendInterpolator
from framemorph.interpolators.neural import NeuralInterpolator
from framemorph.interpolators.optical_flow import OpticalFlowInterpolator


def create_interpolator(config: InterpolationConfig) -> BaseInterpolator:
    """Instantiate the concrete interpolator backend specified by ``config``."""
    device = resolve_device(config.device)
    if config.method == "duplicate":
        return DuplicateInterpolator()
    if config.method == "linear":
        return LinearBlendInterpolator()
    if config.method == "optical_flow":
        return OpticalFlowInterpolator(
            backend=config.flow_backend,
            device=device,
            occlusion_handling=config.occlusion_handling,
            fb_consistency_threshold=config.fb_consistency_threshold,
            splatting_fallback=config.splatting_fallback,
        )
    if config.method == "neural":
        return NeuralInterpolator(
            model_name=config.neural_model,
            device=device,
            use_fp16=config.use_fp16,
            auto_cpu_fallback=config.auto_cpu_fallback,
            weights_path=config.extra.get("weights_path") if config.extra else None,  # type: ignore[arg-type]
            onnx_path=config.extra.get("onnx_path") if config.extra else None,  # type: ignore[arg-type]
            allow_download=bool(config.extra.get("allow_download", True)) if config.extra else True,
            max_width=config.max_width,
            max_height=config.max_height,
        )
    raise ConfigurationError(f"Unsupported interpolation method '{config.method}'.")


class FrameInterpolator:
    """Primary FrameMorph SDK entry point for pair interpolation and video conversion.

    Example:
        >>> interpolator = FrameInterpolator(method="optical_flow", device="auto")
        >>> mid = interpolator.interpolate(frame_a, frame_b, time=0.5)
        >>> interpolator.convert_video("input.mp4", "output_60fps.mp4", target_fps=60)
    """

    def __init__(
        self,
        method: str = "optical_flow",
        device: str = "auto",
        *,
        config: InterpolationConfig | None = None,
        **kwargs: object,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            extra_keys = {"weights_path", "onnx_path", "allow_download"}
            extra = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in extra_keys}
            self.config = InterpolationConfig(
                method=method,  # type: ignore[arg-type]
                device=device,  # type: ignore[arg-type]
                extra=extra,
                **kwargs,  # type: ignore[arg-type]
            )
        self._backend = create_interpolator(self.config)

    @property
    def backend(self) -> BaseInterpolator:
        """Return the underlying concrete interpolator instance."""
        return self._backend

    def interpolate(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        time: float = 0.5,
    ) -> np.ndarray:
        """Synthesize an estimated intermediate frame at ``time in [0.0, 1.0]``."""
        return self._backend.interpolate(frame_a, frame_b, time=time)

    def interpolate_with_metadata(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        time: float = 0.5,
    ) -> InterpolationResult:
        """Synthesize an intermediate frame and return estimation metadata."""
        return self._backend.interpolate_with_metadata(frame_a, frame_b, time=time)

    def convert_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        target_fps: float,
        *,
        audio_policy: str = "preserve",
        progress_callback: Callable[[int, int | None], None] | None = None,
    ):
        """Convert ``input_path`` to ``target_fps`` preserving duration."""
        from framemorph.pipeline.converter import VideoConverter

        converter = VideoConverter(config=self.config, interpolator=self._backend)
        return converter.convert(
            input_path=input_path,
            output_path=output_path,
            target_fps=target_fps,
            audio_policy=audio_policy,  # type: ignore[arg-type]
            progress_callback=progress_callback,
        )

    def generate_slow_motion(
        self,
        input_path: str | Path,
        output_path: str | Path,
        slowdown_factor: float = 2.0,
        *,
        target_fps: float | None = None,
        audio_policy: str = "remove",
        progress_callback: Callable[[int, int | None], None] | None = None,
    ):
        """Generate slow-motion video from ``input_path``."""
        from framemorph.pipeline.slowmo import SlowMotionGenerator

        generator = SlowMotionGenerator(config=self.config, interpolator=self._backend)
        return generator.generate(
            input_path=input_path,
            output_path=output_path,
            slowdown_factor=slowdown_factor,
            target_fps=target_fps,
            audio_policy=audio_policy,  # type: ignore[arg-type]
            progress_callback=progress_callback,
        )

    def unload(self) -> None:
        """Release any held model or GPU resources."""
        self._backend.unload()
