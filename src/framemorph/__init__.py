"""FrameMorph: Video frame interpolation, optical flow, and temporal quality toolkit."""

from __future__ import annotations

from framemorph.config import InterpolationConfig
from framemorph.evaluation.metrics import EvaluationResult, evaluate_interpolation
from framemorph.exceptions import (
    ConfigurationError,
    FrameMorphError,
    InsufficientMemoryError,
    InterpolationError,
    ModelLoadError,
    OpticalFlowError,
    PipelineCancelledError,
    PipelineTimeoutError,
    SecurityLimitError,
    UnsupportedFormatError,
    VideoDecodeError,
    VideoEncodeError,
    VideoIOError,
    VideoValidationError,
)
from framemorph.hardware import HardwareProfile, detect_hardware
from framemorph.interpolators.baselines import DuplicateInterpolator, LinearBlendInterpolator
from framemorph.interpolators.factory import FrameInterpolator
from framemorph.interpolators.neural import NeuralInterpolator
from framemorph.interpolators.optical_flow import OpticalFlowInterpolator
from framemorph.pipeline.converter import VideoConversionResult, VideoConverter
from framemorph.pipeline.slowmo import SlowMotionGenerator, SlowMotionResult
from framemorph.pipeline.streaming import CancellationToken, StreamingPipelineStats
from framemorph.video.metadata import VideoMetadata, inspect_video
from framemorph.video.validator import VideoValidationReport, validate_video_output

__version__ = "1.0.0"

__all__ = [
    "CancellationToken",
    "ConfigurationError",
    "DuplicateInterpolator",
    "EvaluationResult",
    "FrameInterpolator",
    "FrameMorphError",
    "HardwareProfile",
    "InsufficientMemoryError",
    "InterpolationConfig",
    "InterpolationError",
    "LinearBlendInterpolator",
    "ModelLoadError",
    "NeuralInterpolator",
    "OpticalFlowError",
    "OpticalFlowInterpolator",
    "PipelineCancelledError",
    "PipelineTimeoutError",
    "SecurityLimitError",
    "SlowMotionGenerator",
    "SlowMotionResult",
    "StreamingPipelineStats",
    "UnsupportedFormatError",
    "VideoConversionResult",
    "VideoConverter",
    "VideoDecodeError",
    "VideoEncodeError",
    "VideoIOError",
    "VideoMetadata",
    "VideoValidationError",
    "VideoValidationReport",
    "__version__",
    "detect_hardware",
    "evaluate_interpolation",
    "inspect_video",
    "validate_video_output",
]
