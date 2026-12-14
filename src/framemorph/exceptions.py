"""Custom exception hierarchy for FrameMorph."""

from __future__ import annotations


class FrameMorphError(Exception):
    """Base exception for all FrameMorph errors."""


class ConfigurationError(FrameMorphError):
    """Raised when configuration values or parameters are invalid."""


class SecurityLimitError(FrameMorphError):
    """Raised when a configured file size, resolution, or timeout limit is exceeded."""


class VideoIOError(FrameMorphError):
    """Base exception for video reading, writing, or inspection errors."""


class VideoDecodeError(VideoIOError):
    """Raised when a video stream cannot be opened or decoded."""


class VideoEncodeError(VideoIOError):
    """Raised when a video stream cannot be encoded or written."""


class VideoValidationError(VideoIOError):
    """Raised when post-encode video validation fails."""


class UnsupportedFormatError(VideoIOError):
    """Raised when a video container or codec is unsupported."""


class InterpolationError(FrameMorphError):
    """Raised when frame interpolation fails."""


class OpticalFlowError(InterpolationError):
    """Raised when optical flow computation fails."""


class ModelLoadError(InterpolationError):
    """Raised when a neural interpolation model cannot be loaded."""


class InsufficientMemoryError(FrameMorphError):
    """Raised when host RAM or GPU VRAM is insufficient and fallback is disabled."""


class PipelineCancelledError(FrameMorphError):
    """Raised when a streaming video pipeline run is cancelled."""


class PipelineTimeoutError(FrameMorphError):
    """Raised when a streaming video pipeline run exceeds its configured timeout."""
