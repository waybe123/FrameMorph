"""Video processing pipelines: scene detection, streaming, conversion, and slow motion."""

from framemorph.pipeline.converter import VideoConversionResult, VideoConverter
from framemorph.pipeline.scene import SceneChangeDetector, SceneDetectionResult
from framemorph.pipeline.slowmo import SlowMotionGenerator, SlowMotionResult
from framemorph.pipeline.streaming import CancellationToken, StreamingPipelineStats

__all__ = [
    "CancellationToken",
    "SceneChangeDetector",
    "SceneDetectionResult",
    "SlowMotionGenerator",
    "SlowMotionResult",
    "StreamingPipelineStats",
    "VideoConversionResult",
    "VideoConverter",
]
