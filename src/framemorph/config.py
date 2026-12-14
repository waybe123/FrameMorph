"""Configuration dataclasses and validation for FrameMorph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

InterpolationMethod = Literal[
    "duplicate",
    "linear",
    "optical_flow",
    "neural",
]
FlowBackend = Literal["farneback", "dis", "raft"]
DeviceChoice = Literal["auto", "cpu", "cuda"]
AudioPolicy = Literal["preserve", "remove", "stretch"]
SceneMetric = Literal["histogram", "frame_diff", "combined"]


@dataclass(slots=True)
class InterpolationConfig:
    """Configuration for frame interpolation, conversion, and resource safety.

    Attributes:
        method: Interpolation method (``"duplicate"``, ``"linear"``,
            ``"optical_flow"``, or ``"neural"``).
        device: Target compute device (``"auto"``, ``"cpu"``, or ``"cuda"``).
        flow_backend: Dense optical flow backend for ``"optical_flow"`` mode
            (``"farneback"``, ``"dis"``, or ``"raft"``).
        neural_model: Pretrained neural model identifier (e.g. ``"rife_v4.25_lite"``,
            ``"rife_v4.25"``, ``"rife_v4.26"``) or ``"refinement"``.
        use_fp16: Enable mixed-precision inference when running on CUDA.
        batch_size: Pair batch size for neural inference.
        occlusion_handling: Enable forward-backward consistency occlusion masks
            and confidence-weighted blending for optical flow interpolation.
        fb_consistency_threshold: Pixel error threshold for forward-backward
            flow consistency checks.
        splatting_fallback: Use boundary/occlusion fallback reconstruction in
            invalid warp regions.
        scene_detection: Enable scene boundary detection and interpolation bypass.
        scene_threshold: Threshold in ``[0, 1]`` for scene change detection.
        scene_metric: Scene detection metric (``"histogram"``, ``"frame_diff"``,
            or ``"combined"``).
        max_width: Maximum permitted frame width in pixels (security/resource guard).
        max_height: Maximum permitted frame height in pixels (security/resource guard).
        max_file_size_mb: Maximum permitted input file size in megabytes.
        max_buffer_frames: Bounded frame buffer size for streaming execution.
        timeout_seconds: Optional per-job timeout in seconds (``None`` disables).
        auto_cpu_fallback: Automatically fall back to CPU if CUDA VRAM is low
            or CUDA OOM occurs during neural execution.
        validate_output: Re-decode output video after encoding to verify integrity.
        unload_after_run: Unload neural weights from device memory after video jobs.
        extra: Optional backend-specific keyword parameters.
    """

    method: InterpolationMethod = "optical_flow"
    device: DeviceChoice = "auto"
    flow_backend: FlowBackend = "farneback"
    neural_model: str = "rife_v4.25_lite"
    use_fp16: bool = True
    batch_size: int = 1
    occlusion_handling: bool = True
    fb_consistency_threshold: float = 1.5
    splatting_fallback: bool = True
    scene_detection: bool = True
    scene_threshold: float = 0.35
    scene_metric: SceneMetric = "combined"
    max_width: int = 3840
    max_height: int = 2160
    max_file_size_mb: float = 4096.0
    max_buffer_frames: int = 8
    timeout_seconds: float | None = None
    auto_cpu_fallback: bool = True
    validate_output: bool = True
    unload_after_run: bool = False
    extra: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_methods = {"duplicate", "linear", "optical_flow", "neural"}
        if self.method not in valid_methods:
            raise ValueError(
                f"Unsupported method '{self.method}'. Expected one of {sorted(valid_methods)}."
            )
        valid_devices = {"auto", "cpu", "cuda"}
        if self.device not in valid_devices:
            raise ValueError(
                f"Unsupported device '{self.device}'. Expected one of {sorted(valid_devices)}."
            )
        valid_flows = {"farneback", "dis", "raft"}
        if self.flow_backend not in valid_flows:
            raise ValueError(
                f"Unsupported flow_backend '{self.flow_backend}'. Expected one of {sorted(valid_flows)}."
            )
        valid_scenes = {"histogram", "frame_diff", "combined"}
        if self.scene_metric not in valid_scenes:
            raise ValueError(
                f"Unsupported scene_metric '{self.scene_metric}'. Expected one of {sorted(valid_scenes)}."
            )
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if self.fb_consistency_threshold <= 0:
            raise ValueError("fb_consistency_threshold must be > 0.")
        if not 0.0 <= self.scene_threshold <= 1.0:
            raise ValueError("scene_threshold must be in [0.0, 1.0].")
        if self.max_width < 16 or self.max_height < 16:
            raise ValueError("max_width and max_height must be >= 16.")
        if self.max_file_size_mb <= 0:
            raise ValueError("max_file_size_mb must be > 0.")
        if self.max_buffer_frames < 2:
            raise ValueError("max_buffer_frames must be >= 2.")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0 when set.")
