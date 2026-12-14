"""Base classes and shared output structures for frame interpolators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from framemorph.exceptions import InterpolationError


@dataclass(slots=True)
class InterpolationResult:
    """Intermediate frame output with estimation metadata and optional diagnostics.

    Note: Interpolated intermediate frames are motion- or model-based estimates
    between the observed boundary frames, not directly captured ground truth.
    """

    frame: np.ndarray  # RGB uint8 (H, W, 3)
    time: float
    method: str
    is_estimate: bool = True
    diagnostics: dict[str, Any] = field(default_factory=dict)


def validate_frame_pair(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    time: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Validate frame shapes, channels, and interpolation timestamp ``t in [0, 1]``."""
    a = np.asarray(frame_a)
    b = np.asarray(frame_b)
    if a.ndim != 3 or a.shape[2] != 3:
        raise InterpolationError(f"frame_a must have shape (H, W, 3), got {a.shape}.")
    if b.ndim != 3 or b.shape[2] != 3:
        raise InterpolationError(f"frame_b must have shape (H, W, 3), got {b.shape}.")
    if a.shape != b.shape:
        raise InterpolationError(f"Input frame shapes must match, got {a.shape} vs {b.shape}.")
    t = float(time)
    if not (0.0 <= t <= 1.0):
        raise InterpolationError(f"Interpolation time must be in [0.0, 1.0], got {time}.")
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if b.dtype != np.uint8:
        b = np.clip(b, 0, 255).astype(np.uint8)
    return a, b, t


class BaseInterpolator(ABC):
    """Abstract base class for all FrameMorph frame interpolators."""

    method_name: str = "base"

    @abstractmethod
    def interpolate(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        time: float = 0.5,
    ) -> np.ndarray:
        """Synthesize an estimated intermediate RGB uint8 frame at ``time in [0, 1]``."""

    def interpolate_with_metadata(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        time: float = 0.5,
    ) -> InterpolationResult:
        """Interpolate and return frame along with estimation metadata."""
        frame = self.interpolate(frame_a, frame_b, time=time)
        return InterpolationResult(
            frame=frame,
            time=float(time),
            method=self.method_name,
            is_estimate=not (time <= 1e-6 or time >= 1.0 - 1e-6),
        )

    def unload(self) -> None:
        """Release any held device memory or model weights."""
        return None
