"""Classical non-neural interpolation baselines: frame duplication and linear blending."""

from __future__ import annotations

import numpy as np

from framemorph.interpolators.base import BaseInterpolator, validate_frame_pair


class DuplicateInterpolator(BaseInterpolator):
    """Nearest-frame duplication baseline (non-neural, zero motion compensation)."""

    method_name = "duplicate"

    def interpolate(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        time: float = 0.5,
    ) -> np.ndarray:
        """Return ``frame_a`` when ``time < 0.5`` else ``frame_b``."""
        a, b, t = validate_frame_pair(frame_a, frame_b, time)
        return a.copy() if t < 0.5 else b.copy()


class LinearBlendInterpolator(BaseInterpolator):
    """Linear temporal cross-dissolve baseline (non-neural)."""

    method_name = "linear"

    def interpolate(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        time: float = 0.5,
    ) -> np.ndarray:
        """Compute ``(1 - t) * frame_a + t * frame_b`` as uint8 RGB."""
        a, b, t = validate_frame_pair(frame_a, frame_b, time)
        if t <= 1e-6:
            return a.copy()
        if t >= 1.0 - 1e-6:
            return b.copy()
        blended = (1.0 - t) * a.astype(np.float32) + t * b.astype(np.float32)
        return np.clip(np.rint(blended), 0, 255).astype(np.uint8)
