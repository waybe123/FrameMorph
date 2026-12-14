"""Scene boundary detection for bypassing invalid cross-cut interpolation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from framemorph.config import SceneMetric


@dataclass(frozen=True, slots=True)
class SceneDetectionResult:
    """Scene transition score and decision between two consecutive frames."""

    is_scene_change: bool
    score: float
    histogram_diff: float
    frame_diff: float
    threshold: float
    metric: SceneMetric


class SceneChangeDetector:
    """Detect abrupt shot boundaries using histogram and pixel-difference metrics."""

    def __init__(
        self,
        *,
        threshold: float = 0.35,
        metric: SceneMetric = "combined",
        hist_bins: int = 32,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0.0, 1.0].")
        self.threshold = float(threshold)
        self.metric: SceneMetric = metric
        self.hist_bins = int(hist_bins)

    def _histogram_distance(self, frame_a: np.ndarray, frame_b: np.ndarray) -> float:
        """Normalized per-channel L1 histogram distance in [0, 1]."""
        dist = 0.0
        for ch in range(3):
            ha = cv2.calcHist([frame_a], [ch], None, [self.hist_bins], [0, 256]).ravel()
            hb = cv2.calcHist([frame_b], [ch], None, [self.hist_bins], [0, 256]).ravel()
            sa = float(ha.sum())
            sb = float(hb.sum())
            if sa > 0:
                ha = ha / sa
            if sb > 0:
                hb = hb / sb
            dist += 0.5 * float(np.sum(np.abs(ha - hb)))
        return float(np.clip(dist / 3.0, 0.0, 1.0))

    def _frame_difference(self, frame_a: np.ndarray, frame_b: np.ndarray) -> float:
        """Normalized mean absolute pixel difference in [0, 1]."""
        diff = np.abs(frame_a.astype(np.float32) - frame_b.astype(np.float32))
        return float(np.clip(np.mean(diff) / 255.0, 0.0, 1.0))

    def detect(self, frame_a: np.ndarray, frame_b: np.ndarray) -> SceneDetectionResult:
        """Evaluate whether ``(frame_a, frame_b)`` spans a scene boundary."""
        h_diff = self._histogram_distance(frame_a, frame_b)
        f_diff = self._frame_difference(frame_a, frame_b)

        if self.metric == "histogram":
            score = h_diff
        elif self.metric == "frame_diff":
            score = f_diff
        else:
            score = 0.55 * h_diff + 0.45 * f_diff

        return SceneDetectionResult(
            is_scene_change=score >= self.threshold,
            score=round(score, 4),
            histogram_diff=round(h_diff, 4),
            frame_diff=round(f_diff, 4),
            threshold=self.threshold,
            metric=self.metric,
        )
