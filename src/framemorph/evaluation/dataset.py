"""Synthetic and real-video frame triplet generators for reproducible evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from framemorph.video.reader import VideoReader

TripletSource = Literal["synthetic", "real"]

SYNTHETIC_CATEGORIES: tuple[str, ...] = (
    "horizontal_translation",
    "vertical_translation",
    "diagonal_motion",
    "rotating_objects",
    "scaling_objects",
    "multiple_moving_objects",
    "partial_occlusion",
    "scene_changes",
    "camera_like_translation",
    "fast_motion",
)


@dataclass(frozen=True, slots=True)
class TripletSample:
    """Frame triplet ``(frame_a, frame_mid_gt, frame_b)`` with category and source provenance."""

    sample_id: str
    category: str
    source_type: TripletSource
    frame_a: np.ndarray
    frame_mid_gt: np.ndarray
    frame_b: np.ndarray
    time: float = 0.5
    flow_gt: np.ndarray | None = None


def _textured_background(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    base_r = 40.0 + 35.0 * np.sin(xs * 0.045 + seed) + 25.0 * np.cos(ys * 0.035)
    base_g = 65.0 + 30.0 * np.cos(xs * 0.03 + ys * 0.025 + seed * 0.5)
    base_b = 95.0 + 40.0 * np.sin((xs + ys) * 0.025)
    bg = np.stack([base_r, base_g, base_b], axis=-1)
    # Add low-frequency smooth blobs for realistic gradients
    noise = rng.normal(0.0, 12.0, size=(h // 4, w // 4, 3)).astype(np.float32)
    noise_up = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(bg + noise_up, 0, 255).astype(np.uint8)


def _draw_textured_disc(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[int, int, int],
) -> None:
    cv2.circle(
        canvas, (int(round(cx)), int(round(cy))), max(2, int(round(radius))), color, -1, cv2.LINE_AA
    )
    cv2.circle(
        canvas,
        (int(round(cx - radius * 0.25)), int(round(cy - radius * 0.25))),
        max(1, int(round(radius * 0.35))),
        (min(255, color[0] + 45), min(255, color[1] + 45), min(255, color[2] + 45)),
        -1,
        cv2.LINE_AA,
    )


def _render_synthetic_triplet(
    category: str,
    variant: int,
    width: int = 256,
    height: int = 256,
) -> TripletSample:
    seed = (abs(hash(category)) % 10000) + variant * 97
    bg = _textured_background(height, width, seed)
    flow_gt: np.ndarray | None = None

    def make_shifted_object(dx: float, dy: float, r: int = 26):
        cx0 = width * 0.35 + variant * 6.0
        cy0 = height * 0.45 + variant * 4.0
        frames = []
        for t in (0.0, 0.5, 1.0):
            img = bg.copy()
            _draw_textured_disc(img, cx0 + t * dx, cy0 + t * dy, r, (220, 85, 60))
            frames.append(img)
        return frames

    if category == "horizontal_translation":
        dx = float(14 + variant * 4)
        f0, fm, f1 = make_shifted_object(dx, 0.0)
    elif category == "vertical_translation":
        dy = float(14 + variant * 4)
        f0, fm, f1 = make_shifted_object(0.0, dy)
    elif category == "diagonal_motion":
        d = float(12 + variant * 3)
        f0, fm, f1 = make_shifted_object(d, d * 0.75)
    elif category == "rotating_objects":
        frames = []
        base_angle = variant * 18.0
        delta_angle = 26.0 + variant * 4.0
        cx, cy = width // 2, height // 2
        for t in (0.0, 0.5, 1.0):
            img = bg.copy()
            ang = np.deg2rad(base_angle + t * delta_angle)
            dx = 48.0 * np.cos(ang)
            dy = 48.0 * np.sin(ang)
            pt1 = (int(round(cx - dx)), int(round(cy - dy)))
            pt2 = (int(round(cx + dx)), int(round(cy + dy)))
            cv2.line(img, pt1, pt2, (240, 200, 60), 14, cv2.LINE_AA)
            cv2.circle(img, pt2, 12, (230, 80, 90), -1, cv2.LINE_AA)
            frames.append(img)
        f0, fm, f1 = frames
    elif category == "scaling_objects":
        frames = []
        cx, cy = width * 0.5, height * 0.5
        for t in (0.0, 0.5, 1.0):
            img = bg.copy()
            half = int(round(18 + t * (16 + variant * 3)))
            cv2.rectangle(
                img,
                (int(cx - half), int(cy - half)),
                (int(cx + half), int(cy + half)),
                (70, 210, 130),
                -1,
            )
            cv2.rectangle(
                img,
                (int(cx - half // 2), int(cy - half // 2)),
                (int(cx + half // 2), int(cy + half // 2)),
                (235, 235, 90),
                2,
            )
            frames.append(img)
        f0, fm, f1 = frames
    elif category == "multiple_moving_objects":
        frames = []
        for t in (0.0, 0.5, 1.0):
            img = bg.copy()
            _draw_textured_disc(img, 55 + t * (20 + variant * 2), 80 + t * 6, 20, (230, 75, 75))
            _draw_textured_disc(img, 195 - t * (18 + variant * 2), 165 - t * 10, 22, (75, 185, 235))
            cv2.rectangle(
                img,
                (int(105 + t * 8), int(45 + t * 16)),
                (int(145 + t * 8), int(75 + t * 16)),
                (230, 215, 70),
                -1,
            )
            frames.append(img)
        f0, fm, f1 = frames
    elif category == "partial_occlusion":
        frames = []
        occ_x = int(width * 0.52)
        for t in (0.0, 0.5, 1.0):
            img = bg.copy()
            # Moving foreground disc passes behind static vertical pillar
            _draw_textured_disc(
                img, width * 0.34 + t * (34 + variant * 4), height * 0.5, 26, (235, 110, 65)
            )
            cv2.rectangle(img, (occ_x - 16, 20), (occ_x + 16, height - 20), (45, 55, 75), -1)
            frames.append(img)
        f0, fm, f1 = frames
    elif category == "scene_changes":
        f0 = _textured_background(height, width, seed)
        _draw_textured_disc(f0, width * 0.3, height * 0.4, 28, (220, 80, 60))
        f1 = _textured_background(height, width, seed + 555)
        cv2.rectangle(f1, (90, 90), (200, 195), (60, 190, 220), -1)
        # Ground truth at t=0.5 for hard cut is defined as boundary frame A (nearest)
        fm = f0.copy()
    elif category == "camera_like_translation":
        # Global pan over a larger high-detail canvas so exact flow_gt is known everywhere
        large = _textured_background(height + 64, width + 64, seed)
        cv2.circle(large, (140, 140), 34, (225, 120, 70), -1, cv2.LINE_AA)
        cv2.rectangle(large, (180, 90), (245, 165), (80, 200, 160), -1)
        dx = int(10 + variant * 2)
        dy = int(4 + variant)
        f0 = large[16 : 16 + height, 16 : 16 + width].copy()
        fm = large[16 + dy // 2 : 16 + dy // 2 + height, 16 + dx // 2 : 16 + dx // 2 + width].copy()
        f1 = large[16 + dy : 16 + dy + height, 16 + dx : 16 + dx + width].copy()
        flow_gt = np.zeros((height, width, 2), dtype=np.float32)
        flow_gt[..., 0] = -float(dx)
        flow_gt[..., 1] = -float(dy)
    elif category == "fast_motion":
        d = float(30 + variant * 6)
        f0, fm, f1 = make_shifted_object(d, d * 0.25, r=24)
    else:
        raise ValueError(f"Unknown synthetic category '{category}'.")

    return TripletSample(
        sample_id=f"syn_{category}_{variant:02d}",
        category=category,
        source_type="synthetic",
        frame_a=f0,
        frame_mid_gt=fm,
        frame_b=f1,
        time=0.5,
        flow_gt=flow_gt,
    )


def generate_synthetic_triplet_suite(
    variants_per_category: int = 3,
    width: int = 256,
    height: int = 256,
) -> list[TripletSample]:
    """Generate a reproducible suite of controlled synthetic triplets across 10 motion types.

    With default ``variants_per_category=3``, generates 30 triplets covering all
    10 motion, occlusion, and scene-change scenarios.
    """
    samples: list[TripletSample] = []
    for cat in SYNTHETIC_CATEGORIES:
        for v in range(variants_per_category):
            samples.append(_render_synthetic_triplet(cat, v, width=width, height=height))
    return samples


def extract_real_video_triplets(
    video_path: str | Path,
    *,
    max_triplets: int = 15,
    stride: int = 1,
    category: str = "real_video",
) -> list[TripletSample]:
    """Extract held-out ``(frame_i, frame_{i+1}, frame_{i+2})`` triplets from a real video."""
    reader = VideoReader(video_path, max_file_size_mb=None, max_width=None, max_height=None)
    frames = [f.image for f in reader.iter_frames()]
    samples: list[TripletSample] = []
    stem = Path(video_path).stem
    idx = 0
    step = max(1, stride)
    while idx + 2 < len(frames) and len(samples) < max_triplets:
        samples.append(
            TripletSample(
                sample_id=f"real_{stem}_{len(samples):03d}",
                category=category,
                source_type="real",
                frame_a=frames[idx],
                frame_mid_gt=frames[idx + 1],
                frame_b=frames[idx + 2],
                time=0.5,
            )
        )
        idx += 2 * step
    return samples
