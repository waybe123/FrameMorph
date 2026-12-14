"""Dense and sparse optical flow estimation with reliability diagnostics.

All flow vectors represent pixel displacement (dx, dy) between frames in image
pixel coordinates, not physical scene velocity.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from framemorph.exceptions import OpticalFlowError
from framemorph.flow.warping import bilinear_sample, make_coordinate_grid

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FlowMetrics:
    """Pixel-displacement statistics and reliability indicators for a flow field."""

    mean_magnitude_px: float
    max_magnitude_px: float
    median_magnitude_px: float
    dominant_direction_rad: float
    smoothness_error: float
    fb_mean_error_px: float | None = None
    fb_consistent_ratio: float | None = None
    reliability_score: float = 1.0


@dataclass(frozen=True, slots=True)
class BidirectionalFlowResult:
    """Forward (0->1) and backward (1->0) dense flow fields with diagnostics."""

    flow_forward: np.ndarray  # float32 (H, W, 2)
    flow_backward: np.ndarray  # float32 (H, W, 2)
    backend: str
    fb_error_forward: np.ndarray  # float32 (H, W)
    fb_error_backward: np.ndarray  # float32 (H, W)
    metrics: FlowMetrics


@dataclass(frozen=True, slots=True)
class SparseFlowDiagnostics:
    """Diagnostic sparse Lucas-Kanade point tracking summary."""

    num_keypoints: int
    num_tracked: int
    tracking_ratio: float
    mean_displacement_px: float
    max_displacement_px: float
    median_fb_error_px: float
    points_prev: np.ndarray  # (N, 2) float32
    points_next: np.ndarray  # (N, 2) float32
    status: np.ndarray  # (N,) bool


def _to_gray_uint8(frame_rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame_rgb)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] == 3:
        gray = cv2.cvtColor(arr.astype(np.uint8, copy=False), cv2.COLOR_RGB2GRAY)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        gray = cv2.cvtColor(arr.astype(np.uint8, copy=False), cv2.COLOR_RGBA2GRAY)
    else:
        raise OpticalFlowError(f"Expected image shape (H, W, 3) or (H, W), got {arr.shape}.")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def is_dis_supported() -> bool:
    """Return True if OpenCV provides DISOpticalFlow."""
    return hasattr(cv2, "DISOpticalFlow_create")


def is_raft_supported() -> bool:
    """Return True if torchvision RAFT optical flow models are available."""
    try:
        import torch  # noqa: F401
        from torchvision.models.optical_flow import raft_small  # noqa: F401

        return True
    except ImportError:
        return False


def compute_optical_flow(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    *,
    backend: str = "farneback",
    device: str = "cpu",
) -> np.ndarray:
    """Compute dense pixel displacement flow from ``frame_a`` to ``frame_b``.

    Args:
        frame_a: Source frame (H, W, 3) uint8 RGB.
        frame_b: Target frame (H, W, 3) uint8 RGB.
        backend: ``"farneback"``, ``"dis"``, or ``"raft"`` (optional).
        device: Target device for RAFT backend (``"cpu"`` or ``"cuda"``).

    Returns:
        Dense optical flow ``(H, W, 2)`` float32 where channel 0 is ``dx`` and
        channel 1 is ``dy`` in pixels.
    """
    if frame_a.shape[:2] != frame_b.shape[:2]:
        raise OpticalFlowError(
            f"Input frames must share resolution, got {frame_a.shape[:2]} vs {frame_b.shape[:2]}."
        )

    if backend == "farneback":
        gray_a = _to_gray_uint8(frame_a)
        gray_b = _to_gray_uint8(frame_b)
        flow = cv2.calcOpticalFlowFarneback(
            gray_a,
            gray_b,
            None,
            pyr_scale=0.5,
            levels=4,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        return flow.astype(np.float32, copy=False)

    if backend == "dis":
        if not is_dis_supported():
            raise OpticalFlowError("DIS optical flow is not supported in this OpenCV build.")
        gray_a = _to_gray_uint8(frame_a)
        gray_b = _to_gray_uint8(frame_b)
        preset = getattr(cv2, "DISOPTICAL_FLOW_PRESET_MEDIUM", 1)
        dis = cv2.DISOpticalFlow_create(preset)
        flow = dis.calc(gray_a, gray_b, None)
        return flow.astype(np.float32, copy=False)

    if backend == "raft":
        return _compute_raft_flow(frame_a, frame_b, device=device)

    raise OpticalFlowError(f"Unsupported optical flow backend '{backend}'.")


def _compute_raft_flow(frame_a: np.ndarray, frame_b: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Compute dense optical flow via optional torchvision RAFT-Small."""
    try:
        import torch
        import torch.nn.functional as F
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    except ImportError as exc:
        raise OpticalFlowError(
            "RAFT optical flow requires optional dependencies: pip install framemorph[raft]"
        ) from exc

    target_dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    weights = Raft_Small_Weights.DEFAULT
    transforms = weights.transforms()
    model = raft_small(weights=weights, progress=False).to(target_dev).eval()

    t_a = torch.from_numpy(np.asarray(frame_a, dtype=np.uint8)).permute(2, 0, 1)
    t_b = torch.from_numpy(np.asarray(frame_b, dtype=np.uint8)).permute(2, 0, 1)
    h, w = t_a.shape[1], t_a.shape[2]
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    img1, img2 = transforms(t_a, t_b)
    img1 = F.pad(img1.unsqueeze(0), (0, pad_w, 0, pad_h)).to(target_dev)
    img2 = F.pad(img2.unsqueeze(0), (0, pad_w, 0, pad_h)).to(target_dev)

    with torch.no_grad():
        preds = model(img1, img2)
        flow = preds[-1][0, :, :h, :w].permute(1, 2, 0).detach().cpu().numpy()
    return flow.astype(np.float32, copy=False)


def compute_flow_metrics(
    flow: np.ndarray,
    *,
    fb_error_map: np.ndarray | None = None,
    fb_threshold_px: float = 1.5,
) -> FlowMetrics:
    """Compute magnitude, direction, smoothness, and reliability indicators."""
    dx = flow[..., 0]
    dy = flow[..., 1]
    mag = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    # Weight dominant angle by displacement magnitude so static pixels do not dominate
    weights = mag + 1e-6
    mean_sin = float(np.sum(np.sin(ang) * weights) / np.sum(weights))
    mean_cos = float(np.sum(np.cos(ang) * weights) / np.sum(weights))
    dominant_dir = float(np.arctan2(mean_sin, mean_cos))

    # Spatial flow gradient smoothness indicator
    gx = np.diff(flow, axis=1, prepend=flow[:, :1, :])
    gy = np.diff(flow, axis=0, prepend=flow[:1, :, :])
    smoothness = float(np.mean(np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))))

    fb_mean: float | None = None
    fb_ratio: float | None = None
    reliability = float(np.exp(-0.25 * smoothness))
    if fb_error_map is not None:
        fb_mean = float(np.mean(fb_error_map))
        fb_ratio = float(np.mean(fb_error_map <= fb_threshold_px))
        reliability = float(np.clip(0.75 * fb_ratio + 0.25 * np.exp(-0.25 * smoothness), 0.0, 1.0))

    return FlowMetrics(
        mean_magnitude_px=round(float(np.mean(mag)), 4),
        max_magnitude_px=round(float(np.max(mag)), 4),
        median_magnitude_px=round(float(np.median(mag)), 4),
        dominant_direction_rad=round(dominant_dir, 4),
        smoothness_error=round(smoothness, 4),
        fb_mean_error_px=round(fb_mean, 4) if fb_mean is not None else None,
        fb_consistent_ratio=round(fb_ratio, 4) if fb_ratio is not None else None,
        reliability_score=round(reliability, 4),
    )


def _sample_flow_consistency_error(flow_ab: np.ndarray, flow_ba: np.ndarray) -> np.ndarray:
    """Compute ||F_ab(x) + F_ba(x + F_ab(x))||_2 per pixel."""
    h, w = flow_ab.shape[:2]
    grid_x, grid_y = make_coordinate_grid(h, w)
    target_x = grid_x + flow_ab[..., 0]
    target_y = grid_y + flow_ab[..., 1]
    sampled_ba, valid = bilinear_sample(flow_ba, target_x, target_y, boundary_mode="border")
    diff = flow_ab + sampled_ba
    err = np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2).astype(np.float32)
    # Penalize out-of-bounds warps
    err[~valid] += 10.0
    return err


def compute_bidirectional_flow(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    *,
    backend: str = "farneback",
    device: str = "cpu",
    fb_threshold_px: float = 1.5,
) -> BidirectionalFlowResult:
    """Compute forward (A->B) and backward (B->A) dense flow and consistency diagnostics."""
    flow_fwd = compute_optical_flow(frame_a, frame_b, backend=backend, device=device)
    flow_bwd = compute_optical_flow(frame_b, frame_a, backend=backend, device=device)
    fb_err_fwd = _sample_flow_consistency_error(flow_fwd, flow_bwd)
    fb_err_bwd = _sample_flow_consistency_error(flow_bwd, flow_fwd)
    combined_err = 0.5 * (fb_err_fwd + fb_err_bwd)
    metrics = compute_flow_metrics(
        flow_fwd,
        fb_error_map=combined_err,
        fb_threshold_px=fb_threshold_px,
    )
    return BidirectionalFlowResult(
        flow_forward=flow_fwd,
        flow_backward=flow_bwd,
        backend=backend,
        fb_error_forward=fb_err_fwd,
        fb_error_backward=fb_err_bwd,
        metrics=metrics,
    )


def compute_sparse_flow_diagnostics(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    *,
    max_corners: int = 200,
    quality_level: float = 0.01,
    min_distance: int = 8,
) -> SparseFlowDiagnostics:
    """Compute sparse Lucas-Kanade optical flow diagnostics between two frames."""
    gray_a = _to_gray_uint8(frame_a)
    gray_b = _to_gray_uint8(frame_b)

    pts_a = cv2.goodFeaturesToTrack(
        gray_a,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        blockSize=7,
    )
    if pts_a is None or len(pts_a) == 0:
        empty = np.zeros((0, 2), dtype=np.float32)
        return SparseFlowDiagnostics(
            num_keypoints=0,
            num_tracked=0,
            tracking_ratio=0.0,
            mean_displacement_px=0.0,
            max_displacement_px=0.0,
            median_fb_error_px=0.0,
            points_prev=empty,
            points_next=empty,
            status=np.zeros((0,), dtype=bool),
        )

    pts_b, st_fwd, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, pts_a, None)
    pts_a_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, pts_b, None)

    valid = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1)
    p_prev = pts_a.reshape(-1, 2).astype(np.float32)
    p_next = pts_b.reshape(-1, 2).astype(np.float32)
    p_back = pts_a_back.reshape(-1, 2).astype(np.float32)

    if np.any(valid):
        disp = np.linalg.norm(p_next[valid] - p_prev[valid], axis=1)
        fb_err = np.linalg.norm(p_back[valid] - p_prev[valid], axis=1)
        mean_disp = float(np.mean(disp))
        max_disp = float(np.max(disp))
        med_fb = float(np.median(fb_err))
    else:
        mean_disp = 0.0
        max_disp = 0.0
        med_fb = 0.0

    n_kp = len(p_prev)
    n_tracked = int(np.sum(valid))
    return SparseFlowDiagnostics(
        num_keypoints=n_kp,
        num_tracked=n_tracked,
        tracking_ratio=round(n_tracked / max(1, n_kp), 4),
        mean_displacement_px=round(mean_disp, 4),
        max_displacement_px=round(max_disp, 4),
        median_fb_error_px=round(med_fb, 4),
        points_prev=p_prev,
        points_next=p_next,
        status=valid,
    )
