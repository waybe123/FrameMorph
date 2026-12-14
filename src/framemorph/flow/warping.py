"""Motion-based image warping: coordinate grids, bilinear sampling, backward warp, and forward splatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

BoundaryMode = Literal["zeros", "border", "reflect"]


@dataclass(frozen=True, slots=True)
class WarpResult:
    """Warped image output paired with a per-pixel validity mask."""

    image: np.ndarray  # float32 (H, W, C) or (H, W)
    validity_mask: np.ndarray  # float32 (H, W) in [0, 1]


def make_coordinate_grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate pixel coordinate grids ``(grid_x, grid_y)`` of shape ``(H, W)`` float32."""
    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return grid_x, grid_y


def _apply_boundary_coords(
    coords: np.ndarray,
    limit: int,
    mode: BoundaryMode,
) -> np.ndarray:
    if limit <= 1:
        return np.zeros_like(coords, dtype=np.float32)
    if mode in {"border", "zeros"}:
        return np.clip(coords, 0.0, float(limit - 1))
    if mode == "reflect":
        period = 2 * (limit - 1)
        mod = np.mod(coords, float(period))
        return np.where(mod >= limit, float(period) - mod, mod).astype(np.float32)
    raise ValueError(f"Unsupported boundary_mode '{mode}'.")


def bilinear_sample(
    image: np.ndarray,
    sample_x: np.ndarray,
    sample_y: np.ndarray,
    *,
    boundary_mode: BoundaryMode = "border",
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a 2D or HWC image at fractional ``(sample_x, sample_y)`` coordinates.

    Args:
        image: Input array of shape ``(H, W)`` or ``(H, W, C)``.
        sample_x: X sampling coordinates of shape ``(H_out, W_out)``.
        sample_y: Y sampling coordinates of shape ``(H_out, W_out)``.
        boundary_mode: ``"border"`` (clamp), ``"zeros"`` (zero out-of-bounds), or ``"reflect"``.

    Returns:
        Tuple ``(sampled_image, in_bounds_mask)`` where ``sampled_image`` is float32
        and ``in_bounds_mask`` is a boolean array of shape ``(H_out, W_out)``.
    """
    arr = np.asarray(image, dtype=np.float32)
    squeeze_channel = arr.ndim == 2
    if squeeze_channel:
        arr = arr[..., None]

    h, w, _c = arr.shape
    sx = np.asarray(sample_x, dtype=np.float32)
    sy = np.asarray(sample_y, dtype=np.float32)

    in_bounds = (sx >= 0.0) & (sx <= float(w - 1)) & (sy >= 0.0) & (sy <= float(h - 1))

    sx_safe = _apply_boundary_coords(sx, w, boundary_mode)
    sy_safe = _apply_boundary_coords(sy, h, boundary_mode)

    x0 = np.floor(sx_safe).astype(np.int32)
    y0 = np.floor(sy_safe).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = (sx_safe - x0.astype(np.float32))[..., None]
    wy = (sy_safe - y0.astype(np.float32))[..., None]

    v00 = arr[y0, x0]
    v01 = arr[y0, x1]
    v10 = arr[y1, x0]
    v11 = arr[y1, x1]

    out = (
        v00 * ((1.0 - wx) * (1.0 - wy))
        + v01 * (wx * (1.0 - wy))
        + v10 * ((1.0 - wx) * wy)
        + v11 * (wx * wy)
    ).astype(np.float32)

    if boundary_mode == "zeros":
        out = out * in_bounds[..., None].astype(np.float32)

    if squeeze_channel:
        out = out[..., 0]
    return out, in_bounds


def backward_warp(
    source_image: np.ndarray,
    flow_target_to_source: np.ndarray,
    *,
    boundary_mode: BoundaryMode = "border",
) -> WarpResult:
    """Backward-warp ``source_image`` onto the target grid using ``flow_target_to_source``.

    For each target pixel ``(x, y)``, samples ``source_image`` at
    ``(x + flow_target_to_source[y, x, 0], y + flow_target_to_source[y, x, 1])``.
    Note: ``flow_target_to_source`` must point *from* the target coordinate frame
    *back to* the source coordinate frame. Do not pass forward flow ``source->target``
    directly without inverting/reversing coordinates.
    """
    h, w = source_image.shape[:2]
    grid_x, grid_y = make_coordinate_grid(h, w)
    sample_x = grid_x + flow_target_to_source[..., 0]
    sample_y = grid_y + flow_target_to_source[..., 1]
    sampled, in_bounds = bilinear_sample(
        source_image,
        sample_x,
        sample_y,
        boundary_mode=boundary_mode,
    )
    return WarpResult(image=sampled, validity_mask=in_bounds.astype(np.float32))


def forward_splat(
    source_image: np.ndarray,
    flow_source_to_target: np.ndarray,
    *,
    eps: float = 1e-6,
) -> WarpResult:
    """Forward-splat ``source_image`` along ``flow_source_to_target`` using bilinear weights.

    Each source pixel ``(x, y)`` deposits its color onto the four nearest integer
    target pixels around ``(x + dx, y + dy)`` weighted by bilinear overlap. Holes
    (disocclusions) where no source pixel lands receive ``validity_mask == 0.0``.
    """
    arr = np.asarray(source_image, dtype=np.float32)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[..., None]
    h, w, c = arr.shape

    grid_x, grid_y = make_coordinate_grid(h, w)
    tx = grid_x + flow_source_to_target[..., 0]
    ty = grid_y + flow_source_to_target[..., 1]

    x0 = np.floor(tx).astype(np.int32)
    y0 = np.floor(ty).astype(np.int32)
    dx = tx - x0.astype(np.float32)
    dy = ty - y0.astype(np.float32)

    accum = np.zeros((h, w, c), dtype=np.float32)
    weights = np.zeros((h, w), dtype=np.float32)

    corners = (
        (x0, y0, (1.0 - dx) * (1.0 - dy)),
        (x0 + 1, y0, dx * (1.0 - dy)),
        (x0, y0 + 1, (1.0 - dx) * dy),
        (x0 + 1, y0 + 1, dx * dy),
    )

    flat_img = arr.reshape(-1, c)
    for cx, cy, cw in corners:
        valid = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h) & (cw > 0.0)
        if not np.any(valid):
            continue
        vx = cx[valid]
        vy = cy[valid]
        vw = cw[valid]
        v_img = flat_img[valid.ravel()]
        np.add.at(weights, (vy, vx), vw)
        np.add.at(accum, (vy, vx), v_img * vw[:, None])

    has_support = weights > eps
    out = np.zeros_like(accum)
    out[has_support] = accum[has_support] / weights[has_support, None]
    validity = np.clip(weights, 0.0, 1.0) * has_support.astype(np.float32)

    if squeeze:
        out = out[..., 0]
    return WarpResult(image=out.astype(np.float32), validity_mask=validity.astype(np.float32))
