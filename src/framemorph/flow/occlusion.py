"""Occlusion, disocclusion, motion boundary, and confidence-weighted blending."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from framemorph.flow.warping import bilinear_sample, make_coordinate_grid


@dataclass(frozen=True, slots=True)
class OcclusionAnalysis:
    """Diagnostics for occluded, invalid-warp, and motion-boundary regions."""

    fb_error_forward: np.ndarray  # float32 (H, W)
    fb_error_backward: np.ndarray  # float32 (H, W)
    occlusion_mask_a: np.ndarray  # bool (H, W): pixels in A occluded in B
    occlusion_mask_b: np.ndarray  # bool (H, W): pixels in B occluded in A
    motion_boundary_mask: np.ndarray  # float32 (H, W) in [0, 1]
    confidence_a: np.ndarray  # float32 (H, W) in [0, 1]
    confidence_b: np.ndarray  # float32 (H, W) in [0, 1]
    occlusion_ratio: float


def compute_fb_consistency_error(flow_ab: np.ndarray, flow_ba: np.ndarray) -> np.ndarray:
    """Compute per-pixel forward-backward cycle error in pixels."""
    h, w = flow_ab.shape[:2]
    gx, gy = make_coordinate_grid(h, w)
    sampled_ba, in_bounds = bilinear_sample(
        flow_ba,
        gx + flow_ab[..., 0],
        gy + flow_ab[..., 1],
        boundary_mode="border",
    )
    diff = flow_ab + sampled_ba
    err = np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2).astype(np.float32)
    err[~in_bounds] += 10.0
    return err


def compute_motion_boundary_mask(flow: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Compute normalized motion discontinuity strength in ``[0, 1]`` from spatial flow gradients."""
    gx = np.diff(flow, axis=1, prepend=flow[:, :1, :])
    gy = np.diff(flow, axis=0, prepend=flow[:1, :, :])
    grad_mag = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))
    return np.clip(grad_mag / max(scale, 1e-4), 0.0, 1.0).astype(np.float32)


def analyze_occlusions(
    flow_forward: np.ndarray,
    flow_backward: np.ndarray,
    *,
    validity_a: np.ndarray | None = None,
    validity_b: np.ndarray | None = None,
    fb_threshold: float = 1.5,
) -> OcclusionAnalysis:
    """Analyze forward-backward flow consistency, warp validity, and motion boundaries."""
    fb_err_fwd = compute_fb_consistency_error(flow_forward, flow_backward)
    fb_err_bwd = compute_fb_consistency_error(flow_backward, flow_forward)

    occ_a = fb_err_fwd > fb_threshold
    occ_b = fb_err_bwd > fb_threshold

    boundary_fwd = compute_motion_boundary_mask(flow_forward)
    boundary_bwd = compute_motion_boundary_mask(flow_backward)
    motion_boundary = np.maximum(boundary_fwd, boundary_bwd)

    conf_a = np.exp(-np.square(fb_err_fwd / max(fb_threshold, 1e-4))).astype(np.float32)
    conf_b = np.exp(-np.square(fb_err_bwd / max(fb_threshold, 1e-4))).astype(np.float32)

    # Dampen confidence along sharp motion boundaries where bilinear flow blurs edges
    boundary_penalty = 1.0 - 0.35 * motion_boundary
    conf_a *= boundary_penalty
    conf_b *= boundary_penalty

    if validity_a is not None:
        conf_a *= np.clip(validity_a.astype(np.float32), 0.0, 1.0)
        occ_a = occ_a | (validity_a < 0.5)
    if validity_b is not None:
        conf_b *= np.clip(validity_b.astype(np.float32), 0.0, 1.0)
        occ_b = occ_b | (validity_b < 0.5)

    occlusion_ratio = float(0.5 * (np.mean(occ_a) + np.mean(occ_b)))
    return OcclusionAnalysis(
        fb_error_forward=fb_err_fwd,
        fb_error_backward=fb_err_bwd,
        occlusion_mask_a=occ_a,
        occlusion_mask_b=occ_b,
        motion_boundary_mask=motion_boundary,
        confidence_a=np.clip(conf_a, 0.0, 1.0),
        confidence_b=np.clip(conf_b, 0.0, 1.0),
        occlusion_ratio=round(occlusion_ratio, 4),
    )


def occlusion_aware_blend(
    warped_a: np.ndarray,
    warped_b: np.ndarray,
    fallback_frame: np.ndarray,
    confidence_a: np.ndarray,
    confidence_b: np.ndarray,
    t: float,
    *,
    min_confidence: float = 0.05,
) -> np.ndarray:
    """Fuse bidirectional warped candidates with confidence weighting and fallback reconstruction.

    Note: In disoccluded regions where neither frame directly observes the hidden
    background, blending falls back to ``fallback_frame`` as an approximation rather
    than reconstructing unseen physical scene content with certainty.
    """
    wa = np.asarray(warped_a, dtype=np.float32)
    wb = np.asarray(warped_b, dtype=np.float32)
    fb = np.asarray(fallback_frame, dtype=np.float32)

    w_a = ((1.0 - t) * np.clip(confidence_a, 0.0, 1.0))[..., None]
    w_b = (t * np.clip(confidence_b, 0.0, 1.0))[..., None]
    total_w = w_a + w_b

    blended_warped = (w_a * wa + w_b * wb) / np.maximum(total_w, 1e-6)
    reliability = np.clip(total_w / max(min_confidence * 4.0, 1e-4), 0.0, 1.0)
    out = reliability * blended_warped + (1.0 - reliability) * fb
    return np.clip(out, 0.0, 255.0).astype(np.float32)
