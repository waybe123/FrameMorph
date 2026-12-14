"""Bidirectional motion-compensated optical flow interpolator with occlusion handling."""

from __future__ import annotations

import numpy as np

from framemorph.flow.occlusion import OcclusionAnalysis, analyze_occlusions, occlusion_aware_blend
from framemorph.flow.optical_flow import (
    BidirectionalFlowResult,
    compute_bidirectional_flow,
)
from framemorph.flow.warping import backward_warp, forward_splat
from framemorph.interpolators.base import BaseInterpolator, InterpolationResult, validate_frame_pair


class OpticalFlowInterpolator(BaseInterpolator):
    """Bidirectional motion-compensated frame interpolator with occlusion handling.

    Synthesizes an intermediate estimate at arbitrary ``t in [0, 1]`` by:
    1. Estimating forward (0->1) and backward (1->0) dense pixel displacement flows.
    2. Projecting target-anchored flows ``F_{t->0}`` and ``F_{t->1}`` via forward splatting
       with local fallback for splat holes.
    3. Backward-warping both boundary frames onto the intermediate grid.
    4. Computing forward-backward consistency and motion-boundary occlusion confidence.
    5. Performing validity- and confidence-weighted fusion with linear-blend fallback.
    """

    method_name = "optical_flow"

    def __init__(
        self,
        *,
        backend: str = "farneback",
        device: str = "cpu",
        occlusion_handling: bool = True,
        fb_consistency_threshold: float = 1.5,
        splatting_fallback: bool = True,
    ) -> None:
        self.backend = backend
        self.device = device
        self.occlusion_handling = occlusion_handling
        self.fb_consistency_threshold = fb_consistency_threshold
        self.splatting_fallback = splatting_fallback

    def _project_target_flows(
        self,
        flow_ab: np.ndarray,
        flow_ba: np.ndarray,
        t: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project boundary flows onto intermediate time ``t`` via forward splatting."""
        # Flow pointing from target t back to A: -t * F_{0->1} splatted along t * F_{0->1}
        splat_t0 = forward_splat(-t * flow_ab, t * flow_ab)
        # Flow pointing from target t back to B: -(1-t) * F_{1->0} splatted along (1-t) * F_{1->0}
        splat_t1 = forward_splat(-(1.0 - t) * flow_ba, (1.0 - t) * flow_ba)

        if self.splatting_fallback:
            # Fill splat holes with symmetric scaled flow approximation
            approx_t0 = -t * flow_ab
            approx_t1 = -(1.0 - t) * flow_ba
            hole_0 = splat_t0.validity_mask <= 0.05
            hole_1 = splat_t1.validity_mask <= 0.05
            flow_t0 = np.where(hole_0[..., None], approx_t0, splat_t0.image)
            flow_t1 = np.where(hole_1[..., None], approx_t1, splat_t1.image)
        else:
            flow_t0 = splat_t0.image
            flow_t1 = splat_t1.image

        return flow_t0, flow_t1, splat_t0.validity_mask, splat_t1.validity_mask

    def interpolate_detailed(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        time: float = 0.5,
        *,
        flow_cache: BidirectionalFlowResult | None = None,
    ) -> tuple[InterpolationResult, BidirectionalFlowResult | None, OcclusionAnalysis | None]:
        """Interpolate and return detailed flow and occlusion diagnostics."""
        a, b, t = validate_frame_pair(frame_a, frame_b, time)
        if t <= 1e-6:
            return (
                InterpolationResult(
                    frame=a.copy(), time=t, method=self.method_name, is_estimate=False
                ),
                flow_cache,
                None,
            )
        if t >= 1.0 - 1e-6:
            return (
                InterpolationResult(
                    frame=b.copy(), time=t, method=self.method_name, is_estimate=False
                ),
                flow_cache,
                None,
            )

        bi_flow = flow_cache or compute_bidirectional_flow(
            a,
            b,
            backend=self.backend,
            device=self.device,
            fb_threshold_px=self.fb_consistency_threshold,
        )

        flow_t0, flow_t1, splat_val_a, splat_val_b = self._project_target_flows(
            bi_flow.flow_forward,
            bi_flow.flow_backward,
            t,
        )

        warp_a = backward_warp(a, flow_t0, boundary_mode="border")
        warp_b = backward_warp(b, flow_t1, boundary_mode="border")
        linear_fallback = (1.0 - t) * a.astype(np.float32) + t * b.astype(np.float32)

        occlusion: OcclusionAnalysis | None = None
        if self.occlusion_handling:
            val_a = warp_a.validity_mask * np.where(splat_val_a > 0.05, 1.0, 0.35).astype(
                np.float32
            )
            val_b = warp_b.validity_mask * np.where(splat_val_b > 0.05, 1.0, 0.35).astype(
                np.float32
            )
            # Warp forward/backward consistency confidence onto the intermediate grid
            occlusion = analyze_occlusions(
                bi_flow.flow_forward,
                bi_flow.flow_backward,
                validity_a=val_a,
                validity_b=val_b,
                fb_threshold=self.fb_consistency_threshold,
            )
            conf_a_t = (
                backward_warp(occlusion.confidence_a, flow_t0, boundary_mode="border").image * val_a
            )
            conf_b_t = (
                backward_warp(occlusion.confidence_b, flow_t1, boundary_mode="border").image * val_b
            )
            blended = occlusion_aware_blend(
                warp_a.image,
                warp_b.image,
                linear_fallback,
                conf_a_t,
                conf_b_t,
                t,
            )
        else:
            blended = occlusion_aware_blend(
                warp_a.image,
                warp_b.image,
                linear_fallback,
                warp_a.validity_mask,
                warp_b.validity_mask,
                t,
            )

        out_uint8 = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        diagnostics = {
            "flow_backend": self.backend,
            "flow_metrics": bi_flow.metrics,
            "occlusion_ratio": occlusion.occlusion_ratio if occlusion is not None else None,
        }
        result = InterpolationResult(
            frame=out_uint8,
            time=t,
            method=self.method_name,
            is_estimate=True,
            diagnostics=diagnostics,
        )
        return result, bi_flow, occlusion

    def interpolate(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        time: float = 0.5,
    ) -> np.ndarray:
        """Synthesize an intermediate RGB uint8 frame at ``time in [0, 1]``."""
        result, _flow, _occ = self.interpolate_detailed(frame_a, frame_b, time=time)
        return result.frame
