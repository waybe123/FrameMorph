"""Optical flow estimation, image warping, and occlusion analysis."""

from framemorph.flow.occlusion import (
    OcclusionAnalysis,
    analyze_occlusions,
    compute_fb_consistency_error,
    compute_motion_boundary_mask,
    occlusion_aware_blend,
)
from framemorph.flow.optical_flow import (
    BidirectionalFlowResult,
    FlowMetrics,
    SparseFlowDiagnostics,
    compute_bidirectional_flow,
    compute_flow_metrics,
    compute_optical_flow,
    compute_sparse_flow_diagnostics,
)
from framemorph.flow.warping import (
    WarpResult,
    backward_warp,
    bilinear_sample,
    forward_splat,
    make_coordinate_grid,
)

__all__ = [
    "BidirectionalFlowResult",
    "FlowMetrics",
    "OcclusionAnalysis",
    "SparseFlowDiagnostics",
    "WarpResult",
    "analyze_occlusions",
    "backward_warp",
    "bilinear_sample",
    "compute_bidirectional_flow",
    "compute_fb_consistency_error",
    "compute_flow_metrics",
    "compute_motion_boundary_mask",
    "compute_optical_flow",
    "compute_sparse_flow_diagnostics",
    "forward_splat",
    "make_coordinate_grid",
    "occlusion_aware_blend",
]
