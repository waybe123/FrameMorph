"""Tests for baselines, bidirectional interpolation, boundary behavior, and occlusion masks."""

from __future__ import annotations

import numpy as np

from framemorph import (
    DuplicateInterpolator,
    FrameInterpolator,
    LinearBlendInterpolator,
    OpticalFlowInterpolator,
)
from framemorph.evaluation.dataset import generate_synthetic_triplet_suite
from framemorph.evaluation.metrics import compute_psnr
from framemorph.flow.occlusion import analyze_occlusions


def test_boundary_conditions_all_classical_interpolators() -> None:
    rng = np.random.default_rng(7)
    a = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    b = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)

    for interp in (DuplicateInterpolator(), LinearBlendInterpolator(), OpticalFlowInterpolator()):
        out0 = interp.interpolate(a, b, time=0.0)
        out1 = interp.interpolate(a, b, time=1.0)
        assert np.array_equal(out0, a)
        assert np.array_equal(out1, b)


def test_optical_flow_outperforms_linear_on_translating_object() -> None:
    triplets = [
        s
        for s in generate_synthetic_triplet_suite(variants_per_category=1, width=160, height=160)
        if s.category == "horizontal_translation"
    ]
    sample = triplets[0]
    linear = LinearBlendInterpolator()
    flow_interp = OpticalFlowInterpolator(occlusion_handling=True)

    pred_lin = linear.interpolate(sample.frame_a, sample.frame_b, time=0.5)
    pred_flow = flow_interp.interpolate(sample.frame_a, sample.frame_b, time=0.5)

    psnr_lin = compute_psnr(pred_lin, sample.frame_mid_gt)
    psnr_flow = compute_psnr(pred_flow, sample.frame_mid_gt)
    assert psnr_flow > psnr_lin + 2.0


def test_occlusion_analysis_detects_inconsistent_regions() -> None:
    h, w = 64, 64
    flow_fwd = np.zeros((h, w, 2), dtype=np.float32)
    flow_bwd = np.zeros((h, w, 2), dtype=np.float32)
    # Create deliberately conflicting region in center
    flow_fwd[20:40, 20:40, 0] = 8.0
    flow_bwd[20:40, 20:40, 0] = 8.0  # same sign -> cycle error = 16 px!

    occ = analyze_occlusions(flow_fwd, flow_bwd, fb_threshold=1.5)
    assert occ.occlusion_ratio > 0.05
    assert bool(np.all(occ.occlusion_mask_a[22:35, 22:35])) is True
    assert float(np.mean(occ.confidence_a[22:35, 22:35])) < float(
        np.mean(occ.confidence_a[0:10, 0:10])
    )


def test_frame_interpolator_facade() -> None:
    interp = FrameInterpolator(method="linear", device="cpu")
    a = np.zeros((32, 32, 3), dtype=np.uint8)
    b = np.full((32, 32, 3), 200, dtype=np.uint8)
    mid = interp.interpolate(a, b, time=0.25)
    assert mid.dtype == np.uint8
    assert np.allclose(mid, 50, atol=1)
