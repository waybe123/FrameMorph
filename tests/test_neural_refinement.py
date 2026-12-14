"""Tests for RIFE neural interpolation (CPU & CUDA), padding, and refinement network training."""

from __future__ import annotations

import numpy as np
import pytest

from framemorph.evaluation.dataset import generate_synthetic_triplet_suite
from framemorph.evaluation.metrics import compute_psnr
from framemorph.hardware import detect_hardware
from framemorph.interpolators.neural import NeuralInterpolator
from framemorph.interpolators.refinement import train_refinement_model


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rife_neural_inference_and_non64_padding(device: str) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    hw = detect_hardware()
    if device == "cuda" and not hw.cuda_available:
        pytest.skip("CUDA device not available")

    # Non-multiple-of-64 resolution (130x194) verifies padding & unpadding
    a = np.zeros((130, 194, 3), dtype=np.uint8)
    b = np.zeros((130, 194, 3), dtype=np.uint8)
    a[30:90, 40:100] = [230, 90, 60]
    b[30:90, 56:116] = [230, 90, 60]

    ni = NeuralInterpolator(
        model_name="rife_v4.25_lite", device=device, use_fp16=(device == "cuda")
    )
    try:
        assert np.array_equal(ni.interpolate(a, b, time=0.0), a)
        assert np.array_equal(ni.interpolate(a, b, time=1.0), b)
        mid = ni.interpolate(a, b, time=0.5)
        assert mid.shape == a.shape
        assert mid.dtype == np.uint8
        assert ni.model_load_time_sec >= 0.0

        # Check object centroid moved near midpoint (cols 48..108)
        gt = np.zeros_like(a)
        gt[30:90, 48:108] = [230, 90, 60]
        assert compute_psnr(mid, gt) > 22.0
    finally:
        ni.unload()


def test_refinement_network_training_on_triplets() -> None:
    pytest.importorskip("torch")
    triplets = [
        (s.frame_a, s.frame_mid_gt, s.frame_b)
        for s in generate_synthetic_triplet_suite(variants_per_category=1, width=64, height=64)[:3]
    ]
    model, report = train_refinement_model(
        triplets,
        epochs=4,
        lr=2e-3,
        loss_type="combined",
        device="cpu",
    )
    assert report.epochs == 4
    assert report.num_triplets == 3
    assert report.final_loss <= report.initial_loss
    assert model is not None
