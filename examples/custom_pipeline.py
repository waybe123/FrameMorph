"""Custom pipeline example: VFR inspection, cancellation token, and evaluation."""

from __future__ import annotations

import numpy as np

from framemorph import (
    CancellationToken,
    InterpolationConfig,
    OpticalFlowInterpolator,
    evaluate_interpolation,
)


def main() -> None:
    config = InterpolationConfig(
        method="optical_flow",
        flow_backend="farneback",
        occlusion_handling=True,
        scene_detection=True,
        validate_output=True,
    )
    print("Configured:", config.method, config.flow_backend)

    # Demonstrate pair interpolation + evaluation
    frame_a = np.zeros((128, 128, 3), dtype=np.uint8)
    frame_gt = np.zeros((128, 128, 3), dtype=np.uint8)
    frame_b = np.zeros((128, 128, 3), dtype=np.uint8)
    frame_a[40:80, 20:60] = [60, 180, 230]
    frame_gt[40:80, 32:72] = [60, 180, 230]
    frame_b[40:80, 44:84] = [60, 180, 230]

    interp = OpticalFlowInterpolator(backend="farneback", occlusion_handling=True)
    pred = interp.interpolate(frame_a, frame_b, time=0.5)
    metrics = evaluate_interpolation(
        pred,
        frame_a=frame_a,
        frame_b=frame_b,
        ground_truth=frame_gt,
        method="optical_flow",
    )
    print("PSNR (dB):", metrics.psnr_db, "SSIM:", metrics.ssim)

    token = CancellationToken()
    print("Cancellation token active:", token.is_cancelled)


if __name__ == "__main__":
    main()
