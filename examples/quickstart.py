"""Quickstart example demonstrating FrameMorph Python SDK usage."""

from __future__ import annotations

import numpy as np

from framemorph import FrameInterpolator, detect_hardware


def main() -> None:
    print("Hardware:", detect_hardware())

    frame_a = np.zeros((128, 128, 3), dtype=np.uint8)
    frame_b = np.zeros((128, 128, 3), dtype=np.uint8)
    frame_a[44:84, 30:70] = [235, 95, 65]
    frame_b[44:84, 54:94] = [235, 95, 65]

    interpolator = FrameInterpolator(method="optical_flow", device="auto")
    mid = interpolator.interpolate(frame_a, frame_b, time=0.5)
    print("Interpolated midpoint shape:", mid.shape, mid.dtype)


if __name__ == "__main__":
    main()
