# FrameMorph Benchmark Results

All benchmarks below were executed locally on Windows 11 (`Intel Core i7-12700H`, 16 GB RAM, `NVIDIA GeForce RTX 3060 Laptop GPU` 6 GB VRAM) using `framemorph==1.0.0`.

## Evaluation Protocol

- **Quality Metrics**: Computed in `RGB` color space on `0-255 uint8` images with `border_crop=0` pixels.
- **Synthetic Suite**: 30 controlled frame triplets across 10 motion/occlusion/scene-cut scenarios (`horizontal_translation`, `vertical_translation`, `diagonal_motion`, `rotating_objects`, `scaling_objects`, `multiple_moving_objects`, `partial_occlusion`, `scene_changes`, `camera_like_translation`, `fast_motion`).
- **Real Video Suite**: 20 held-out `(frame_t, frame_{t+1}, frame_{t+2})` triplets extracted from Apache-2.0 OpenCV sample videos (`vtest.avi` / `vtest_short.mp4` and `tree.avi`).
- **Timing Protocol**: Model loading time (`model_load_time_sec`) is measured separately from steady-state pair inference (`2` warmup iterations, `5` timed iterations).

## Quality Results

| Method | Source | Samples | PSNR (dB) | SSIM | MAE | Warping Error | Temporal Consistency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `duplicate` | synthetic | 30 | 22.2317 | 0.8282 | 6.9584 | 4.4343 | 0.3679 |
| `linear` | synthetic | 30 | 25.3459 | 0.8741 | 4.7534 | 4.8262 | 0.9999 |
| `optical_flow` | synthetic | 30 | 28.1478 | 0.8565 | 4.3527 | 4.5259 | 0.6733 |
| `neural` (`rife_v4.25_lite`) | synthetic | 30 | 35.2621 | 0.9234 | 2.4865 | 3.1950 | 0.8154 |
| `duplicate` | real | 20 | 26.4218 | 0.9298 | 3.5432 | 1.9217 | 0.3679 |
| `linear` | real | 20 | 28.4013 | 0.9457 | 3.1699 | 2.3601 | 0.9997 |
| `optical_flow` | real | 20 | 29.4272 | 0.9457 | 2.9849 | 1.9392 | 0.9163 |
| `neural` (`rife_v4.25_lite`) | real | 20 | 29.5360 | 0.9468 | 2.8879 | 1.8986 | 0.7530 |

## Multi-Resolution Throughput (CPU vs CUDA)

| Method | Device | Resolution | Load Time (s) | Latency (ms) | Pair FPS | Peak RAM (MB) | Peak VRAM (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `duplicate` | `cpu` | 256x256 | 0.0000 | 0.013 | 78370.02 | 1235.22 | 0.00 |
| `linear` | `cpu` | 256x256 | 0.0000 | 0.376 | 2660.85 | 1235.23 | 0.00 |
| `optical_flow` | `cpu` | 256x256 | 0.0000 | 139.873 | 7.15 | 1242.80 | 0.00 |
| `neural` | `cpu` | 256x256 | 0.0496 | 95.020 | 10.52 | 1325.07 | 0.00 |
| `neural` | `cuda` | 256x256 | 0.1334 | 31.984 | 31.27 | 1262.38 | 55.61 |
| `optical_flow` | `cpu` | 480p (854x480) | 0.0000 | 1125.913 | 0.89 | 1268.29 | 0.00 |
| `neural` | `cpu` | 480p (854x480) | 0.0436 | 611.736 | 1.64 | 1567.76 | 0.00 |
| `neural` | `cuda` | 480p (854x480) | 0.1300 | 41.530 | 24.08 | 1514.77 | 260.61 |
| `optical_flow` | `cpu` | 720p (1280x720) | 0.0000 | 2551.822 | 0.39 | 1528.52 | 0.00 |
| `neural` | `cpu` | 720p (1280x720) | 0.0515 | 1343.487 | 0.74 | 1455.06 | 0.00 |
| `neural` | `cuda` | 720p (1280x720) | 0.1352 | 71.550 | 13.98 | 1425.30 | 529.33 |
| `optical_flow` | `cpu` | 1080p (1920x1080) | 0.0000 | 6277.971 | 0.16 | 1451.94 | 0.00 |
| `neural` | `cpu` | 1080p (1920x1080) | 0.0430 | 2933.229 | 0.34 | 1867.26 | 0.00 |
| `neural` | `cuda` | 1080p (1920x1080) | 0.1364 | 135.010 | 7.41 | 1343.18 | 1100.46 |

## End-to-End Video Conversion (`vtest_short.mp4`, 768x576, 10.11 FPS -> 60 FPS, 142 frames)

| Method | Device | Duration (s) | E2E FPS | Peak RAM (MB) | Peak VRAM (MB) |
| --- | --- | ---: | ---: | ---: | ---: |
| `duplicate` | `cpu` | 0.9199 | 154.37 | 1435.47 | 0.00 |
| `linear` | `cpu` | 2.2422 | 63.33 | 1437.68 | 0.00 |
| `optical_flow` | `cpu` | 117.4810 | 1.21 | 1465.04 | 0.00 |
| `neural` | `cuda` | 6.9282 | 20.50 | 1448.28 | 250.77 |
