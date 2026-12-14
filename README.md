<p align="center">
  <img src="docs/assets/framemorph_logo.svg" alt="FrameMorph Logo" width="640"/>
</p>

<h1 align="center">FrameMorph</h1>

<p align="center">
  A video frame interpolation toolkit featuring bidirectional optical flow, neural motion interpolation, frame rate conversion, and reproducible temporal quality benchmarks.
</p>

---

## Overview

**FrameMorph** (`framemorph`) is a standalone, memory-bounded Python library and CLI for computer vision frame interpolation, frame rate conversion, slow-motion generation, and temporal quality evaluation.

### Key Capabilities

- **Streaming Video I/O (`PyAV`)**: Supports `MP4`, `MOV`, `MKV`, `AVI`, and `WEBM` with resolution, duration, FPS, codec, audio stream metadata, and variable-frame-rate (VFR) per-frame timestamp extraction without loading entire videos into RAM.
- **Classical Interpolation Baselines**: Nearest-frame duplication (`duplicate`) and linear temporal blending (`linear`) for reference comparisons.
- **Optical Flow & Motion-Based Warping**: Farneback dense flow, DIS optical flow (when supported by OpenCV), diagnostic Lucas-Kanade sparse tracking, optional RAFT flow, scratch NumPy bilinear sampling, backward warping, forward splatting, and validity masks.
- **Occlusion-Aware Bidirectional Interpolation**: Arbitrary `t in [0, 1]` synthesis using forward-backward flow consistency checks, motion boundary weighting, and fallback reconstruction.
- **Neural Interpolation Backend**: Integrates pretrained MIT-licensed **RIFE IFNet** (`rife_v4.25_lite`, `rife_v4.25`, `rife_v4.26` via `safetensors`, never `pickle` and never bundled inside the wheel), supporting CPU, CUDA, automatic 64-pixel padding/unpadding, FP16 mixed precision, controlled CPU fallback, and optional ONNX Runtime execution.
- **Lightweight Trainable Refinement Network**: `ResidualRefinementNet` U-Net with L1, Charbonnier, and differentiable SSIM losses for paired frame triplet refinement.
- **Frame Rate Conversion & Slow Motion**: Distinct pipelines for duration-preserving FPS conversion (`24->48`, `25->50`, `30->60`, `30->120`, arbitrary FPS) and duration-scaling slow motion (`2x`, `4x`, custom factor) with scene-change bypass and post-encode re-decode verification.

---

## Architecture

```mermaid
flowchart LR
    A["Input Video (MP4/MOV/MKV/AVI/WEBM)"] --> B["VideoReader (PyAV, VFR Timestamps)"]
    B --> C["SceneChangeDetector (Histogram + Pixel Diff)"]
    C -->|Cut Detected| D["Duplicate Fallback"]
    C -->|Continuous| E{"Interpolator"}
    E -->|Baseline| F["Duplicate / Linear Blend"]
    E -->|Optical Flow| G["Bidirectional Flow + Forward Splat + Backward Warp + Occlusion Fusion"]
    E -->|Neural| H["RIFE IFNet (safetensors, CPU/CUDA FP16)"]
    D --> I["VideoWriter (PyAV + Optional Audio)"]
    F --> I
    G --> I
    H --> I
    I --> J["validate_video_output (Re-decode Check)"]
```

---

## Installation

Core CPU engine (no PyTorch required):

```bash
pip install framemorph
```

With neural interpolation (`torch` + `safetensors`):

```bash
pip install "framemorph[neural]"
```

Directly from GitHub (`v1.0.0`):

```bash
pip install "git+https://github.com/waybe123/FrameMorph.git@v1.0.0"
# With neural dependencies:
pip install "framemorph[neural] @ git+https://github.com/waybe123/FrameMorph.git@v1.0.0"
```

---

## Quick Start

### Python SDK

```python
from framemorph import FrameInterpolator

interpolator = FrameInterpolator(
    method="optical_flow",
    device="auto",
)

# Synthesize intermediate estimate at t=0.5 between two RGB uint8 frames
mid_frame = interpolator.interpolate(frame_a, frame_b, time=0.5)

# Convert a video to 60 FPS while preserving duration and validating output
result = interpolator.convert_video(
    input_path="input.mp4",
    output_path="output_60fps.mp4",
    target_fps=60,
)
print(result.stats.output_fps, result.stats.validation.valid)
```

For neural interpolation (MIT-licensed pretrained RIFE weights downloaded on demand to `~/.cache/framemorph/models/`):

```python
from framemorph import FrameInterpolator, SlowMotionGenerator, InterpolationConfig

neural = FrameInterpolator(method="neural", device="auto")
mid = neural.interpolate(frame_a, frame_b, time=0.5)
neural.unload()

slowmo = SlowMotionGenerator(InterpolationConfig(method="neural", device="auto"))
slow_res = slowmo.generate("input.mp4", "slow_2x.mp4", slowdown_factor=2.0, audio_policy="remove")
```

### CLI Examples

```bash
framemorph --version
framemorph inspect input.mp4
framemorph interpolate frame_a.png frame_b.png mid.png --time 0.5 --method optical_flow
framemorph convert input.mp4 output_60fps.mp4 --fps 60 --method neural
framemorph slowmo input.mp4 output_2x.mp4 --factor 2.0 --method optical_flow --audio remove
framemorph evaluate pred.png --frame-a a.png --frame-b b.png --gt gt.png
framemorph batch ./inputs ./outputs --fps 60 --method optical_flow
framemorph benchmark --output-dir benchmark_results --resolutions 256x256,480p,720p
```

---

## Optical Flow, Warping & Occlusion Design

1. **Pixel Displacement Units**: Flow vectors represent image-space pixel displacement `(dx, dy)` between two frames, not physical scene velocity.
2. **Coordinate Separation**: Forward flow `F_{0->1}` (source to target) is never passed directly to `backward_warp`. FrameMorph projects target-anchored flows `F_{t->0}` and `F_{t->1}` onto the intermediate grid using bilinear `forward_splat` with symmetric fallback in splat holes, then backward-warps both boundary frames.
3. **Occlusion Handling**: Forward-backward cycle error `||F_{0->1}(x) + F_{1->0}(x + F_{0->1}(x))||_2` and spatial flow gradients identify occluded pixels and motion boundaries. Confidence-weighted blending prefers the visible boundary view and falls back to linear blending where both views are unreliable. Intermediate and disoccluded regions are estimates rather than exact reconstructions of unseen content.

---

## Real Interpolation Visual Examples

Generated on a held-out triplet from the Apache-2.0 OpenCV `vtest.avi` sequence (`768x576`):

![Real Video Interpolation Comparison](docs/assets/real_interpolation_comparison.png)

![Absolute Pixel Error Heatmaps](docs/assets/real_error_heatmaps.png)

---

## Benchmarks

Evaluated on Windows 11 (`Intel Core i7-12700H`, 16 GB RAM, `NVIDIA GeForce RTX 3060 Laptop GPU` 6 GB VRAM) using RGB `0-255 uint8` frames (`border_crop=0` px).

### Quality Comparison (30 Controlled Synthetic Triplets + 20 Real Video Triplets)

| Method | Source | Samples | PSNR (dB) | SSIM | MAE | Warping Error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `duplicate` | synthetic | 30 | 22.2317 | 0.8282 | 6.9584 | 4.4343 |
| `linear` | synthetic | 30 | 25.3459 | 0.8741 | 4.7534 | 4.8262 |
| `optical_flow` | synthetic | 30 | 28.1478 | 0.8565 | 4.3527 | 4.5259 |
| `neural` (`rife_v4.25_lite`, pretrained) | synthetic | 30 | 35.2621 | 0.9234 | 2.4865 | 3.1950 |
| `duplicate` | real (`vtest.avi` + `tree.avi`) | 20 | 26.4218 | 0.9298 | 3.5432 | 1.9217 |
| `linear` | real (`vtest.avi` + `tree.avi`) | 20 | 28.4013 | 0.9457 | 3.1699 | 2.3601 |
| `optical_flow` | real (`vtest.avi` + `tree.avi`) | 20 | 29.4272 | 0.9457 | 2.9849 | 1.9392 |
| `neural` (`rife_v4.25_lite`, pretrained) | real (`vtest.avi` + `tree.avi`) | 20 | 29.5360 | 0.9468 | 2.8879 | 1.8986 |

![Quality Comparison Chart](docs/assets/quality_comparison.png)

### CPU vs CUDA Steady-State Performance

Model loading time is measured separately (`0.04–0.05s` CPU, `0.13–0.14s` CUDA) from steady-state pair inference:

| Method | Device | 256x256 FPS | 480p FPS | 720p FPS | 1080p FPS | 1080p Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `optical_flow` (Farneback + NumPy) | `cpu` | 7.15 | 0.89 | 0.39 | 0.16 | 0.0 MB |
| `neural` (`rife_v4.25_lite`) | `cpu` | 10.52 | 1.64 | 0.74 | 0.34 | 0.0 MB |
| `neural` (`rife_v4.25_lite`, FP16) | `cuda` | 31.27 | 24.08 | 13.98 | 7.41 | 1100.46 MB |

![Performance Comparison Chart](docs/assets/performance_comparison.png)

### End-to-End Video Conversion (`vtest_short.mp4`, 768x576, 10.11 FPS -> 60 FPS, 142 frames)

- `duplicate (cpu)`: `0.92 s` (`154.37` E2E FPS)
- `linear (cpu)`: `2.24 s` (`63.33` E2E FPS)
- `optical_flow (cpu)`: `117.48 s` (`1.21` E2E FPS)
- `neural (cuda)`: `6.93 s` (`20.50` E2E FPS, `250.77 MB` peak VRAM)

Full tables and raw reports are available in [docs/benchmarks.md](docs/benchmarks.md).

---

## Known Limitations & Roadmap

- **Non-real-time HD execution**: Neither CPU optical flow nor RIFE v4.25-lite at 720p/1080p runs at real-time 30/60 FPS on this laptop GPU (`13.98` pair FPS at 720p, `7.41` pair FPS at 1080p).
- **Occlusion uncertainty**: Disoccluded areas hidden in both input frames cannot be deterministically recovered; FrameMorph uses confidence-weighted blending and linear fallback.
- **Audio time-stretching**: Slow-motion `audio_policy="stretch"` requires an external `ffmpeg` binary on `PATH` for `atempo` filtering; if unavailable, FrameMorph warns and removes audio to avoid A/V desync.
- **Large-scale refinement training & RAFT benchmarks**: The lightweight `ResidualRefinementNet` is verified via small-scale triplet training tests; large-dataset training (e.g., Vimeo-90K) and optional RAFT backend benchmarks are left for future releases.
- **Platform verification**: Tested on Windows 11 x64 (`Python 3.12.9`); Linux/macOS and Python `3.10`/`3.11` are targeted via standard cross-platform APIs and GitHub Actions CI.

---

## Attribution & License

- FrameMorph source code is licensed under the [MIT License](LICENSE).
- Pretrained neural interpolation weights (`rife_v4.25_lite`, `rife_v4.25`, `rife_v4.26`) are from [hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE) (MIT License) via `Comfy-Org/Frame-Interpolation` (`safetensors` packaging) and are downloaded on demand rather than redistributed inside the Python wheel.
- Benchmark sample clips `vtest.avi` and `tree.avi` are from [OpenCV `samples/data`](https://github.com/opencv/opencv) (Apache-2.0 License).
