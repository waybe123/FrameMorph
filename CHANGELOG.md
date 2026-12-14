# Changelog

All notable changes to FrameMorph will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-14

### Added
- Streaming PyAV video input/output engine supporting MP4, MOV, MKV, AVI, and WEBM with VFR timestamp extraction and bounded memory buffering.
- Classical interpolation baselines: nearest-frame duplication and linear blending.
- Optical flow engine supporting Farneback, DIS, diagnostic Lucas-Kanade sparse flow, and optional RAFT backend, plus forward-backward consistency metrics.
- Motion-based image warping: coordinate grid generation, bilinear sampling, backward warping, forward splatting, boundary handling, and validity masks.
- Bidirectional motion-compensated interpolation with arbitrary `t in [0, 1]`, occlusion/disocclusion analysis, confidence-weighted blending, and fallback reconstruction.
- Neural interpolation backend integrating MIT-licensed RIFE IFNet (v4.25 / v4.25-lite / v4.26 via `safetensors`) with CPU/CUDA execution, automatic resolution padding, optional mixed precision, and optional ONNX Runtime execution.
- Lightweight trainable U-Net / residual refinement network (`ResidualRefinementNet`) with L1, Charbonnier, and optional SSIM losses.
- Frame rate conversion (24->48, 25->50, 30->60, 30->120, arbitrary target FPS) and slow-motion generation (2x, 4x, custom factor) with audio handling.
- Histogram and frame-difference scene boundary detection with interpolation bypass.
- Hardware-aware execution (CPU/GPU/RAM/VRAM detection, batch size control, resolution limits, automatic CPU fallback, model unloading).
- Post-encoding video output verification via re-decoding.
- Evaluation metrics (PSNR, SSIM, MAE, MSE, optional LPIPS, warping error, temporal consistency, EPE), synthetic + real high-FPS benchmark suite, and static PNG/JSON/CSV/Markdown report generation.
- Public Python SDK and `framemorph` CLI (`inspect`, `interpolate`, `convert`, `slowmo`, `evaluate`, `batch`, `benchmark`, `--version`).
