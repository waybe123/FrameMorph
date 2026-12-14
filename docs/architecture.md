# FrameMorph Architecture

FrameMorph is structured as a modular, streaming computer vision package with strict separation between video I/O, motion estimation, warping, interpolation backends, and quality evaluation.

## Layers

1. **Video I/O (`framemorph.video`)**:
   - `inspect_video`: Reads container metadata, audio stream descriptors, and per-frame packet timestamps via PyAV without loading video pixels into memory.
   - `VideoReader`: Sequential frame generator supporting variable-frame-rate (VFR) timestamps and configurable file-size/resolution limits.
   - `VideoWriter`: Incremental encoder writing constant-rate frames to MP4, MOV, MKV, AVI, and WEBM, with optional audio preservation or FFmpeg `atempo` time-stretching (`shell=False`).
   - `validate_video_output`: Re-decodes every generated output file to verify resolution, frame count, duration, monotonic timestamps, and audio synchronization.

2. **Motion & Warping (`framemorph.flow`)**:
   - `optical_flow`: Farneback dense flow, DIS dense flow, diagnostic Lucas-Kanade sparse flow, and optional RAFT backend. All vectors measure pixel displacement `(dx, dy)` in image coordinates.
   - `warping`: Coordinate grid generation, scratch NumPy bilinear sampling, backward warping, forward splatting, boundary handling (`zeros`, `border`, `reflect`), and explicit validity masks.
   - `occlusion`: Forward-backward cycle consistency error, motion boundary detection, and confidence-weighted blending with fallback reconstruction.

3. **Interpolators (`framemorph.interpolators`)**:
   - Classical baselines: `DuplicateInterpolator`, `LinearBlendInterpolator`.
   - Motion-compensated: `OpticalFlowInterpolator`.
   - Pretrained neural: `NeuralInterpolator` (MIT-licensed RIFE IFNet v4.25/v4.26 loaded via `safetensors`).
   - Trainable refinement: `ResidualRefinementNet` (`build_refinement_network`, `train_refinement_model`).

4. **Pipelines (`framemorph.pipeline`)**:
   - `SceneChangeDetector`: Histogram + pixel-difference cut detection to bypass invalid cross-cut interpolation.
   - `VideoConverter`: Arbitrary FPS conversion preserving source video duration.
   - `SlowMotionGenerator`: Duration-scaling slow-motion generation (`2x`, `4x`, custom factor).
   - `run_streaming_pipeline`: Bounded pair buffering, progress callbacks, thread-safe cancellation, and timeouts.

5. **Evaluation & Reporting (`framemorph.evaluation`)**:
   - Reference and consistency metrics (`PSNR`, `SSIM`, `MAE`, `MSE`, optional `LPIPS`, `warping_error`, `temporal_consistency`, `EPE`).
   - Controlled 10-category synthetic triplet suite + real high-FPS video triplet extractor.
   - Static PNG grids, error heatmaps, charts, JSON, CSV, and Markdown reports.
