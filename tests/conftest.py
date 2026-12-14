"""Shared fixtures for FrameMorph tests (synthetic real-codec videos and frame pairs)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pytest


def _render_moving_scene_frame(
    idx: int, width: int, height: int, *, scene_cut_at: int | None = None
) -> np.ndarray:
    """Render a deterministic textured scene with moving shapes for real codec testing."""
    rng = np.random.default_rng(100 if (scene_cut_at is None or idx < scene_cut_at) else 999)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    if scene_cut_at is not None and idx >= scene_cut_at:
        bg = np.stack(
            [
                160.0 + 35.0 * np.sin(xs * 0.05),
                75.0 + 30.0 * np.cos(ys * 0.04),
                55.0 + 25.0 * np.sin((xs + ys) * 0.03),
            ],
            axis=-1,
        )
        img = np.clip(bg, 0, 255).astype(np.uint8)
        cv2.rectangle(
            img,
            (25 + (idx - scene_cut_at) * 6, 25),
            (90 + (idx - scene_cut_at) * 6, 95),
            (40, 220, 210),
            -1,
        )
        return img

    bg = np.stack(
        [
            45.0 + 30.0 * np.sin(xs * 0.04 + 0.3),
            80.0 + 35.0 * np.cos(ys * 0.03),
            120.0 + 30.0 * np.sin((xs + ys) * 0.025),
        ],
        axis=-1,
    )
    _ = rng
    img = np.clip(bg, 0, 255).astype(np.uint8)
    cx = int(round(36 + idx * 5))
    cy = int(round(height * 0.5 + 10.0 * np.sin(idx * 0.4)))
    cv2.circle(img, (cx, cy), min(width, height) // 7, (230, 95, 65), -1, cv2.LINE_AA)
    cv2.rectangle(img, (width - 55, 20), (width - 20, height - 20), (60, 200, 130), -1)
    return img


def write_test_video(
    path: Path,
    *,
    width: int = 160,
    height: int = 128,
    fps: int = 24,
    num_frames: int = 16,
    with_audio: bool = False,
    vfr: bool = False,
    scene_cut_at: int | None = None,
) -> Path:
    """Write a real encoded video file (optionally with AAC/Opus audio or VFR timestamps)."""
    ext = path.suffix.lower()
    vcodec = {
        ".mp4": "libx264",
        ".mov": "libx264",
        ".mkv": "libx264",
        ".avi": "mpeg4",
        ".webm": "libvpx-vp9",
    }[ext]
    acodec = {
        ".mp4": "aac",
        ".mov": "aac",
        ".mkv": "aac",
        ".avi": "libmp3lame",
        ".webm": "libopus",
    }[ext]

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        rate = 1000 if vfr else fps
        vstream = container.add_stream(vcodec, rate=rate)
        v_ctx = getattr(vstream, "cctx", vstream.codec_context)
        v_ctx.width = width
        v_ctx.height = height
        v_ctx.pix_fmt = "yuv420p"
        tb = Fraction(1, 1000) if vfr else Fraction(1, 90000)
        vstream.time_base = tb

        astream = None
        if with_audio:
            astream = container.add_stream(acodec, rate=44100)
            a_ctx = getattr(astream, "cctx", astream.codec_context)
            a_ctx.layout = "mono"

        pts_acc = 0
        for i in range(num_frames):
            rgb = _render_moving_scene_frame(i, width, height, scene_cut_at=scene_cut_at)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            if vfr:
                dt = int(round((1000.0 / fps) * (0.6 if i % 2 == 0 else 1.6)))
                frame.pts = pts_acc
                pts_acc += max(10, dt)
            else:
                frame.pts = int(round((i / fps) * 90000))
            frame.time_base = tb
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode(None):
            container.mux(pkt)

        if astream is not None:
            total_dur = (pts_acc / 1000.0) if vfr else (num_frames / fps)
            sr = 44100
            samples_per_chunk = 1024
            total_samples = max(samples_per_chunk, int(round(total_dur * sr)))
            t_arr = np.arange(total_samples, dtype=np.float32) / sr
            wave = (0.25 * np.sin(2.0 * np.pi * 440.0 * t_arr)).astype(np.float32)
            for start in range(0, total_samples, samples_per_chunk):
                chunk = wave[start : start + samples_per_chunk]
                if len(chunk) < samples_per_chunk:
                    chunk = np.pad(chunk, (0, samples_per_chunk - len(chunk)))
                aframe = av.AudioFrame.from_ndarray(chunk[None, :], format="fltp", layout="mono")
                aframe.sample_rate = sr
                aframe.pts = start
                aframe.time_base = Fraction(1, sr)
                for apkt in astream.encode(aframe):
                    container.mux(apkt)
            for apkt in astream.encode(None):
                container.mux(apkt)

    return path


@pytest.fixture()
def sample_mp4(tmp_path: Path) -> Path:
    """Create a 24 FPS MP4 test video with audio."""
    return write_test_video(tmp_path / "clip_24fps.mp4", fps=24, num_frames=14, with_audio=True)


@pytest.fixture()
def sample_vfr_mp4(tmp_path: Path) -> Path:
    """Create a variable-frame-rate MP4 test video."""
    return write_test_video(tmp_path / "clip_vfr.mp4", fps=24, num_frames=14, vfr=True)


@pytest.fixture()
def sample_scene_cut_mp4(tmp_path: Path) -> Path:
    """Create a 24 FPS MP4 video with a hard scene cut at frame 6."""
    return write_test_video(
        tmp_path / "clip_scenecut.mp4",
        fps=24,
        num_frames=12,
        scene_cut_at=6,
    )
