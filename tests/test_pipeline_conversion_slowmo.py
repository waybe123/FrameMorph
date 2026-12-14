"""Tests for FPS conversion, slow-motion, scene cuts, audio sync, cancellation, and overwrite safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from framemorph import (
    CancellationToken,
    InterpolationConfig,
    SlowMotionGenerator,
    VideoConverter,
    inspect_video,
)
from framemorph.exceptions import PipelineCancelledError, VideoEncodeError
from framemorph.pipeline.scene import SceneChangeDetector
from tests.conftest import write_test_video


@pytest.mark.parametrize("src_fps,target_fps", [(24, 48), (25, 50), (30, 60), (30, 120)])
def test_standard_fps_conversions_preserve_duration(
    tmp_path: Path, src_fps: int, target_fps: int
) -> None:
    in_vid = write_test_video(
        tmp_path / f"in_{src_fps}.mp4", width=128, height=96, fps=src_fps, num_frames=10
    )
    out_vid = tmp_path / f"out_{target_fps}.mp4"
    cfg = InterpolationConfig(method="optical_flow", device="cpu", validate_output=True)
    res = VideoConverter(config=cfg).convert(
        in_vid, out_vid, target_fps=target_fps, audio_policy="remove"
    )
    assert res.stats.validation is not None
    assert res.stats.validation.valid is True
    assert abs(res.stats.output_fps - target_fps) / target_fps < 0.08
    assert abs(res.stats.output_duration_sec - res.stats.input_duration_sec) < 0.2


def test_vfr_conversion_and_audio_preservation(
    sample_vfr_mp4: Path, sample_mp4: Path, tmp_path: Path
) -> None:
    vfr_out = tmp_path / "vfr_48fps.mp4"
    cfg = InterpolationConfig(method="linear", device="cpu", validate_output=True)
    res_vfr = VideoConverter(config=cfg).convert(
        sample_vfr_mp4, vfr_out, target_fps=48, audio_policy="remove"
    )
    assert res_vfr.stats.validation is not None and res_vfr.stats.validation.valid

    audio_out = tmp_path / "with_audio_48fps.mp4"
    res_audio = VideoConverter(config=cfg).convert(
        sample_mp4, audio_out, target_fps=48, audio_policy="preserve"
    )
    assert res_audio.stats.audio_included is True
    assert res_audio.stats.validation is not None
    assert res_audio.stats.validation.has_audio is True


def test_slow_motion_duration_and_audio_warning(sample_mp4: Path, tmp_path: Path) -> None:
    in_meta = inspect_video(sample_mp4)
    out_2x = tmp_path / "slowmo_2x.mp4"
    cfg = InterpolationConfig(method="linear", device="cpu", validate_output=True)
    gen = SlowMotionGenerator(config=cfg)
    res = gen.generate(sample_mp4, out_2x, slowdown_factor=2.0, audio_policy="remove")
    assert res.stats.output_duration_sec >= in_meta.duration * 1.75
    assert res.stats.validation is not None and res.stats.validation.valid

    out_preserve_warn = tmp_path / "slowmo_preserve_warn.mp4"
    res_warn = gen.generate(
        sample_mp4, out_preserve_warn, slowdown_factor=2.0, audio_policy="preserve"
    )
    assert len(res_warn.stats.warnings) >= 1


def test_scene_change_detection_and_pipeline_bypass(
    sample_scene_cut_mp4: Path, tmp_path: Path
) -> None:
    detector = SceneChangeDetector(threshold=0.25, metric="combined")
    from framemorph.video import VideoReader

    frames = [f.image for f in VideoReader(sample_scene_cut_mp4).iter_frames()]
    assert detector.detect(frames[0], frames[1]).is_scene_change is False
    assert detector.detect(frames[5], frames[6]).is_scene_change is True

    out_cut = tmp_path / "cut_48fps.mp4"
    cfg = InterpolationConfig(method="linear", scene_detection=True, scene_threshold=0.25)
    res = VideoConverter(config=cfg).convert(
        sample_scene_cut_mp4, out_cut, target_fps=48, audio_policy="remove"
    )
    assert res.stats.scene_cuts_bypassed >= 1


def test_cancellation_and_no_input_overwrite(sample_mp4: Path, tmp_path: Path) -> None:
    cfg = InterpolationConfig(method="linear")
    conv = VideoConverter(config=cfg)
    with pytest.raises(VideoEncodeError):
        conv.convert(sample_mp4, sample_mp4, target_fps=48)

    token = CancellationToken()
    token.cancel()
    with pytest.raises(PipelineCancelledError):
        conv.convert(sample_mp4, tmp_path / "cancelled.mp4", target_fps=48, cancel_token=token)
