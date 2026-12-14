"""Integration tests for all FrameMorph CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from tests.conftest import write_test_video

from framemorph.cli import main


def test_cli_inspect_interpolate_convert_slowmo_evaluate_batch_benchmark(
    sample_mp4: Path, tmp_path: Path, capsys
) -> None:
    # inspect
    assert main(["inspect", str(sample_mp4)]) == 0
    insp_out = json.loads(capsys.readouterr().out)
    assert insp_out["width"] == 160
    assert insp_out["height"] == 128

    # interpolate
    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    img_out = tmp_path / "mid.png"
    Image.new("RGB", (64, 64), (20, 40, 60)).save(img_a)
    Image.new("RGB", (64, 64), (120, 140, 160)).save(img_b)
    assert main(["interpolate", str(img_a), str(img_b), str(img_out), "--method", "linear"]) == 0
    _ = capsys.readouterr()
    assert img_out.exists()

    # evaluate
    assert (
        main(
            [
                "evaluate",
                str(img_out),
                "--frame-a",
                str(img_a),
                "--frame-b",
                str(img_b),
                "--gt",
                str(img_out),
                "--method",
                "linear",
            ]
        )
        == 0
    )
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out["ssim"] == 1.0

    # convert
    conv_out = tmp_path / "conv_48.mp4"
    assert (
        main(
            [
                "convert",
                str(sample_mp4),
                str(conv_out),
                "--fps",
                "48",
                "--method",
                "linear",
                "--audio",
                "remove",
            ]
        )
        == 0
    )
    conv_json = json.loads(capsys.readouterr().out)
    assert conv_json["validation"]["valid"] is True

    # slowmo
    slow_out = tmp_path / "slow_2x.mp4"
    assert (
        main(
            [
                "slowmo",
                str(sample_mp4),
                str(slow_out),
                "--factor",
                "2.0",
                "--method",
                "linear",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert slow_out.exists()

    # batch
    in_dir = tmp_path / "batch_in"
    out_dir = tmp_path / "batch_out"
    write_test_video(in_dir / "b1.mp4", width=96, height=96, fps=24, num_frames=8)
    assert main(["batch", str(in_dir), str(out_dir), "--fps", "48", "--method", "duplicate"]) == 0
    batch_json = json.loads(capsys.readouterr().out)
    assert len(batch_json) == 1

    # benchmark
    bench_dir = tmp_path / "cli_bench"
    assert (
        main(
            [
                "benchmark",
                "--output-dir",
                str(bench_dir),
                "--methods",
                "duplicate,linear",
                "--resolutions",
                "256x256",
                "--no-download",
            ]
        )
        == 0
    )
    bench_json = json.loads(capsys.readouterr().out)
    assert Path(bench_json["artifacts"]["markdown"]).exists()
