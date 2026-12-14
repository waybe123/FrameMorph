"""Neural frame interpolation backend integrating MIT-licensed RIFE IFNet via safetensors.

Pretrained weights are downloaded on demand to the user cache and are never
bundled inside the Python wheel. FrameMorph does not claim these pretrained
RIFE weights as trained from scratch.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from framemorph.exceptions import ModelLoadError, SecurityLimitError
from framemorph.hardware import release_memory, resolve_device
from framemorph.interpolators.base import BaseInterpolator, validate_frame_pair

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PretrainedModelSpec:
    """Metadata and safe download location for a supported RIFE checkpoint."""

    name: str
    filename: str
    url: str
    license_name: str
    upstream: str
    block_channels: tuple[int, int, int, int, int]
    description: str


PRETRAINED_RIFE_MODELS: dict[str, PretrainedModelSpec] = {
    "rife_v4.25_lite": PretrainedModelSpec(
        name="rife_v4.25_lite",
        filename="rife_v4.25_lite.safetensors",
        url="https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/main/frame_interpolation/rife_v4.25_lite.safetensors",
        license_name="MIT",
        upstream="hzwer/Practical-RIFE (repackaged as safetensors by Comfy-Org)",
        block_channels=(192, 128, 96, 64, 24),
        description="Lightweight 5-scale RIFE v4.25 IFNet model (~20 MB).",
    ),
    "rife_v4.25": PretrainedModelSpec(
        name="rife_v4.25",
        filename="rife_v4.25.safetensors",
        url="https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/main/frame_interpolation/rife_v4.25.safetensors",
        license_name="MIT",
        upstream="hzwer/Practical-RIFE (repackaged as safetensors by Comfy-Org)",
        block_channels=(192, 128, 96, 64, 32),
        description="Standard 5-scale RIFE v4.25 IFNet model.",
    ),
    "rife_v4.26": PretrainedModelSpec(
        name="rife_v4.26",
        filename="rife_v4.26.safetensors",
        url="https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/main/frame_interpolation/rife_v4.26.safetensors",
        license_name="MIT",
        upstream="hzwer/Practical-RIFE (repackaged as safetensors by Comfy-Org)",
        block_channels=(192, 128, 96, 64, 32),
        description="Standard 5-scale RIFE v4.26 IFNet model.",
    ),
}


def get_model_cache_dir() -> Path:
    """Return local cache directory for downloaded safetensors weights."""
    env_dir = os.environ.get("FRAMEMORPH_CACHE_DIR")
    base = Path(env_dir) if env_dir else Path.home() / ".cache" / "framemorph" / "models"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_rife_weights(
    model_name: str = "rife_v4.25_lite",
    *,
    weights_path: str | Path | None = None,
    allow_download: bool = True,
) -> tuple[Path, PretrainedModelSpec]:
    """Resolve local safetensors weights path, downloading if permitted and absent."""
    if model_name not in PRETRAINED_RIFE_MODELS:
        raise ModelLoadError(
            f"Unknown neural model '{model_name}'. Available: {sorted(PRETRAINED_RIFE_MODELS)}."
        )
    spec = PRETRAINED_RIFE_MODELS[model_name]

    if weights_path is not None:
        explicit = Path(weights_path)
        if not explicit.exists():
            raise ModelLoadError(f"Specified weights file not found: '{explicit}'.")
        if explicit.suffix.lower() != ".safetensors":
            raise ModelLoadError(
                f"Unsafe or unsupported checkpoint format '{explicit.suffix}'. Only .safetensors is allowed."
            )
        return explicit, spec

    target = get_model_cache_dir() / spec.filename
    if target.exists() and target.stat().st_size > 1024:
        return target, spec

    if not allow_download:
        raise ModelLoadError(
            f"Pretrained weights '{spec.filename}' not found in '{target}' and allow_download=False."
        )

    logger.info(
        "Downloading pretrained MIT-licensed RIFE weights '%s' from %s", spec.name, spec.url
    )
    try:
        req = urllib.request.Request(
            spec.url,
            headers={"User-Agent": "FrameMorph/1.0 (https://github.com/waybe123/FrameMorph)"},
        )
        with (
            urllib.request.urlopen(req, timeout=120) as resp,
            tempfile.NamedTemporaryFile(
                dir=target.parent,
                prefix=f"{spec.name}_",
                suffix=".tmp",
                delete=False,
            ) as tmp,
        ):
            tmp_path = Path(tmp.name)
            while True:
                chunk = resp.read(1024 * 512)
                if not chunk:
                    break
                tmp.write(chunk)
        tmp_path.replace(target)
        logger.info("Cached RIFE weights at '%s' (sha256=%s)", target, _sha256_file(target)[:16])
        return target, spec
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to download RIFE weights '{spec.filename}': {exc}. "
            "Provide local safetensors weights via weights_path or check network access."
        ) from exc


def _build_ifnet_module(block_channels: tuple[int, int, int, int, int]):
    """Construct the 5-scale RIFE v4.25/v4.26 IFNet PyTorch module."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def warp_tensor(ten_input: torch.Tensor, ten_flow: torch.Tensor) -> torch.Tensor:
        b, _c, h, w = ten_flow.shape
        device = ten_flow.device
        dtype = ten_flow.dtype
        hor = (
            torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
            .view(1, 1, 1, w)
            .expand(b, -1, h, -1)
        )
        ver = (
            torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
            .view(1, 1, h, 1)
            .expand(b, -1, -1, w)
        )
        grid_base = torch.cat([hor, ver], dim=1)
        norm_flow = torch.cat(
            [
                ten_flow[:, 0:1] / max((ten_input.shape[3] - 1.0) / 2.0, 1.0),
                ten_flow[:, 1:2] / max((ten_input.shape[2] - 1.0) / 2.0, 1.0),
            ],
            dim=1,
        )
        grid = (grid_base + norm_flow).permute(0, 2, 3, 1)
        return F.grid_sample(
            input=ten_input,
            grid=grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def conv_leaky(in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    class ResConv(nn.Module):
        def __init__(self, c: int) -> None:
            super().__init__()
            self.conv = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, bias=True)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
            self.relu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.relu(self.conv(x) * self.beta + x)

    class Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cnn0 = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
            self.cnn1 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1)
            self.cnn2 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1)
            self.cnn3 = nn.ConvTranspose2d(16, 4, kernel_size=4, stride=2, padding=1)
            self.relu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.relu(self.cnn0(x))
            x = self.relu(self.cnn1(x))
            x = self.relu(self.cnn2(x))
            return self.cnn3(x)

    class IFBlock(nn.Module):
        def __init__(self, in_planes: int, c: int) -> None:
            super().__init__()
            self.conv0 = nn.Sequential(
                conv_leaky(in_planes, c // 2, k=3, s=2, p=1),
                conv_leaky(c // 2, c, k=3, s=2, p=1),
            )
            self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
            self.lastconv = nn.Sequential(
                nn.ConvTranspose2d(c, 4 * 13, kernel_size=4, stride=2, padding=1),
                nn.PixelShuffle(2),
            )

        def forward(
            self,
            x: torch.Tensor,
            flow: torch.Tensor | None = None,
            scale: int = 1,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if scale != 1:
                x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                if scale != 1:
                    flow = F.interpolate(
                        flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False
                    ) * (1.0 / scale)
                x = torch.cat((x, flow), dim=1)
            feat = self.convblock(self.conv0(x))
            tmp = self.lastconv(feat)
            if scale != 1:
                tmp = F.interpolate(
                    tmp, scale_factor=float(scale), mode="bilinear", align_corners=False
                )
            out_flow = tmp[:, :4] * float(scale)
            out_mask = tmp[:, 4:5]
            out_feat = tmp[:, 5:]
            return out_flow, out_mask, out_feat

    class IFNetV4(nn.Module):
        def __init__(self, channels: tuple[int, int, int, int, int]) -> None:
            super().__init__()
            c0, c1, c2, c3, c4 = channels
            self.blocks = nn.ModuleList(
                [
                    IFBlock(7 + 8, c=c0),
                    IFBlock(8 + 4 + 8 + 8, c=c1),
                    IFBlock(8 + 4 + 8 + 8, c=c2),
                    IFBlock(8 + 4 + 8 + 8, c=c3),
                    IFBlock(8 + 4 + 8 + 8, c=c4),
                ]
            )
            self.encode = Head()

        def forward(
            self,
            img0: torch.Tensor,
            img1: torch.Tensor,
            timestep: float = 0.5,
            scale_list: tuple[int, ...] = (16, 8, 4, 2, 1),
        ) -> torch.Tensor:
            img0 = torch.clamp(img0, 0.0, 1.0)
            img1 = torch.clamp(img1, 0.0, 1.0)
            b, _c, h, w = img0.shape
            ph = ((h - 1) // 64 + 1) * 64
            pw = ((w - 1) // 64 + 1) * 64
            pad = (0, pw - w, 0, ph - h)
            if pad[1] > 0 or pad[3] > 0:
                img0 = F.pad(img0, pad, mode="replicate")
                img1 = F.pad(img1, pad, mode="replicate")

            t_plane = torch.full(
                (b, 1, img0.shape[2], img0.shape[3]),
                float(timestep),
                device=img0.device,
                dtype=img0.dtype,
            )

            f0 = self.encode(img0)
            f1 = self.encode(img1)

            flow: torch.Tensor | None = None
            mask: torch.Tensor | None = None
            feat: torch.Tensor | None = None
            warped0 = img0
            warped1 = img1

            for idx, block in enumerate(self.blocks):
                if flow is None:
                    flow, mask, feat = block(
                        torch.cat((img0, img1, f0, f1, t_plane), dim=1),
                        None,
                        scale=scale_list[idx],
                    )
                else:
                    wf0 = warp_tensor(f0, flow[:, :2])
                    wf1 = warp_tensor(f1, flow[:, 2:4])
                    fd, mask, feat = block(
                        torch.cat((warped0, warped1, wf0, wf1, t_plane, mask, feat), dim=1),
                        flow,
                        scale=scale_list[idx],
                    )
                    flow = flow + fd

                warped0 = warp_tensor(img0, flow[:, :2])
                warped1 = warp_tensor(img1, flow[:, 2:4])

            final_mask = torch.sigmoid(mask)
            merged = warped0 * final_mask + warped1 * (1.0 - final_mask)
            return torch.clamp(merged[:, :, :h, :w], 0.0, 1.0)

    return IFNetV4(block_channels)


class NeuralInterpolator(BaseInterpolator):
    """Neural frame interpolator backed by pretrained MIT-licensed RIFE IFNet weights.

    Supports CPU execution, CUDA execution with optional FP16 mixed precision,
    automatic padding/unpadding, resolution safety guards, automatic CPU fallback
    on CUDA OOM, and optional ONNX Runtime execution.
    """

    method_name = "neural"

    def __init__(
        self,
        *,
        model_name: str = "rife_v4.25_lite",
        device: str = "auto",
        use_fp16: bool = True,
        auto_cpu_fallback: bool = True,
        weights_path: str | Path | None = None,
        onnx_path: str | Path | None = None,
        allow_download: bool = True,
        max_width: int = 3840,
        max_height: int = 2160,
    ) -> None:
        self.model_name = model_name
        self.requested_device = device
        self.device = resolve_device(device)
        self.use_fp16 = use_fp16
        self.auto_cpu_fallback = auto_cpu_fallback
        self.weights_path = weights_path
        self.onnx_path = Path(onnx_path) if onnx_path is not None else None
        self.allow_download = allow_download
        self.max_width = max_width
        self.max_height = max_height

        self._model: Any = None
        self._onnx_session: Any = None
        self._spec: PretrainedModelSpec | None = None
        self.model_load_time_sec: float = 0.0
        self.pretrained_provenance: str = "hzwer/Practical-RIFE (MIT License)"

    def load(self) -> None:
        """Load the neural model weights onto the resolved compute device."""
        if self._model is not None or self._onnx_session is not None:
            return
        t0 = time.perf_counter()

        if self.onnx_path is not None:
            self._load_onnx(self.onnx_path)
            self.model_load_time_sec = round(time.perf_counter() - t0, 4)
            return

        try:
            import torch
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ModelLoadError(
                "Neural interpolation requires PyTorch and safetensors: pip install framemorph[neural]"
            ) from exc

        resolved_path, spec = ensure_rife_weights(
            self.model_name,
            weights_path=self.weights_path,
            allow_download=self.allow_download,
        )
        state_dict = load_file(str(resolved_path), device="cpu")

        # Auto-detect block 4 channel count from loaded weights to prevent mismatch
        b4_key = "blocks.4.conv0.1.0.bias"
        channels = list(spec.block_channels)
        if b4_key in state_dict:
            channels[4] = int(state_dict[b4_key].shape[0])

        model = _build_ifnet_module(tuple(channels))  # type: ignore[arg-type]
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise ModelLoadError(
                f"Checkpoint '{resolved_path.name}' mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
        model.eval()
        target_dev = torch.device(self.device)
        model = model.to(target_dev)
        self._model = model
        self._spec = spec
        self.pretrained_provenance = f"{spec.upstream} ({spec.license_name} License)"
        self.model_load_time_sec = round(time.perf_counter() - t0, 4)

    def _load_onnx(self, onnx_path: Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ModelLoadError(
                "ONNX Runtime inference requires onnxruntime: pip install framemorph[onnx]"
            ) from exc
        if not onnx_path.exists():
            raise ModelLoadError(f"ONNX model file not found: '{onnx_path}'.")
        providers = ["CPUExecutionProvider"]
        if self.device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._onnx_session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.pretrained_provenance = f"ONNX Runtime ({onnx_path.name})"

    def unload(self) -> None:
        """Unload model weights from memory and release CUDA cache."""
        self._model = None
        self._onnx_session = None
        release_memory(clear_cuda=True)

    def _check_resolution(self, height: int, width: int) -> None:
        if width > self.max_width or height > self.max_height:
            raise SecurityLimitError(
                f"Frame resolution {width}x{height} exceeds configured limit {self.max_width}x{self.max_height}."
            )

    def interpolate(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        time: float = 0.5,
    ) -> np.ndarray:
        """Synthesize an intermediate RGB uint8 frame using the neural backend."""
        a, b, t = validate_frame_pair(frame_a, frame_b, time)
        self._check_resolution(a.shape[0], a.shape[1])
        if t <= 1e-6:
            return a.copy()
        if t >= 1.0 - 1e-6:
            return b.copy()

        self.load()
        if self._onnx_session is not None:
            return self._infer_onnx(a, b, t)

        return self._infer_torch_batch([(a, b)], [t])[0]

    def interpolate_batch(
        self,
        pairs: list[tuple[np.ndarray, np.ndarray]],
        times: list[float],
    ) -> list[np.ndarray]:
        """Run batched neural interpolation across multiple same-resolution pairs."""
        if not pairs:
            return []
        if len(pairs) != len(times):
            raise ValueError("pairs and times must have the same length.")

        validated: list[tuple[np.ndarray, np.ndarray, float]] = []
        for (fa, fb), t in zip(pairs, times, strict=True):
            a, b, tv = validate_frame_pair(fa, fb, t)
            self._check_resolution(a.shape[0], a.shape[1])
            validated.append((a, b, tv))

        self.load()
        if self._onnx_session is not None:
            return [self._infer_onnx(a, b, tv) for a, b, tv in validated]

        # Handle boundary times directly and batch interior frames
        results: list[np.ndarray | None] = [None] * len(validated)
        interior_indices: list[int] = []
        interior_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        interior_times: list[float] = []
        for idx, (a, b, tv) in enumerate(validated):
            if tv <= 1e-6:
                results[idx] = a.copy()
            elif tv >= 1.0 - 1e-6:
                results[idx] = b.copy()
            else:
                interior_indices.append(idx)
                interior_pairs.append((a, b))
                interior_times.append(tv)

        if interior_pairs:
            # RIFE IFNet expects a scalar timestep per forward call unless grouped by t;
            # group identical timesteps for batching, preserving exact ordering.
            unique_t = set(round(tv, 6) for tv in interior_times)
            if len(unique_t) == 1:
                preds = self._infer_torch_batch(interior_pairs, interior_times)
                for idx, pred in zip(interior_indices, preds, strict=True):
                    results[idx] = pred
            else:
                for idx, pair, tv in zip(
                    interior_indices, interior_pairs, interior_times, strict=True
                ):
                    results[idx] = self._infer_torch_batch([pair], [tv])[0]

        return [r for r in results if r is not None]

    def _infer_torch_batch(
        self,
        pairs: list[tuple[np.ndarray, np.ndarray]],
        times: list[float],
    ) -> list[np.ndarray]:
        import torch

        t0_batch = np.stack([a.astype(np.float32) / 255.0 for a, _ in pairs], axis=0).transpose(
            0, 3, 1, 2
        )
        t1_batch = np.stack([b.astype(np.float32) / 255.0 for _, b in pairs], axis=0).transpose(
            0, 3, 1, 2
        )
        timestep = float(times[0])

        def run_on_device(dev_str: str) -> np.ndarray:
            dev = torch.device(dev_str)
            ten0 = torch.from_numpy(t0_batch).to(dev, non_blocking=False)
            ten1 = torch.from_numpy(t1_batch).to(dev, non_blocking=False)
            with torch.inference_mode():
                if dev_str == "cuda" and self.use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        pred = self._model(ten0, ten1, timestep=timestep)
                else:
                    pred = self._model(ten0, ten1, timestep=timestep)
            return pred.float().clamp(0.0, 1.0).cpu().numpy()

        try:
            out_nchw = run_on_device(self.device)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if (
                self.device == "cuda"
                and self.auto_cpu_fallback
                and ("out of memory" in msg or "cuda" in msg)
            ):
                logger.warning("CUDA inference error (%s); falling back to CPU.", exc)
                self.device = "cpu"
                self._model = self._model.to("cpu")
                release_memory(clear_cuda=True)
                out_nchw = run_on_device("cpu")
            else:
                raise

        out_nhwc = np.clip(np.rint(out_nchw.transpose(0, 2, 3, 1) * 255.0), 0, 255).astype(np.uint8)
        return [out_nhwc[i] for i in range(out_nhwc.shape[0])]

    def _infer_onnx(self, a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        h, w = a.shape[:2]
        ph = ((h - 1) // 64 + 1) * 64
        pw = ((w - 1) // 64 + 1) * 64
        pad_a = np.pad(a, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
        pad_b = np.pad(b, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
        in0 = (pad_a.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        in1 = (pad_b.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]

        inputs = self._onnx_session.get_inputs()
        feed: dict[str, Any] = {}
        for inp in inputs:
            name_l = inp.name.lower()
            if "0" in name_l or "img0" in name_l or name_l == "a":
                feed[inp.name] = in0
            elif "1" in name_l or "img1" in name_l or name_l == "b":
                feed[inp.name] = in1
            elif "time" in name_l or name_l == "t":
                feed[inp.name] = np.array([t], dtype=np.float32)
        if len(feed) < 2 and len(inputs) >= 2:
            feed[inputs[0].name] = in0
            feed[inputs[1].name] = in1
            if len(inputs) >= 3:
                feed[inputs[2].name] = np.array([t], dtype=np.float32)

        out = self._onnx_session.run(None, feed)[0]
        pred = out[0, :, :h, :w].transpose(1, 2, 0)
        return np.clip(np.rint(pred * 255.0), 0, 255).astype(np.uint8)
