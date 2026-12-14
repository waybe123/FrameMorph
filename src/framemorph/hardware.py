"""Hardware detection, resource estimation, and memory-safety helpers."""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import platform
from dataclasses import dataclass

import psutil

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Snapshot of detected CPU, system RAM, and CUDA GPU resources."""

    os_name: str
    cpu_count_logical: int
    cpu_count_physical: int
    ram_total_mb: float
    ram_available_mb: float
    torch_available: bool
    cuda_available: bool
    gpu_name: str | None
    vram_total_mb: float
    vram_free_mb: float


def _try_import_torch():
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ImportError:
        return None


def detect_hardware() -> HardwareProfile:
    """Detect CPU, RAM, PyTorch availability, and CUDA VRAM without telemetry."""
    vm = psutil.virtual_memory()
    torch = _try_import_torch()
    torch_available = torch is not None
    cuda_available = False
    gpu_name: str | None = None
    vram_total_mb = 0.0
    vram_free_mb = 0.0

    if torch is not None and torch.cuda.is_available():
        try:
            cuda_available = True
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            gpu_name = str(props.name)
            vram_total_mb = float(props.total_memory) / (1024.0 * 1024.0)
            free_bytes, _total_bytes = torch.cuda.mem_get_info(idx)
            vram_free_mb = float(free_bytes) / (1024.0 * 1024.0)
        except Exception as exc:  # pragma: no cover - defensive on broken driver
            logger.warning("CUDA detected but device query failed: %s", exc)
            cuda_available = False

    return HardwareProfile(
        os_name=f"{platform.system()} {platform.release()}",
        cpu_count_logical=os.cpu_count() or 1,
        cpu_count_physical=psutil.cpu_count(logical=False) or (os.cpu_count() or 1),
        ram_total_mb=round(float(vm.total) / (1024.0 * 1024.0), 2),
        ram_available_mb=round(float(vm.available) / (1024.0 * 1024.0), 2),
        torch_available=torch_available,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_total_mb=round(vram_total_mb, 2),
        vram_free_mb=round(vram_free_mb, 2),
    )


def resolve_device(requested: str, min_vram_mb: float = 400.0) -> str:
    """Resolve ``"auto"``, ``"cpu"``, or ``"cuda"`` based on hardware availability.

    Args:
        requested: Requested device string.
        min_vram_mb: Minimum free VRAM in MiB required to select CUDA in ``"auto"`` mode.

    Returns:
        ``"cuda"`` or ``"cpu"``.
    """
    if requested == "cpu":
        return "cpu"
    profile = detect_hardware()
    if requested == "cuda":
        if not profile.cuda_available:
            logger.warning("CUDA requested but unavailable; falling back to CPU.")
            return "cpu"
        return "cuda"
    if profile.cuda_available and profile.vram_free_mb >= min_vram_mb:
        return "cuda"
    return "cpu"


def estimate_pair_vram_mb(width: int, height: int, batch_size: int = 1, fp16: bool = True) -> float:
    """Rough conservative estimate of working VRAM for neural frame-pair inference."""
    pixels = max(1, width * height)
    bytes_per_elem = 2.0 if fp16 else 4.0
    # Feature pyramids + multi-scale intermediate tensors (~120x RGB image footprint)
    per_pair_mb = (pixels * 3.0 * bytes_per_elem * 45.0) / (1024.0 * 1024.0)
    return 180.0 + per_pair_mb * max(1, batch_size)


def select_safe_batch_size(
    width: int,
    height: int,
    requested_batch: int,
    device: str,
    fp16: bool = True,
) -> int:
    """Clamp batch size according to available VRAM when running on CUDA."""
    if device != "cuda" or requested_batch <= 1:
        return max(1, requested_batch)
    profile = detect_hardware()
    if not profile.cuda_available:
        return 1
    usable_vram = max(0.0, profile.vram_free_mb * 0.75)
    batch = max(1, requested_batch)
    while batch > 1 and estimate_pair_vram_mb(width, height, batch, fp16=fp16) > usable_vram:
        batch //= 2
    return max(1, batch)


def release_memory(clear_cuda: bool = True) -> None:
    """Run garbage collection and optionally clear PyTorch CUDA allocator cache."""
    gc.collect()
    if clear_cuda:
        torch = _try_import_torch()
        if torch is not None and torch.cuda.is_available():
            with contextlib.suppress(Exception):  # pragma: no cover
                torch.cuda.empty_cache()


class MemoryTracker:
    """Track peak process RSS RAM and peak CUDA VRAM during an operation."""

    def __init__(self, track_cuda: bool = True) -> None:
        self._proc = psutil.Process(os.getpid())
        self._torch = _try_import_torch() if track_cuda else None
        self._cuda_active = bool(self._torch is not None and self._torch.cuda.is_available())
        self.start_ram_mb: float = 0.0
        self.peak_ram_mb: float = 0.0
        self.peak_vram_mb: float = 0.0

    def __enter__(self) -> MemoryTracker:
        self.start_ram_mb = self._current_ram_mb()
        self.peak_ram_mb = self.start_ram_mb
        if self._cuda_active and self._torch is not None:
            try:
                self._torch.cuda.reset_peak_memory_stats()
            except Exception:
                self._cuda_active = False
        return self

    def sample(self) -> None:
        """Update peak RSS RAM and peak CUDA VRAM measurements."""
        ram = self._current_ram_mb()
        if ram > self.peak_ram_mb:
            self.peak_ram_mb = ram
        if self._cuda_active and self._torch is not None:
            try:
                vram = float(self._torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
                if vram > self.peak_vram_mb:
                    self.peak_vram_mb = vram
            except Exception:
                pass

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.sample()

    def _current_ram_mb(self) -> float:
        return float(self._proc.memory_info().rss) / (1024.0 * 1024.0)
