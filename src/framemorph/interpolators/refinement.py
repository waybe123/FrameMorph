"""Lightweight trainable U-Net / residual refinement network for frame interpolation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from framemorph.exceptions import ModelLoadError


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        return torch, nn, F
    except ImportError as exc:
        raise ModelLoadError(
            "ResidualRefinementNet requires PyTorch: pip install framemorph[neural]"
        ) from exc


@dataclass(frozen=True, slots=True)
class RefinementTrainReport:
    """Training summary for the lightweight residual refinement network."""

    epochs: int
    num_triplets: int
    initial_loss: float
    final_loss: float
    loss_history: tuple[float, ...]
    device: str


def build_refinement_network(base_channels: int = 24, use_flow: bool = False):
    """Build a compact U-Net residual refinement network.

    Inputs concatenated along channel dimension:
    - ``frame_a`` (3 ch)
    - ``frame_b`` (3 ch)
    - ``warped_a`` (3 ch)
    - ``warped_b`` (3 ch)
    - ``timestep`` (1 ch)
    - optional bidirectional ``flow`` (4 ch) if ``use_flow=True``

    Output:
    - Residual RGB correction added to ``(1 - t) * warped_a + t * warped_b``.
    """
    torch, nn, F = _require_torch()
    in_channels = 13 + (4 if use_flow else 0)

    class ConvBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class ResidualRefinementNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c = base_channels
            self.enc1 = ConvBlock(in_channels, c)
            self.enc2 = ConvBlock(c, c * 2)
            self.bottleneck = ConvBlock(c * 2, c * 4)
            self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
            self.dec2 = ConvBlock(c * 4, c * 2)
            self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
            self.dec1 = ConvBlock(c * 2, c)
            self.head = nn.Conv2d(c, 3, kernel_size=3, padding=1)

        def forward(
            self,
            frame_a: torch.Tensor,
            frame_b: torch.Tensor,
            warped_a: torch.Tensor,
            warped_b: torch.Tensor,
            timestep: float | torch.Tensor = 0.5,
            flow: torch.Tensor | None = None,
        ) -> torch.Tensor:
            b, _ch, h, w = frame_a.shape
            pad_h = (4 - h % 4) % 4
            pad_w = (4 - w % 4) % 4

            def pad4(t: torch.Tensor) -> torch.Tensor:
                return F.pad(t, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else t

            fa = pad4(frame_a)
            fb = pad4(frame_b)
            wa = pad4(warped_a)
            wb = pad4(warped_b)

            if not torch.is_tensor(timestep):
                t_val = float(timestep)
                t_map = torch.full(
                    (b, 1, fa.shape[2], fa.shape[3]), t_val, device=fa.device, dtype=fa.dtype
                )
                t_blend = t_val
            else:
                t_map = timestep.view(b, 1, 1, 1).expand(b, 1, fa.shape[2], fa.shape[3])
                t_blend = timestep.view(b, 1, 1, 1)

            parts = [fa, fb, wa, wb, t_map]
            if flow is not None:
                parts.append(pad4(flow))
            x = torch.cat(parts, dim=1)

            s1 = self.enc1(x)
            s2 = self.enc2(F.avg_pool2d(s1, 2))
            bn = self.bottleneck(F.avg_pool2d(s2, 2))
            d2 = self.dec2(torch.cat([self.up2(bn), s2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))
            residual = torch.tanh(self.head(d1)) * 0.5
            base = (1.0 - t_blend) * wa + t_blend * wb
            out = torch.clamp(base + residual, 0.0, 1.0)
            return out[:, :, :h, :w]

    return ResidualRefinementNet()


def charbonnier_loss(pred, target, eps: float = 1e-3):
    """Differentiable Charbonnier (smooth L1) reconstruction loss."""
    torch, _nn, _F = _require_torch()
    diff = pred - target
    return torch.mean(torch.sqrt(diff * diff + eps * eps))


def ssim_loss(pred, target, window_size: int = 11):
    """Differentiable 1 - SSIM structural similarity loss on ``[0, 1]`` BCHW tensors."""
    torch, _nn, F = _require_torch()
    c1 = 0.01**2
    c2 = 0.03**2
    channels = pred.shape[1]
    coords = torch.arange(window_size, dtype=pred.dtype, device=pred.device) - window_size // 2
    g = torch.exp(-(coords**2) / (2.0 * 1.5**2))
    g = g / g.sum()
    kernel_2d = (g[:, None] * g[None, :]).expand(channels, 1, window_size, window_size).contiguous()
    pad = window_size // 2

    mu1 = F.conv2d(pred, kernel_2d, padding=pad, groups=channels)
    mu2 = F.conv2d(target, kernel_2d, padding=pad, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, kernel_2d, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel_2d, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred * target, kernel_2d, padding=pad, groups=channels) - mu1_mu2

    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return torch.clamp(1.0 - ssim_map.mean(), 0.0, 2.0)


def train_refinement_model(
    triplets: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    epochs: int = 5,
    lr: float = 1e-3,
    loss_type: str = "charbonnier",
    ssim_weight: float = 0.1,
    device: str = "cpu",
    seed: int = 42,
):
    """Train a lightweight ``ResidualRefinementNet`` on paired ``(frame_a, frame_mid, frame_b)`` triplets.

    Returns:
        Tuple ``(trained_model, RefinementTrainReport)``.
    """
    torch, _nn, F = _require_torch()
    if not triplets:
        raise ValueError("triplets must contain at least one (frame_a, frame_mid, frame_b) sample.")

    torch.manual_seed(seed)
    target_dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = build_refinement_network(base_channels=24, use_flow=False).to(target_dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Prepare tensors (N, 3, H, W) in [0, 1]
    fa_t = torch.stack(
        [torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1) for a, _, _ in triplets]
    ).to(target_dev)
    fm_t = torch.stack(
        [torch.from_numpy(m.astype(np.float32) / 255.0).permute(2, 0, 1) for _, m, _ in triplets]
    ).to(target_dev)
    fb_t = torch.stack(
        [torch.from_numpy(b.astype(np.float32) / 255.0).permute(2, 0, 1) for _, _, b in triplets]
    ).to(target_dev)

    history: list[float] = []
    model.train()
    for _epoch in range(max(1, epochs)):
        optimizer.zero_grad(set_to_none=True)
        pred = model(fa_t, fb_t, fa_t, fb_t, timestep=0.5)
        if loss_type == "l1":
            loss = F.l1_loss(pred, fm_t)
        elif loss_type == "charbonnier":
            loss = charbonnier_loss(pred, fm_t)
        elif loss_type == "combined":
            loss = charbonnier_loss(pred, fm_t) + ssim_weight * ssim_loss(pred, fm_t)
        else:
            raise ValueError(f"Unsupported loss_type '{loss_type}'.")
        loss.backward()
        optimizer.step()
        history.append(round(float(loss.detach().cpu().item()), 6))

    model.eval()
    report = RefinementTrainReport(
        epochs=len(history),
        num_triplets=len(triplets),
        initial_loss=history[0],
        final_loss=history[-1],
        loss_history=tuple(history),
        device=str(target_dev),
    )
    return model, report
