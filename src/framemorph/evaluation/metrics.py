"""Evaluation metrics for frame interpolation quality, temporal consistency, and optical flow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from framemorph.flow.optical_flow import compute_optical_flow
from framemorph.flow.warping import backward_warp


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Comprehensive evaluation summary for an interpolated frame or frame sequence.

    Ground-truth quality metrics (PSNR, SSIM, MAE, MSE, LPIPS) remain ``None``
    when no ground-truth reference frame is supplied.
    """

    method: str
    psnr_db: float | None
    ssim: float | None
    mae: float | None
    mse: float | None
    lpips: float | None
    warping_error: float | None
    temporal_consistency: float | None
    epe: float | None
    flow_magnitude_error: float | None
    value_range: str = "0-255 uint8"
    color_space: str = "RGB"
    border_crop_px: int = 0


def _crop_border(img: np.ndarray, border_crop: int) -> np.ndarray:
    if border_crop <= 0:
        return img
    h, w = img.shape[:2]
    if 2 * border_crop >= h or 2 * border_crop >= w:
        raise ValueError(f"border_crop={border_crop} is too large for image dimensions {w}x{h}.")
    return img[border_crop : h - border_crop, border_crop : w - border_crop]


def compute_psnr(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    border_crop: int = 0,
    data_range: float = 255.0,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) on RGB uint8 images."""
    p = _crop_border(np.asarray(pred, dtype=np.uint8), border_crop)
    g = _crop_border(np.asarray(gt, dtype=np.uint8), border_crop)
    if np.array_equal(p, g):
        return float("inf")
    return round(float(peak_signal_noise_ratio(g, p, data_range=data_range)), 4)


def compute_ssim(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    border_crop: int = 0,
    data_range: float = 255.0,
) -> float:
    """Compute Structural Similarity Index (SSIM) on RGB uint8 images."""
    p = _crop_border(np.asarray(pred, dtype=np.uint8), border_crop)
    g = _crop_border(np.asarray(gt, dtype=np.uint8), border_crop)
    win = min(7, p.shape[0], p.shape[1])
    if win % 2 == 0:
        win = max(3, win - 1)
    val = structural_similarity(g, p, channel_axis=-1, data_range=data_range, win_size=win)
    return round(float(val), 5)


def compute_mae_mse(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    border_crop: int = 0,
) -> tuple[float, float]:
    """Compute Mean Absolute Error and Mean Squared Error in ``[0, 255]`` pixel units."""
    p = _crop_border(np.asarray(pred, dtype=np.float32), border_crop)
    g = _crop_border(np.asarray(gt, dtype=np.float32), border_crop)
    diff = p - g
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    return round(mae, 4), round(mse, 4)


def compute_optional_lpips(pred: np.ndarray, gt: np.ndarray) -> float | None:
    """Compute LPIPS perceptual distance if the optional ``lpips`` package is installed."""
    try:
        import lpips  # type: ignore[import-not-found]
        import torch
    except ImportError:
        return None

    loss_fn = lpips.LPIPS(net="alex")
    t_p = torch.from_numpy(pred.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
    t_g = torch.from_numpy(gt.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        dist = loss_fn(t_p, t_g).item()
    return round(float(dist), 5)


def compute_warping_error(
    frame_a: np.ndarray,
    pred_mid: np.ndarray,
    frame_b: np.ndarray,
) -> float:
    """Measure bidirectional photometric warping error (MAE in ``[0, 255]``) relative to boundaries."""
    flow_ma = compute_optical_flow(pred_mid, frame_a, backend="farneback")
    flow_mb = compute_optical_flow(pred_mid, frame_b, backend="farneback")
    warp_a = backward_warp(frame_a, flow_ma, boundary_mode="border")
    warp_b = backward_warp(frame_b, flow_mb, boundary_mode="border")
    p_f = pred_mid.astype(np.float32)
    err_a = np.abs(p_f - warp_a.image) * warp_a.validity_mask[..., None]
    err_b = np.abs(p_f - warp_b.image) * warp_b.validity_mask[..., None]
    denom = max(1.0, float(np.sum(warp_a.validity_mask) + np.sum(warp_b.validity_mask)) * 3.0)
    return round(float((np.sum(err_a) + np.sum(err_b)) / denom), 4)


def compute_temporal_consistency(
    frame_a: np.ndarray,
    pred_mid: np.ndarray,
    frame_b: np.ndarray,
) -> float:
    """Compute normalized temporal consistency score in ``[0, 1]`` (higher is smoother).

    Compares symmetric transition smoothness ``||pred - A|| - ||B - pred||`` and
    second-order temporal residual ``pred - 0.5*(A + B)`` normalized by motion energy.
    """
    a = frame_a.astype(np.float32)
    p = pred_mid.astype(np.float32)
    b = frame_b.astype(np.float32)
    d_ap = float(np.mean(np.abs(p - a)))
    d_pb = float(np.mean(np.abs(b - p)))
    d_ab = float(np.mean(np.abs(b - a)))
    if d_ab < 1e-4:
        # Static scene: penalize any spurious flicker
        flicker = 0.5 * (d_ap + d_pb)
        return round(float(np.exp(-flicker / 5.0)), 4)
    asymmetry = abs(d_ap - d_pb) / max(d_ab, 1e-4)
    excess_energy = max(0.0, (d_ap + d_pb) - d_ab) / max(d_ab, 1e-4)
    score = np.exp(-(asymmetry + 0.5 * excess_energy))
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def compute_flow_error(
    pred_flow: np.ndarray,
    gt_flow: np.ndarray,
) -> tuple[float, float]:
    """Compute optical flow Endpoint Error (EPE) and magnitude error in pixels."""
    diff = pred_flow.astype(np.float32) - gt_flow.astype(np.float32)
    epe = float(np.mean(np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2)))
    mag_pred = np.sqrt(pred_flow[..., 0] ** 2 + pred_flow[..., 1] ** 2)
    mag_gt = np.sqrt(gt_flow[..., 0] ** 2 + gt_flow[..., 1] ** 2)
    mag_err = float(np.mean(np.abs(mag_pred - mag_gt)))
    return round(epe, 4), round(mag_err, 4)


def evaluate_interpolation(
    pred: np.ndarray,
    *,
    frame_a: np.ndarray | None = None,
    frame_b: np.ndarray | None = None,
    ground_truth: np.ndarray | None = None,
    pred_flow: np.ndarray | None = None,
    gt_flow: np.ndarray | None = None,
    method: str = "unknown",
    border_crop: int = 0,
    include_lpips: bool = False,
) -> EvaluationResult:
    """Evaluate an interpolated frame using all applicable reference and consistency metrics."""
    psnr_val: float | None = None
    ssim_val: float | None = None
    mae_val: float | None = None
    mse_val: float | None = None
    lpips_val: float | None = None

    if ground_truth is not None:
        psnr_val = compute_psnr(pred, ground_truth, border_crop=border_crop)
        ssim_val = compute_ssim(pred, ground_truth, border_crop=border_crop)
        mae_val, mse_val = compute_mae_mse(pred, ground_truth, border_crop=border_crop)
        if include_lpips:
            lpips_val = compute_optional_lpips(pred, ground_truth)

    warp_err: float | None = None
    temp_cons: float | None = None
    if frame_a is not None and frame_b is not None:
        warp_err = compute_warping_error(frame_a, pred, frame_b)
        temp_cons = compute_temporal_consistency(frame_a, pred, frame_b)

    epe_val: float | None = None
    mag_err_val: float | None = None
    if pred_flow is not None and gt_flow is not None:
        epe_val, mag_err_val = compute_flow_error(pred_flow, gt_flow)

    return EvaluationResult(
        method=method,
        psnr_db=psnr_val,
        ssim=ssim_val,
        mae=mae_val,
        mse=mse_val,
        lpips=lpips_val,
        warping_error=warp_err,
        temporal_consistency=temp_cons,
        epe=epe_val,
        flow_magnitude_error=mag_err_val,
        border_crop_px=border_crop,
    )
