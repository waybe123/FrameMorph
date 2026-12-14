"""Interpolator implementations and unified factory."""

from framemorph.interpolators.base import BaseInterpolator, InterpolationResult
from framemorph.interpolators.baselines import DuplicateInterpolator, LinearBlendInterpolator
from framemorph.interpolators.factory import FrameInterpolator, create_interpolator
from framemorph.interpolators.neural import NeuralInterpolator, ensure_rife_weights
from framemorph.interpolators.optical_flow import OpticalFlowInterpolator
from framemorph.interpolators.refinement import (
    RefinementTrainReport,
    build_refinement_network,
    charbonnier_loss,
    ssim_loss,
    train_refinement_model,
)

__all__ = [
    "BaseInterpolator",
    "DuplicateInterpolator",
    "FrameInterpolator",
    "InterpolationResult",
    "LinearBlendInterpolator",
    "NeuralInterpolator",
    "OpticalFlowInterpolator",
    "RefinementTrainReport",
    "build_refinement_network",
    "charbonnier_loss",
    "create_interpolator",
    "ensure_rife_weights",
    "ssim_loss",
    "train_refinement_model",
]
