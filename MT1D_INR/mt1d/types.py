"""Shared data structures and runtime configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CaseData:
    key: str
    display_name: str
    frequencies_hz: np.ndarray
    log10_rho_obs: np.ndarray
    phase_obs_deg: np.ndarray
    sigma_log10_rho: np.ndarray
    sigma_phase_deg: np.ndarray
    boundaries_m: np.ndarray
    thickness_m: np.ndarray
    midpoints_m: np.ndarray
    zmax_m: float
    plot_max_depth_m: float
    log_depth: bool
    model_x: str
    inr_activation: str
    inr_output_offset: float
    inr_output_scale: float
    learning_rate: float
    max_epochs: int
    prior_mean: float
    prior_level_sd: float
    prior_difference_sd: float
    posterior_bounds: tuple[float, float]
    true_rho: np.ndarray | None = None
    true_thickness_m: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunConfig:
    """Settings shared by INR and Occam for an equal-target comparison."""

    target_rms: float = 1.0
    starting_rho_ohm_m: float = 100.0
    min_epochs: int = 10
    patience: int = 1200
    min_delta: float = 1.0e-6
    cpu_threads: int = 1
    device: str = "cpu"
    occam_iterations: int = 50
    occam_lambda0: float = 10.0
    occam_lambda_factor: float = 10.0
    occam_lambda_min: float = 1.0e-4
    occam_lambda_max: float = 1.0e5
    occam_lambda_searches: int = 10
    occam_jacobian_step: float = 1.0e-4
    occam_target_tolerance: float = 0.01
    occam_linear_ridge: float = 1.0e-10

