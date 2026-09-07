"""Implicit neural representation and data-misfit-only inversion."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from .forward import joint_rms, mt_forward_torch
from .runtime import set_seed
from .types import CaseData, RunConfig

SUBMITTED_ARCHITECTURE = (128, 128, 64)


class INR1D(nn.Module):
    """Continuous depth-to-log10-resistivity function."""

    def __init__(self, activation: str, offset: float, scale: float,
                 hidden: tuple[int, ...] = SUBMITTED_ARCHITECTURE):
        super().__init__()
        if not hidden or any(width <= 0 for width in hidden):
            raise ValueError("hidden must contain positive widths.")
        layers: list[nn.Module] = []
        previous = 1
        for width in hidden:
            layers.extend((nn.Linear(previous, width), nn.LeakyReLU(0.01)))
            previous = width
        output = nn.Sigmoid() if activation == "sigmoid" else nn.Tanh()
        layers.extend((nn.Linear(previous, 1), output))
        self.net = nn.Sequential(*layers)
        self.activation_name = activation
        self.register_buffer("output_offset", torch.tensor(float(offset)))
        self.register_buffer("output_scale", torch.tensor(float(scale)))

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        return self.output_offset + self.output_scale * self.net(depth)


def initialize_homogeneous(model: INR1D, starting_log10_rho: float) -> None:
    """Use a homogeneous initial physical model while hidden weights remain random."""
    final = model.net[-2]
    transformed = (starting_log10_rho - float(model.output_offset)) / float(model.output_scale)
    if model.activation_name == "sigmoid":
        if not 0 < transformed < 1:
            raise ValueError("Starting model lies outside the INR output range.")
        bias = math.log(transformed / (1.0 - transformed))
    else:
        if not -1 < transformed < 1:
            raise ValueError("Starting model lies outside the INR output range.")
        bias = math.atanh(transformed)
    with torch.no_grad():
        final.weight.zero_()
        final.bias.fill_(bias)


def normalized_depth(depth_m: np.ndarray, zmax_m: float) -> np.ndarray:
    return (2.0 * np.asarray(depth_m, dtype=float) / zmax_m - 1.0)[:, None]


def dense_depth(case: CaseData, count: int = 800) -> np.ndarray:
    if case.log_depth:
        first = max(1e-3, min(case.boundaries_m[0], 10.0))
        return np.geomspace(first, case.plot_max_depth_m, count)
    return np.linspace(0.0, case.plot_max_depth_m, count)


def invert_inr(case: CaseData, config: RunConfig, seed: int, device: torch.device,
               hidden: tuple[int, ...] = SUBMITTED_ARCHITECTURE) -> dict[str, Any]:
    """Train one fresh INR. The loss has no roughness or other model penalty."""
    set_seed(seed)
    end_start = time.perf_counter()
    dtype = torch.float32
    model = INR1D(case.inr_activation, case.inr_output_offset,
                  case.inr_output_scale, hidden).to(device=device, dtype=dtype)
    initialize_homogeneous(model, math.log10(config.starting_rho_ohm_m))
    optimizer = torch.optim.Adam(model.parameters(), lr=case.learning_rate)
    z = torch.as_tensor(normalized_depth(case.midpoints_m, case.zmax_m), dtype=dtype, device=device)
    thickness = torch.as_tensor(case.thickness_m, dtype=dtype, device=device)
    frequency = torch.as_tensor(case.frequencies_hz, dtype=dtype, device=device)
    observed_rho = torch.as_tensor(case.log10_rho_obs, dtype=dtype, device=device)
    observed_phase = torch.as_tensor(case.phase_obs_deg, dtype=dtype, device=device)
    sigma_rho = torch.as_tensor(case.sigma_log10_rho, dtype=dtype, device=device)
    sigma_phase = torch.as_tensor(case.sigma_phase_deg, dtype=dtype, device=device)
    history: list[float] = []
    best, stale = float("inf"), 0
    reason = f"maximum epochs ({case.max_epochs}) reached"
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inversion_start = time.perf_counter()
    for epoch in range(1, case.max_epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        layer_model = model(z).flatten()
        pred_rho, pred_phase = mt_forward_torch(layer_model, thickness, frequency)
        residual = torch.cat(((pred_rho - observed_rho) / sigma_rho,
                              (pred_phase - observed_phase) / sigma_phase))
        loss = torch.mean(residual ** 2)
        rms = float(torch.sqrt(loss).detach())
        history.append(rms)
        if rms < best - config.min_delta:
            best, stale = rms, 0
        else:
            stale += 1
        if epoch >= config.min_epochs and rms <= config.target_rms:
            reason = f"target RMS <= {config.target_rms:g} reached"
            break
        if epoch >= config.min_epochs and stale >= config.patience:
            reason = f"early stopping after {config.patience} non-improving epochs"
            break
        loss.backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inversion_time = time.perf_counter() - inversion_start
    with torch.inference_mode():
        layer_model = model(z).flatten()
        pred_rho, pred_phase = mt_forward_torch(layer_model, thickness, frequency)
    layer_np = layer_model.cpu().numpy().astype(float)
    rho_np = pred_rho.cpu().numpy().astype(float)
    phase_np = pred_phase.cpu().numpy().astype(float)
    end_to_end = time.perf_counter() - end_start
    depth = dense_depth(case)
    dense_z = torch.as_tensor(normalized_depth(depth, case.zmax_m), dtype=dtype, device=device)
    with torch.inference_mode():
        dense_model = model(dense_z).flatten().cpu().numpy().astype(float)
    final_rms = joint_rms(rho_np, phase_np, case)
    return {
        "method": "INR", "seed": seed, "success": final_rms <= config.target_rms,
        "stopping_reason": reason, "iterations": len(history),
        "forward_evaluations": len(history) + 1, "jacobian_evaluations": 0,
        "linear_solves": 0, "inversion_time_s": inversion_time,
        "end_to_end_time_s": end_to_end, "final_rms": final_rms,
        "parameters": sum(p.numel() for p in model.parameters()),
        "log10_model": layer_np, "log10_rho_pred": rho_np,
        "phase_pred_deg": phase_np, "history": np.asarray(history),
        "dense_depth_m": depth, "dense_log10_model": dense_model,
        "device": str(device), "hidden_architecture": np.asarray(hidden),
    }

