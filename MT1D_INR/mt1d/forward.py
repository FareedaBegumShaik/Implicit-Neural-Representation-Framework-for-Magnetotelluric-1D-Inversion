"""Differentiable and NumPy 1-D MT Wait-recursion forward solvers."""

from __future__ import annotations

import math

import numpy as np
import torch

from .types import CaseData

MU0 = 4.0 * math.pi * 1.0e-7


def mt_forward_numpy(log10_rho: np.ndarray, thickness_m: np.ndarray,
                     frequencies_hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rho = 10.0 ** np.asarray(log10_rho, dtype=float)
    frequency = np.asarray(frequencies_hz, dtype=float)
    if rho.size != np.asarray(thickness_m).size + 1:
        raise ValueError("Model size must equal number of finite layers plus the half-space.")
    omega = 2.0 * np.pi * frequency
    impedance = np.sqrt(1j * omega * MU0 * rho[-1])
    for k in range(rho.size - 2, -1, -1):
        intrinsic = np.sqrt(1j * omega * MU0 * rho[k])
        gamma = np.sqrt(1j * omega * MU0 / rho[k])
        reflection = (intrinsic - impedance) / (intrinsic + impedance)
        attenuation = np.exp(-2.0 * gamma * thickness_m[k])
        impedance = intrinsic * (1.0 - reflection * attenuation) / (1.0 + reflection * attenuation)
    rho_app = np.abs(impedance) ** 2 / (MU0 * omega)
    return np.log10(rho_app), np.degrees(np.arctan2(impedance.imag, impedance.real))


def mt_forward_batch(models: np.ndarray, thickness_m: np.ndarray,
                     frequencies_hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.atleast_2d(np.asarray(models, dtype=float))
    rho = 10.0 ** values
    omega = 2.0 * np.pi * np.asarray(frequencies_hz, dtype=float)[None, :]
    impedance = np.sqrt(1j * omega * MU0 * rho[:, -1, None])
    for k in range(rho.shape[1] - 2, -1, -1):
        layer = rho[:, k, None]
        intrinsic = np.sqrt(1j * omega * MU0 * layer)
        gamma = np.sqrt(1j * omega * MU0 / layer)
        reflection = (intrinsic - impedance) / (intrinsic + impedance)
        attenuation = np.exp(-2.0 * gamma * thickness_m[k])
        impedance = intrinsic * (1.0 - reflection * attenuation) / (1.0 + reflection * attenuation)
    rho_app = np.abs(impedance) ** 2 / (MU0 * omega)
    return np.log10(rho_app), np.degrees(np.arctan2(impedance.imag, impedance.real))


def mt_forward_torch(log10_rho: torch.Tensor, thickness_m: torch.Tensor,
                     frequencies_hz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rho = torch.pow(10.0, log10_rho)
    omega = 2.0 * math.pi * frequencies_hz
    j_omega_mu0 = torch.complex(torch.zeros_like(omega), omega * MU0)
    impedance = torch.sqrt(j_omega_mu0 * rho[-1])
    for k in range(rho.numel() - 2, -1, -1):
        intrinsic = torch.sqrt(j_omega_mu0 * rho[k])
        gamma = torch.sqrt(j_omega_mu0 / rho[k])
        reflection = (intrinsic - impedance) / (intrinsic + impedance)
        attenuation = torch.exp(-2.0 * gamma * thickness_m[k])
        impedance = intrinsic * (1.0 - reflection * attenuation) / (1.0 + reflection * attenuation)
    rho_app = torch.abs(impedance) ** 2 / (MU0 * omega)
    phase = torch.atan2(impedance.imag, impedance.real) * (180.0 / math.pi)
    return torch.log10(rho_app + 1e-12), phase


def joint_rms(log_rho: np.ndarray, phase: np.ndarray, case: CaseData) -> float:
    residual = np.r_[(np.asarray(log_rho) - case.log10_rho_obs) / case.sigma_log10_rho,
                     (np.asarray(phase) - case.phase_obs_deg) / case.sigma_phase_deg]
    return float(np.sqrt(np.mean(residual ** 2)))
