"""Adaptive-lambda conventional Occam inversion with first differences."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .forward import joint_rms, mt_forward_numpy
from .inr import dense_depth
from .types import CaseData, RunConfig


def numerical_jacobian(model: np.ndarray, case: CaseData, step: float) -> tuple[np.ndarray, np.ndarray, int]:
    rho, phase = mt_forward_numpy(model, case.thickness_m, case.frequencies_hz)
    base = np.r_[rho, phase]
    jacobian = np.empty((base.size, model.size))
    for column in range(model.size):
        perturbed = model.copy()
        perturbed[column] += step
        r, p = mt_forward_numpy(perturbed, case.thickness_m, case.frequencies_hz)
        jacobian[:, column] = (np.r_[r, p] - base) / step
    return base, jacobian, model.size + 1


def first_difference(size: int) -> np.ndarray:
    difference = np.zeros((size, size))
    for row in range(1, size):
        difference[row, row] = 1.0
        difference[row, row - 1] = -1.0
    return difference


def _linear_solution(model: np.ndarray, prediction: np.ndarray, data: np.ndarray,
                     errors: np.ndarray, jacobian: np.ndarray, difference: np.ndarray,
                     lam: float, ridge: float) -> np.ndarray:
    weighted_j = jacobian / errors[:, None]
    weighted_data = (data - prediction + jacobian @ model) / errors
    lhs = weighted_j.T @ weighted_j + lam * (difference.T @ difference)
    rhs = weighted_j.T @ weighted_data
    try:
        return np.linalg.solve(lhs + ridge * np.eye(model.size), rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(lhs + ridge * np.eye(model.size), rhs, rcond=None)[0]


def interpolate_layer_model(model: np.ndarray, case: CaseData, depth: np.ndarray) -> np.ndarray:
    coordinates = case.midpoints_m.copy()
    coordinates[-1] = case.zmax_m
    return np.interp(depth, coordinates, model, left=model[0], right=model[-1])


def invert_occam(case: CaseData, config: RunConfig) -> dict[str, Any]:
    """Find the smoothest first-difference model satisfying the common RMS target."""
    end_start = time.perf_counter()
    n_model = case.midpoints_m.size
    model = np.full(n_model, math.log10(config.starting_rho_ohm_m))
    data = np.r_[case.log10_rho_obs, case.phase_obs_deg]
    errors = np.r_[case.sigma_log10_rho, case.sigma_phase_deg]
    difference = first_difference(n_model)
    lam, factor = config.occam_lambda0, config.occam_lambda_factor
    forward_calls = jacobian_calls = linear_solves = lambda_trials = 0
    history: list[float] = []
    success = False
    reason = f"maximum outer iterations ({config.occam_iterations}) reached"
    inversion_start = time.perf_counter()

    for outer in range(1, config.occam_iterations + 1):
        prediction, jacobian, calls = numerical_jacobian(model, case, config.occam_jacobian_step)
        forward_calls += calls
        jacobian_calls += 1
        n_frequency = case.frequencies_hz.size
        current_rms = joint_rms(prediction[:n_frequency], prediction[n_frequency:], case)

        def candidate(value: float) -> dict[str, Any]:
            nonlocal linear_solves, forward_calls, lambda_trials
            trial_model = _linear_solution(model, prediction, data, errors, jacobian,
                                           difference, value, config.occam_linear_ridge)
            linear_solves += 1
            lambda_trials += 1
            rho, phase = mt_forward_numpy(trial_model, case.thickness_m, case.frequencies_hz)
            forward_calls += 1
            return {"lambda": value, "model": trial_model, "rho": rho, "phase": phase,
                    "rms": joint_rms(rho, phase, case)}

        left = candidate(max(lam / factor, config.occam_lambda_min))
        middle = candidate(lam)
        right = candidate(min(lam * factor, config.occam_lambda_max))
        for _ in range(config.occam_lambda_searches):
            if middle["rms"] <= left["rms"] and middle["rms"] <= right["rms"]:
                break
            if left["rms"] < min(middle["rms"], right["rms"]):
                if left["lambda"] <= config.occam_lambda_min:
                    middle = left
                    break
                right, middle = middle, left
                left = candidate(max(middle["lambda"] / factor, config.occam_lambda_min))
            elif right["rms"] < min(middle["rms"], left["rms"]):
                if right["lambda"] >= config.occam_lambda_max:
                    middle = right
                    break
                left, middle = middle, right
                right = candidate(min(middle["lambda"] * factor, config.occam_lambda_max))
            else:
                break
        if middle["rms"] > current_rms:
            lam = max(lam / factor ** 2, config.occam_lambda_min)
            history.append(current_rms)
            continue
        model, lam = middle["model"], middle["lambda"]
        history.append(middle["rms"])
        if middle["rms"] > config.target_rms:
            continue

        accepted = middle
        base_prediction, smooth_jacobian, calls = numerical_jacobian(
            model, case, config.occam_jacobian_step)
        forward_calls += calls
        jacobian_calls += 1
        rejected: float | None = None
        smooth_lambda = lam
        for _ in range(config.occam_lambda_searches + 10):
            smooth_lambda *= math.sqrt(factor)
            if smooth_lambda > config.occam_lambda_max:
                break
            smooth_model = _linear_solution(model, base_prediction, data, errors,
                                            smooth_jacobian, difference, smooth_lambda,
                                            config.occam_linear_ridge)
            linear_solves += 1
            lambda_trials += 1
            rho, phase = mt_forward_numpy(smooth_model, case.thickness_m, case.frequencies_hz)
            forward_calls += 1
            rms = joint_rms(rho, phase, case)
            if rms <= config.target_rms:
                accepted = {"lambda": smooth_lambda, "model": smooth_model,
                            "rho": rho, "phase": phase, "rms": rms}
            else:
                rejected = smooth_lambda
                break
        if rejected is not None:
            low, high = accepted["lambda"], rejected
            for _ in range(24):
                trial_lambda = math.sqrt(low * high)
                trial_model = _linear_solution(model, base_prediction, data, errors,
                                               smooth_jacobian, difference, trial_lambda,
                                               config.occam_linear_ridge)
                linear_solves += 1
                lambda_trials += 1
                rho, phase = mt_forward_numpy(trial_model, case.thickness_m, case.frequencies_hz)
                forward_calls += 1
                rms = joint_rms(rho, phase, case)
                if rms <= config.target_rms:
                    accepted = {"lambda": trial_lambda, "model": trial_model,
                                "rho": rho, "phase": phase, "rms": rms}
                    low = trial_lambda
                    if config.target_rms - rms <= config.occam_target_tolerance:
                        break
                else:
                    high = trial_lambda
        model, lam = accepted["model"], accepted["lambda"]
        final_rho, final_phase, final_rms = accepted["rho"], accepted["phase"], accepted["rms"]
        success, reason = True, "target reached; smoothest acceptable model selected"
        break
    else:
        outer = config.occam_iterations

    if not success:
        final_rho, final_phase = mt_forward_numpy(model, case.thickness_m, case.frequencies_hz)
        final_rms = joint_rms(final_rho, final_phase, case)
        forward_calls += 1
    inversion_time = time.perf_counter() - inversion_start
    end_to_end = time.perf_counter() - end_start
    depth = dense_depth(case)
    return {
        "method": "Occam", "seed": -1, "success": success,
        "stopping_reason": reason, "iterations": outer,
        "forward_evaluations": forward_calls, "jacobian_evaluations": jacobian_calls,
        "linear_solves": linear_solves, "lambda_trials": lambda_trials,
        "final_lambda": lam, "inversion_time_s": inversion_time,
        "end_to_end_time_s": end_to_end, "final_rms": final_rms,
        "parameters": n_model, "log10_model": model,
        "log10_rho_pred": final_rho, "phase_pred_deg": final_phase,
        "history": np.asarray(history), "dense_depth_m": depth,
        "dense_log10_model": interpolate_layer_model(model, case, depth), "device": "cpu",
    }
