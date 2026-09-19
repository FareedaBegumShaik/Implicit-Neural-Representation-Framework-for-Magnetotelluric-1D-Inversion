"""Noise-robustness and fixed-regularization study for synthetic MT inversion.

The submitted INR is intentionally left unregularized.  Its initialization is
held fixed across noise realizations so that this workflow measures sensitivity
to the observations rather than repeating the separate initialization study.
Occam is evaluated at explicitly fixed first-difference weights.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np

from .data import load_case
from .forward import joint_rms, mt_forward_numpy
from .inr import SUBMITTED_ARCHITECTURE, dense_depth, invert_inr
from .metrics import write_csv
from .occam import (_linear_solution, first_difference,
                    interpolate_layer_model, numerical_jacobian)
from .plots import true_log_profile
from .runtime import (configure_plotting, configure_runtime, fresh_output,
                      metadata, save_figure, write_json)
from .types import CaseData, RunConfig


def noisy_synthetic_case(case: CaseData, clean_log10_rho: np.ndarray,
                         clean_phase_deg: np.ndarray, seed: int,
                         noise_scale: float = 1.0) -> CaseData:
    """Return one reproducible independent Gaussian noise realization."""
    if noise_scale <= 0.0:
        raise ValueError("noise_scale must be positive.")
    rng = np.random.default_rng(seed)
    sigma_rho = noise_scale * case.sigma_log10_rho
    sigma_phase = noise_scale * case.sigma_phase_deg
    return replace(
        case,
        log10_rho_obs=np.asarray(clean_log10_rho) + rng.normal(0.0, sigma_rho),
        phase_obs_deg=np.asarray(clean_phase_deg) + rng.normal(0.0, sigma_phase),
        sigma_log10_rho=sigma_rho,
        sigma_phase_deg=sigma_phase,
        metadata={**case.metadata, "noise_seed": seed,
                  "noise_scale": noise_scale},
    )


def _penalized_objective(model: np.ndarray, rho: np.ndarray,
                         phase: np.ndarray, case: CaseData,
                         difference: np.ndarray, lam: float) -> float:
    residual = np.r_[(rho - case.log10_rho_obs) / case.sigma_log10_rho,
                     (phase - case.phase_obs_deg) / case.sigma_phase_deg]
    return float(residual @ residual + lam * np.sum((difference @ model) ** 2))


def invert_occam_fixed_lambda(case: CaseData, config: RunConfig,
                              lam: float) -> dict[str, Any]:
    """Gauss-Newton Occam inversion with one fixed roughness weight.

    This routine is separate from :func:`invert_occam`, which adaptively finds
    the smoothest model satisfying a target RMS.  A short backtracking search
    is used only to stabilize the nonlinear update; ``lam`` is never changed.
    """
    if not np.isfinite(lam) or lam <= 0.0:
        raise ValueError("The fixed Occam lambda must be positive and finite.")
    end_start = time.perf_counter()
    n_model = case.midpoints_m.size
    model = np.full(n_model, math.log10(config.starting_rho_ohm_m))
    data = np.r_[case.log10_rho_obs, case.phase_obs_deg]
    errors = np.r_[case.sigma_log10_rho, case.sigma_phase_deg]
    difference = first_difference(n_model)
    history: list[float] = []
    forward_calls = jacobian_calls = linear_solves = 0
    reason = f"maximum fixed-lambda iterations ({config.occam_iterations}) reached"
    inversion_start = time.perf_counter()

    for iteration in range(1, config.occam_iterations + 1):
        prediction, jacobian, calls = numerical_jacobian(
            model, case, config.occam_jacobian_step)
        forward_calls += calls
        jacobian_calls += 1
        n_frequency = case.frequencies_hz.size
        rho, phase = prediction[:n_frequency], prediction[n_frequency:]
        current_objective = _penalized_objective(
            model, rho, phase, case, difference, lam)
        proposal = _linear_solution(
            model, prediction, data, errors, jacobian, difference, lam,
            config.occam_linear_ridge)
        linear_solves += 1
        direction = proposal - model

        best: tuple[float, np.ndarray, np.ndarray, np.ndarray, float] | None = None
        for step in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            trial_model = model + step * direction
            trial_rho, trial_phase = mt_forward_numpy(
                trial_model, case.thickness_m, case.frequencies_hz)
            forward_calls += 1
            if not (np.all(np.isfinite(trial_rho)) and
                    np.all(np.isfinite(trial_phase))):
                continue
            objective = _penalized_objective(
                trial_model, trial_rho, trial_phase, case, difference, lam)
            candidate = (objective, trial_model, trial_rho, trial_phase, step)
            if best is None or objective < best[0]:
                best = candidate

        if best is None or best[0] >= current_objective:
            reason = "no decreasing fixed-lambda step found"
            break
        previous = model
        _, model, rho, phase, accepted_step = best
        rms = joint_rms(rho, phase, case)
        history.append(rms)
        if np.max(np.abs(model - previous)) <= 1.0e-5:
            reason = "fixed-lambda model update converged"
            break
        relative_improvement = (current_objective - best[0]) / max(
            abs(current_objective), 1.0e-12)
        if relative_improvement <= 1.0e-7:
            reason = "fixed-lambda objective converged"
            break
    else:
        iteration = config.occam_iterations

    final_rho, final_phase = mt_forward_numpy(
        model, case.thickness_m, case.frequencies_hz)
    forward_calls += 1
    final_rms = joint_rms(final_rho, final_phase, case)
    inversion_time = time.perf_counter() - inversion_start
    depth = dense_depth(case)
    return {
        "method": "Occam", "seed": -1, "success": np.isfinite(final_rms),
        "stopping_reason": reason, "iterations": iteration,
        "forward_evaluations": forward_calls,
        "jacobian_evaluations": jacobian_calls,
        "linear_solves": linear_solves, "fixed_lambda": float(lam),
        "inversion_time_s": inversion_time,
        "end_to_end_time_s": time.perf_counter() - end_start,
        "final_rms": final_rms, "parameters": n_model,
        "log10_model": model, "log10_rho_pred": final_rho,
        "phase_pred_deg": final_phase, "history": np.asarray(history),
        "dense_depth_m": depth,
        "dense_log10_model": interpolate_layer_model(model, case, depth),
        "device": "cpu", "accepted_step": accepted_step if history else 0.0,
    }


def _run_metrics(run: dict[str, Any], case: CaseData,
                 clean_log10_rho: np.ndarray,
                 clean_phase_deg: np.ndarray) -> dict[str, float]:
    clean_residual = np.r_[
        (run["log10_rho_pred"] - clean_log10_rho) / case.sigma_log10_rho,
        (run["phase_pred_deg"] - clean_phase_deg) / case.sigma_phase_deg,
    ]
    depth = run["dense_depth_m"]
    truth = true_log_profile(case, depth)
    squared = (run["dense_log10_model"] - truth) ** 2
    differences = np.diff(run["log10_model"])
    return {
        "noisy_data_normalized_rms": float(run["final_rms"]),
        "clean_response_normalized_rms": float(
            np.sqrt(np.mean(clean_residual ** 2))),
        "model_rmse_log10_ohm_m": float(np.sqrt(
            np.trapz(squared, depth) /
            max(float(depth[-1] - depth[0]), 1.0e-12))),
        "first_difference_roughness": float(np.mean(differences ** 2)),
        "total_variation_log10_ohm_m": float(np.sum(np.abs(differences))),
        "maximum_adjacent_contrast_log10_ohm_m": float(
            np.max(np.abs(differences))),
    }


def select_matched_occam(inr_run: dict[str, Any],
                         occam_runs: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Select the fixed-lambda Occam result closest to the INR data RMS."""
    target = max(float(inr_run["final_rms"]), 1.0e-12)
    candidates = list(occam_runs)
    if not candidates:
        raise ValueError("At least one Occam result is required.")
    return min(candidates, key=lambda run: abs(math.log(
        max(float(run["final_rms"]), 1.0e-12) / target)))


def _iqr(values: np.ndarray) -> float:
    return float(np.percentile(values, 75.0) - np.percentile(values, 25.0))


def _summarize(rows: list[dict[str, Any]], group_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    metric_names = (
        "noisy_data_normalized_rms", "clean_response_normalized_rms",
        "model_rmse_log10_ohm_m", "first_difference_roughness",
        "total_variation_log10_ohm_m",
        "maximum_adjacent_contrast_log10_ohm_m",
    )
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row[name] for name in group_keys)
        groups.setdefault(key, []).append(row)
    output = []
    for key, members in groups.items():
        summary = {name: value for name, value in zip(group_keys, key)}
        summary["number_of_noise_realizations"] = len(members)
        for metric in metric_names:
            values = np.asarray([member[metric] for member in members], dtype=float)
            summary[f"median_{metric}"] = float(np.median(values))
            summary[f"iqr_{metric}"] = _iqr(values)
        output.append(summary)
    return output


def _boxplot(axis: plt.Axes, inr_values: np.ndarray,
             occam_values: np.ndarray, ylabel: str, title: str,
             log_y: bool = False) -> None:
    boxes = axis.boxplot([inr_values, occam_values], labels=["INR", "Occam\nmatched"],
                         patch_artist=True, showfliers=True)
    for patch, color in zip(boxes["boxes"], ("#2166ac", "#b2182b")):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    if log_y and np.all(np.r_[inr_values, occam_values] > 0.0):
        axis.set_yscale("log")
    axis.set(ylabel=ylabel, title=title)
    axis.grid(True, axis="y", ls="--", alpha=0.3)


def _plot_matched_metrics(inr_rows: list[dict[str, Any]],
                          occam_rows: list[dict[str, Any]], output: Path) -> None:
    panels = (
        ("noisy_data_normalized_rms", "Normalized RMS", "Fit to noisy observations", False),
        ("clean_response_normalized_rms", "Normalized RMS", "Prediction of clean response", False),
        ("model_rmse_log10_ohm_m", "RMSE (log10 Ω m)", "Recovery of the true model", False),
        ("first_difference_roughness", "Mean squared first difference", "Model roughness", True),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    for axis, (key, ylabel, title, log_y) in zip(axes.flat, panels):
        _boxplot(axis,
                 np.asarray([row[key] for row in inr_rows]),
                 np.asarray([row[key] for row in occam_rows]),
                 ylabel, title, log_y)
    fig.suptitle("Noise robustness at approximately matched data RMS")
    fig.tight_layout()
    save_figure(fig, output / "matched_noise_robustness_metrics")


def _plot_tradeoff(all_rows: list[dict[str, Any]], lambdas: tuple[float, ...],
                   output: Path) -> None:
    inr = [row for row in all_rows if row["method"] == "INR"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(lambdas)))
    for lam, color in zip(lambdas, colors):
        rows = [row for row in all_rows if row["method"] == "Occam" and
                np.isclose(float(row["fixed_lambda"]), lam)]
        x = np.asarray([row["noisy_data_normalized_rms"] for row in rows])
        for axis, key in zip(axes, ("model_rmse_log10_ohm_m",
                                    "first_difference_roughness")):
            y = np.asarray([row[key] for row in rows])
            axis.scatter(x, y, s=18, alpha=0.35, color=color)
            axis.scatter(np.median(x), np.median(y), s=60, color=color,
                         edgecolor="black", linewidth=0.5, label=f"λ={lam:g}")
    x_inr = np.asarray([row["noisy_data_normalized_rms"] for row in inr])
    for axis, key in zip(axes, ("model_rmse_log10_ohm_m",
                                "first_difference_roughness")):
        y_inr = np.asarray([row[key] for row in inr])
        axis.scatter(x_inr, y_inr, marker="x", s=28, color="black", alpha=0.5)
        axis.scatter(np.median(x_inr), np.median(y_inr), marker="*", s=130,
                     color="black", label="INR")
        axis.set_xlabel("Noisy-data normalized RMS")
        axis.grid(True, which="both", ls="--", alpha=0.3)
    axes[0].set(ylabel="Model RMSE (log10 Ω m)", title="Data fit–model error trade-off")
    axes[1].set(ylabel="Mean squared first difference", title="Data fit–roughness trade-off")
    axes[1].set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(6, len(labels)),
               frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save_figure(fig, output / "regularization_tradeoffs")


def _plot_predictive_and_model(clean_rho: np.ndarray, clean_phase: np.ndarray,
                               frequencies: np.ndarray, truth: np.ndarray,
                               depth: np.ndarray, inr_runs: list[dict[str, Any]],
                               occam_runs: list[dict[str, Any]], output: Path) -> None:
    period = 1.0 / frequencies
    order = np.argsort(period)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5))
    for runs, color, label in ((inr_runs, "#2166ac", "INR"),
                               (occam_runs, "#b2182b", "Occam matched")):
        rho = np.percentile([run["log10_rho_pred"] for run in runs],
                            [2.5, 50.0, 97.5], axis=0)
        phase = np.percentile([run["phase_pred_deg"] for run in runs],
                              [2.5, 50.0, 97.5], axis=0)
        model = np.percentile([run["dense_log10_model"] for run in runs],
                              [2.5, 50.0, 97.5], axis=0)
        axes[0].fill_between(period[order], 10.0 ** rho[0, order],
                             10.0 ** rho[2, order], color=color, alpha=0.16)
        axes[0].plot(period[order], 10.0 ** rho[1, order], color=color,
                     lw=1.8, label=label)
        axes[1].fill_between(period[order], phase[0, order], phase[2, order],
                             color=color, alpha=0.16)
        axes[1].plot(period[order], phase[1, order], color=color,
                     lw=1.8, label=label)
        axes[2].fill_betweenx(depth, 10.0 ** model[0], 10.0 ** model[2],
                              color=color, alpha=0.16)
        axes[2].plot(10.0 ** model[1], depth, color=color, lw=1.8, label=label)
    axes[0].plot(period[order], 10.0 ** clean_rho[order], "k--", lw=1.4,
                 label="Clean response")
    axes[1].plot(period[order], clean_phase[order], "k--", lw=1.4,
                 label="Clean response")
    axes[2].plot(10.0 ** truth, depth, "k--", lw=1.5, label="True model")
    axes[0].set(xscale="log", yscale="log", xlabel="Period (s)",
                ylabel="Apparent resistivity (Ω m)", title="Predictive resistivity")
    axes[1].set(xscale="log", xlabel="Period (s)", ylabel="Phase (degrees)",
                title="Predictive phase")
    axes[2].set(xscale="log", xlabel="Resistivity (Ω m)", ylabel="Depth (m)",
                ylim=(float(depth[-1]), float(depth[0])), title="Recovered models")
    for axis in axes:
        axis.grid(True, which="both", ls="--", alpha=0.28)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Response and model variability across independent noise realizations")
    fig.tight_layout()
    save_figure(fig, output / "noise_ensemble_responses_models")


def run_regularization_noise_workflow(
        config_path: Path, result_root: Path, noise_realizations: int = 20,
        first_noise_seed: int = 1000, inr_seed: int = 0,
        lambdas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
        target_rms: float = 1.0, noise_scale: float = 1.0,
        max_epochs: int | None = None, occam_iterations: int = 30,
        device_name: str = "cpu") -> Path:
    """Run the complete synthetic noise/regularization experiment."""
    if noise_realizations < 2:
        raise ValueError("Use at least two noise realizations.")
    lambdas = tuple(float(value) for value in lambdas)
    if not lambdas or any(value <= 0.0 or not np.isfinite(value)
                          for value in lambdas):
        raise ValueError("All fixed Occam lambdas must be positive and finite.")
    configure_plotting()
    case = load_case(config_path)
    if case.true_rho is None or case.true_thickness_m is None:
        raise ValueError("The regularization study requires a configured true model.")
    if max_epochs is not None:
        case.max_epochs = max_epochs
    config = RunConfig(target_rms=target_rms, device=device_name,
                       occam_iterations=occam_iterations)
    device = configure_runtime(config)
    output = fresh_output(result_root, "regularization_noise_robustness")
    clean_rho, clean_phase = mt_forward_numpy(
        np.log10(case.true_rho), case.true_thickness_m, case.frequencies_hz)

    # Untimed framework warm-up; the same initialization is then reused so
    # only the observations change between realizations.
    warm_case = noisy_synthetic_case(
        case, clean_rho, clean_phase, first_noise_seed, noise_scale)
    invert_inr(replace(warm_case, max_epochs=1), replace(config, min_epochs=2),
               987_654, device, SUBMITTED_ARCHITECTURE)

    all_rows: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []
    inr_runs: list[dict[str, Any]] = []
    matched_occam_runs: list[dict[str, Any]] = []
    all_occam_runs: list[list[dict[str, Any]]] = []
    noise_rho: list[np.ndarray] = []
    noise_phase: list[np.ndarray] = []
    noise_table: list[dict[str, Any]] = []

    for realization in range(noise_realizations):
        noise_seed = first_noise_seed + realization
        noisy_case = noisy_synthetic_case(
            case, clean_rho, clean_phase, noise_seed, noise_scale)
        noise_rho.append(noisy_case.log10_rho_obs)
        noise_phase.append(noisy_case.phase_obs_deg)
        for index, frequency in enumerate(case.frequencies_hz):
            noise_table.append({
                "noise_realization": realization + 1,
                "noise_seed": noise_seed, "frequency_hz": float(frequency),
                "clean_log10_rho": float(clean_rho[index]),
                "noisy_log10_rho": float(noisy_case.log10_rho_obs[index]),
                "sigma_log10_rho": float(noisy_case.sigma_log10_rho[index]),
                "clean_phase_deg": float(clean_phase[index]),
                "noisy_phase_deg": float(noisy_case.phase_obs_deg[index]),
                "sigma_phase_deg": float(noisy_case.sigma_phase_deg[index]),
            })

        inr_run = invert_inr(noisy_case, config, inr_seed, device,
                             SUBMITTED_ARCHITECTURE)
        inr_runs.append(inr_run)
        inr_metrics = _run_metrics(inr_run, noisy_case, clean_rho, clean_phase)
        inr_row = {
            "noise_realization": realization + 1, "noise_seed": noise_seed,
            "method": "INR", "fixed_lambda": "",
            "matched_to_inr": True, "inr_initialization_seed": inr_seed,
            **inr_metrics, "epochs_or_iterations": int(inr_run["iterations"]),
            "inversion_time_s": float(inr_run["inversion_time_s"]),
        }
        all_rows.append(inr_row)
        matched_rows.append(inr_row.copy())

        occam_runs = []
        occam_rows = []
        for lam in lambdas:
            run = invert_occam_fixed_lambda(noisy_case, config, lam)
            metrics = _run_metrics(run, noisy_case, clean_rho, clean_phase)
            row = {
                "noise_realization": realization + 1, "noise_seed": noise_seed,
                "method": "Occam", "fixed_lambda": lam,
                "matched_to_inr": False, "inr_initialization_seed": "",
                **metrics, "epochs_or_iterations": int(run["iterations"]),
                "inversion_time_s": float(run["inversion_time_s"]),
            }
            occam_runs.append(run)
            occam_rows.append(row)
            all_rows.append(row)
        all_occam_runs.append(occam_runs)
        matched = select_matched_occam(inr_run, occam_runs)
        matched_index = next(index for index, run in enumerate(occam_runs)
                             if run is matched)
        matched_occam_runs.append(matched)
        occam_rows[matched_index]["matched_to_inr"] = True
        matched_rows.append(occam_rows[matched_index].copy())
        print(
            f"Noise {realization + 1}/{noise_realizations}, seed={noise_seed}: "
            f"INR RMS={inr_run['final_rms']:.4f}; matched Occam "
            f"lambda={matched['fixed_lambda']:g}, RMS={matched['final_rms']:.4f}")

    write_csv(output / "noise_realizations.csv", noise_table)
    write_csv(output / "all_regularization_runs.csv", all_rows)
    write_csv(output / "matched_rms_runs.csv", matched_rows)
    summaries = _summarize(all_rows, ("method", "fixed_lambda"))
    matched_summaries = _summarize(matched_rows, ("method",))
    write_csv(output / "summary_by_method_and_lambda.csv", summaries)
    write_csv(output / "matched_rms_summary.csv", matched_summaries)

    depth = inr_runs[0]["dense_depth_m"]
    truth = true_log_profile(case, depth)
    inr_models = np.asarray([run["dense_log10_model"] for run in inr_runs])
    occam_models = np.asarray(
        [run["dense_log10_model"] for run in matched_occam_runs])
    inr_q = np.percentile(inr_models, [2.5, 50.0, 97.5], axis=0)
    occam_q = np.percentile(occam_models, [2.5, 50.0, 97.5], axis=0)
    variability_rows = [{
        "depth_m": float(z), "true_log10_ohm_m": float(t),
        "inr_p2_5": float(i0), "inr_median": float(i1),
        "inr_p97_5": float(i2), "occam_matched_p2_5": float(o0),
        "occam_matched_median": float(o1), "occam_matched_p97_5": float(o2),
    } for z, t, i0, i1, i2, o0, o1, o2 in zip(
        depth, truth, inr_q[0], inr_q[1], inr_q[2],
        occam_q[0], occam_q[1], occam_q[2])]
    write_csv(output / "matched_model_variability_profiles.csv", variability_rows)

    occam_response_rho = np.asarray([
        [run["log10_rho_pred"] for run in group] for group in all_occam_runs])
    occam_response_phase = np.asarray([
        [run["phase_pred_deg"] for run in group] for group in all_occam_runs])
    occam_dense_models = np.asarray([
        [run["dense_log10_model"] for run in group] for group in all_occam_runs])
    np.savez_compressed(
        output / "regularization_noise_arrays.npz",
        fixed_lambdas=np.asarray(lambdas), frequencies_hz=case.frequencies_hz,
        dense_depth_m=depth, true_dense_log10_model=truth,
        clean_log10_rho=clean_rho, clean_phase_deg=clean_phase,
        noisy_log10_rho=np.asarray(noise_rho),
        noisy_phase_deg=np.asarray(noise_phase),
        inr_log10_rho=np.asarray([run["log10_rho_pred"] for run in inr_runs]),
        inr_phase_deg=np.asarray([run["phase_pred_deg"] for run in inr_runs]),
        inr_dense_log10_model=inr_models,
        occam_log10_rho=occam_response_rho,
        occam_phase_deg=occam_response_phase,
        occam_dense_log10_model=occam_dense_models,
        matched_occam_lambda=np.asarray(
            [run["fixed_lambda"] for run in matched_occam_runs]),
    )

    _plot_tradeoff(all_rows, lambdas, output)
    _plot_matched_metrics(
        [row for row in matched_rows if row["method"] == "INR"],
        [row for row in matched_rows if row["method"] == "Occam"], output)
    _plot_predictive_and_model(
        clean_rho, clean_phase, case.frequencies_hz, truth, depth,
        inr_runs, matched_occam_runs, output)

    run_metadata = metadata(
        case, config, "synthetic fixed-lambda regularization and noise robustness")
    run_metadata.update({
        "noise_realizations": noise_realizations,
        "noise_seed_range": [first_noise_seed,
                             first_noise_seed + noise_realizations - 1],
        "noise_scale": noise_scale, "fixed_occam_lambdas": list(lambdas),
        "inr_architecture": [1, *SUBMITTED_ARCHITECTURE, 1],
        "inr_initialization_seed_held_fixed": inr_seed,
        "matching_rule": "Occam lambda with minimum absolute log RMS ratio to the INR RMS for the same noise realization",
        "roughness_definition": "mean(diff(log10 resistivity))^2 on the common forward mesh",
        "total_variation_definition": "sum(abs(diff(log10 resistivity))) on the common forward mesh",
        "noise_definition": "independent zero-mean Gaussian perturbations in log10 apparent resistivity and phase",
        "explicit_inr_regularization": False,
    })
    write_json(output / "experiment_metadata.json", run_metadata)
    print(f"Regularization/noise-robustness results written to {output.resolve()}")
    return output
