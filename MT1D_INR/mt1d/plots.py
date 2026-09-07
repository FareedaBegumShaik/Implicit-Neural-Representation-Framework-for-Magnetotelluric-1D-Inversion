"""Publication-style plots for individual and comparative workflows."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .runtime import save_figure
from .types import CaseData, RunConfig


def observation_errors(case: CaseData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observed = 10.0 ** case.log10_rho_obs
    low = observed - 10.0 ** (case.log10_rho_obs - case.sigma_log10_rho)
    high = 10.0 ** (case.log10_rho_obs + case.sigma_log10_rho) - observed
    return observed, low, high


def true_log_profile(case: CaseData, depth: np.ndarray) -> np.ndarray:
    if case.true_rho is None or case.true_thickness_m is None:
        raise ValueError("This dataset has no true model.")
    interfaces = np.cumsum(case.true_thickness_m)
    return np.log10(case.true_rho[np.searchsorted(interfaces, depth, side="right")])


def _x(case: CaseData, log_values: np.ndarray) -> np.ndarray:
    return log_values if case.model_x == "log10" else 10.0 ** log_values


def format_model_axis(axis: plt.Axes, case: CaseData) -> None:
    axis.set_xlabel("log10 resistivity (Ω m)" if case.model_x == "log10" else "Resistivity (Ω m)")
    if case.model_x != "log10":
        axis.set_xscale("log")
    if case.log_depth:
        axis.set_yscale("log")
        lower = max(1e-3, min(case.boundaries_m[0], 10.0))
        axis.set_ylim(case.plot_max_depth_m, lower)
    else:
        axis.set_ylim(case.plot_max_depth_m, 0.0)
    axis.set_ylabel("Depth (m)")


def median_inr(runs: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    selected = [run for run in runs if run["success"]] or runs
    return {
        "rho": np.median([r["log10_rho_pred"] for r in selected], axis=0),
        "phase": np.median([r["phase_pred_deg"] for r in selected], axis=0),
        "model": np.median([r["dense_log10_model"] for r in selected], axis=0),
        "depth": selected[0]["dense_depth_m"],
    }


def _observations(axes: tuple[plt.Axes, plt.Axes], case: CaseData) -> tuple[np.ndarray, np.ndarray]:
    period = 1.0 / case.frequencies_hz
    order = np.argsort(period)
    observed, lower, upper = observation_errors(case)
    axes[0].errorbar(period[order], observed[order],
                     yerr=np.vstack((lower, upper))[:, order], fmt="ko", ms=3,
                     capsize=1.4, label="Observed")
    axes[1].errorbar(period[order], case.phase_obs_deg[order],
                     yerr=case.sigma_phase_deg[order], fmt="ko", ms=3,
                     capsize=1.4, label="Observed")
    return period, order


def plot_individual(case: CaseData, runs: list[dict[str, Any]], output: Path) -> None:
    method = runs[0]["method"]
    if method == "INR":
        representative = median_inr(runs)
        rho, phase, model, depth = (representative[k] for k in ("rho", "phase", "model", "depth"))
    else:
        rms_values = np.asarray([r["final_rms"] for r in runs])
        index = int(np.argmin(np.abs(rms_values - np.median(rms_values))))
        run = runs[index]
        rho, phase, model, depth = run["log10_rho_pred"], run["phase_pred_deg"], run["dense_log10_model"], run["dense_depth_m"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    period, order = _observations((axes[0], axes[1]), case)
    color = "blue" if method == "INR" else "red"
    style = "-" if method == "INR" else "--"
    axes[0].plot(period[order], 10.0 ** rho[order], color=color, ls=style, lw=2, label=method)
    axes[1].plot(period[order], phase[order], color=color, ls=style, lw=2, label=method)
    if case.true_rho is not None:
        axes[2].plot(_x(case, true_log_profile(case, depth)), depth, "k-", lw=2, label="True model")
    axes[2].plot(_x(case, model), depth, color=color, ls=style, lw=2, label=method)
    axes[0].set(xscale="log", yscale="log", xlabel="Period (s)", ylabel="Apparent resistivity (Ω m)", title="Data fit: resistivity")
    axes[1].set(xscale="log", xlabel="Period (s)", ylabel="Phase (degrees)", title="Data fit: phase")
    format_model_axis(axes[2], case)
    axes[2].set_title("Recovered model")
    for axis in axes:
        axis.grid(True, which="both", ls="--", alpha=0.28)
        axis.legend(frameon=False)
    fig.suptitle(f"{case.display_name}: {method} inversion")
    fig.tight_layout()
    save_figure(fig, output / f"{case.key}_{method.lower()}_fits_model")


def plot_individual_residuals(case: CaseData, runs: list[dict[str, Any]],
                              output: Path) -> None:
    """Plot signed uncertainty-normalized residuals for one method."""
    method = runs[0]["method"]
    if method == "INR":
        response = median_inr(runs)
        rho, phase = response["rho"], response["phase"]
    else:
        rms = np.asarray([run["final_rms"] for run in runs], dtype=float)
        run = runs[int(np.argmin(np.abs(rms - np.median(rms))))]
        rho, phase = run["log10_rho_pred"], run["phase_pred_deg"]
    period = 1.0 / case.frequencies_hz
    order = np.argsort(period)
    values = (
        ((rho - case.log10_rho_obs) / case.sigma_log10_rho,
         "Apparent-resistivity residuals"),
        ((phase - case.phase_obs_deg) / case.sigma_phase_deg,
         "Phase residuals"),
    )
    color, style = (("blue", "-") if method == "INR" else ("red", "--"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for axis, (residual, title) in zip(axes, values):
        axis.plot(period[order], residual[order], color=color, ls=style,
                  marker="o", ms=3, lw=1.3, label=method)
        axis.axhline(0.0, color="black", ls=":", lw=0.9)
        axis.set(xscale="log", xlabel="Period (s)",
                 ylabel="Signed normalized residual", title=title)
        axis.grid(True, which="both", ls="--", alpha=0.28)
        axis.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output / f"{case.key}_{method.lower()}_residuals")


def plot_convergence(case: CaseData, inr_runs: list[dict[str, Any]] | None,
                     occam_runs: list[dict[str, Any]] | None, config: RunConfig,
                     output: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.0, 4.5))
    if inr_runs:
        selected = [r for r in inr_runs if r["success"]] or inr_runs
        rms_values = np.asarray([r["final_rms"] for r in selected])
        run = selected[int(np.argmin(np.abs(rms_values - np.median(rms_values))))]
        axis.plot(np.arange(1, len(run["history"]) + 1), run["history"], "b-", lw=1.7, label="INR")
    if occam_runs:
        run = occam_runs[0]
        axis.plot(np.arange(1, len(run["history"]) + 1), run["history"], "r--o", ms=3, lw=1.5, label="Occam")
    axis.axhline(config.target_rms, color="black", ls=":", label="Target RMS")
    axis.set(xlabel="Epoch or iteration", ylabel="Joint normalized RMS", title=f"{case.display_name}: RMS convergence")
    axis.grid(True, ls="--", alpha=0.3)
    axis.legend(frameon=False)
    save_figure(fig, output / f"{case.key}_rms_convergence")


def plot_initialization_uncertainty(case: CaseData, runs: list[dict[str, Any]], output: Path) -> None:
    selected = [r for r in runs if r["success"]] or runs
    models = np.asarray([r["dense_log10_model"] for r in selected])
    q = np.percentile(models, [2.5, 50.0, 97.5], axis=0)
    depth = selected[0]["dense_depth_m"]
    fig, axis = plt.subplots(figsize=(5.6, 6.2))
    axis.fill_betweenx(depth, _x(case, q[0]), _x(case, q[2]), color="red", alpha=0.18, label="95% initialization interval")
    axis.plot(_x(case, q[1]), depth, "r-", lw=2.2, label="INR median")
    if case.true_rho is not None:
        axis.plot(_x(case, true_log_profile(case, depth)), depth, "k--", lw=1.5, label="True model")
    format_model_axis(axis, case)
    axis.set_title(f"{case.display_name}: INR initialization uncertainty")
    axis.grid(True, which="both", ls="--", alpha=0.28)
    axis.legend(frameon=False)
    save_figure(fig, output / f"{case.key}_inr_initialization_uncertainty")
    interval_path = output / f"{case.key}_initialization_interval.csv"
    with interval_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["depth_m", "p2_5_log10_ohm_m", "median_log10_ohm_m",
                         "p97_5_log10_ohm_m", "interval_width_log10_ohm_m"])
        writer.writerows(zip(depth, q[0], q[1], q[2], q[2] - q[0]))


def plot_seed_stability(case: CaseData, runs: list[dict[str, Any]], output: Path) -> None:
    """Show whether the initialization interval stabilizes as seeds are added."""
    selected = [run for run in runs if run["success"]] or runs
    n = len(selected)
    requested = [10, 20, 40, 60, 80, 100]
    counts = sorted(set([count for count in requested if count <= n] + [n]))
    rows = []
    for count in counts:
        models = np.asarray([run["dense_log10_model"] for run in selected[:count]])
        q = np.percentile(models, [2.5, 97.5], axis=0)
        width = q[1] - q[0]
        rows.append({"converged_initializations": count,
                     "mean_95_interval_width_log10_ohm_m": float(np.mean(width)),
                     "maximum_95_interval_width_log10_ohm_m": float(np.max(width))})
    with (output / f"{case.key}_seed_count_stability.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axis = plt.subplots(figsize=(6.5, 4.5))
    axis.plot([row["converged_initializations"] for row in rows],
              [row["mean_95_interval_width_log10_ohm_m"] for row in rows],
              "bo-", lw=1.8)
    axis.set(xlabel="Number of converged INR initializations",
             ylabel="Mean 95% interval width (log10 Ω m)",
             title=f"{case.display_name}: seed-count stability")
    axis.grid(True, ls="--", alpha=0.3)
    save_figure(fig, output / f"{case.key}_seed_count_stability")


def plot_comparison(case: CaseData, inr_runs: list[dict[str, Any]],
                    occam_runs: list[dict[str, Any]], output: Path) -> None:
    inr, occam = median_inr(inr_runs), occam_runs[0]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5))
    period, order = _observations((axes[0], axes[1]), case)
    axes[0].plot(period[order], 10.0 ** inr["rho"][order], "b-", lw=2, label="INR")
    axes[0].plot(period[order], 10.0 ** occam["log10_rho_pred"][order], "r--", lw=2, label="Occam")
    axes[1].plot(period[order], inr["phase"][order], "b-", lw=2, label="INR")
    axes[1].plot(period[order], occam["phase_pred_deg"][order], "r--", lw=2, label="Occam")
    if case.true_rho is not None:
        axes[2].plot(_x(case, true_log_profile(case, inr["depth"])), inr["depth"], "k-", lw=2, label="True model")
    axes[2].plot(_x(case, inr["model"]), inr["depth"], "b-", lw=2, label="INR")
    axes[2].plot(_x(case, occam["dense_log10_model"]), occam["dense_depth_m"], "r--", lw=2, label="Occam")
    axes[0].set(xscale="log", yscale="log", xlabel="Period (s)", ylabel="Apparent resistivity (Ω m)", title="MT data fit: resistivity")
    axes[1].set(xscale="log", xlabel="Period (s)", ylabel="Phase (degrees)", title="MT data fit: phase")
    format_model_axis(axes[2], case)
    axes[2].set_title("Recovered model")
    for axis in axes:
        axis.grid(True, which="both", ls="--", alpha=0.28)
        axis.legend(frameon=False)
    fig.suptitle(f"{case.display_name}: common-target INR and Occam comparison")
    fig.tight_layout()
    save_figure(fig, output / f"{case.key}_comparison")


def plot_residuals(case: CaseData, inr_runs: list[dict[str, Any]],
                   occam_runs: list[dict[str, Any]], output: Path) -> None:
    inr, occam = median_inr(inr_runs), occam_runs[0]
    period, order = 1.0 / case.frequencies_hz, np.argsort(1.0 / case.frequencies_hz)
    residuals = (
        ((inr["rho"] - case.log10_rho_obs) / case.sigma_log10_rho,
         (occam["log10_rho_pred"] - case.log10_rho_obs) / case.sigma_log10_rho,
         "Apparent-resistivity residuals"),
        ((inr["phase"] - case.phase_obs_deg) / case.sigma_phase_deg,
         (occam["phase_pred_deg"] - case.phase_obs_deg) / case.sigma_phase_deg,
         "Phase residuals"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for axis, (a, b, title) in zip(axes, residuals):
        axis.plot(period[order], a[order], "bo-", ms=3, lw=1.3, label="INR")
        axis.plot(period[order], b[order], "ro--", ms=3, lw=1.3, label="Occam")
        axis.axhline(0.0, color="black", ls=":", lw=0.9)
        axis.set(xscale="log", xlabel="Period (s)", ylabel="Signed normalized residual", title=title)
        axis.grid(True, which="both", ls="--", alpha=0.28)
        axis.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output / f"{case.key}_residuals")
