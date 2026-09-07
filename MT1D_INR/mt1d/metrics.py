"""Performance metrics and manuscript-ready computational-cost tables."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .plots import true_log_profile
from .runtime import save_figure
from .types import CaseData, RunConfig


PERFORMANCE_METRIC_NAMES = ("MSE", "MAE", "RMSE", "R²", "Correlation", "95% CI", "SSIM")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_metrics(run: dict[str, Any], case: CaseData) -> dict[str, float]:
    rho = (run["log10_rho_pred"] - case.log10_rho_obs) / case.sigma_log10_rho
    phase = (run["phase_pred_deg"] - case.phase_obs_deg) / case.sigma_phase_deg
    output = {
        "joint_normalized_rms": float(np.sqrt(np.mean(np.r_[rho, phase] ** 2))),
        "resistivity_normalized_rms": float(np.sqrt(np.mean(rho ** 2))),
        "phase_normalized_rms": float(np.sqrt(np.mean(phase ** 2))),
        "maximum_absolute_resistivity_residual": float(np.max(np.abs(rho))),
        "maximum_absolute_phase_residual": float(np.max(np.abs(phase))),
    }
    if case.true_rho is not None:
        depth = run["dense_depth_m"]
        squared = (run["dense_log10_model"] - true_log_profile(case, depth)) ** 2
        integral = np.trapz(squared, depth)
        output["depth_averaged_log10_model_rmse"] = float(
            np.sqrt(integral / max(depth[-1] - depth[0], 1e-12)))
    return output


def performance_metrics(observed: np.ndarray,
                        predicted: np.ndarray) -> dict[str, float]:
    """Return the seven data-fit statistics used in the manuscript table.

    ``95% CI`` is the normal-approximation half-width for the mean residual,
    ``1.96 * std(residual) / sqrt(n)``.  ``SSIM`` is the global 1-D form used
    by the submitted comparison code, with C1=0.01² and C2=0.03².
    """
    observed = np.asarray(observed, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()
    if observed.shape != predicted.shape or observed.size < 2:
        raise ValueError("Observed and predicted arrays must have the same shape and at least two values.")
    if not (np.all(np.isfinite(observed)) and np.all(np.isfinite(predicted))):
        raise ValueError("Performance metrics require finite values.")

    residual = observed - predicted
    mse = float(np.mean(residual ** 2))
    ss_total = float(np.sum((observed - np.mean(observed)) ** 2))
    observed_sd = float(np.std(observed))
    predicted_sd = float(np.std(predicted))
    correlation = (float(np.corrcoef(observed, predicted)[0, 1])
                   if observed_sd > 0.0 and predicted_sd > 0.0 else float("nan"))

    mean_observed, mean_predicted = float(np.mean(observed)), float(np.mean(predicted))
    covariance = float(np.mean((observed - mean_observed) *
                               (predicted - mean_predicted)))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_denominator = ((mean_observed ** 2 + mean_predicted ** 2 + c1) *
                        (observed_sd ** 2 + predicted_sd ** 2 + c2))
    ssim = (((2.0 * mean_observed * mean_predicted + c1) *
             (2.0 * covariance + c2)) / ssim_denominator
            if ssim_denominator > 0.0 else float("nan"))

    return {
        "MSE": mse,
        "MAE": float(np.mean(np.abs(residual))),
        "RMSE": float(np.sqrt(mse)),
        "R²": float(1.0 - np.sum(residual ** 2) / ss_total) if ss_total > 0.0 else float("nan"),
        "Correlation": correlation,
        "95% CI": float(1.96 * np.std(residual) / np.sqrt(observed.size)),
        "SSIM": ssim,
    }


def manuscript_mt_metrics(case: CaseData, log10_rho_pred: np.ndarray,
                          phase_pred_deg: np.ndarray) -> dict[str, float]:
    """Reproduce the manuscript table using [log10(rho_a), phase] vectors.

    This intentionally preserves the submitted definition: log10 apparent
    resistivity and phase in degrees are concatenated before calculation.
    """
    observed = np.r_[case.log10_rho_obs, case.phase_obs_deg]
    predicted = np.r_[log10_rho_pred, phase_pred_deg]
    return performance_metrics(observed, predicted)


def _representative_response(runs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Return the response used in the corresponding publication plots."""
    if not runs:
        raise ValueError("At least one inversion run is required.")
    if runs[0]["method"] == "INR":
        selected = [run for run in runs if run["success"]] or runs
        return (np.median([run["log10_rho_pred"] for run in selected], axis=0),
                np.median([run["phase_pred_deg"] for run in selected], axis=0))
    rms = np.asarray([run["final_rms"] for run in runs], dtype=float)
    run = runs[int(np.argmin(np.abs(rms - np.median(rms))))]
    return run["log10_rho_pred"], run["phase_pred_deg"]


def performance_table(case: CaseData, method_runs: dict[str, list[dict[str, Any]]],
                      output: Path) -> None:
    """Write manuscript-style performance metrics as CSV, PNG and PDF."""
    columns: dict[str, dict[str, float]] = {}
    normalized: dict[str, dict[str, float]] = {}
    for method, runs in method_runs.items():
        rho, phase = _representative_response(runs)
        columns[method] = manuscript_mt_metrics(case, rho, phase)
        rho_residual = (rho - case.log10_rho_obs) / case.sigma_log10_rho
        phase_residual = (phase - case.phase_obs_deg) / case.sigma_phase_deg
        normalized[method] = {
            "Joint normalized RMS": float(np.sqrt(np.mean(
                np.r_[rho_residual, phase_residual] ** 2))),
            "Resistivity normalized RMS": float(np.sqrt(np.mean(rho_residual ** 2))),
            "Phase normalized RMS": float(np.sqrt(np.mean(phase_residual ** 2))),
            "Maximum |resistivity residual|": float(np.max(np.abs(rho_residual))),
            "Maximum |phase residual|": float(np.max(np.abs(phase_residual))),
        }

    rows = [{"Metric": metric, **{method: values[metric]
                                  for method, values in columns.items()}}
            for metric in PERFORMANCE_METRIC_NAMES]
    write_csv(output / f"{case.key}_performance_metrics.csv", rows)

    cells = [[row["Metric"], *[f"{float(row[method]):.4f}" for method in columns]]
             for row in rows]
    fig, axis = plt.subplots(figsize=(6.8, 3.5))
    axis.axis("off")
    table = axis.table(cellText=cells, colLabels=["Metric", *columns],
                       cellLoc="center", colLoc="center", bbox=[0.03, 0.02, 0.94, 0.84])
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#333333")
        cell.set_facecolor("#eeeeee" if row == 0 else "white")
        if row == 0:
            cell.get_text().set_fontweight("bold")
    fig.suptitle(f"{case.display_name}: MT data-fit performance metrics",
                 fontsize=13, fontweight="bold")
    save_figure(fig, output / f"{case.key}_performance_metrics")

    normalized_rows = [
        {"Metric": metric, **{method: values[metric]
                              for method, values in normalized.items()}}
        for metric in next(iter(normalized.values()))
    ]
    write_csv(output / f"{case.key}_normalized_fit_metrics.csv", normalized_rows)
    normalized_cells = [
        [row["Metric"], *[f"{float(row[method]):.4f}" for method in normalized]]
        for row in normalized_rows
    ]
    fig, axis = plt.subplots(figsize=(7.6, 3.1))
    axis.axis("off")
    table = axis.table(cellText=normalized_cells,
                       colLabels=["Metric", *normalized], cellLoc="center",
                       colLoc="center", bbox=[0.03, 0.02, 0.94, 0.80])
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#333333")
        cell.set_facecolor("#eeeeee" if row == 0 else "white")
        if row == 0:
            cell.get_text().set_fontweight("bold")
    fig.suptitle(f"{case.display_name}: uncertainty-normalized fit metrics",
                 fontsize=13, fontweight="bold")
    save_figure(fig, output / f"{case.key}_normalized_fit_metrics")


def summarize_runs(runs: list[dict[str, Any]], case: CaseData,
                   config: RunConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, run in enumerate(runs, 1):
        row: dict[str, Any] = {
            "dataset": case.display_name, "method": run["method"], "run": index,
            "seed": int(run["seed"]), "target_reached": bool(run["success"]),
            "epochs_or_iterations": int(run["iterations"]),
            "forward_evaluations": int(run["forward_evaluations"]),
            "jacobian_evaluations": int(run["jacobian_evaluations"]),
            "linear_solves": int(run["linear_solves"]),
            "inversion_time_s": float(run["inversion_time_s"]),
            "end_to_end_time_s": float(run["end_to_end_time_s"]),
            "model_or_trainable_parameters": int(run["parameters"]),
        }
        row.update(run_metrics(run, case))
        rows.append(row)
    median = lambda key: statistics.median(float(run[key]) for run in runs)
    single_run = len(runs) == 1
    summary = {
        "Dataset": case.display_name,
        "Method": runs[0]["method"],
        "Layers": int(case.midpoints_m.size),
        "Trainable parameters": int(runs[0]["parameters"]),
        "Target RMS": float(config.target_rms),
        "Final RMS": median("final_rms"),
        ("Epochs or iterations" if single_run else
         "Median epochs or iterations"): median("iterations"),
        ("Inversion time (s)" if single_run else
         "Median inversion time (s)"): median("inversion_time_s"),
        ("End-to-end time (s)" if single_run else
         "Median end-to-end time (s)"): median("end_to_end_time_s"),
    }
    return rows, summary


def cost_table(summaries: list[dict[str, Any]], output: Path) -> None:
    columns = list(summaries[0])
    labels = {
        "Trainable parameters": "Trainable\nparameters",
        "Epochs or iterations": "Epochs or\niterations",
        "Median epochs or iterations": "Median epochs\nor iterations",
        "Inversion time (s)": "Inversion\ntime (s)",
        "Median inversion time (s)": "Median inversion\ntime (s)",
        "End-to-end time (s)": "End-to-end\ntime (s)",
        "Median end-to-end time (s)": "Median end-to-end\ntime (s)",
    }
    cells: list[list[Any]] = []
    for row in summaries:
        formatted: list[Any] = []
        for column in columns:
            value = row[column]
            if column in {"Target RMS", "Final RMS"}:
                value = f"{float(value):.3f}"
            elif "time (s)" in column:
                value = f"{float(value):.3f}"
            elif column in {"Epochs or iterations", "Median epochs or iterations"}:
                value = f"{float(value):g}"
            formatted.append(value)
        cells.append(formatted)
    write_csv(output / "computational_cost.csv", summaries)
    fig, axis = plt.subplots(figsize=(14.5, 1.8 + 0.45 * len(cells)))
    axis.axis("off")
    fig.suptitle("Computational cost of INR and Occam inversion",
                 fontsize=15, fontweight="bold")
    table = axis.table(cellText=cells, colLabels=[labels.get(c, c) for c in columns],
                       cellLoc="center", colLoc="center", bbox=[0, 0, 1, 0.78])
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#333333")
        cell.set_facecolor("#eeeeee" if row == 0 else "white")
        if row == 0:
            cell.get_text().set_fontweight("bold")
    save_figure(fig, output / "computational_cost")
