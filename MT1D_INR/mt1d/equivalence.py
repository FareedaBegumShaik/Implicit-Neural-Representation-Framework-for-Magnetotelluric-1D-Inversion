"""Single-truth INR test of lower-crustal conductance equivalence.

The synthetic Earth contains a 20-km-thick, 100 ohm m lower crust between
20 and 40 km depth, giving a longitudinal conductance of 200 S. Noise-free
responses from this model are treated as observations and inverted with the
submitted INR on a fixed 1-km forward mesh.

The comparison is strictly between the synthetic truth and the recovered INR
model and response. Independent neural initializations quantify optimization
sensitivity and the range of acceptable equivalent models; they are not a
Bayesian posterior sample.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .forward import joint_rms, mt_forward_numpy
from .inr import SUBMITTED_ARCHITECTURE, invert_inr
from .runtime import (configure_plotting, configure_runtime, fresh_output,
                      save_figure, write_json)
from .types import CaseData, RunConfig

# Synthetic reference model. Resistivity is in ohm m; thickness is in m.
TRUE_RHO = np.array([1.0e4, 100.0, 1.0e3])
TRUE_H = np.array([20.0e3, 20.0e3])

PERIOD_S = np.logspace(-3.0, 3.0, 61)
FREQUENCY_HZ = 1.0 / PERIOD_S
CRUST_BASE_M = 40.0e3
INVERSION_BASE_M = 60.0e3
CELL_THICKNESS_M = 1.0e3
RHO_ERROR_FRACTION = 0.05
SIGMA_LOG10_RHO = np.log10(1.0 + RHO_ERROR_FRACTION)
SIGMA_PHASE_DEG = np.degrees(np.arctan(RHO_ERROR_FRACTION))


def _synthetic_case() -> CaseData:
    """Return synthetic observations and the fixed INR forward mesh."""
    log_rho, phase = mt_forward_numpy(
        np.log10(TRUE_RHO), TRUE_H, FREQUENCY_HZ)
    boundaries = np.arange(CELL_THICKNESS_M, INVERSION_BASE_M + 0.5,
                           CELL_THICKNESS_M)
    thickness = np.diff(np.r_[0.0, boundaries])
    midpoints = np.r_[boundaries - 0.5 * CELL_THICKNESS_M,
                      INVERSION_BASE_M]
    return CaseData(
        key="lower_crust_equivalence",
        display_name="Lower-crustal conductance equivalence",
        frequencies_hz=FREQUENCY_HZ.copy(),
        log10_rho_obs=log_rho,
        phase_obs_deg=phase,
        sigma_log10_rho=np.full(PERIOD_S.size, SIGMA_LOG10_RHO),
        sigma_phase_deg=np.full(PERIOD_S.size, SIGMA_PHASE_DEG),
        boundaries_m=boundaries,
        thickness_m=thickness,
        midpoints_m=midpoints,
        zmax_m=INVERSION_BASE_M,
        plot_max_depth_m=INVERSION_BASE_M,
        log_depth=False,
        model_x="resistivity",
        inr_activation="sigmoid",
        inr_output_offset=0.0,
        inr_output_scale=5.0,
        learning_rate=3.0e-3,
        max_epochs=4000,
        prior_mean=3.0,
        prior_level_sd=1.0,
        prior_difference_sd=0.35,
        posterior_bounds=(0.0, 5.0),
        true_rho=TRUE_RHO.copy(),
        true_thickness_m=TRUE_H.copy(),
        metadata={
            "source": "Jones (1992), Electrical conductivity of the continental lower crust, Fig. 3-6",
            "noise_added": False,
            "uncertainty": "5% impedance-equivalent error floors",
        },
    )


def _step_model(rho: np.ndarray, h: np.ndarray,
                bottom: float = INVERSION_BASE_M) -> tuple[np.ndarray, np.ndarray]:
    """Return plotting coordinates for a piecewise-constant Earth model."""
    resistivity = np.asarray(rho, dtype=float)
    thickness = np.asarray(h, dtype=float)
    if resistivity.size != thickness.size + 1:
        raise ValueError("A layered model needs one more resistivity than thickness.")
    depth, value = [0.0], [resistivity[0]]
    for index, interface in enumerate(np.cumsum(thickness)):
        depth.extend((float(interface), float(interface)))
        value.extend((float(resistivity[index]), float(resistivity[index + 1])))
    depth.append(float(bottom))
    value.append(float(resistivity[-1]))
    return np.asarray(value), np.asarray(depth)


def _conductance_metrics(run: dict[str, Any], case: CaseData) -> dict[str, float]:
    """Summarize the recovered 20-40 km conductor on the fixed mesh."""
    centers = case.midpoints_m[:-1]
    rho = 10.0 ** np.asarray(run["log10_model"][:-1], dtype=float)
    lower = (centers >= 20.0e3) & (centers < CRUST_BASE_M)
    total_s = float(np.sum(case.thickness_m[lower] / rho[lower]))
    conductor = lower & (rho < 1.0e3)
    if not np.any(conductor):
        conductor = lower
    effective_h = float(np.sum(case.thickness_m[conductor]))
    conductive_s = float(np.sum(case.thickness_m[conductor] / rho[conductor]))
    effective_rho = effective_h / max(conductive_s, 1.0e-15)
    return {
        "lower_crust_conductance_S": total_s,
        "conductive_part_conductance_S": conductive_s,
        "effective_conductor_thickness_m": effective_h,
        "effective_conductor_resistivity_ohm_m": effective_rho,
    }


def _selected(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [run for run in runs if run["success"]] or runs


def _write_runs(path: Path, runs: list[dict[str, Any]], case: CaseData) -> None:
    fields = ("seed", "target_reached", "final_rms", "epochs", "time_s",
              "lower_crust_conductance_S", "conductive_part_conductance_S",
              "effective_conductor_thickness_m",
              "effective_conductor_resistivity_ohm_m")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            values = _conductance_metrics(run, case)
            writer.writerow({
                "seed": run["seed"], "target_reached": run["success"],
                "final_rms": run["final_rms"], "epochs": run["iterations"],
                "time_s": run["inversion_time_s"], **values,
            })


def _plot_models_and_data(case: CaseData, runs: list[dict[str, Any]],
                          output: Path) -> None:
    chosen = _selected(runs)
    depth = chosen[0]["dense_depth_m"]
    model_q = np.percentile(
        [run["dense_log10_model"] for run in chosen], [2.5, 50.0, 97.5], axis=0)
    rho_q = np.percentile(
        [run["log10_rho_pred"] for run in chosen], [2.5, 50.0, 97.5], axis=0)
    phase_q = np.percentile(
        [run["phase_pred_deg"] for run in chosen], [2.5, 50.0, 97.5], axis=0)
    true_x, true_y = _step_model(TRUE_RHO, TRUE_H)
    period, order = 1.0 / case.frequencies_hz, np.argsort(1.0 / case.frequencies_hz)
    observed = 10.0 ** case.log10_rho_obs
    factor = 10.0 ** case.sigma_log10_rho
    yerr = np.vstack((observed - observed / factor, observed * factor - observed))

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.8))
    axes[0].plot(true_x, true_y / 1000.0, "k-", lw=2.2,
                 label="Synthetic truth")
    axes[0].fill_betweenx(depth / 1000.0, 10.0 ** model_q[0],
                          10.0 ** model_q[2], color="#2166ac", alpha=0.18,
                          label="95% initialization interval")
    axes[0].plot(10.0 ** model_q[1], depth / 1000.0,
                 color="#2166ac", lw=2.0,
                 label="INR ensemble median")
    axes[0].set(xscale="log", ylim=(INVERSION_BASE_M / 1000.0, 0.0),
                xlabel="Resistivity (Ω m)", ylabel="Depth (km)",
                title="(a) True and recovered models")

    axes[1].errorbar(period[order], observed[order], yerr=yerr[:, order],
                     fmt="ko", ms=3.0, capsize=1.4, lw=0.7,
                     label="Synthetic observations")
    axes[1].fill_between(period[order], 10.0 ** rho_q[0, order],
                         10.0 ** rho_q[2, order], color="#2166ac", alpha=0.18,
                         label="95% initialization interval")
    axes[1].plot(period[order], 10.0 ** rho_q[1, order],
                 color="#2166ac", lw=2.0, label="INR-predicted response")
    axes[1].set(xscale="log", yscale="log", xlabel="Period (s)",
                ylabel="Apparent resistivity (Ω m)",
                title="(b) Apparent-resistivity fit")

    axes[2].errorbar(period[order], case.phase_obs_deg[order],
                     yerr=case.sigma_phase_deg[order], fmt="ko", ms=3.0,
                     capsize=1.4, lw=0.7, label="Synthetic observations")
    axes[2].fill_between(period[order], phase_q[0, order], phase_q[2, order],
                         color="#2166ac", alpha=0.18,
                         label="95% initialization interval")
    axes[2].plot(period[order], phase_q[1, order],
                 color="#2166ac", lw=2.0, label="INR-predicted response")
    axes[2].set(xscale="log", xlabel="Period (s)", ylabel="Phase (degrees)",
                title="(c) Phase fit")
    for axis in axes:
        axis.grid(True, which="both", ls="--", alpha=0.25)
        axis.legend(frameon=False, fontsize=7.5)
    fig.suptitle("INR recovery of a conductance-equivalent lower crust")
    fig.tight_layout()
    save_figure(fig, output / "equivalence_models_and_data")


def _plot_residuals(case: CaseData, runs: list[dict[str, Any]], output: Path) -> None:
    chosen = _selected(runs)
    rho = np.median([run["log10_rho_pred"] for run in chosen], axis=0)
    phase = np.median([run["phase_pred_deg"] for run in chosen], axis=0)
    period, order = 1.0 / case.frequencies_hz, np.argsort(1.0 / case.frequencies_hz)
    values = (
        ((rho - case.log10_rho_obs) / case.sigma_log10_rho,
         "(a) Apparent-resistivity residuals"),
        ((phase - case.phase_obs_deg) / case.sigma_phase_deg,
         "(b) Phase residuals"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2))
    for axis, (inr, title) in zip(axes, values):
        axis.plot(period[order], inr[order], "o-", color="#2166ac", ms=3,
                  lw=1.4, label="INR ensemble median")
        axis.axhline(0.0, color="black", lw=0.8)
        axis.axhspan(-1.0, 1.0, color="0.5", alpha=0.10, label="±1 uncertainty")
        axis.set(xscale="log", xlabel="Period (s)",
                 ylabel="Signed normalized residual", title=title)
        axis.grid(True, which="both", ls="--", alpha=0.25)
        axis.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output / "equivalence_normalized_residuals")


def _plot_convergence(runs: list[dict[str, Any]], target_rms: float,
                      output: Path) -> None:
    chosen = _selected(runs)
    maximum = max(len(run["history"]) for run in chosen)
    histories = np.empty((len(chosen), maximum), dtype=float)
    for index, run in enumerate(chosen):
        history = np.asarray(run["history"], dtype=float)
        histories[index, :history.size] = history
        histories[index, history.size:] = history[-1]
    quantile = np.percentile(histories, [2.5, 50.0, 97.5], axis=0)
    epoch = np.arange(1, maximum + 1)
    fig, axis = plt.subplots(figsize=(7.0, 4.6))
    axis.fill_between(epoch, quantile[0], quantile[2], color="#92c5de",
                      alpha=0.30, label="95% initialization interval")
    axis.plot(epoch, quantile[1], color="#2166ac", lw=2.0,
              label="Median convergence")
    axis.axhline(target_rms, color="black", ls="--", label="Target RMS")
    axis.set(xlabel="Epoch", ylabel="Joint normalized RMS",
             title="INR convergence across independent initializations")
    axis.set_yscale("log")
    axis.grid(True, which="both", ls="--", alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output / "equivalence_rms_convergence")


def _plot_conductance(case: CaseData, runs: list[dict[str, Any]], output: Path) -> None:
    chosen = _selected(runs)
    metrics = [_conductance_metrics(run, case) for run in chosen]
    conductance = np.asarray([row["lower_crust_conductance_S"] for row in metrics])
    rms = np.asarray([run["final_rms"] for run in chosen])
    times = np.asarray([run["inversion_time_s"] for run in chosen])

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    axes[0].hist(conductance, bins="auto", color="#4393c3", alpha=0.82,
                 edgecolor="white")
    axes[0].axvline(200.0, color="black", ls="--", lw=1.8,
                    label="True conductance: 200 S")
    axes[0].axvline(np.median(conductance), color="#2166ac", lw=2.0,
                    label=f"INR median: {np.median(conductance):.1f} S")
    axes[0].set(xlabel="Recovered 20–40 km conductance (S)", ylabel="Count",
                title="(a) Lower-crustal conductance")
    axes[0].grid(True, axis="y", ls="--", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)

    scatter = axes[1].scatter(conductance, rms, c=times,
                              cmap="viridis", s=34, edgecolor="black",
                              linewidth=0.25)
    axes[1].axvline(200.0, color="black", ls="--", lw=1.5,
                    label="True conductance")
    axes[1].axhline(1.0, color="0.35", ls=":", lw=1.5,
                    label="Target RMS")
    axes[1].set(xlabel="Recovered 20–40 km conductance (S)",
                ylabel="Final normalized RMS",
                title="(b) Fit–conductance relationship")
    axes[1].grid(True, ls="--", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    fig.colorbar(scatter, ax=axes[1], label="Inversion time (s)")
    fig.tight_layout()
    save_figure(fig, output / "equivalence_conductance_evidence")

    rows = [{"seed": run["seed"], "final_rms": run["final_rms"], **metric}
            for run, metric in zip(chosen, metrics)]
    with (output / "equivalence_conductance_by_run.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_histograms(case: CaseData, runs: list[dict[str, Any]], output: Path) -> None:
    chosen = _selected(runs)
    metrics = [_conductance_metrics(run, case) for run in chosen]
    values = (
        ([row["lower_crust_conductance_S"] for row in metrics],
         "20–40 km conductance (S)", 200.0),
        ([row["effective_conductor_resistivity_ohm_m"] for row in metrics],
         "Effective conductor resistivity (Ω m)", 100.0),
        ([run["final_rms"] for run in chosen], "Final normalized RMS", None),
        ([run["inversion_time_s"] for run in chosen], "Inversion time (s)", None),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4))
    for axis, (array, label, truth) in zip(axes.flat, values):
        data = np.asarray(array)
        axis.hist(data, bins="auto", color="#4393c3", alpha=0.82,
                  edgecolor="white")
        if truth is not None:
            axis.axvline(truth, color="black", ls="--", lw=1.7,
                         label=f"True value = {truth:g}")
        axis.axvline(np.median(data), color="#b2182b", lw=1.8,
                     label=f"Median = {np.median(data):.3g}")
        axis.set(xlabel=label, ylabel="Count")
        axis.grid(True, axis="y", alpha=0.2)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Accepted INR solutions: equivalence diagnostics")
    fig.tight_layout()
    save_figure(fig, output / "equivalence_parameter_histograms")


def _write_model_table(output: Path, runs: list[dict[str, Any]],
                       case: CaseData) -> None:
    metrics = [_conductance_metrics(run, case) for run in _selected(runs)]
    recovered = {key: float(np.median([row[key] for row in metrics]))
                 for key in metrics[0]}
    rows = [
        ("Synthetic truth", "Upper crust", "0–20", 1.0e4, 20.0, 2.0),
        ("Synthetic truth", "Lower crust", "20–40", 100.0, 20.0, 200.0),
        ("Synthetic truth", "Upper mantle", ">40", 1.0e3, np.nan, np.nan),
        ("INR ensemble median", "Effective lower crust", "20–40",
         recovered["effective_conductor_resistivity_ohm_m"],
         recovered["effective_conductor_thickness_m"] / 1000.0,
         recovered["lower_crust_conductance_S"]),
    ]
    headings = ("Model", "Region", "Depth (km)", "Resistivity (Ω m)",
                "Thickness (km)", "Conductance (S)")
    with (output / "equivalence_model_summary.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headings)
        writer.writerows(rows)
    cells = [[row[0], row[1], row[2], f"{row[3]:g}",
              "—" if np.isnan(row[4]) else f"{row[4]:g}",
              "—" if np.isnan(row[5]) else f"{row[5]:g}"] for row in rows]
    fig, axis = plt.subplots(figsize=(10.5, 3.5))
    axis.axis("off")
    table = axis.table(cellText=cells, colLabels=headings, cellLoc="center",
                       colLoc="center", bbox=[0.0, 0.0, 1.0, 0.86])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#333333")
        cell.set_facecolor("#eeeeee" if row == 0 else "white")
        if row == 0:
            cell.get_text().set_fontweight("bold")
    fig.suptitle("True model and median INR equivalent", fontweight="bold")
    save_figure(fig, output / "equivalence_model_summary")


def run_equivalence_workflow(result_root: Path, device_name: str = "cpu",
                             seeds: int = 100, first_seed: int = 0,
                             max_epochs: int = 4000,
                             target_rms: float = 1.0) -> Path:
    if seeds < 2:
        raise ValueError("At least two seeds are required for an initialization interval.")
    configure_plotting()
    output = fresh_output(result_root, "equivalence_inr_single_truth")
    case = _synthetic_case()
    case.max_epochs = max_epochs
    config = RunConfig(target_rms=target_rms, min_epochs=100,
                       patience=max_epochs, device=device_name)
    device = configure_runtime(config)

    invert_inr(replace(case, max_epochs=1), replace(config, min_epochs=2),
               900_001, device, SUBMITTED_ARCHITECTURE)
    runs: list[dict[str, Any]] = []
    for index, seed in enumerate(range(first_seed, first_seed + seeds), 1):
        run = invert_inr(case, config, seed, device, SUBMITTED_ARCHITECTURE)
        runs.append(run)
        metric = _conductance_metrics(run, case)
        print(f"Equivalence INR {index}/{seeds}, seed={seed}: "
              f"{run['inversion_time_s']:.3f} s, RMS={run['final_rms']:.4f}, "
              f"epochs={run['iterations']}, S20-40={metric['lower_crust_conductance_S']:.2f} S, "
              f"target={run['success']}")

    _write_runs(output / "equivalence_all_runs.csv", runs, case)
    chosen = _selected(runs)
    metrics = [_conductance_metrics(run, case) for run in chosen]
    conductance = np.asarray([row["lower_crust_conductance_S"] for row in metrics])
    median_metrics = {key: float(np.median([row[key] for row in metrics]))
                      for key in metrics[0]}
    median_rho = np.median([run["log10_rho_pred"] for run in chosen], axis=0)
    median_phase = np.median([run["phase_pred_deg"] for run in chosen], axis=0)
    median_response_rms = joint_rms(median_rho, median_phase, case)

    _plot_models_and_data(case, runs, output)
    _plot_residuals(case, runs, output)
    _plot_convergence(runs, target_rms, output)
    _plot_conductance(case, runs, output)
    _plot_histograms(case, runs, output)
    _write_model_table(output, runs, case)

    summary = {
        "experiment": "single-truth INR lower-crustal equivalence test",
        "synthetic_truth": "three-layer reference model",
        "interpretation": "optimization-initialization ensemble, not Bayesian posterior",
        "architecture": "1-128-128-64-1",
        "learning_rate": case.learning_rate,
        "explicit_regularization": False,
        "period_range_s": [float(PERIOD_S.min()), float(PERIOD_S.max())],
        "period_count": int(PERIOD_S.size),
        "inversion_mesh": "1-km fixed layers to 60 km plus half-space",
        "noise_added": False,
        "rho_error_fraction": RHO_ERROR_FRACTION,
        "sigma_log10_rho": float(SIGMA_LOG10_RHO),
        "sigma_phase_deg": float(SIGMA_PHASE_DEG),
        "true_model": {"rho_ohm_m": TRUE_RHO.tolist(),
                       "finite_thickness_m": TRUE_H.tolist(),
                       "lower_crust_conductance_S": 200.0},
        "requested_runs": seeds,
        "target_converged_runs": len([run for run in runs if run["success"]]),
        "target_rms": target_rms,
        "displayed_solution": "ensemble median of target-converged runs",
        "ensemble_median_response_rms": median_response_rms,
        "median_epochs": float(np.median([run["iterations"] for run in chosen])),
        "median_conductance_metrics": median_metrics,
        "median_lower_crust_conductance_S": float(np.median(conductance)),
        "p2_5_lower_crust_conductance_S": float(np.percentile(conductance, 2.5)),
        "p97_5_lower_crust_conductance_S": float(np.percentile(conductance, 97.5)),
        "median_inversion_time_s": float(np.median(
            [run["inversion_time_s"] for run in runs])),
    }
    write_json(output / "equivalence_summary.json", summary)
    print(f"Equivalence outputs written to {output.resolve()}")
    return output
