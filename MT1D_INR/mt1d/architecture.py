"""Controlled synthetic study of INR width and depth."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .data import load_case
from .inr import invert_inr
from .metrics import write_csv
from .plots import observation_errors, true_log_profile
from .runtime import (configure_plotting, configure_runtime, fresh_output,
                      save_figure, write_json)
from .types import RunConfig

DEPTH_ARCHITECTURES = (
    ("1 layer", (64,)), ("2 layers", (64, 64)),
    ("3 layers", (64, 64, 64)), ("4 layers", (64, 64, 64, 64)),
    ("5 layers", (64, 64, 64, 64, 64)),
)
WIDTH_ARCHITECTURES = (
    ("tiny", (16, 16, 8)), ("small", (32, 32, 16)),
    ("medium", (64, 64, 32)), ("submitted", (128, 128, 64)),
    ("large", (256, 256, 128)),
)
GRID_DEPTHS = (1, 2, 3, 4, 5)
GRID_WIDTHS = (16, 32, 64, 128)
GRID_ARCHITECTURES = tuple(
    (f"depth {depth}, width {width}", (width,) * depth)
    for depth in GRID_DEPTHS for width in GRID_WIDTHS
)


def _network(hidden: tuple[int, ...]) -> str:
    return "-".join(map(str, (1, *hidden, 1)))


def _heatmap_text_color(value: float, matrix: np.ndarray) -> str:
    """Use black only on the bright-yellow end of a viridis heatmap."""
    finite = np.asarray(matrix, dtype=float)[np.isfinite(matrix)]
    if finite.size == 0 or not np.isfinite(value):
        return "white"
    lower, upper = float(np.min(finite)), float(np.max(finite))
    scaled = 0.0 if upper <= lower else (float(value) - lower) / (upper - lower)
    return "black" if scaled >= 0.80 else "white"


def _model_rmse(run: dict[str, Any], case: Any) -> float:
    depth = run["dense_depth_m"]
    squared = (run["dense_log10_model"] - true_log_profile(case, depth)) ** 2
    return float(np.sqrt(np.trapz(squared, depth) / (depth[-1] - depth[0])))


def _run_family(name: str, architectures: tuple[tuple[str, tuple[int, ...]], ...],
                case: Any, config: RunConfig, seeds: int, first_seed: int,
                device: Any) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []
    for architecture_index, (label, hidden) in enumerate(architectures):
        print(f"\n{name.capitalize()} study: {label}, {_network(hidden)}")
        warm = invert_inr(replace(case, max_epochs=1), replace(config, min_epochs=2),
                          900_000 + architecture_index, device, hidden)
        del warm
        runs = []
        for index in range(seeds):
            run = invert_inr(case, config, first_seed + index, device, hidden)
            runs.append(run)
            print(f"  seed={first_seed + index}: RMS={run['final_rms']:.4f}, "
                  f"epochs={run['iterations']}, time={run['inversion_time_s']:.3f} s")
        groups[label] = runs
        summaries.append({
            "study": name, "architecture": label, "network": _network(hidden),
            "hidden_layers": len(hidden), "base_width": hidden[0],
            "trainable_parameters": int(runs[0]["parameters"]),
            "median_final_rms": float(np.median([r["final_rms"] for r in runs])),
            "median_model_rmse_log10_ohm_m": float(np.median([_model_rmse(r, case) for r in runs])),
            "median_epochs": float(np.median([r["iterations"] for r in runs])),
            "median_inversion_time_s": float(np.median([r["inversion_time_s"] for r in runs])),
        })
    return groups, summaries


def _plot_family(name: str, architectures: tuple[tuple[str, tuple[int, ...]], ...],
                 groups: dict[str, list[dict[str, Any]]], summaries: list[dict[str, Any]],
                 case: Any, target: float, output: Path) -> None:
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(architectures)))
    period, order = 1.0 / case.frequencies_hz, np.argsort(1.0 / case.frequencies_hz)
    observed, low, high = observation_errors(case)
    depth = next(iter(groups.values()))[0]["dense_depth_m"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    axes[0, 0].errorbar(period[order], observed[order], yerr=np.vstack((low, high))[:, order], fmt="ko", ms=3, capsize=1.2, label="Observed")
    axes[0, 1].errorbar(period[order], case.phase_obs_deg[order], yerr=case.sigma_phase_deg[order], fmt="ko", ms=3, capsize=1.2, label="Observed")
    axes[1, 0].plot(10.0 ** true_log_profile(case, depth), depth, "k-", lw=2.2, label="True model")
    for color, (label, hidden) in zip(colors, architectures):
        runs = [r for r in groups[label] if r["success"]] or groups[label]
        rho = np.median([r["log10_rho_pred"] for r in runs], axis=0)
        phase = np.median([r["phase_pred_deg"] for r in runs], axis=0)
        model = np.median([r["dense_log10_model"] for r in runs], axis=0)
        representative = min(runs, key=lambda r: abs(r["final_rms"] - np.median([x["final_rms"] for x in runs])))
        legend = f"{label}: {_network(hidden)}"
        axes[0, 0].plot(period[order], 10.0 ** rho[order], color=color, lw=1.6, label=legend)
        axes[0, 1].plot(period[order], phase[order], color=color, lw=1.6, label=legend)
        axes[1, 0].plot(10.0 ** model, depth, color=color, lw=1.6, label=legend)
        axes[1, 1].plot(np.arange(1, len(representative["history"]) + 1), representative["history"], color=color, lw=1.3, label=legend)
    axes[0, 0].set(xscale="log", yscale="log", xlabel="Period (s)", ylabel="Apparent resistivity (Ω m)", title="Data fit: resistivity")
    axes[0, 1].set(xscale="log", xlabel="Period (s)", ylabel="Phase (degrees)", title="Data fit: phase")
    axes[1, 0].set(xscale="log", ylim=(case.plot_max_depth_m, 0), xlabel="Resistivity (Ω m)", ylabel="Depth (m)", title="Recovered models")
    axes[1, 1].axhline(target, color="black", ls=":", label="Target RMS")
    axes[1, 1].set(xlabel="Epoch", ylabel="Joint normalized RMS", title="Representative convergence")
    for axis in axes.flat:
        axis.grid(True, which="both", ls="--", alpha=0.28)
        axis.legend(frameon=False, fontsize=6.8)
    fig.suptitle(f"Synthetic INR {name} study")
    fig.tight_layout()
    save_figure(fig, output / f"{name}_data_model_convergence")

    x = np.array([s["hidden_layers"] if name == "depth" else s["base_width"] for s in summaries])
    values = (("median_inversion_time_s", "Median inversion time (s)", "Computational cost"),
              ("median_final_rms", "Median final RMS", "Data fit"),
              ("median_model_rmse_log10_ohm_m", "Model RMSE (log10 Ω m)", "Model recovery"))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    for axis, (key, ylabel, title) in zip(axes, values):
        y = np.array([s[key] for s in summaries])
        axis.plot(x, y, "o-", lw=1.8)
        if name == "width":
            axis.set_xscale("log", base=2)
        axis.set(xlabel="Hidden layers" if name == "depth" else "Base width", ylabel=ylabel, title=title)
        axis.grid(True, which="both", ls="--", alpha=0.3)
    fig.tight_layout()
    save_figure(fig, output / f"{name}_cost_accuracy")
    write_csv(output / f"{name}_architecture_summary.csv", summaries)

    columns = ["Architecture", "Network", "Hidden layers", "Parameters",
               "Final RMS", "Model RMSE", "Median epochs", "Median time (s)"]
    cells = [[row["architecture"], row["network"], row["hidden_layers"],
              f"{row['trainable_parameters']:,}", f"{row['median_final_rms']:.3f}",
              f"{row['median_model_rmse_log10_ohm_m']:.3f}",
              f"{row['median_epochs']:g}", f"{row['median_inversion_time_s']:.3f}"]
             for row in summaries]
    fig, axis = plt.subplots(figsize=(13.5, 3.8))
    axis.axis("off")
    fig.suptitle(f"Synthetic INR {name} study: computational cost", fontweight="bold")
    table = axis.table(cellText=cells, colLabels=columns, cellLoc="center",
                       colLoc="center", bbox=[0, 0, 1, 0.80])
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#333333")
        cell.set_facecolor("#eeeeee" if row == 0 else "white")
        if row == 0:
            cell.get_text().set_fontweight("bold")
    save_figure(fig, output / f"{name}_computational_cost_table")


def _plot_grid(groups: dict[str, list[dict[str, Any]]],
               summaries: list[dict[str, Any]], case: Any,
               output: Path) -> None:
    """Visualize width-depth interactions without overlaying twenty curves."""
    keys = ("median_final_rms", "median_model_rmse_log10_ohm_m",
            "median_inversion_time_s", "trainable_parameters")
    titles = ("Median final RMS", "Median model RMSE (log10 Ω m)",
              "Median inversion time (s)", "Trainable parameters")
    matrices = {key: np.full((len(GRID_DEPTHS), len(GRID_WIDTHS)), np.nan)
                for key in keys}
    for row in summaries:
        depth_index = GRID_DEPTHS.index(int(row["hidden_layers"]))
        width_index = GRID_WIDTHS.index(int(row["base_width"]))
        for key in keys:
            matrices[key][depth_index, width_index] = float(row[key])
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
    for axis, key, title in zip(axes.flat, keys, titles):
        image = axis.imshow(matrices[key], origin="lower", aspect="auto",
                            cmap="viridis")
        axis.set_xticks(range(len(GRID_WIDTHS)), GRID_WIDTHS)
        axis.set_yticks(range(len(GRID_DEPTHS)), GRID_DEPTHS)
        axis.set(xlabel="Neurons per hidden layer", ylabel="Hidden layers",
                 title=title)
        for row in range(len(GRID_DEPTHS)):
            for column in range(len(GRID_WIDTHS)):
                value = matrices[key][row, column]
                text = f"{value:,.0f}" if key == "trainable_parameters" else f"{value:.3f}"
                axis.text(column, row, text, ha="center", va="center",
                          fontsize=7,
                          color=_heatmap_text_color(value, matrices[key]))
        fig.colorbar(image, ax=axis, shrink=0.82)
    fig.suptitle("Synthetic INR width-depth interaction study", fontsize=15)
    fig.tight_layout()
    save_figure(fig, output / "grid_accuracy_cost_heatmaps")

    depth = next(iter(groups.values()))[0]["dense_depth_m"]
    truth = true_log_profile(case, depth)
    fig, axes = plt.subplots(len(GRID_DEPTHS), len(GRID_WIDTHS),
                             figsize=(12.5, 14.0), sharex=True, sharey=True)
    for row_index, number_layers in enumerate(GRID_DEPTHS):
        for column_index, width in enumerate(GRID_WIDTHS):
            axis = axes[row_index, column_index]
            label = f"depth {number_layers}, width {width}"
            runs = [run for run in groups[label] if run["success"]] or groups[label]
            model = np.median([run["dense_log10_model"] for run in runs], axis=0)
            summary = next(item for item in summaries if item["architecture"] == label)
            axis.plot(10.0 ** truth, depth, "k-", lw=1.1)
            axis.plot(10.0 ** model, depth, color="#2166ac", lw=1.25)
            axis.set_xscale("log")
            axis.set_ylim(case.plot_max_depth_m, 0.0)
            axis.grid(True, which="both", ls=":", alpha=0.25)
            axis.set_title(f"D={number_layers}, W={width}\n"
                           f"RMS={summary['median_final_rms']:.3f}; "
                           f"RMSE={summary['median_model_rmse_log10_ohm_m']:.3f}",
                           fontsize=8)
            if column_index == 0:
                axis.set_ylabel("Depth (m)")
            if row_index == len(GRID_DEPTHS) - 1:
                axis.set_xlabel("Resistivity (Ω m)")
    fig.suptitle("Recovered models for combined INR width and depth changes\n"
                 "black: true model; blue: ensemble median", fontsize=14)
    fig.tight_layout()
    save_figure(fig, output / "grid_recovered_models")
    write_csv(output / "grid_architecture_summary.csv", summaries)


def run_architecture_workflow(config_path: Path, result_root: Path,
                              study: str = "all", seeds: int = 10,
                              first_seed: int = 0, target_rms: float = 1.0,
                              device_name: str = "cpu") -> Path:
    configure_plotting()
    case = load_case(config_path)
    if case.true_rho is None:
        raise ValueError("Architecture study requires a configured true model.")
    config = RunConfig(target_rms=target_rms, device=device_name)
    device = configure_runtime(config)
    output = fresh_output(result_root, "architecture_study")
    if study == "all":
        selected = (("depth", DEPTH_ARCHITECTURES),
                    ("width", WIDTH_ARCHITECTURES),
                    ("grid", GRID_ARCHITECTURES))
    elif study == "both":
        selected = (("depth", DEPTH_ARCHITECTURES),
                    ("width", WIDTH_ARCHITECTURES))
    elif study == "grid":
        selected = (("grid", GRID_ARCHITECTURES),)
    else:
        selected = ((study, DEPTH_ARCHITECTURES if study == "depth"
                     else WIDTH_ARCHITECTURES),)
    combined = []
    for name, architectures in selected:
        groups, summaries = _run_family(name, architectures, case, config, seeds, first_seed, device)
        if name == "grid":
            _plot_grid(groups, summaries, case, output)
        else:
            _plot_family(name, architectures, groups, summaries, case, target_rms, output)
        combined.extend(summaries)
    write_csv(output / "architecture_combined_summary.csv", combined)
    write_json(output / "architecture_design.json", {
        "depth_control": "64 neurons per hidden layer; 1-5 hidden layers",
        "width_control": "three hidden layers with a 2:2:1 width ratio",
        "grid_control": "full factorial: 1-5 hidden layers x constant widths 16, 32, 64, 128",
        "grid_architectures": {label: [1, *hidden, 1]
                               for label, hidden in GRID_ARCHITECTURES},
        "submitted_architecture": [1, 128, 128, 64, 1],
        "seeds_per_architecture": seeds, "fresh_execution": True,
        "explicit_INR_regularization": False,
    })
    print(f"Architecture-study outputs written to {output.resolve()}")
    return output
