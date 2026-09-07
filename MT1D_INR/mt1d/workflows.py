"""Fresh-run workflows used by the small scripts in ``scripts/``."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .data import load_case
from .inr import SUBMITTED_ARCHITECTURE, invert_inr
from .metrics import cost_table, performance_table, summarize_runs, write_csv
from .occam import invert_occam
from .plots import (plot_comparison, plot_convergence, plot_individual,
                    plot_individual_residuals, plot_initialization_uncertainty,
                    plot_residuals, plot_seed_stability)
from .runtime import (configure_plotting, configure_runtime, fresh_output,
                      metadata, write_json)
from .types import CaseData, RunConfig


def _save_statistics(output: Path, method: str, rows: list[dict[str, Any]],
                     summary: dict[str, Any]) -> None:
    write_csv(output / f"{method.lower()}_all_runs.csv", rows)
    write_json(output / f"{method.lower()}_summary.json", summary)


def fresh_inr_runs(case: CaseData, config: RunConfig, seeds: int,
                   first_seed: int = 0,
                   hidden: tuple[int, ...] = SUBMITTED_ARCHITECTURE) -> list[dict[str, Any]]:
    """Perform fresh initializations; no saved run is inspected or loaded."""
    if seeds < 1:
        raise ValueError("seeds must be at least one.")
    device = configure_runtime(config)
    invert_inr(replace(case, max_epochs=1), replace(config, min_epochs=2),
               900_001, device, hidden)  # untimed framework warm-up
    runs = []
    for index in range(seeds):
        seed = first_seed + index
        result = invert_inr(case, config, seed, device, hidden)
        runs.append(result)
        print(f"{case.display_name} INR {index + 1}/{seeds}, seed={seed}: "
              f"{result['inversion_time_s']:.3f} s, RMS={result['final_rms']:.4f}, "
              f"epochs={result['iterations']}, target={result['success']}")
    return runs


def fresh_occam_runs(case: CaseData, config: RunConfig, repeats: int) -> list[dict[str, Any]]:
    """Repeat Occam from scratch for robust median timing."""
    if repeats < 1:
        raise ValueError("repeats must be at least one.")
    configure_runtime(replace(config, device="cpu"))
    invert_occam(case, config)  # untimed warm-up
    runs = []
    for index in range(repeats):
        result = invert_occam(case, config)
        result["seed"] = index
        runs.append(result)
        print(f"{case.display_name} Occam {index + 1}/{repeats}: "
              f"{result['inversion_time_s']:.3f} s, RMS={result['final_rms']:.4f}, "
              f"iterations={result['iterations']}, target={result['success']}")
    return runs


def run_inr_workflow(config_path: Path, result_root: Path, seed: int = 0,
                     target_rms: float = 1.0,
                     max_epochs: int | None = None, device: str = "cpu") -> Path:
    configure_plotting()
    case = load_case(config_path)
    if max_epochs is not None:
        case.max_epochs = max_epochs
    config = RunConfig(target_rms=target_rms, device=device)
    output = fresh_output(result_root, f"inr_{case.key}")
    runs = fresh_inr_runs(case, config, 1, seed)
    plot_individual(case, runs, output)
    plot_individual_residuals(case, runs, output)
    plot_convergence(case, runs, None, config, output)
    rows, summary = summarize_runs(runs, case, config)
    _save_statistics(output, "INR", rows, summary)
    performance_table(case, {"INR": runs}, output)
    cost_table([summary], output)
    write_json(output / "run_metadata.json",
               metadata(case, config, "one fresh INR inversion"))
    print(f"All INR plots and tables written to {output.resolve()}")
    return output


def run_occam_workflow(config_path: Path, result_root: Path,
                       target_rms: float = 1.0) -> Path:
    configure_plotting()
    case = load_case(config_path)
    config = RunConfig(target_rms=target_rms, device="cpu")
    output = fresh_output(result_root, f"occam_{case.key}")
    runs = fresh_occam_runs(case, config, 1)
    plot_individual(case, runs, output)
    plot_individual_residuals(case, runs, output)
    plot_convergence(case, None, runs, config, output)
    rows, summary = summarize_runs(runs, case, config)
    _save_statistics(output, "Occam", rows, summary)
    performance_table(case, {"Occam": runs}, output)
    cost_table([summary], output)
    write_json(output / "run_metadata.json",
               metadata(case, config, "one fresh Occam inversion"))
    print(f"All Occam plots and tables written to {output.resolve()}")
    return output


def run_comparison_workflow(config_path: Path, result_root: Path,
                            inr_seed: int = 0,
                            target_rms: float = 1.0,
                            max_epochs: int | None = None,
                            device: str = "cpu") -> Path:
    configure_plotting()
    case = load_case(config_path)
    if max_epochs is not None:
        case.max_epochs = max_epochs
    config = RunConfig(target_rms=target_rms, device=device)
    output = fresh_output(result_root, f"comparison_{case.key}")
    inr_runs = fresh_inr_runs(case, config, 1, inr_seed)
    occam_runs = fresh_occam_runs(case, config, 1)
    plot_individual(case, inr_runs, output)
    plot_individual(case, occam_runs, output)
    plot_comparison(case, inr_runs, occam_runs, output)
    plot_residuals(case, inr_runs, occam_runs, output)
    plot_convergence(case, inr_runs, occam_runs, config, output)
    inr_rows, inr_summary = summarize_runs(inr_runs, case, config)
    occam_rows, occam_summary = summarize_runs(occam_runs, case, config)
    _save_statistics(output, "INR", inr_rows, inr_summary)
    _save_statistics(output, "Occam", occam_rows, occam_summary)
    performance_table(case, {"Occam": occam_runs, "INR": inr_runs}, output)
    cost_table([inr_summary, occam_summary], output)
    write_json(output / "run_metadata.json", metadata(case, config, "fresh equal-target comparison"))
    print(f"All comparison plots and tables written to {output.resolve()}")
    return output


def run_stability_workflow(config_path: Path, result_root: Path,
                           seeds: int = 100, first_seed: int = 0,
                           target_rms: float = 1.0,
                           max_epochs: int | None = None,
                           device: str = "cpu") -> Path:
    """Run only the multi-initialization INR optimization-stability study."""
    configure_plotting()
    case = load_case(config_path)
    if max_epochs is not None:
        case.max_epochs = max_epochs
    config = RunConfig(target_rms=target_rms, device=device)
    output = fresh_output(result_root, f"optimization_stability_{case.key}")
    runs = fresh_inr_runs(case, config, seeds, first_seed)
    plot_convergence(case, runs, None, config, output)
    plot_initialization_uncertainty(case, runs, output)
    plot_seed_stability(case, runs, output)
    rows, summary = summarize_runs(runs, case, config)
    _save_statistics(output, "INR", rows, summary)
    write_json(output / "run_metadata.json",
               metadata(case, config,
                        "fresh INR optimization-stability ensemble"))
    print(f"Optimization-stability results written to {output.resolve()}")
    return output
