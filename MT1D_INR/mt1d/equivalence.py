"""One-truth INR test of thin-conductor longitudinal-conductance equivalence.

The synthetic Earth is 400 ohm m / 30 m, 40 ohm m / 10 m, and a
1000 ohm m half-space. Each independent INR inversion estimates the three
resistivities and both finite-layer thicknesses. There is no explicit
roughness, conductance, thickness, or model regularization term.

The multi-seed distribution is an optimization-initialization ensemble. It
is evidence of parameter trade-off and optimization stability, not a
Bayesian posterior distribution.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from torch import nn

from .forward import joint_rms, mt_forward_numpy, mt_forward_torch
from .inr import INR1D, SUBMITTED_ARCHITECTURE, initialize_homogeneous
from .runtime import (configure_plotting, configure_runtime, fresh_output,
                      save_figure, set_seed, write_json)
from .types import CaseData, RunConfig

TRUE_RHO = np.array([400.0, 40.0, 1000.0])
TRUE_H = np.array([30.0, 10.0])
H_LO = np.array([10.0, 1.0])
H_HI = np.array([55.0, 25.0])
MODEL_DEPTH_MAX_M = 100.0


def _synthetic_case() -> CaseData:
    """Noise-free MT response with error floors defining acceptable misfit."""
    # 35 logarithmic samples over T = 10^-7 to 10^0 s.  The equivalent
    # frequency array is stored in ascending order from 10^0 to 10^7 Hz.
    frequency = np.logspace(0.0, 7.0, 35)
    log_rho, phase = mt_forward_numpy(np.log10(TRUE_RHO), TRUE_H, frequency)
    return CaseData(
        key="conductance_equivalence", display_name="Thin-conductor equivalence",
        frequencies_hz=frequency, log10_rho_obs=log_rho, phase_obs_deg=phase,
        sigma_log10_rho=np.full(frequency.size, 0.03),
        sigma_phase_deg=np.full(frequency.size, 1.0),
        boundaries_m=np.cumsum(TRUE_H), thickness_m=TRUE_H.copy(),
        midpoints_m=np.array([15.0, 35.0, 70.0]), zmax_m=MODEL_DEPTH_MAX_M,
        plot_max_depth_m=MODEL_DEPTH_MAX_M, log_depth=False,
        model_x="resistivity", inr_activation="sigmoid",
        inr_output_offset=1.0, inr_output_scale=2.35,
        learning_rate=2.0e-3, max_epochs=4000, prior_mean=2.0,
        prior_level_sd=1.0, prior_difference_sd=0.35,
        posterior_bounds=(1.0, 3.35), true_rho=TRUE_RHO.copy(),
        true_thickness_m=TRUE_H.copy(), metadata={"noise_added": False})


def _logit(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, 1.0e-6, 1.0 - 1.0e-6)
    return np.log(value / (1.0 - value))


def _physical_thickness(raw: torch.Tensor) -> torch.Tensor:
    low = torch.as_tensor(H_LO, dtype=raw.dtype, device=raw.device)
    high = torch.as_tensor(H_HI, dtype=raw.dtype, device=raw.device)
    return low + (high - low) * torch.sigmoid(raw)


def _sample_depths(thickness: torch.Tensor) -> torch.Tensor:
    h1, h2 = thickness[0], thickness[1]
    physical = torch.stack((0.5 * h1, h1 + 0.5 * h2,
                            0.5 * (h1 + h2 + MODEL_DEPTH_MAX_M)))
    return (2.0 * physical / MODEL_DEPTH_MAX_M - 1.0).unsqueeze(1)


def _initialize_network(model: INR1D, starting_log10_rho: float) -> None:
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
    initialize_homogeneous(model, starting_log10_rho)


def _invert(case: CaseData, config: RunConfig, seed: int,
            device: torch.device) -> dict[str, Any]:
    set_seed(seed)
    dtype = torch.float32
    model = INR1D(case.inr_activation, case.inr_output_offset,
                  case.inr_output_scale, SUBMITTED_ARCHITECTURE).to(device, dtype=dtype)
    _initialize_network(model, math.log10(config.starting_rho_ohm_m))
    rng = np.random.default_rng(seed)
    h0 = rng.uniform(H_LO, H_HI)
    raw_h = nn.Parameter(torch.as_tensor(
        _logit((h0 - H_LO) / (H_HI - H_LO)), dtype=dtype, device=device))
    optimizer = torch.optim.Adam((
        {"params": model.parameters(), "lr": case.learning_rate},
        {"params": [raw_h], "lr": 1.0e-2}))
    frequency = torch.as_tensor(case.frequencies_hz, dtype=dtype, device=device)
    observed_rho = torch.as_tensor(case.log10_rho_obs, dtype=dtype, device=device)
    observed_phase = torch.as_tensor(case.phase_obs_deg, dtype=dtype, device=device)
    sigma_rho = torch.as_tensor(case.sigma_log10_rho, dtype=dtype, device=device)
    sigma_phase = torch.as_tensor(case.sigma_phase_deg, dtype=dtype, device=device)
    history: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for epoch in range(1, case.max_epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        thickness = _physical_thickness(raw_h)
        log_model = model(_sample_depths(thickness)).flatten()
        pred_rho, pred_phase = mt_forward_torch(log_model, thickness, frequency)
        residual = torch.cat(((pred_rho - observed_rho) / sigma_rho,
                              (pred_phase - observed_phase) / sigma_phase))
        loss = torch.mean(residual.square())
        rms = float(torch.sqrt(loss).detach())
        history.append(rms)
        if epoch >= config.min_epochs and rms <= config.target_rms:
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    with torch.inference_mode():
        thickness = _physical_thickness(raw_h)
        log_model = model(_sample_depths(thickness)).flatten()
        pred_rho, pred_phase = mt_forward_torch(log_model, thickness, frequency)
    rho = torch.pow(10.0, log_model).cpu().numpy().astype(float)
    h = thickness.cpu().numpy().astype(float)
    pred_rho_np = pred_rho.cpu().numpy().astype(float)
    pred_phase_np = pred_phase.cpu().numpy().astype(float)
    final_rms = joint_rms(pred_rho_np, pred_phase_np, case)
    return {"seed": seed, "success": bool(final_rms <= config.target_rms),
            "rms": final_rms, "epochs": epoch, "time_s": elapsed,
            "rho": rho, "h": h, "conductance_s": float(h[1] / rho[1]),
            "log10_rho_pred": pred_rho_np, "phase_pred_deg": pred_phase_np,
            "history": np.asarray(history, dtype=float)}


def _step_model(rho: np.ndarray, h: np.ndarray,
                bottom: float = MODEL_DEPTH_MAX_M) -> tuple[np.ndarray, np.ndarray]:
    depth, value = [0.0], [rho[0]]
    for index, interface in enumerate(np.cumsum(h)):
        depth.extend((float(interface), float(interface)))
        value.extend((float(rho[index]), float(rho[index + 1])))
    depth.append(bottom)
    value.append(float(rho[-1]))
    return np.asarray(value), np.asarray(depth)


def _write_runs(path: Path, results: list[dict[str, Any]]) -> None:
    fields = ("seed", "success", "rms", "epochs", "time_s", "rho1_ohm_m",
              "rho2_ohm_m", "rho3_ohm_m", "h1_m", "h2_m",
              "middle_conductance_S")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({"seed": result["seed"], "success": result["success"],
                             "rms": result["rms"], "epochs": result["epochs"],
                             "time_s": result["time_s"],
                             "rho1_ohm_m": result["rho"][0],
                             "rho2_ohm_m": result["rho"][1],
                             "rho3_ohm_m": result["rho"][2],
                             "h1_m": result["h"][0], "h2_m": result["h"][1],
                             "middle_conductance_S": result["conductance_s"]})


def _plot_main(case: CaseData, result: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6))
    true_x, true_y = _step_model(TRUE_RHO, TRUE_H)
    recovered_x, recovered_y = _step_model(result["rho"], result["h"])
    axes[0].plot(true_x, true_y, "k-", lw=2.1, label="True")
    axes[0].plot(recovered_x, recovered_y, "r--", lw=2.1,
                 label=f"Recovered (seed {result['seed']})")
    axes[0].set(xscale="log", ylim=(MODEL_DEPTH_MAX_M, 0),
                xlabel="Resistivity (Ω m)", ylabel="Depth (m)",
                title="True and recovered models")
    period = 1.0 / case.frequencies_hz
    order = np.argsort(period)
    observed = 10.0 ** case.log10_rho_obs
    factor = 10.0 ** case.sigma_log10_rho
    yerr = np.vstack((observed - observed / factor, observed * factor - observed))
    axes[1].errorbar(period[order], observed[order], yerr=yerr[:, order],
                     fmt="ko", ms=3.0, capsize=1.5, lw=0.7, label="Synthetic data")
    axes[1].plot(period[order], 10.0 ** result["log10_rho_pred"][order],
                 "r-", lw=2.0, label="Recovered response")
    axes[1].set(xscale="log", yscale="log", xlabel="Period (s)",
                ylabel="Apparent resistivity (Ω m)",
                title="Apparent-resistivity fit")
    axes[2].errorbar(period[order], case.phase_obs_deg[order],
                     yerr=case.sigma_phase_deg[order], fmt="ko", ms=3.0,
                     capsize=1.5, lw=0.7, label="Synthetic data")
    axes[2].plot(period[order], result["phase_pred_deg"][order],
                 "r-", lw=2.0, label="Recovered response")
    axes[2].set(xscale="log", xlabel="Period (s)", ylabel="Phase (degrees)",
                title="Phase fit")
    for axis in axes:
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(frameon=False)
    fig.suptitle("INR thin-conductor equivalence test")
    fig.tight_layout()
    save_figure(fig, output / "equivalence_models_and_data")


def _plot_histograms(array: np.ndarray, output: Path) -> None:
    labels = (r"$\rho_1$ (Ω m)", r"$\rho_2$ (Ω m)", r"$\rho_3$ (Ω m)",
              r"$h_1$ (m)", r"$h_2$ (m)", "Middle-layer S (S)")
    true_values = (*TRUE_RHO, *TRUE_H, TRUE_H[1] / TRUE_RHO[1])
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.0))
    for index, (axis, label, truth) in enumerate(zip(axes.flat, labels, true_values)):
        axis.hist(array[:, index], bins="auto", color="steelblue", alpha=0.78,
                  edgecolor="white")
        axis.axvline(truth, color="black", ls="--", lw=1.8,
                    label=f"True = {truth:g}")
        axis.axvline(np.median(array[:, index]), color="firebrick", lw=1.8,
                    label=f"Median = {np.median(array[:, index]):.3g}")
        axis.set(xlabel=label, ylabel="Count")
        axis.legend(frameon=False, fontsize=7.5)
        axis.grid(True, axis="y", alpha=0.2)
    fig.suptitle("Accepted INR solutions: parameter histograms")
    fig.tight_layout()
    save_figure(fig, output / "equivalence_parameter_histograms")


def _plot_correlation(array: np.ndarray, rms: np.ndarray, output: Path) -> float:
    labels = (r"$\rho_1$", r"$\rho_2$", r"$\rho_3$", r"$h_1$", r"$h_2$", r"$S_2$")
    correlation = np.corrcoef(array, rowvar=False)
    rho2_h2 = float(correlation[1, 4])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    image = axes[0].imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
    axes[0].set(xticks=np.arange(6), yticks=np.arange(6),
                xticklabels=labels, yticklabels=labels,
                title="Pearson parameter correlation")
    for row in range(6):
        for column in range(6):
            axes[0].text(column, row, f"{correlation[row, column]:.2f}",
                         ha="center", va="center", fontsize=8,
                         color="white" if abs(correlation[row, column]) > 0.55 else "black")
    fig.colorbar(image, ax=axes[0], shrink=0.82, label="Pearson r")
    scatter = axes[1].scatter(array[:, 1], array[:, 4], c=rms, s=30,
                              cmap="viridis_r", norm=Normalize(rms.min(), rms.max()),
                              edgecolor="black", linewidth=0.25)
    rho_line = np.linspace(max(1.0, array[:, 1].min() * 0.9),
                           array[:, 1].max() * 1.1, 200)
    axes[1].plot(rho_line, (TRUE_H[1] / TRUE_RHO[1]) * rho_line,
                 "k--", lw=1.7, label=r"$h_2/\rho_2=0.25$ S")
    axes[1].plot(TRUE_RHO[1], TRUE_H[1], "r*", ms=12, label="True layer 2")
    axes[1].set(xlabel=r"Middle-layer resistivity $\rho_2$ (Ω m)",
                ylabel=r"Middle-layer thickness $h_2$ (m)",
                title=fr"Conductance trade-off ($r={rho2_h2:.3f}$)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(frameon=False)
    fig.colorbar(scatter, ax=axes[1], label="Final RMS")
    fig.tight_layout()
    save_figure(fig, output / "equivalence_correlation_evidence")
    return rho2_h2


def _plot_convergence(result: dict[str, Any], target_rms: float,
                      output: Path) -> None:
    fig, axis = plt.subplots(figsize=(6.5, 4.5))
    axis.plot(np.arange(1, result["history"].size + 1), result["history"],
              color="blue", lw=1.8, label="RMS")
    axis.axhline(target_rms, color="black", ls="--", label="Target RMS")
    axis.set(xlabel="Epoch", ylabel="RMS misfit",
             title=f"Representative INR convergence (seed {result['seed']})")
    axis.grid(True, alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output / "equivalence_rms_convergence")


def _write_layer_table(result: dict[str, Any], output: Path) -> None:
    rows = [
        ("Layer 1", TRUE_RHO[0], result["rho"][0], TRUE_H[0], result["h"][0],
         TRUE_H[0] / TRUE_RHO[0], result["h"][0] / result["rho"][0]),
        ("Layer 2", TRUE_RHO[1], result["rho"][1], TRUE_H[1], result["h"][1],
         TRUE_H[1] / TRUE_RHO[1], result["conductance_s"]),
        ("Half-space", TRUE_RHO[2], result["rho"][2], np.nan, np.nan, np.nan, np.nan)]
    headings = ("Layer", "True ρ (Ω m)", "Recovered ρ (Ω m)",
                "True h (m)", "Recovered h (m)", "True S (S)", "Recovered S (S)")
    with (output / "equivalence_layer_values.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headings)
        writer.writerows(rows)
    display = [[row[0]] + ["—" if np.isnan(value) else f"{value:.4f}" for value in row[1:]]
               for row in rows]
    fig, axis = plt.subplots(figsize=(12.5, 2.7))
    axis.axis("off")
    table = axis.table(cellText=display, colLabels=headings, cellLoc="center",
                       loc="center", colColours=["#eeeeee"] * len(headings))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)
    axis.set_title(f"True and representative recovered layer values (seed {result['seed']})", pad=12)
    fig.tight_layout()
    save_figure(fig, output / "equivalence_layer_values")


def run_equivalence_workflow(result_root: Path, device_name: str = "cpu",
                             seeds: int = 100, first_seed: int = 0,
                             max_epochs: int = 4000,
                             target_rms: float = 1.0) -> Path:
    if seeds < 2:
        raise ValueError("At least two seeds are required for correlation evidence.")
    configure_plotting()
    output = fresh_output(result_root, "equivalence")
    case = _synthetic_case()
    case.max_epochs = max_epochs
    config = RunConfig(target_rms=target_rms, min_epochs=100,
                       patience=max_epochs, device=device_name)
    device = configure_runtime(config)
    results: list[dict[str, Any]] = []
    for index, seed in enumerate(range(first_seed, first_seed + seeds), 1):
        result = _invert(case, config, seed, device)
        results.append(result)
        print(f"Equivalence INR {index}/{seeds}, seed={seed}: "
              f"{result['time_s']:.3f} s, RMS={result['rms']:.4f}, "
              f"epochs={result['epochs']}, target={result['success']}")
    _write_runs(output / "equivalence_all_runs.csv", results)
    accepted = [result for result in results if result["success"]]
    if len(accepted) < 2:
        raise RuntimeError("Fewer than two inversions reached the target. Increase "
                           "--max-epochs or use a justified larger --target-rms.")
    representative = min(accepted, key=lambda item: item["rms"])
    parameter_array = np.asarray([[*result["rho"], *result["h"], result["conductance_s"]]
                                  for result in accepted])
    rms = np.asarray([result["rms"] for result in accepted])
    rho2_h2_correlation = _plot_correlation(parameter_array, rms, output)
    _plot_histograms(parameter_array, output)
    _plot_main(case, representative, output)
    _plot_convergence(representative, target_rms, output)
    _write_layer_table(representative, output)
    true_s = float(TRUE_H[1] / TRUE_RHO[1])
    recovered_s = float(representative["conductance_s"])
    summary = {
        "experiment": "one synthetic truth inverted from multiple INR initializations",
        "interpretation": "optimization-initialization ensemble, not Bayesian posterior",
        "architecture": "1-128-128-64-1", "explicit_regularization": False,
        "true_model": {"rho_ohm_m": TRUE_RHO.tolist(),
                       "finite_layer_thickness_m": TRUE_H.tolist()},
        "requested_runs": seeds, "target_converged_runs": len(accepted),
        "target_rms": target_rms, "representative_seed": representative["seed"],
        "representative_rms": representative["rms"],
        "representative_epochs": representative["epochs"],
        "representative_time_s": representative["time_s"],
        "recovered_model": {"rho_ohm_m": representative["rho"].tolist(),
                            "finite_layer_thickness_m": representative["h"].tolist()},
        "true_middle_conductance_S": true_s,
        "recovered_middle_conductance_S": recovered_s,
        "middle_conductance_relative_error_percent": 100.0 * (recovered_s - true_s) / true_s,
        "rho2_h2_Pearson_correlation": rho2_h2_correlation,
        "median_inversion_time_s": float(np.median([r["time_s"] for r in results]))}
    write_json(output / "equivalence_summary.json", summary)
    print("\nRepresentative recovered physical model")
    print(f"Layer 1: rho={representative['rho'][0]:.4f} ohm m, h={representative['h'][0]:.4f} m")
    print(f"Layer 2: rho={representative['rho'][1]:.4f} ohm m, h={representative['h'][1]:.4f} m")
    print(f"Half-space: rho={representative['rho'][2]:.4f} ohm m")
    print(f"Middle-layer conductance: true={true_s:.6f} S, recovered={recovered_s:.6f} S")
    print(f"rho2-h2 Pearson correlation across accepted runs: {rho2_h2_correlation:.4f}")
    print(f"Equivalence outputs written to {output.resolve()}")
    return output
