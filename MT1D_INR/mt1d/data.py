"""Load observations, uncertainties, mesh and priors from JSON/CSV files."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .types import CaseData


def layer_geometry(boundaries_m: np.ndarray, zmax_m: float) -> tuple[np.ndarray, np.ndarray]:
    boundaries = np.asarray(boundaries_m, dtype=float)
    if boundaries.ndim != 1 or boundaries.size < 1:
        raise ValueError("At least one layer boundary is required.")
    if boundaries[0] <= 0 or np.any(np.diff(boundaries) <= 0):
        raise ValueError("Layer boundaries must be positive and strictly increasing.")
    if not np.isclose(boundaries[-1], zmax_m):
        raise ValueError("The last boundary must equal mesh.zmax_m.")
    tops = np.r_[0.0, boundaries[:-1]]
    return np.r_[0.5 * (tops + boundaries), zmax_m], boundaries - tops


def _column(rows: list[dict[str, str]], name: str) -> np.ndarray:
    if not rows or name not in rows[0]:
        raise KeyError(f"Column '{name}' is missing from the CSV file.")
    return np.asarray([float(row[name]) for row in rows], dtype=float)


def load_case(config_path: str | Path) -> CaseData:
    config_path = Path(config_path).resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    csv_path = Path(raw["data_csv"])
    if not csv_path.is_absolute():
        csv_path = (config_path.parent / csv_path).resolve()
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    columns = raw["columns"]
    if "frequency_hz" in columns:
        frequency = _column(rows, columns["frequency_hz"])
    elif "period_s" in columns:
        frequency = 1.0 / _column(rows, columns["period_s"])
    else:
        raise ValueError("Map frequency_hz or period_s in columns.")
    if "log10_rho_app" in columns:
        log_rho = _column(rows, columns["log10_rho_app"])
    elif "rho_app_ohm_m" in columns:
        log_rho = np.log10(_column(rows, columns["rho_app_ohm_m"]))
    else:
        raise ValueError("Map log10_rho_app or rho_app_ohm_m in columns.")
    phase = _column(rows, columns["phase_deg"])
    if "sigma_log10_rho" in columns:
        sigma_rho = _column(rows, columns["sigma_log10_rho"])
    elif "rho_error_percent" in columns:
        sigma_rho = np.log10(1.0 + _column(rows, columns["rho_error_percent"]) / 100.0)
    else:
        raise ValueError("Map sigma_log10_rho or rho_error_percent in columns.")
    sigma_phase = _column(rows, columns["sigma_phase_deg"])
    lengths = {a.size for a in (frequency, log_rho, phase, sigma_rho, sigma_phase)}
    if len(lengths) != 1 or np.any(frequency <= 0) or np.any(sigma_rho <= 0) or np.any(sigma_phase <= 0):
        raise ValueError("Data columns must have equal lengths; frequency and uncertainties must be positive.")

    mesh = raw["mesh"]
    n_layers, zmax = int(mesh["n_layers"]), float(mesh["zmax_m"])
    if "boundaries_m" in mesh:
        boundaries = np.asarray(mesh["boundaries_m"], dtype=float)
    elif mesh.get("spacing", "log") == "linear":
        boundaries = np.linspace(zmax / n_layers, zmax, n_layers - 1)
    else:
        boundaries = np.geomspace(float(mesh.get("first_boundary_m", 1.0)), zmax, n_layers - 1)
    midpoints, thickness = layer_geometry(boundaries, zmax)

    inr, posterior, plot = raw.get("inr", {}), raw.get("posterior", {}), raw.get("plot", {})
    activation = inr.get("output_activation", "sigmoid")
    if activation == "sigmoid":
        low, high = map(float, inr.get("log10_output_bounds", [0.0, 4.0]))
        offset, scale = low, high - low
    elif activation == "tanh":
        offset, scale = float(inr.get("output_offset", 2.0)), float(inr.get("output_scale", 2.0))
    else:
        raise ValueError("output_activation must be sigmoid or tanh.")
    truth = raw.get("true_model")
    true_rho = None if truth is None else np.asarray(truth["rho_ohm_m"], dtype=float)
    true_h = None if truth is None else np.asarray(truth["finite_thickness_m"], dtype=float)
    if true_rho is not None and true_rho.size != true_h.size + 1:
        raise ValueError("The true model must have one more resistivity than finite thicknesses.")
    return CaseData(
        key=str(raw.get("key", csv_path.stem)).lower().replace(" ", "_"),
        display_name=str(raw.get("display_name", csv_path.stem)),
        frequencies_hz=frequency, log10_rho_obs=log_rho, phase_obs_deg=phase,
        sigma_log10_rho=sigma_rho, sigma_phase_deg=sigma_phase,
        boundaries_m=boundaries, thickness_m=thickness, midpoints_m=midpoints,
        zmax_m=zmax, plot_max_depth_m=float(plot.get("max_depth_m", zmax)),
        log_depth=bool(plot.get("log_depth", True)), model_x=str(plot.get("model_x", "log10")),
        inr_activation=activation, inr_output_offset=offset, inr_output_scale=scale,
        learning_rate=float(inr.get("learning_rate", 1e-3)),
        max_epochs=int(inr.get("max_epochs", 4000)),
        prior_mean=float(posterior.get("mean_log10_ohm_m", 2.0)),
        prior_level_sd=float(posterior.get("level_sd_log10_ohm_m", 1.0)),
        prior_difference_sd=float(posterior.get("difference_sd_log10_ohm_m", 0.35)),
        posterior_bounds=tuple(map(float, posterior.get("bounds_log10_ohm_m", [0.0, 4.0]))),
        true_rho=true_rho, true_thickness_m=true_h,
        metadata={"source_config": str(config_path), "source_data": str(csv_path)},
    )

