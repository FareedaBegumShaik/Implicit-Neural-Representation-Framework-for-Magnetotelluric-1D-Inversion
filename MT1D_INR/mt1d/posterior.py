"""Affine-invariant ensemble MCMC on physical layer resistivities."""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .data import load_case
from .forward import mt_forward_batch
from .inr import dense_depth, invert_inr
from .metrics import write_csv
from .occam import invert_occam
from .plots import _x, format_model_axis, observation_errors
from .runtime import (configure_plotting, configure_runtime, fresh_output,
                      save_figure, write_json)
from .types import CaseData, RunConfig


class LogPosterior:
    """Gaussian MT likelihood and stated Gaussian level/difference prior."""

    def __init__(self, case: CaseData):
        self.case = case

    def __call__(self, models: np.ndarray) -> np.ndarray:
        values = np.atleast_2d(np.asarray(models, dtype=float))
        lower, upper = self.case.posterior_bounds
        valid = np.all(np.isfinite(values), axis=1) & np.all((values >= lower) & (values <= upper), axis=1)
        result = np.full(values.shape[0], -np.inf)
        if not np.any(valid):
            return result
        models_valid = values[valid]
        rho, phase = mt_forward_batch(models_valid, self.case.thickness_m, self.case.frequencies_hz)
        residual = np.concatenate(((rho - self.case.log10_rho_obs) / self.case.sigma_log10_rho,
                                   (phase - self.case.phase_obs_deg) / self.case.sigma_phase_deg), axis=1)
        level = (models_valid - self.case.prior_mean) / self.case.prior_level_sd
        difference = np.diff(models_valid, axis=1) / self.case.prior_difference_sd
        result[valid] = -0.5 * (np.sum(residual ** 2, axis=1) +
                                np.sum(level ** 2, axis=1) + np.sum(difference ** 2, axis=1))
        return result


def _update(walkers: np.ndarray, logp: np.ndarray, group: np.ndarray,
            complement: np.ndarray, evaluator: LogPosterior,
            rng: np.random.Generator, a: float = 2.0) -> tuple[int, int]:
    partners = complement[rng.integers(0, complement.size, size=group.size)]
    z = ((a - 1.0) * rng.random(group.size) + 1.0) ** 2 / a
    proposal = walkers[partners] + z[:, None] * (walkers[group] - walkers[partners])
    proposal_logp = evaluator(proposal)
    accepted = np.log(rng.random(group.size)) < ((walkers.shape[1] - 1) * np.log(z) + proposal_logp - logp[group])
    selected = group[accepted]
    walkers[selected], logp[selected] = proposal[accepted], proposal_logp[accepted]
    return int(np.sum(accepted)), int(group.size)


def split_rhat(chain: np.ndarray) -> np.ndarray:
    half = chain.shape[0] // 2
    split = np.concatenate((chain[:half], chain[-half:]), axis=1)
    n = split.shape[0]
    means, variances = np.mean(split, axis=0), np.var(split, axis=0, ddof=1)
    between, within = n * np.var(means, axis=0, ddof=1), np.mean(variances, axis=0)
    return np.sqrt((((n - 1.0) / n) * within + between / n) / np.maximum(within, 1e-15))


def autocorrelation_time(chain: np.ndarray) -> np.ndarray:
    n_draw, _, n_parameter = chain.shape
    tau = np.ones(n_parameter)
    for parameter in range(n_parameter):
        series = chain[:, :, parameter] - np.mean(chain[:, :, parameter], axis=0, keepdims=True)
        denominator = np.sum(series ** 2, axis=0)
        positive = []
        for lag in range(1, min(n_draw // 2, 200) + 1):
            rho = float(np.mean(np.sum(series[:-lag] * series[lag:], axis=0) /
                                np.maximum(denominator, 1e-15)))
            if rho <= 0:
                break
            positive.append(rho)
        tau[parameter] = 1.0 + 2.0 * np.sum(positive)
    return tau


def _mcmc_diagnostics(chain: np.ndarray, acceptance: float
                      ) -> tuple[float, float, bool]:
    """Return max split-Rhat, minimum ESS and the diagnostic decision."""
    rhat = split_rhat(chain)
    tau = autocorrelation_time(chain)
    ess = chain.shape[0] * chain.shape[1] / tau
    max_rhat = float(np.max(rhat))
    min_ess = float(np.min(ess))
    passed = max_rhat <= 1.05 and min_ess >= 400 and 0.1 <= acceptance <= 0.8
    return max_rhat, min_ess, passed


def run_mcmc(case: CaseData, start: np.ndarray, burn: int, steps: int,
             thin: int, walkers: int | None, seed: int,
             min_steps: int = 40000, check_every: int = 20000,
             required_passes: int = 2) -> tuple[np.ndarray, dict[str, Any]]:
    """Run MCMC until diagnostics pass repeatedly or ``steps`` is exhausted.

    ``steps`` is the maximum number of production iterations. Diagnostics are
    checked every ``check_every`` iterations after ``min_steps``. Requiring
    consecutive passes guards against accepting a transient threshold crossing.
    """
    if burn < 0 or steps < 1 or thin < 1:
        raise ValueError("burn must be non-negative; steps and thin must be positive.")
    if min_steps < 1 or min_steps > steps:
        raise ValueError("min_steps must be between 1 and steps.")
    if check_every < 1 or required_passes < 1:
        raise ValueError("check_every and required_passes must be positive.")
    nwalkers = max(2 * start.size + 2, 64) if walkers is None else walkers
    if nwalkers < 2 * start.size or nwalkers % 2:
        raise ValueError("walkers must be even and at least twice the number of layers.")
    rng = np.random.default_rng(seed)
    lower, upper = case.posterior_bounds
    ensemble = np.clip(start[None, :] + rng.normal(0, 0.035, (nwalkers, start.size)),
                       lower + 1e-5, upper - 1e-5)
    evaluator = LogPosterior(case)
    logp = evaluator(ensemble)
    even, odd = np.arange(0, nwalkers, 2), np.arange(1, nwalkers, 2)
    accepted = attempted = 0
    stored: list[np.ndarray] = []
    production_steps = 0
    consecutive_passes = 0
    stopped_after_convergence = False
    started = time.perf_counter()
    for iteration in range(burn + steps):
        a, n = _update(ensemble, logp, even, odd, evaluator, rng)
        b, m = _update(ensemble, logp, odd, even, evaluator, rng)
        accepted, attempted = accepted + a + b, attempted + n + m
        if iteration >= burn:
            production_steps = iteration - burn + 1
            if (production_steps - 1) % thin == 0:
                stored.append(ensemble.copy())
            should_check = (production_steps >= min_steps and
                            (production_steps % check_every == 0 or
                             production_steps == steps))
            if should_check:
                acceptance = accepted / attempted
                max_rhat, min_ess, passed = _mcmc_diagnostics(
                    np.asarray(stored), acceptance)
                consecutive_passes = consecutive_passes + 1 if passed else 0
                print(f"MCMC diagnostic at production step {production_steps}: "
                      f"Rhat={max_rhat:.4f}, ESS={min_ess:.1f}, "
                      f"acceptance={acceptance:.3f}, "
                      f"consecutive passes={consecutive_passes}/{required_passes}")
                if consecutive_passes >= required_passes:
                    stopped_after_convergence = True
                    break
        if (iteration + 1) % 5000 == 0:
            print(f"MCMC {iteration + 1}/{burn + steps}; acceptance={accepted / attempted:.3f}")
    chain = np.asarray(stored)
    acceptance = accepted / attempted
    max_rhat, min_ess, diagnostic_thresholds_passed = _mcmc_diagnostics(
        chain, acceptance)
    passed = diagnostic_thresholds_passed and (
        stopped_after_convergence or required_passes == 1)
    return chain.reshape(-1, start.size), {
        "method": "Affine-invariant ensemble MCMC", "n_walkers": nwalkers,
        "burn_in_steps": burn, "production_steps": production_steps,
        "maximum_production_steps": steps, "thin": thin,
        "minimum_production_steps": min_steps,
        "diagnostic_check_interval": check_every,
        "required_consecutive_passes": required_passes,
        "consecutive_passes_achieved": consecutive_passes,
        "stopped_after_convergence": stopped_after_convergence,
        "posterior_samples": int(chain.shape[0] * chain.shape[1]),
        "acceptance_fraction": float(acceptance), "max_split_rhat": max_rhat,
        "minimum_effective_sample_size": min_ess,
        "elapsed_time_s": float(time.perf_counter() - started),
        "diagnostic_status": "PASS" if passed else "NOT_CONVERGED",
    }


def _interpolate(models: np.ndarray, case: CaseData, depth: np.ndarray) -> np.ndarray:
    x = np.log10(case.midpoints_m) if case.log_depth else case.midpoints_m
    xp = np.log10(depth) if case.log_depth else depth
    return np.asarray([np.interp(xp, x, model) for model in models])


def plot_posterior(case: CaseData, samples: np.ndarray, output: Path,
                   reference: dict[str, Any] | None = None,
                   reference_method: str = "") -> None:
    chosen = samples[np.linspace(0, samples.shape[0] - 1, min(3000, samples.shape[0]), dtype=int)]
    rho, phase = mt_forward_batch(chosen, case.thickness_m, case.frequencies_hz)
    rho_q, phase_q = np.percentile(rho, [2.5, 50, 97.5], axis=0), np.percentile(phase, [2.5, 50, 97.5], axis=0)
    depth = dense_depth(case, 600)
    model_q = np.percentile(_interpolate(chosen, case, depth), [2.5, 50, 97.5], axis=0)
    period, order = 1.0 / case.frequencies_hz, np.argsort(1.0 / case.frequencies_hz)
    observed, low, high = observation_errors(case)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    axes[0].fill_between(period[order], 10.0 ** rho_q[0, order], 10.0 ** rho_q[2, order], alpha=0.3, label="95% predictive interval")
    axes[0].plot(period[order], 10.0 ** rho_q[1, order], lw=2, label="Posterior median")
    axes[0].errorbar(period[order], observed[order], yerr=np.vstack((low, high))[:, order], fmt="ko", ms=3, capsize=1.3, label="Observed")
    axes[1].fill_between(period[order], phase_q[0, order], phase_q[2, order], alpha=0.3, label="95% predictive interval")
    axes[1].plot(period[order], phase_q[1, order], lw=2, label="Posterior median")
    axes[1].errorbar(period[order], case.phase_obs_deg[order], yerr=case.sigma_phase_deg[order], fmt="ko", ms=3, capsize=1.3, label="Observed")
    axes[2].fill_betweenx(depth, _x(case, model_q[0]), _x(case, model_q[2]), alpha=0.3, label="95% credible interval")
    axes[2].plot(_x(case, model_q[1]), depth, lw=2, label="Posterior median")
    if reference is not None:
        reference_model = np.interp(depth, reference["dense_depth_m"],
                                    reference["dense_log10_model"])
        axes[2].plot(_x(case, reference_model), depth, "r--", lw=1.7,
                     label=f"{reference_method.upper()} reference")
    axes[0].set(xscale="log", yscale="log", xlabel="Period (s)", ylabel="Apparent resistivity (Ω m)", title="Posterior predictive: resistivity")
    axes[1].set(xscale="log", xlabel="Period (s)", ylabel="Phase (degrees)", title="Posterior predictive: phase")
    format_model_axis(axes[2], case)
    axes[2].set_title("Bayesian model posterior")
    for axis in axes:
        axis.grid(True, which="both", ls="--", alpha=0.28)
        axis.legend(frameon=False, fontsize=7.5)
    subtitle = (f"\nMCMC initialized from {reference_method.upper()} reference"
                if reference_method else "")
    fig.suptitle(f"{case.display_name}: Bayesian posterior uncertainty{subtitle}")
    fig.tight_layout()
    save_figure(fig, output / f"{case.key}_mcmc_posterior")


def _posterior_products(case: CaseData, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    chosen = samples[np.linspace(0, samples.shape[0] - 1,
                                 min(3000, samples.shape[0]), dtype=int)]
    rho, phase = mt_forward_batch(chosen, case.thickness_m, case.frequencies_hz)
    depth = dense_depth(case, 600)
    return (np.percentile(rho, [2.5, 50, 97.5], axis=0),
            np.percentile(phase, [2.5, 50, 97.5], axis=0),
            np.percentile(_interpolate(chosen, case, depth), [2.5, 50, 97.5], axis=0),
            depth)


def plot_posterior_comparison(case: CaseData, inr_samples: np.ndarray,
                              occam_samples: np.ndarray,
                              inr_reference: dict[str, Any] | None,
                              occam_reference: dict[str, Any] | None,
                              output: Path) -> None:
    """Compare independently initialized chains targeting the same posterior."""
    inr_rho, inr_phase, inr_model, depth = _posterior_products(case, inr_samples)
    occam_rho, occam_phase, occam_model, _ = _posterior_products(case, occam_samples)
    period, order = 1.0 / case.frequencies_hz, np.argsort(1.0 / case.frequencies_hz)
    observed, low, high = observation_errors(case)
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7))

    axes[0].fill_between(period[order], 10.0 ** inr_rho[0, order],
                         10.0 ** inr_rho[2, order], color="#2166ac", alpha=0.18,
                         label="95% posterior: INR")
    axes[0].fill_between(period[order], 10.0 ** occam_rho[0, order],
                         10.0 ** occam_rho[2, order], color="#b2182b", alpha=0.16,
                         label="95% posterior: Occam")
    axes[0].plot(period[order], 10.0 ** inr_rho[1, order], color="#2166ac",
                 lw=1.8, label="Median: INR")
    axes[0].plot(period[order], 10.0 ** occam_rho[1, order], color="#b2182b",
                 ls="--", lw=1.8, label="Median: Occam")
    axes[0].errorbar(period[order], observed[order],
                     yerr=np.vstack((low, high))[:, order], fmt="ko", ms=3,
                     capsize=1.3, label="Observed")

    axes[1].fill_between(period[order], inr_phase[0, order], inr_phase[2, order],
                         color="#2166ac", alpha=0.18,
                         label="95% posterior: INR")
    axes[1].fill_between(period[order], occam_phase[0, order], occam_phase[2, order],
                         color="#b2182b", alpha=0.16,
                         label="95% posterior: Occam")
    axes[1].plot(period[order], inr_phase[1, order], color="#2166ac", lw=1.8,
                 label="Median: INR")
    axes[1].plot(period[order], occam_phase[1, order], color="#b2182b", ls="--",
                 lw=1.8, label="Median: Occam")
    axes[1].errorbar(period[order], case.phase_obs_deg[order],
                     yerr=case.sigma_phase_deg[order], fmt="ko", ms=3,
                     capsize=1.3, label="Observed")

    axes[2].fill_betweenx(depth, _x(case, inr_model[0]), _x(case, inr_model[2]),
                          color="#2166ac", alpha=0.18,
                          label="95% posterior: INR")
    axes[2].fill_betweenx(depth, _x(case, occam_model[0]), _x(case, occam_model[2]),
                          color="#b2182b", alpha=0.16,
                          label="95% posterior: Occam")
    axes[2].plot(_x(case, inr_model[1]), depth, color="#2166ac", lw=1.8,
                 label="Median: INR")
    axes[2].plot(_x(case, occam_model[1]), depth, color="#b2182b", ls="--",
                 lw=1.8, label="Median: Occam")
    if inr_reference is not None:
        axes[2].plot(_x(case, np.interp(depth, inr_reference["dense_depth_m"],
                                        inr_reference["dense_log10_model"])),
                     depth, color="#053061", ls=":", lw=1.4,
                     label="INR reference")
    if occam_reference is not None:
        axes[2].plot(_x(case, np.interp(depth, occam_reference["dense_depth_m"],
                                        occam_reference["dense_log10_model"])),
                     depth, color="#67001f", ls="-.", lw=1.4,
                     label="Occam reference")
    axes[0].set(xscale="log", yscale="log", xlabel="Period (s)",
                ylabel="Apparent resistivity (Ω m)",
                title="Posterior predictive: resistivity")
    axes[1].set(xscale="log", xlabel="Period (s)", ylabel="Phase (degrees)",
                title="Posterior predictive: phase")
    format_model_axis(axes[2], case)
    axes[2].set_title("Physical-model posterior")
    for axis in axes:
        axis.grid(True, which="both", ls="--", alpha=0.28)
        axis.legend(frameon=False, fontsize=6.7)
    fig.suptitle(f"{case.display_name}: Bayesian posterior comparison\n"
                 "independent INR- and Occam-initialized MCMC ensembles")
    fig.tight_layout()
    save_figure(fig, output / f"{case.key}_bayesian_posterior_comparison")


def run_posterior_workflow(config_path: Path, result_root: Path,
                           reference_method: str, burn: int = 20000,
                           steps: int = 250000, thin: int = 50,
                           walkers: int | None = None, seed: int = 2026,
                           target_rms: float = 1.0,
                           reference_seed: int = 0,
                           device_name: str = "cpu",
                           min_steps: int = 40000,
                           check_every: int = 20000,
                           required_passes: int = 2) -> Path:
    configure_plotting()
    case = load_case(config_path)
    reference_method = reference_method.lower()
    if reference_method not in {"inr", "occam"}:
        raise ValueError("reference_method must be 'inr' or 'occam'.")
    output = fresh_output(result_root, f"bayesian_{reference_method}_{case.key}")
    config = RunConfig(target_rms=target_rms, device=device_name)
    if reference_method == "inr":
        reference = invert_inr(case, config, reference_seed,
                               configure_runtime(config))
    else:
        reference = invert_occam(case, config)
    lower, upper = case.posterior_bounds
    start = np.clip(reference["log10_model"], lower + 1e-6, upper - 1e-6)
    samples, diagnostics = run_mcmc(
        case, start, burn, steps, thin, walkers, seed,
        min_steps, check_every, required_passes)
    q = np.percentile(samples, [2.5, 50, 97.5], axis=0)
    diagnostics.update({
        "dataset": case.display_name,
        "prior_mean_log10_ohm_m": case.prior_mean,
        "prior_level_sd_log10_ohm_m": case.prior_level_sd,
        "prior_difference_sd_log10_ohm_m": case.prior_difference_sd,
        "posterior_bounds_log10_ohm_m": list(case.posterior_bounds),
        "mean_95_interval_width_log10_ohm_m": float(np.mean(q[2] - q[0])),
        "posterior_space": "physical layer log10 resistivities, not network weights",
        "reference_method": reference_method.upper(),
        "reference_model_final_rms": float(reference["final_rms"]),
        "reference_model_iterations": int(reference["iterations"]),
        "posterior_target_note": (
            "INR- and Occam-initialized chains use the same likelihood, prior, "
            "bounds and mesh and therefore target the same physical-model posterior."
        ),
    })
    np.savez_compressed(output / "posterior_samples.npz", samples=samples,
                        layer_midpoints_m=case.midpoints_m)
    write_csv(output / "posterior_summary.csv", [{
        "depth_m": float(case.midpoints_m[i]), "p2_5_log10_ohm_m": float(q[0, i]),
        "median_log10_ohm_m": float(q[1, i]), "p97_5_log10_ohm_m": float(q[2, i]),
        "interval_width_log10_ohm_m": float(q[2, i] - q[0, i]),
    } for i in range(case.midpoints_m.size)])
    write_json(output / "mcmc_diagnostics.json", diagnostics)
    plot_posterior(case, samples, output, reference, reference_method)
    if diagnostics["diagnostic_status"] != "PASS":
        warnings.warn("MCMC diagnostics did not pass. The plot was generated, but "
                      "inspect mcmc_diagnostics.json before interpreting its intervals.")
    print(f"Bayesian outputs written to {output.resolve()}")
    return output


def run_posterior_comparison_workflow(
        config_path: Path, result_root: Path, burn: int = 20000,
        steps: int = 250000, thin: int = 50, walkers: int | None = None,
        seed: int = 2026, target_rms: float = 1.0,
        inr_reference_seed: int = 0, device_name: str = "cpu",
        min_steps: int = 40000, check_every: int = 20000,
        required_passes: int = 2) -> Path:
    """Compare two independent ensembles targeting one physical posterior."""
    configure_plotting()
    case = load_case(config_path)
    output = fresh_output(result_root, f"bayesian_comparison_{case.key}")
    config = RunConfig(target_rms=target_rms, device=device_name)
    inr_reference = invert_inr(case, config, inr_reference_seed,
                               configure_runtime(config))
    occam_reference = invert_occam(case, config)
    lower, upper = case.posterior_bounds
    inr_start = np.clip(inr_reference["log10_model"], lower + 1e-6, upper - 1e-6)
    occam_start = np.clip(occam_reference["log10_model"], lower + 1e-6, upper - 1e-6)
    print("Running MCMC initialized from the fresh INR model...")
    inr_samples, inr_diagnostics = run_mcmc(
        case, inr_start, burn, steps, thin, walkers, seed,
        min_steps, check_every, required_passes)
    print("Running MCMC initialized from the fresh Occam model...")
    occam_samples, occam_diagnostics = run_mcmc(
        case, occam_start, burn, steps, thin, walkers, seed + 1,
        min_steps, check_every, required_passes)
    inr_q = np.percentile(inr_samples, [2.5, 50, 97.5], axis=0)
    occam_q = np.percentile(occam_samples, [2.5, 50, 97.5], axis=0)
    median_difference = np.abs(inr_q[1] - occam_q[1])
    inr_width, occam_width = inr_q[2] - inr_q[0], occam_q[2] - occam_q[0]
    overlap = np.maximum(0.0, np.minimum(inr_q[2], occam_q[2]) -
                         np.maximum(inr_q[0], occam_q[0]))
    union = np.maximum(inr_q[2], occam_q[2]) - np.minimum(inr_q[0], occam_q[0])
    comparison = {
        "dataset": case.display_name,
        "posterior_definition": (
            "One physical-layer posterior with identical likelihood, Gaussian prior, "
            "bounds and mesh; only MCMC initialization differs."
        ),
        "INR_reference_RMS": float(inr_reference["final_rms"]),
        "Occam_reference_RMS": float(occam_reference["final_rms"]),
        "INR_initialized_diagnostics": inr_diagnostics,
        "Occam_initialized_diagnostics": occam_diagnostics,
        "both_chains_passed": (inr_diagnostics["diagnostic_status"] == "PASS" and
                                occam_diagnostics["diagnostic_status"] == "PASS"),
        "mean_absolute_posterior_median_difference_log10_ohm_m": float(np.mean(median_difference)),
        "maximum_absolute_posterior_median_difference_log10_ohm_m": float(np.max(median_difference)),
        "mean_INR_initialized_95_width_log10_ohm_m": float(np.mean(inr_width)),
        "mean_Occam_initialized_95_width_log10_ohm_m": float(np.mean(occam_width)),
        "mean_95_interval_overlap_fraction": float(np.mean(overlap / np.maximum(union, 1e-15))),
    }
    np.savez_compressed(output / "inr_initialized_posterior_samples.npz",
                        samples=inr_samples, layer_midpoints_m=case.midpoints_m)
    np.savez_compressed(output / "occam_initialized_posterior_samples.npz",
                        samples=occam_samples, layer_midpoints_m=case.midpoints_m)
    write_csv(output / "posterior_comparison_by_layer.csv", [{
        "depth_m": float(case.midpoints_m[index]),
        "INR_start_p2_5": float(inr_q[0, index]),
        "INR_start_median": float(inr_q[1, index]),
        "INR_start_p97_5": float(inr_q[2, index]),
        "Occam_start_p2_5": float(occam_q[0, index]),
        "Occam_start_median": float(occam_q[1, index]),
        "Occam_start_p97_5": float(occam_q[2, index]),
        "absolute_median_difference": float(median_difference[index]),
        "interval_overlap_fraction": float(overlap[index] / max(union[index], 1e-15)),
    } for index in range(case.midpoints_m.size)])
    write_json(output / "bayesian_comparison_diagnostics.json", comparison)
    plot_posterior_comparison(case, inr_samples, occam_samples,
                              inr_reference, occam_reference, output)
    if not comparison["both_chains_passed"]:
        warnings.warn("At least one MCMC ensemble did not pass diagnostics. The plot "
                      "was generated; inspect bayesian_comparison_diagnostics.json.")
    print(f"Bayesian comparison outputs written to {output.resolve()}")
    return output
