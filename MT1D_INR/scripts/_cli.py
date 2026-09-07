"""Argument parsers shared by the intentionally small runnable scripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mt1d.architecture import run_architecture_workflow
from mt1d.equivalence import run_equivalence_workflow
from mt1d.posterior import (run_posterior_comparison_workflow,
                            run_posterior_workflow)
from mt1d.workflows import (run_comparison_workflow, run_inr_workflow,
                            run_occam_workflow, run_stability_workflow)

RESULTS = ROOT / "results"


def _dataset_config(dataset: str) -> Path:
    return ROOT / "configs" / f"{dataset}.json"


def inr(dataset: str) -> None:
    parser = argparse.ArgumentParser(description=f"One fresh INR inversion for {dataset}; standard plots and tables are generated.")
    parser.add_argument("--config", type=Path, default=_dataset_config(dataset))
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-rms", type=float, default=1.0)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    run_inr_workflow(args.config, args.output_root, args.seed,
                     args.target_rms, args.max_epochs, args.device)


def occam(dataset: str) -> None:
    parser = argparse.ArgumentParser(description=f"One fresh Occam inversion for {dataset}; standard plots and tables are generated.")
    parser.add_argument("--config", type=Path, default=_dataset_config(dataset))
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--target-rms", type=float, default=1.0)
    args = parser.parse_args()
    run_occam_workflow(args.config, args.output_root, args.target_rms)


def comparison(dataset: str) -> None:
    parser = argparse.ArgumentParser(description=f"Fresh common-target INR/Occam comparison for {dataset}; all comparison plots are generated.")
    parser.add_argument("--config", type=Path, default=_dataset_config(dataset))
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--inr-seed", type=int, default=0)
    parser.add_argument("--target-rms", type=float, default=1.0)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    run_comparison_workflow(args.config, args.output_root, args.inr_seed,
                            args.target_rms, args.max_epochs, args.device)


def stability(dataset: str) -> None:
    parser = argparse.ArgumentParser(
        description=f"Fresh multi-initialization INR optimization-stability study for {dataset}.")
    parser.add_argument("--config", type=Path, default=_dataset_config(dataset))
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--target-rms", type=float, default=1.0)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    run_stability_workflow(args.config, args.output_root, args.seeds,
                           args.first_seed, args.target_rms, args.max_epochs,
                           args.device)


def posterior(dataset: str, reference_method: str) -> None:
    parser = argparse.ArgumentParser(
        description=f"Fresh MCMC posterior for {dataset}, initialized from a fresh {reference_method.upper()} model.")
    parser.add_argument("--config", type=Path, default=_dataset_config(dataset))
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--burn", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--thin", type=int, default=10)
    parser.add_argument("--walkers", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--target-rms", type=float, default=1.0)
    if reference_method == "inr":
        parser.add_argument("--reference-seed", type=int, default=0,
                            help="Seed for the fresh INR reference inversion.")
        parser.add_argument("--device", choices=("cpu", "cuda", "auto"),
                            default="cpu")
    else:
        parser.set_defaults(reference_seed=0, device="cpu")
    args = parser.parse_args()
    run_posterior_workflow(args.config, args.output_root, reference_method,
                           args.burn, args.steps, args.thin, args.walkers,
                           args.seed, args.target_rms, args.reference_seed,
                           args.device)


def posterior_comparison(dataset: str) -> None:
    parser = argparse.ArgumentParser(
        description=f"Compare INR- and Occam-initialized MCMC ensembles for {dataset}.")
    parser.add_argument("--config", type=Path, default=_dataset_config(dataset))
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--burn", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--thin", type=int, default=10)
    parser.add_argument("--walkers", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--inr-reference-seed", type=int, default=0)
    parser.add_argument("--target-rms", type=float, default=1.0)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    run_posterior_comparison_workflow(
        args.config, args.output_root, args.burn, args.steps, args.thin,
        args.walkers, args.seed, args.target_rms, args.inr_reference_seed,
        args.device)


def equivalence() -> None:
    parser = argparse.ArgumentParser(
        description="One-truth, multi-initialization INR conductance-equivalence experiment.")
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=4000)
    parser.add_argument("--target-rms", type=float, default=1.0)
    args = parser.parse_args()
    run_equivalence_workflow(args.output_root, args.device, args.seeds,
                             args.first_seed, args.max_epochs, args.target_rms)


def architecture() -> None:
    parser = argparse.ArgumentParser(description="Controlled synthetic INR depth and width study.")
    parser.add_argument("--config", type=Path, default=_dataset_config("synthetic"))
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--study", choices=("all", "both", "depth", "width", "grid"),
                        default="all")
    parser.add_argument("--seeds-per-architecture", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--target-rms", type=float, default=1.0)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    run_architecture_workflow(args.config, args.output_root, args.study,
                              args.seeds_per_architecture, args.first_seed,
                              args.target_rms, args.device)
