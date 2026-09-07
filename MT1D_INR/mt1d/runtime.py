"""Reproducibility, plotting and output-directory helpers."""

from __future__ import annotations

import json
import os
import platform
import random
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .types import CaseData, RunConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_runtime(config: RunConfig) -> torch.device:
    torch.set_num_threads(max(1, config.cpu_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    requested = config.device.lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(requested)


def configure_plotting() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def fresh_output(root: Path, label: str) -> Path:
    """Create a new timestamped result folder; no prior inversion is loaded."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = root / f"{label}_{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_figure(figure: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def metadata(case: CaseData, config: RunConfig, workflow: str) -> dict[str, Any]:
    return {
        "workflow": workflow,
        "dataset": case.display_name,
        "configuration": asdict(config),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or "unavailable",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": config.device,
            "cpu_threads": config.cpu_threads,
        },
        "cache_policy": "fresh execution; prior inversion files are never loaded",
        "explicit_inr_regularization": False,
    }

