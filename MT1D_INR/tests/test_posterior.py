from pathlib import Path

import numpy as np

from mt1d.data import load_case
from mt1d.posterior import LogPosterior, run_posterior_comparison_workflow

ROOT = Path(__file__).resolve().parents[1]


def test_log_posterior_accepts_model_ensemble():
    case = load_case(ROOT / "configs" / "coprod.json")
    models = np.full((3, case.midpoints_m.size), case.prior_mean)
    values = LogPosterior(case)(models)
    assert values.shape == (3,)
    assert np.all(np.isfinite(values))


def test_comparison_workflow_is_available():
    assert callable(run_posterior_comparison_workflow)
