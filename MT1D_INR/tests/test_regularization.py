from dataclasses import replace

import numpy as np
import pytest

from mt1d.data import load_case
from mt1d.regularization import (noisy_synthetic_case,
                                 select_matched_occam)


def _synthetic_case():
    return load_case("configs/synthetic.json")


def test_noise_realization_is_reproducible_and_scales_uncertainty():
    case = _synthetic_case()
    clean_rho = np.zeros_like(case.log10_rho_obs)
    clean_phase = np.zeros_like(case.phase_obs_deg)
    first = noisy_synthetic_case(case, clean_rho, clean_phase, 123, 2.0)
    second = noisy_synthetic_case(case, clean_rho, clean_phase, 123, 2.0)
    assert np.array_equal(first.log10_rho_obs, second.log10_rho_obs)
    assert np.array_equal(first.phase_obs_deg, second.phase_obs_deg)
    assert np.allclose(first.sigma_log10_rho, 2.0 * case.sigma_log10_rho)
    assert np.allclose(first.sigma_phase_deg, 2.0 * case.sigma_phase_deg)


def test_invalid_noise_scale_is_rejected():
    case = _synthetic_case()
    with pytest.raises(ValueError):
        noisy_synthetic_case(case, case.log10_rho_obs, case.phase_obs_deg,
                             seed=0, noise_scale=0.0)


def test_matched_occam_uses_closest_rms_ratio():
    inr = {"final_rms": 1.0}
    candidates = [
        {"final_rms": 0.5, "fixed_lambda": 1.0},
        {"final_rms": 0.95, "fixed_lambda": 10.0},
        {"final_rms": 1.4, "fixed_lambda": 100.0},
    ]
    assert select_matched_occam(inr, candidates)["fixed_lambda"] == 10.0
