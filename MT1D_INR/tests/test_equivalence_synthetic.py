"""Checks for the original thin-conductor equivalence experiment."""

import numpy as np

from mt1d.equivalence_synthetic import (FREQUENCY_HZ, PERIOD_S, TRUE_H,
                                        TRUE_RHO, _synthetic_case)


def test_original_synthetic_model() -> None:
    assert np.allclose(TRUE_RHO, [400.0, 40.0, 1000.0])
    assert np.allclose(TRUE_H, [30.0, 10.0])
    assert np.isclose(TRUE_H[1] / TRUE_RHO[1], 0.25)


def test_original_period_sampling() -> None:
    assert PERIOD_S.size == 25
    assert np.isclose(PERIOD_S.min(), 1.0e-5)
    assert np.isclose(PERIOD_S.max(), 1.0)
    assert np.allclose(FREQUENCY_HZ, 1.0 / PERIOD_S)


def test_original_case_shapes() -> None:
    case = _synthetic_case()
    assert case.log10_rho_obs.shape == PERIOD_S.shape
    assert case.phase_obs_deg.shape == PERIOD_S.shape
    assert np.all(np.isfinite(case.log10_rho_obs))
    assert np.all(np.isfinite(case.phase_obs_deg))
