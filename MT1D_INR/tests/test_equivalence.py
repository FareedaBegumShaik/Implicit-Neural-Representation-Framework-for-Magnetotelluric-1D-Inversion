"""Checks for the single-truth lower-crustal INR experiment."""

import numpy as np

from mt1d.equivalence import (PERIOD_S, TRUE_H, TRUE_RHO, _step_model,
                              _synthetic_case)
from mt1d.forward import mt_forward_numpy


def test_true_lower_crustal_conductance() -> None:
    assert np.isclose(TRUE_H[1] / TRUE_RHO[1], 200.0)


def test_true_model_has_finite_responses() -> None:
    case = _synthetic_case()
    log_rho, phase = mt_forward_numpy(
        np.log10(TRUE_RHO), TRUE_H, case.frequencies_hz)
    assert log_rho.shape == phase.shape == PERIOD_S.shape
    assert np.all(np.isfinite(log_rho))
    assert np.all(np.isfinite(phase))


def test_step_model_contains_both_true_interfaces() -> None:
    rho, depth = _step_model(TRUE_RHO, TRUE_H)
    assert rho.shape == depth.shape == (6,)
    assert np.count_nonzero(depth == 20.0e3) == 2
    assert np.count_nonzero(depth == 40.0e3) == 2


def test_period_range_and_fixed_mesh() -> None:
    case = _synthetic_case()
    assert PERIOD_S.size == 61
    assert np.isclose(PERIOD_S.min(), 1.0e-3)
    assert np.isclose(PERIOD_S.max(), 1.0e3)
    assert np.allclose(case.thickness_m, 1.0e3)
    assert case.log10_rho_obs.size == 61
