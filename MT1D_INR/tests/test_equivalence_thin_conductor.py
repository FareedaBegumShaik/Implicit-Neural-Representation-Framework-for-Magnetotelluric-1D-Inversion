"""Checks for the four-layer thin-conductor INR experiment."""

import numpy as np

from mt1d.equivalence_thin_conductor import (
    CELL_THICKNESS_M, PERIOD_S, TRUE_CONDUCTOR_S, TRUE_H,
    TRUE_LOWER_CRUST_S, TRUE_RHO, _integrated_conductance, _step_model,
    _synthetic_case)
from mt1d.forward import mt_forward_numpy


def test_true_thin_conductor_values() -> None:
    assert np.allclose(TRUE_RHO, [1.0e4, 5.0, 1.0e4, 1.0e3])
    assert np.allclose(TRUE_H, [20.0e3, 1.0e3, 19.0e3])
    assert np.isclose(TRUE_CONDUCTOR_S, 200.0)
    assert np.isclose(TRUE_LOWER_CRUST_S, 201.9)


def test_true_model_has_finite_responses() -> None:
    case = _synthetic_case()
    log_rho, phase = mt_forward_numpy(
        np.log10(TRUE_RHO), TRUE_H, case.frequencies_hz)
    assert log_rho.shape == phase.shape == PERIOD_S.shape
    assert np.all(np.isfinite(log_rho))
    assert np.all(np.isfinite(phase))


def test_step_model_contains_three_interfaces() -> None:
    rho, depth = _step_model(TRUE_RHO, TRUE_H)
    assert rho.shape == depth.shape == (8,)
    for interface in (20.0e3, 21.0e3, 40.0e3):
        assert np.count_nonzero(depth == interface) == 2


def test_period_range_and_mesh_resolution() -> None:
    case = _synthetic_case()
    assert PERIOD_S.size == 61
    assert np.isclose(PERIOD_S.min(), 1.0e-3)
    assert np.isclose(PERIOD_S.max(), 1.0e3)
    assert np.allclose(case.thickness_m, CELL_THICKNESS_M)
    assert np.count_nonzero(
        (case.midpoints_m[:-1] >= 20.0e3) &
        (case.midpoints_m[:-1] < 21.0e3)) == 4


def test_conductance_integral_for_true_dense_model() -> None:
    depth = np.linspace(0.0, 60.0e3, 2401)
    log_rho = np.empty_like(depth)
    log_rho[depth < 20.0e3] = np.log10(1.0e4)
    log_rho[(depth >= 20.0e3) & (depth <= 21.0e3)] = np.log10(5.0)
    log_rho[(depth > 21.0e3) & (depth < 40.0e3)] = np.log10(1.0e4)
    log_rho[depth >= 40.0e3] = np.log10(1.0e3)
    target = _integrated_conductance(depth, log_rho, 20.0e3, 21.0e3)
    assert np.isclose(target, TRUE_CONDUCTOR_S, rtol=0.01)
