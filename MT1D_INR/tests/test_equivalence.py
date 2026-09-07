"""Checks for the one-truth longitudinal-conductance experiment."""

import numpy as np

from mt1d.equivalence import TRUE_H, TRUE_RHO, _step_model, _synthetic_case
from mt1d.forward import joint_rms, mt_forward_numpy


def test_true_middle_layer_conductance() -> None:
    assert np.isclose(TRUE_H[1] / TRUE_RHO[1], 0.25)


def test_classic_equivalent_layer_is_within_assumed_mt_errors() -> None:
    case = _synthetic_case()
    log_rho, phase = mt_forward_numpy(
        np.log10(np.array([400.0, 13.3, 1000.0])),
        np.array([30.0, 3.3]), case.frequencies_hz)
    assert np.isclose(3.3 / 13.3, 0.25, rtol=0.01)
    assert joint_rms(log_rho, phase, case) < 1.0


def test_step_model_contains_both_interfaces() -> None:
    rho, depth = _step_model(TRUE_RHO, TRUE_H)
    assert rho.shape == depth.shape == (6,)
    assert np.count_nonzero(depth == 30.0) == 2
    assert np.count_nonzero(depth == 40.0) == 2
