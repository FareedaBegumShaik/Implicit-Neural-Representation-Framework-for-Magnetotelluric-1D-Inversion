import numpy as np

from mt1d.forward import mt_forward_numpy


def test_uniform_halfspace_response():
    frequency = np.logspace(-3, 3, 13)
    log_rho, phase = mt_forward_numpy(np.array([2.0]), np.array([]), frequency)
    assert np.allclose(log_rho, 2.0, atol=1e-12)
    assert np.allclose(phase, 45.0, atol=1e-12)


def test_layer_count_is_validated():
    try:
        mt_forward_numpy(np.array([2.0, 2.0]), np.array([]), np.array([1.0]))
    except ValueError:
        return
    raise AssertionError("Expected an invalid model/thickness combination to fail")

