import torch

from mt1d.inr import INR1D, SUBMITTED_ARCHITECTURE


def test_submitted_architecture_parameter_count():
    model = INR1D("sigmoid", 0.0, 4.0, SUBMITTED_ARCHITECTURE)
    assert sum(parameter.numel() for parameter in model.parameters()) == 25089
    output = model(torch.tensor([[-1.0], [0.0], [1.0]]))
    assert output.shape == (3, 1)
    assert torch.all((output >= 0.0) & (output <= 4.0))

