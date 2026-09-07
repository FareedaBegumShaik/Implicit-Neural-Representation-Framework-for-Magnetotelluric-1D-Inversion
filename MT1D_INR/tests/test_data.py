from pathlib import Path

from mt1d.data import load_case

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_configuration():
    case = load_case(ROOT / "configs" / "synthetic.json")
    assert case.midpoints_m.size == 40
    assert case.true_rho is not None
    assert case.frequencies_hz.size == case.log10_rho_obs.size


def test_coprod_configuration_and_depth_scale():
    case = load_case(ROOT / "configs" / "coprod.json")
    assert case.key == "coprod"
    assert case.midpoints_m.size == 25
    assert case.plot_max_depth_m == 110000.0

