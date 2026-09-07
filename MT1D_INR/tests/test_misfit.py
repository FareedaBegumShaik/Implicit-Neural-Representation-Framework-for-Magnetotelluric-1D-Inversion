from pathlib import Path

from mt1d.data import load_case
from mt1d.forward import joint_rms

ROOT = Path(__file__).resolve().parents[1]


def test_identical_predictions_have_zero_rms():
    case = load_case(ROOT / "configs" / "synthetic.json")
    assert joint_rms(case.log10_rho_obs, case.phase_obs_deg, case) == 0.0
