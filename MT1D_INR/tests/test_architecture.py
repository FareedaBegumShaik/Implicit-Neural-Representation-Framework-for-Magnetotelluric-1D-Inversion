from mt1d.architecture import (GRID_ARCHITECTURES, GRID_DEPTHS, GRID_WIDTHS,
                               WIDTH_ARCHITECTURES)


def test_width_depth_grid_is_full_factorial():
    assert len(GRID_ARCHITECTURES) == len(GRID_DEPTHS) * len(GRID_WIDTHS) == 20
    assert len({hidden for _, hidden in GRID_ARCHITECTURES}) == 20


def test_submitted_network_is_in_width_study():
    assert ("submitted", (128, 128, 64)) in WIDTH_ARCHITECTURES

