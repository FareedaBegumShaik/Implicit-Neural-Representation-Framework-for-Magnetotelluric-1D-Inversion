from mt1d.architecture import (GRID_ARCHITECTURES, GRID_DEPTHS, GRID_WIDTHS,
                               WIDTH_ARCHITECTURES, _heatmap_text_color)

import numpy as np


def test_width_depth_grid_is_full_factorial():
    assert len(GRID_ARCHITECTURES) == len(GRID_DEPTHS) * len(GRID_WIDTHS) == 20
    assert len({hidden for _, hidden in GRID_ARCHITECTURES}) == 20


def test_submitted_network_is_in_width_study():
    assert ("submitted", (128, 128, 64)) in WIDTH_ARCHITECTURES


def test_heatmap_text_is_black_only_on_bright_yellow_cells():
    values = np.array([[0.0, 0.5], [0.79, 1.0]])
    assert _heatmap_text_color(0.0, values) == "white"
    assert _heatmap_text_color(0.79, values) == "white"
    assert _heatmap_text_color(1.0, values) == "black"
