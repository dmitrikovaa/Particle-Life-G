import numpy as np
import pytest

from src.particle_life_g.boundary import wrap_positions


def test_right_edge_wraps_to_left():
    result = wrap_positions(np.array([1.02]), 1.0)
    np.testing.assert_allclose(result, [0.02])


def test_left_edge_wraps_to_right():
    result = wrap_positions(np.array([-0.01]), 1.0)
    np.testing.assert_allclose(result, [0.99])


def test_values_inside_stay_unchanged():
    values = np.array([0.0, 0.25, 0.5, 0.999])
    np.testing.assert_allclose(wrap_positions(values, 1.0), values)


def test_tiny_negative_value_stays_in_range():
    result = wrap_positions(np.array([-1e-17]), 1.0)
    assert np.all(result >= 0.0)
    assert np.all(result < 1.0)


def test_invalid_world_size():
    with pytest.raises(ValueError):
        wrap_positions(np.array([0.5]), 0.0)
