import numpy as np
import pytest

from particle_life_g.boundary import wrap_positions


# rechts raus -> kommt links wieder rein
def test_right_edge_wraps_to_left():
    result = wrap_positions(np.array([1.02]), 1.0)
    # allclose statt == weil kommazahlen nie ganz exakt sind:
    np.testing.assert_allclose(result, [0.02])


# links raus -> kommt rechts wieder rein
def test_left_edge_wraps_to_right():
    result = wrap_positions(np.array([-0.01]), 1.0)
    np.testing.assert_allclose(result, [0.99])


# wer schon drin ist bleibt wo er ist
def test_values_inside_stay_unchanged():
    values = np.array([0.0, 0.25, 0.5, 0.999])
    np.testing.assert_allclose(wrap_positions(values, 1.0), values)


# winzige minuszahl würde durch rundung genau 1.0 ergeben
# check, dass sie trotzdem zwischen 0 und >1 landet
def test_tiny_negative_value_stays_in_range():
    result = wrap_positions(np.array([-1e-17]), 1.0)
    assert np.all(result >= 0.0)
    assert np.all(result < 1.0)


# welt mit größe 0 macht keinen sinn also muss ValueError werfen
def test_invalid_world_size():
    with pytest.raises(ValueError):
        wrap_positions(np.array([0.5]), 0.0)
