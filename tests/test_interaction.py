import numpy as np
import pytest

from particle_life_g.interaction import InteractionMatrix, random_interaction_matrix

# Beispielmatrix aus der Aufgabenstellung (Typen A, B, C, D)
example = [
    [0.5, -0.3, 0.8, 0.0],
    [-0.7, 0.2, 0.0, 0.4],
    [0.1, 0.6, -0.4, -0.2],
    [0.0, -0.5, 0.7, 0.3],
]


def test_random_has_correct_shape():
    matrix = random_interaction_matrix(4, seed=1)
    assert matrix.values.shape == (4, 4)
    assert matrix.n_types == 4


def test_random_values_between_minus_one_and_one():
    matrix = random_interaction_matrix(8, seed=1)
    assert np.all(matrix.values >= -1)
    assert np.all(matrix.values <= 1)


def test_same_seed_gives_same_matrix():
    a = random_interaction_matrix(4, seed=56)
    b = random_interaction_matrix(4, seed=56)
    assert np.array_equal(a.values, b.values)


def test_different_seed_gives_different_matrix():
    a = random_interaction_matrix(4, seed=1)
    b = random_interaction_matrix(4, seed=2)
    assert not np.array_equal(a.values, b.values)


def test_random_matrix_is_not_symmetric():
    matrix = random_interaction_matrix(4, seed=1)
    assert not np.array_equal(matrix.values, matrix.values.T)


def test_given_values_are_stored():
    matrix = InteractionMatrix(example)
    assert matrix.values[0, 1] == -0.3  # A reagiert auf B
    assert matrix.values[1, 0] == -0.7  # B reagiert anders auf A -> asymmetrisch


def test_not_square_raises_error():
    with pytest.raises(ValueError):
        InteractionMatrix([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])


def test_value_too_big_raises_error():
    with pytest.raises(ValueError):
        InteractionMatrix([[0.0, 2.0], [0.0, 0.0]])


def test_pair_values():
    matrix = InteractionMatrix([[0.5, -0.3], [-0.7, 0.2]])
    pairs = matrix.pair_values([0, 1, 1])

    assert pairs.shape == (3, 3)
    assert pairs[0, 1] == -0.3  # Partikel 0 (Typ 0) reagiert auf Partikel 1 (Typ 1)
    assert pairs[1, 0] == -0.7  # Partikel 1 (Typ 1) reagiert auf Partikel 0 (Typ 0)
    assert pairs[1, 2] == 0.2  # beide vom Typ 1
