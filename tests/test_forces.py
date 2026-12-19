import numpy as np

from particle_life_g.interaction import InteractionMatrix
from particle_life_g.physics import compute_forces, forces

R_MIN = 0.1
R_MAX = 0.3
WORLD = 1.0


def strength_at(distance, attraction):
    """Hilfsfunktion: forces() für genau einen Abstand aufrufen."""
    dist = np.array([[distance]])
    attr = np.array([[attraction]])
    return forces(dist, attr, R_MAX, R_MIN)[0, 0]


# Tests für forces() (Issue #6)


def test_no_force_beyond_r_max():
    # ab r_max keine Wirkung mehr
    assert strength_at(0.3, 1.0) == 0
    assert strength_at(0.5, 1.0) == 0
    assert strength_at(0.5, -1.0) == 0


def test_no_force_at_infinity():
    # Diagonale aus distance_pairs ist unendlich
    assert strength_at(np.inf, 1.0) == 0


def test_force_is_zero_at_r_min():
    # Wohlfühlabstand: egal welcher Typ, Kraft ist 0
    # (isclose wegen kleiner Rundungsfehler bei Kommazahlen)
    assert np.isclose(strength_at(R_MIN, 1.0), 0)
    assert np.isclose(strength_at(R_MIN, -1.0), 0)


def test_too_close_always_repels():
    # auch bei Anziehung +1 stoßen sich zu nahe Partikel ab
    assert strength_at(0.05, 1.0) < 0
    assert strength_at(0.05, -1.0) < 0


def test_distance_zero_is_finite():
    # Kraft ist gekappt: -1 statt unendlich
    assert strength_at(0.0, 1.0) == -1


def test_full_strength_in_the_middle():
    # Mitte des Hügels = genau der Matrixwert
    assert np.isclose(strength_at(0.2, 0.5), 0.5)
    assert np.isclose(strength_at(0.2, -0.5), -0.5)


def test_sign_follows_matrix_value():
    # mittlerer Bereich: Vorzeichen kommt aus der Matrix
    assert strength_at(0.15, 1.0) > 0  # Anziehung
    assert strength_at(0.15, -1.0) < 0  # Abstoßung


def test_curve_is_continuous():
    # keine Sprünge an den Grenzen r_min und r_max
    eps = 1e-12
    assert np.isclose(strength_at(R_MIN - eps, 1.0), strength_at(R_MIN + eps, 1.0))
    assert np.isclose(strength_at(R_MAX - eps, 1.0), strength_at(R_MAX + eps, 1.0))


# Tests für compute_forces()


def two_particle_forces(distance, value):
    """Zwei Partikel vom Typ 0 nebeneinander auf y = 0.5."""
    x = np.array([0.4, 0.4 + distance])
    y = np.array([0.5, 0.5])
    types = np.array([0, 0])
    matrix = InteractionMatrix([[value]])
    return compute_forces(x, y, types, matrix, R_MAX, R_MIN, WORLD)


def test_output_shape():
    force_x, force_y = two_particle_forces(0.2, 1.0)
    assert force_x.shape == (2,)
    assert force_y.shape == (2,)


def test_attraction_pulls_together():
    force_x, force_y = two_particle_forces(0.2, 1.0)
    assert force_x[0] > 0  # Partikel 0 wird nach rechts gezogen
    assert force_x[1] < 0  # Partikel 1 wird nach links gezogen
    assert np.allclose(force_y, 0)  # beide auf gleicher Höhe


def test_repulsion_pushes_apart():
    force_x, _ = two_particle_forces(0.2, -1.0)
    assert force_x[0] < 0  # Partikel 0 nach links weg
    assert force_x[1] > 0  # Partikel 1 nach rechts weg


def test_no_influence_beyond_r_max():
    force_x, force_y = two_particle_forces(0.4, 1.0)
    assert np.allclose(force_x, 0)
    assert np.allclose(force_y, 0)


def test_too_close_repels_even_with_attraction():
    force_x, _ = two_particle_forces(0.05, 1.0)
    assert force_x[0] < 0
    assert force_x[1] > 0


def test_same_position_gives_no_nan():
    force_x, force_y = two_particle_forces(0.0, 1.0)
    assert not np.any(np.isnan(force_x))
    assert not np.any(np.isnan(force_y))


def test_force_over_the_border():
    # x = 0.05 und x = 0.95: über den Rand nur 0.1 entfernt
    x = np.array([0.05, 0.95])
    y = np.array([0.5, 0.5])
    types = np.array([0, 0])
    matrix = InteractionMatrix([[1.0]])
    force_x, _ = compute_forces(x, y, types, matrix, R_MAX, 0.05, WORLD)
    # Anziehung über den Rand: Partikel 0 wird nach LINKS gezogen
    assert force_x[0] < 0
    assert force_x[1] > 0


def test_asymmetric_matrix():
    # Typ 0 mag Typ 1 (+1), Typ 1 flieht vor Typ 0 (-1)
    # -> 3. Newtonsches Gesetz gilt nicht
    x = np.array([0.4, 0.6])
    y = np.array([0.5, 0.5])
    types = np.array([0, 1])
    matrix = InteractionMatrix([[0.0, 1.0], [-1.0, 0.0]])
    force_x, _ = compute_forces(x, y, types, matrix, R_MAX, R_MIN, WORLD)
    assert force_x[0] > 0  # 0 läuft auf 1 zu
    assert force_x[1] > 0  # 1 läuft vor 0 weg (auch nach rechts)
