import numpy as np

from particle_life_g.physics import distance_pairs


def test_shapes():
    x = np.array([0.1, 0.2, 0.3])
    y = np.array([0.1, 0.2, 0.3])
    dx, dy, dist = distance_pairs(x, y, world_size=1.0)
    assert dx.shape == dy.shape == dist.shape == (3, 3)


def test_two_particles_known_distance():
    # Partikel 0 bei (0.1, 0.1), Partikel 1 bei (0.4, 0.5) -> Abstand 0.5 (3-4-5-Dreieck)
    x = np.array([0.1, 0.4])
    y = np.array([0.1, 0.5])
    dx, dy, dist = distance_pairs(x, y, world_size=1.0)

    assert np.isclose(dx[0, 1], 0.3)  # Richtung von 0 nach 1
    assert np.isclose(dy[0, 1], 0.4)
    assert np.isclose(dist[0, 1], 0.5)
    assert np.isclose(dist[1, 0], 0.5)  # gleicher Abstand in beide Richtungen
    assert np.isclose(dx[1, 0], -0.3)  # Richtung von 1 nach 0 ist umgekehrt


def test_shorter_way_over_the_border():
    # x = 0.05 und x = 0.95: über den Rand nur 0.1 entfernt, nicht 0.9
    x = np.array([0.05, 0.95])
    y = np.array([0.5, 0.5])
    dx, _, dist = distance_pairs(x, y, world_size=1.0)

    assert np.isclose(dist[0, 1], 0.1)
    assert np.isclose(dx[0, 1], -0.1)  # kürzester Weg geht von 0.05 nach links über den Rand


def test_particle_is_not_paired_with_itself():
    x = np.array([0.2, 0.7])
    y = np.array([0.3, 0.3])
    _, _, dist = distance_pairs(x, y, world_size=1.0)

    assert np.isinf(dist[0, 0])
    assert np.isinf(dist[1, 1])
