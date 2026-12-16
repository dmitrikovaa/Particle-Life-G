import numpy as np
import pytest

from particle_life_g.particles import Particles


# hilfsfunktion
# baut ein fertiges particles-objekt. die werte nach dem = sind standardwerte,
# jeder test ändert nur das, was er gerade braucht.
def make_particles(n_particles=1000, n_types=4, world_size=1.0, seed=50):
    rng = np.random.default_rng(seed)  # zufallsgenerator mit festem seed
    particles = Particles()  # erstellt ein neues particles-objekt. dabei läuft automatisch __init__, und alle attribute werden none.
    particles.init_state(n_particles, n_types, world_size, rng)  # arrays füllen mit init state von particles.py
    return particles


# wir testen basically ob wenn wir n_particles ändern, dann auch x y und so geändert wird, das muss alles gleich sein
def test_arrays_have_correct_length():
    p = make_particles(n_particles=250)
    assert p.x.shape == (250,)
    assert p.y.shape == (250,)
    assert p.vx.shape == (250,)
    assert p.vy.shape == (250,)
    assert p.types.shape == (250,)

# guckt ob alle werte in der worldsize drinnen sind
def test_positions_inside_world():
    p = make_particles(world_size=5.0)
    assert np.all(p.x >= 0.0)
    assert np.all(p.x < 5.0)
    assert np.all(p.y >= 0.0)
    assert np.all(p.y < 5.0)


# am anfang sollten alle partikel still stehem wie in particles.py bestimmt
def test_velocities_start_at_zero():
    p = make_particles()
    assert np.all(p.vx == 0.0)
    assert np.all(p.vy == 0.0)


# bei 4 typen dürfen nur die werte 0 1 2 3 vorkommen.
def test_types_in_valid_range():
    p = make_particles(n_types=4)
    assert np.all(p.types >= 0)
    assert np.all(p.types <= 3)


# reproduzierbarkeit: gleicher seed muss exakt gleiche arrays ergeben.
# assert_array_equal vergleicht exakt (nicht nur ungefähr)
# weil bei gleichem Seed jede zahl bit genau gleich sein muss
def test_same_seed_gives_same_state():
    a = make_particles(seed=12345)
    b = make_particles(seed=12345) #beide kriegen selben seed
    np.testing.assert_array_equal(a.x, b.x) # vergleicht a und b beide müssten gleich sein weil gleiche seed
    np.testing.assert_array_equal(a.y, b.y) # nochmal
    np.testing.assert_array_equal(a.types, b.types)


# Gegenprobe: Ein anderer Seed muss andere Werte ergeben.
# Sonst wäre der Zufall kaputt und immer gleich.
def test_different_seed_gives_different_state():
    a = make_particles(seed=1)
    b = make_particles(seed=2)
    assert not np.array_equal(a.x, b.x) # hier true oder false sind die gleich ja nein


# Die nächsten drei Tests prüfen ungültige Eingaben.

# 0 partikel
def test_invalid_n_particles():
    with pytest.raises(ValueError):
        make_particles(n_particles=0)


# 0 partikeltypen
def test_invalid_n_types():
    with pytest.raises(ValueError):
        make_particles(n_types=0)


# weltgröße 0
def test_invalid_world_size():
    with pytest.raises(ValueError):
        make_particles(world_size=0.0)