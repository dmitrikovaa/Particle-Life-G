import numpy as np
import pytest

from particle_life_g.config import SimulationConfig
from particle_life_g.particles import Particles
from particle_life_g.simulation import Simulation


def make_simulation(seed=42, **kwargs):
    # Kleine Simulation für schnelle Tests
    config = SimulationConfig(n_particles=50, seed=seed, **kwargs)
    return Simulation(config)


def test_simulation_uses_particles_class():
    simulation = make_simulation()
    assert isinstance(simulation.particles, Particles)
    assert len(simulation.particles.x) == 50


def test_same_seed_same_start():
    a = make_simulation(seed=7)
    b = make_simulation(seed=7)
    assert np.array_equal(a.particles.x, b.particles.x)
    assert np.array_equal(a.particles.types, b.particles.types)
    assert np.array_equal(a.matrix.values, b.matrix.values)


def test_same_seed_same_result_after_steps():
    a = make_simulation(seed=7)
    b = make_simulation(seed=7)
    for _ in range(20):
        a.step()
        b.step()
    assert np.array_equal(a.particles.x, b.particles.x)
    assert np.array_equal(a.particles.y, b.particles.y)


def test_step_changes_positions():
    simulation = make_simulation()
    x_before = simulation.particles.x.copy()
    simulation.step()
    assert not np.array_equal(simulation.particles.x, x_before)


def test_many_steps_without_window():
    # 100 Schritte ohne Visual, keine NaN, alle Partikel in der Welt
    simulation = make_simulation()
    for _ in range(100):
        simulation.step()
    x = simulation.particles.x
    assert not np.any(np.isnan(x))
    assert np.all((x >= 0) & (x < simulation.config.world_size))


def test_friction_slows_particles_down():
    # Matrix nur Nullen, also keine Anziehung, nur Dämpfung wirkt
    # (Partikel weit auseinander, r_min tut auch nichts)
    simulation = make_simulation(interaction_matrix=np.zeros((4, 4)))
    simulation.particles.x = np.linspace(0, 900, 50)
    simulation.particles.y = np.zeros(50)
    simulation.particles.vx = np.ones(50)
    simulation.step()
    assert np.all(np.abs(simulation.particles.vx) < 1)


def test_invalid_r_min_raises_error():
    with pytest.raises(ValueError):
        SimulationConfig(n_particles=10, r_min=60.0, r_max=50.0)
