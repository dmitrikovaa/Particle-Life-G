import numpy as np

from particle_life_g.run_no_vis import run_no_vis


# simulation läuft ohne fenster und es sind noch alle 30 partikel da
def test_run_no_vis_runs():
    simulation = run_no_vis(30, 10, 1)
    assert len(simulation.particles.x) == 30


# nach den schritten sind alle partikel noch in der welt (0 bis 1000)
def test_particles_stay_in_world():
    simulation = run_no_vis(30, 10, 1)
    x = simulation.particles.x  # holt die x positionen der partikeln
    assert np.all(x >= 0)
    assert np.all(x < 1000)


# gleicher seed -> gleiches ergebnis
def test_same_seed_same_result():
    a = run_no_vis(30, 10, 3)
    b = run_no_vis(30, 10, 3)
    assert np.array_equal(a.particles.x, b.particles.x)
