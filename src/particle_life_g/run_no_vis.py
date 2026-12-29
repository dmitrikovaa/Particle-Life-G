import time

import numpy as np

from particle_life_g.config import SimulationConfig
from particle_life_g.simulation import Simulation

# einstellungen: hier einfach die zahlen ändern!!
N_PARTICLES = 200
STEPS = 100
SEED = 67


def run_no_vis(n_particles, steps, seed):
    # lasst die Simulation laufen ohne etwas anzuzeigen

    # config und simulation erstellen
    config = SimulationConfig(n_particles=n_particles, seed=seed)
    simulation = Simulation(config)

    print("start mit", n_particles, "partikeln und", steps, "schritten")

    # zeit starten
    start_time = time.time()

    # schritte ausführen
    for step in range(steps):
        simulation.step()

        # alle 20 schritte kurz zeigen wie schnell die partikel sind und so
        if step % 20 == 0:
            vx = simulation.particles.vx
            vy = simulation.particles.vy
            speed = np.mean(np.sqrt(vx**2 + vy**2))
            print("schritt", step, "- mittlere geschwindigkeit:", round(speed, 3))

    # zeit stoppen und ausgeben
    duration = time.time() - start_time
    print("fertig nach", round(duration, 2), "sekunden")

    return simulation


# direkt gestartet -> simulation läuft, importiert -> nichts passiert
if __name__ == "__main__":
    run_no_vis(N_PARTICLES, STEPS, SEED)
