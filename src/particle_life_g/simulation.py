import numpy as np

from particle_life_g.boundary import wrap_positions
from particle_life_g.config import SimulationConfig
from particle_life_g.interaction import InteractionMatrix, random_interaction_matrix
from particle_life_g.particles import Particles
from particle_life_g.physics import compute_forces


class Simulation:
    def __init__(self, config: SimulationConfig) -> None:
        """Initialisiert die Simulation"""

        # Konfiguration speichern
        self.config = config

        # Zufallszahlengenerator mit dem Seed initialisieren
        self.rng = np.random.default_rng(config.seed)

        # Interaktionsmatrix erstellen
        if config.interaction_matrix is not None:
            self.matrix = InteractionMatrix(config.interaction_matrix)
        else:
            self.matrix = random_interaction_matrix(config.n_types, seed=config.seed)

        # Partikel erzeugen und zufällig verteilen
        self.particles = Particles()
        self.particles.init_state(config.n_particles, config.n_types, config.world_size, self.rng)

    def step(self) -> None:
        """Führt einen Simulationsschritt aus"""

        # Aktuelle Positionen und Geschwindigkeiten der Partikel holen
        x = self.particles.x
        y = self.particles.y
        vx = self.particles.vx
        vy = self.particles.vy
        types = self.particles.types

        # Gesamtkraft auf jedes Partikel berechnen
        force_x, force_y = compute_forces(
            x,
            y,
            types,
            self.matrix,
            self.config.r_max,
            self.config.r_min,
            self.config.world_size,
        )

        # Interaktionsstärke: alle Kräfte gleich stark skalieren
        force_x *= self.config.force_scale
        force_y *= self.config.force_scale

        # Kräfte auf die Geschwindigkeiten übertragen
        vx += force_x * self.config.dt
        vy += force_y * self.config.dt

        # Reibung reduziert die Geschwindigkeit
        # Ohne Reibung werden Partikel immer schneller
        vx *= 1 - self.config.friction
        vy *= 1 - self.config.friction

        # Zufällige Bewegung hinzufügen, falls Noise aktiviert ist
        if self.config.noise > 0:
            vx += self.rng.normal(0, self.config.noise, size=len(vx))
            # 0	Mittelwert der Zufallsverteilung
            # self.config.noise	Standardabweichung
            # size=len(vx) So viele Zufallswerte wie Partikel vorhanden sind

            vy += self.rng.normal(0, self.config.noise, size=len(vy))
            # Wenn noise = 0 ist, wird der gesamte Block übersprungen

        # Positionen anhand der neuen Geschwindigkeiten aktualisieren
        x += vx * self.config.dt
        y += vy * self.config.dt

        # Partikel bleiben innerhalb der Welt
        # und wechseln am Rand auf die andere Seite, kommen wieder
        self.particles.x = wrap_positions(x, self.config.world_size)
        self.particles.y = wrap_positions(y, self.config.world_size)
