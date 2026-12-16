"""Zustand aller Partikel als NumPy-Arrays."""

import numpy as np


class Particles:
    """Positionen, Geschwindigkeiten und Typen aller Partikel.

    Index i gehört in allen Arrays zum selben Partikel.
    """

    def __init__(self):
        self.x = None
        self.y = None
        self.vx = None
        self.vy = None
        self.types = None

    def init_state(self, n_particles, n_types, world_size, rng):
        """Füllt die Arrays mit einem zufälligen Startzustand.
        Positionen sind gleichverteilt in [0, world_size).
        Typen liegen in 0..n_types-1. Geschwindigkeiten starten bei 0.
        Aller Zufall kommt aus rng, damit gleicher Seed gleiche Arrays ergibt.
        """
        if n_particles < 1:
            raise ValueError("n_particles muss mindestens 1 sein")
        if n_types < 1:
            raise ValueError("n_types muss mindestens 1 sein")
        if world_size <= 0:
            raise ValueError("world_size muss größer als 0 sein")


        # zufällige positionen, gleichmäßig verteilt zwischen 0 und world_size
        # size=n_particles heißt ein Wert pro partikel

        self.x = rng.uniform(0.0, world_size, size=n_particles)
        self.y = rng.uniform(0.0, world_size, size=n_particles)

        # alle partikel starten ohne bewegung geschwindigkeit 0
        # die bewegung entsteht später durch die kräfte im step().

        self.vx = np.zeros(n_particles)
        self.vy = np.zeros(n_particles)

        # zufälliger typ pro partikel ganze Zahl von 0 bis n_types - 1
        # die obere grenze (n_types) ist bei rng.integers ausgeschlossen.

        self.types = rng.integers(0, n_types, size=n_particles)

        