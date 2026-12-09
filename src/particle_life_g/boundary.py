"""Randbehandlung der Simulationswelt (Wrap-around)."""

import numpy as np


def wrap_positions(positions, world_size):
    """Bildet Koordinaten periodisch in den Bereich [0, world_size) ab.

    Ein Partikel, das rechts hinausläuft, kommt links wieder herein.
    Die Funktion arbeitet für eine Achse und wird für x und y getrennt aufgerufen.
    """
    if world_size <= 0:
        raise ValueError("world_size muss größer als 0 sein")

    wrapped = np.mod(positions, world_size)
    wrapped[wrapped >= world_size] = 0.0
    return wrapped
