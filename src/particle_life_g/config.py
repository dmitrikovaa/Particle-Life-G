from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass  # spezielle Python-Klasse zum Speichern von Daten
class SimulationConfig:
    """
    Zentrale Konfiguration der Particle-Life-Simulation.
    Speichert alle wichtigen Simulationsparameter an einer Stelle.
    """

    n_particles: int  # Wie viele Partikel sollen simuliert werden?
    n_types: int = 4  # Wie viele verschiedene Partikeltypen gibt es?
    # Also 4  in unserem Fall
    seed: int | None = None  # Zufalls-Seed

    interaction_matrix: NDArray[np.float64] | None = None
    # wir haben 4x4 Matrix für die Interaktion der Partikeltypen
    # None bedeutet, dass noch keine Matrix übergeben wurde

    r_max: float = 50.0  # maximale Interaktionsreichweite,
    # also max Entfernung, bis zu der Partikel
    # miteinander interagieren
    r_min: float = 15.0  # Wohlfühlabstand: hier ist die Kraft 0,
    # darunter stoßen sich alle Partikel ab
    force_scale: float = 100.0  # Interaktionsstärke: Faktor für alle Kräfte
    friction: float = 0.1  # Dämpfung der Geschwindigkeit
    dt: float = 0.01  # Größe des Zeitschritts für die Berechnung
    noise: float = 0.0  # zufällige Bewegung (stärke)
    world_size: float = 1000.0  # Größe der Simulationswelt (quadratische Welt)

    def __post_init__(self) -> None:
        """Überprüft, ob alle Konfigurationswerte gültig sind."""

        if self.n_particles <= 0:
            raise ValueError("n_particles must be greater than 0")
            # Es muss mindestens ein Partikel geben

        if self.n_types < 4:
            raise ValueError("n_types must be at least 4")
            # Mindestens vier Partikeltypen werden benötigt

        if self.dt <= 0:
            raise ValueError("dt must be greater than 0")
            # Der Zeitschritt muss positiv sein

        if self.r_max <= 0:
            raise ValueError("r_max must be greater than 0")
            # Die Interaktionsreichweite muss positiv sein
            
        if not 0 < self.r_min < self.r_max:
            raise ValueError("r_min must be between 0 and r_max")
            # Wohlfühlabstand muss kleiner als die Reichweite sein

        if self.force_scale <= 0:
            raise ValueError("force_scale must be greater than 0")
            # Die Interaktionsstärke muss positiv sein

        if self.world_size <= 0:
            raise ValueError("world_size must be greater than 0")
            # Die Größe der Welt muss positiv sein

        if not 0 <= self.friction <= 1:
            raise ValueError("friction must be between 0 and 1")
            # Reibung darf nur zwischen 0 und 1 liegen

        if self.noise < 0:
            raise ValueError("noise must be greater than or equal to 0")
            # Noise darf nicht negativ sein

        if self.interaction_matrix is not None:
            self.interaction_matrix = np.asarray(
                self.interaction_matrix, dtype=np.float64
            )  # Wandelt die Matrix in ein NumPy-Array mit Fließkommazahlen um

            expected_shape = (self.n_types, self.n_types)
            # Die Matrix muss so viele Zeilen und Spalten wie Partikeltypen haben

            if self.interaction_matrix.shape != expected_shape:
                raise ValueError(f"interaction_matrix must have shape {expected_shape}")
                # sonst kommt Fehlermeldung, wenn die Matrix nicht die richtige Größe hat
