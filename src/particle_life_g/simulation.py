## ISSUE 09

import numpy as np
from types import SimpleNamespaceu
from config import SimulationConfig
from interaction import InteractionMatrix, random_interaction_matrix
from physics import distance_pairs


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
            self.matrix = random_interaction_matrix(
                config.n_types, seed=config.seed)

        # Zufällige Startpositionen der Partikel erzeugen
        x = self.rng.uniform(0, config.world_size, size=config.n_particles)
        y = self.rng.uniform(0, config.world_size, size=config.n_particles)

        # Anfangsgeschwindigkeiten auf 0 setzen
        vx = np.zeros(config.n_particles)
        vy = np.zeros(config.n_particles)

        # Jedem Partikel einen zufälligen Typ zuweisen
        types = self.rng.integers(
            0, config.n_types, size=config.n_particles)

        # Alle Partikeldaten gemeinsam speichern
        self.particles = SimpleNamespace(
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            types=types,)



#### ISSUE 10

    def step(self) -> None:
        """Führt einen Simulationsschritt aus"""

        # Aktuelle Positionen und Geschwindigkeiten der Partikel holen
        x = self.particles.x
        y = self.particles.y
        vx = self.particles.vx
        vy = self.particles.vy
        types = self.particles.types

        # Abstände und Richtungen zwischen allen Partikelpaaren berechnen
        dx, dy, dist = distance_pairs(x, y, self.config.world_size)
        # dist enthält die Abstände zwischen allen Partikeln

        # Wechselwirkungswerte für alle Partikelpaare bestimmen
        interactions = self.matrix.pair_values(types)

        #Nur Partikel innerhalb der maximalen Reichweite berücksichtigen
        active = dist < self.config.r_max
        #prüfen ob zwei Partikel nah genug beieinander sind
        # um sich gegenseitig zu beeinflussen
        # Wenn der Abstand kleiner als r_max ist: True

        # Die Kraft nimmt mit zunehmendem Abstand ab
        strength = np.zeros_like(dist)      # zuerst mit Null Matrix
        strength[active] = (
            interactions[active] * (1 - dist[active] / self.config.r_max))

        #interactions[active]: ursprüngliche Stärke aus der Interaktionsmatrix
        # dist[active]: Abstände der Partikelpaare
        # self.config.r_max:  maximale Reichweite
        # 1 - dist / r_max: Faktor, der die Wechselwirkung abschwächt

        # Kräfte force in x- y-Richtung berechnen & aufsummieren
        force_x = np.sum(strength * dx / np.maximum(dist, 1e-10), axis=1)
        force_y = np.sum(strength * dy / np.maximum(dist, 1e-10), axis=1)
        # strength * dx / dist: Berechnet den horizontalen 
        # Kraftanteil zwischen zwei Partikeln
        # teilen Richtungswerte durch die Länge des Vektors & erhalten Einheitsvektor
        # np.sum(..., axis=1): Addiert alle horizontalen/vertikal Kräfte, 
        # die auf dasselbe Partikel wirken
        # np-maximum(dist, 1e-10) verhindert Division durch Null 
                #   also dass der Abstand nie kleiner als 1e-10 ist.

        # Kräfte auf die Geschwindigkeiten übertragen
        vx += force_x * self.config.dt      
        vy += force_y * self.config.dt

        # Reibung reduziert die Geschwindigkeit
        # Ohne Reibung werden Partikel immer schneller
        vx *= 1 - self.config.friction
        vy *= 1 - self.config.friction

        # Zufällige Bewegung hinzufügen, falls Noise aktiviert ist
        if self.config.noise > 0:       
            vx += self.rng.normal(
                0, self.config.noise, size=len  (vx)) 
                            # 0	Mittelwert der Zufallsverteilung
                            #self.config.noise	Standardabweichung
                            #size=len(vx) So viele Zufallswerte wie Partikel vorhanden sind

            vy += self.rng.normal(
                0, self.config.noise, size=len(vy))
            #Wenn noise = 0 ist, wird der gesamte Block übersprungen


        # Positionen anhand der neuen Geschwindigkeiten aktualisieren
        x += vx * self.config.dt
        y += vy * self.config.dt

        # Partikel bleiben innerhalb der Welt 
        # und wechseln am Rand auf die andere Seite, kommen wieder
        x %= self.config.world_size
        y %= self.config.world_size
