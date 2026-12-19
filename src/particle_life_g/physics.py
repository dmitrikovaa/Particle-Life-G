# Abstände und Kräfte zwischen Partikeln.

import numpy as np


def distance_pairs(
    x: np.ndarray, y: np.ndarray, world_size: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Berechnet Richtung und Abstand für jedes Paar von Partikeln.
    Es zählt immer der kürzere Weg, auch wenn er über den Rand geht.

    Arguments:
        x: x-Positionen aller Partikel, Länge N.
        y: y-Positionen aller Partikel, Länge N.
        world_size: Seitenlänge der quadratischen Welt.

    Returns:
        dx, dy, dist – jeweils Form (N, N).
        "dx[i, j]", "dy[i, j]": Vektor von Partikel i zu Partikel j.
        "dist[i, j]": Länge dieses Vektors.
        Auf der Diagonale (Partikel mit sich selbst) ist "dist" unendlich,
        damit ein Partikel keine Kraft auf sich selbst ausübt.
    """
    # differenz jedes Partikels zu jedem anderen: Zeile i, Spalte j = Partikel j - Partikel i
    # differenzvektoren für alle Paare auf einmal

    # x[:, None] fügt eine zweite Achse hinten an (N,1)-> Spalte. x[None, :] - vorne (1,N) -> Zeile
    # bekommen eine Matrix (N,N) für x-Koord und eine für y-Koord mit Vektoren von i zu j
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]

    # Wrap-around: ist der Weg länger als die halbe Welt, ist der Weg über den Rand kürzer
    dx = dx - world_size * np.round(
        dx / world_size
    )  # np.round(dx / world_size) ergibt -1, 0 oder 1 und korrigiert den Vektor entsprechend
    dy = dy - world_size * np.round(dy / world_size)

    # euklidischen Abstand (Länge der Vektoren) für jedes Paar berechnen
    dist = np.sqrt(dx**2 + dy**2)
    np.fill_diagonal(
        dist, np.inf
    )  # kein Paar mit sich selbst, Abstand eines Partikels zu sich selbst auf unendlich setzen
    # -> die Kraftfunktion gibt dort automatisch 0 zurück

    return dx, dy, dist  # dx, dy = Richtung von i nach j (mit Wrap-around), dist = Länge davon


def forces(dist, attraction, r_max, r_min):
    """Kraft für jedes Partikelpaar

    Form wie beim Lennard-Jones-Potential, aber vereinfacht:
    - dist < r_min:          immer Abstoßung (-1 bis 0), egal welcher Typ
    - r_min <= dist < r_max: "Hügel" mit Anziehung oder Abstoßung laut Matrix
    - dist >= r_max:         keine Kraft

    Arguments:
        dist: Abstände aller Paare, Form (N, N).
        attraction: Matrixwert für jedes Paar, Form (N, N), Werte in [-1, 1].
        r_max: maximale Reichweite, ab hier keine Wirkung mehr.
        r_min: hier ist die Kraft genau 0.

    Returns:
        Stärke der Kraft für jedes Paar, Form (N, N).
    """
    # Startwert: überall 0.
    strength = np.zeros_like(dist)

    # Bereich 1: zu nah (dist < r_min) -> immer Abstoßung
    # (linke Seite der Lennard-Jones-Kurve)
    #
    # Aber: Potenzial geht bei dist -> 0 gegen unendlich.
    # Deshalb "cutten" wir die Kraft:
    #   dist = 0     -> -1   (stärkste Abstoßung, aber endlich)
    #   dist = r_min ->  0   (weder Anziehung, noch Abstoßung)
    # dazwischen eine Gerade: dist / r_min - 1
    #
    # Der Matrixwert spielt hier keine Rolle.
    # So stoßen sich auch Typen ab, die sich eigentlich anziehen.
    close = dist < r_min
    strength[close] = dist[close] / r_min - 1

    # Bereich 2: mittlerer Abstand (r_min <= dist < r_max)
    # rechts vom Minimum der Lennard-Jones-Kurve:
    # Hier wirkt die Matrix
    #
    # Form: ein "Hügel"-Dreieck
    #   dist = r_min -> 0
    #   dist = Mitte -> volle Stärke (= Matrixwert)
    #   dist = r_max -> 0
    middle = (r_min + r_max) / 2
    half_width = (r_max - r_min) / 2

    # 1 in der Mitte, 0 am Rand des Dreiecks
    between = (dist >= r_min) & (dist < r_max)
    intensity = 1 - np.abs(dist[between] - middle) / half_width

    # Matrixwert mal Intensität
    strength[between] = attraction[between] * intensity

    # Bereich 3: zu weit weg (dist >= r_max)
    #  dort steht noch die 0 vom Anfang.

    return strength


def compute_forces(x, y, types, matrix, r_max, r_min, world_size):
    """Gesamtkraft in x- und y-Richtung auf jedes Partikel.

    1. Richtung und Abstand für jedes Paar   -> distance_pairs()
    2. Matrixwert für jedes Paar             -> matrix.pair_values()
    3. Stärke der Kraft für jedes Paar       -> forces()
    4. Richtung * Stärke, für jedes Partikel aufsummieren

    Arguments:
        x, y: Positionen aller Partikel, je Länge N
        types: Typ jedes Partikels, Länge N
        matrix: InteractionMatrix-Objekt
        r_max: maximale Reichweite
        r_min: Neutrale abstand
        world_size: Seitenlänge der Welt

    Returns:
        force_x, force_y: Kraft auf jedes Partikel, je Länge N.
    """

    dx, dy, dist = distance_pairs(x, y, world_size)

    # Matrixwert für jedes Paar
    attraction = matrix.pair_values(types)

    # Kraft (eine Zahl pro Paar)
    strength = forces(dist, attraction, r_max, r_min)

    # Richtung normieren (Länge = 1)
    # -> damit nur 'strength' die Kraftgröße bestimmt
    # np.maximum verhindert Division durch 0 bei dist = 0
    safe_dist = np.maximum(dist, 1e-10)  # verhindert dann die Division durch 0
    direction_x = dx / safe_dist
    direction_y = dy / safe_dist

    # Kraftvektor pro Paar (+ = Anziehung zu j, - = Abstoßung von j)
    # und alle Kräfte auf Partikel i aufsummieren (axis=1 = über die Zeile)
    force_x = np.sum(strength * direction_x, axis=1)
    force_y = np.sum(strength * direction_y, axis=1)

    return force_x, force_y
