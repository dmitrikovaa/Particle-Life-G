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
