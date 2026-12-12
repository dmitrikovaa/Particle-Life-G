import numpy as np


class InteractionMatrix:
    """Speichert für jedes Paar von Partikeltypen einen Wert zwischen -1 und 1.

    values[i, j] = wie ein Partikel vom Typ i auf ein Partikel vom Typ j reagiert.
    Positiv = Anziehung, negativ = Abstoßung, 0 = keine Wirkung.
    Die Matrix muss nicht symmetrisch sein.
    """

    def __init__(self, values):
        values = np.array(
            values, dtype=float
        )  # eingabe in ein NumPy-Array mit Kommazahlen umwandeln

        # matrix muss eine Tabelle (2 Dimensionen) sein
        # und genauso viele Zeilen wie Spalten haben
        if values.ndim != 2 or values.shape[0] != values.shape[1]:
            raise ValueError("Interaktionsmatrix muss quadratisch sein (n_types x n_types)")

        # Alle Werte müssen zwischen -1 und 1 liegen
        if not np.all(np.abs(values) <= 1):
            raise ValueError("Alle Werte der Interaktionsmatrix müssen zwischen -1 und 1 liegen")

        self.values = values  # matrix im Objekt speichern
        self.n_types = len(values)  # anzahl der Partikeltypen = Anzahl der Zeilen der Matrix

    def pair_values(self, types):
        """Gibt für jedes Partikelpaar (a, b) den Wert values[types[a], types[b]] zurück."""
        types = np.array(types)
        return self.values[types[:, None], types[None, :]]  # typen als Zeile, Spalte


def random_interaction_matrix(n_types, seed=None):
    """Erzeugt eine zufällige Interaktionsmatrix. Gleicher Seed -> gleiche Matrix."""
    rng = np.random.default_rng(seed)  # zufallsgenerator
    values = rng.uniform(-1, 1, size=(n_types, n_types))
    return InteractionMatrix(values)
