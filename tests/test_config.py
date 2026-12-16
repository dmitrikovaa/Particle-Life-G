import numpy as np
import pytest

from particle_life_g.config import SimulationConfig


def test_valid_config():
    config = SimulationConfig(n_particles=1000)  
    # Erstellt eine gültige Konfiguration mit 1000 Partikeln

    assert config.n_particles == 1000       
    # Prüft, ob die Partikelanzahl richtig gespeichert wurde
    assert config.n_types == 4      
    # Prüft, ob standardmäßig vier Partikeltypen verwendet werden


@pytest.mark.parametrize(
    "parameter, value",
    [
        ("n_particles", 0),         # Keine Partikel sind erlaubt
        ("n_particles", -1),    # Negative Partikelanzahl ist nicht erlaubt
        ("n_types", 3),         # Weniger als vier Partikeltypen sind nicht erlaubt
        ("dt", 0),          # Der Zeitschritt darf nicht 0 sein
        ("r_max", 0),        # Die Interaktionsreichweite muss positiv sein
        ("world_size", 0),       # Die Weltgröße muss positiv sein
        ("friction", -0.1),          # Reibung darf nicht negativ sein
        ("friction", 1.1),       # Reibung darf nicht größer als 1 sein
        ("noise", -1),  # Noise darf nicht negativ sein
    ],
)

def test_invalid_config(parameter, value):
    # Erstellt eine Konfiguration mit einem Standardwert
    config_values = {"n_particles": 100}

    # Ersetzt den Standardwert durch den ungültigen Testwert
    config_values[parameter] = value

    with pytest.raises(ValueError):  
        # Bei ungültigen Werten wird ein Fehler erwartet
        SimulationConfig(**config_values)  
        # Erstellt die Konfiguration mit den Testwerten


def test_invalid_interaction_matrix():
    matrix = np.zeros((3, 3))  # Erstellt eine 3x3-Matrix, obwohl vier Partikeltypen vorgesehen sind

    with pytest.raises(ValueError, match="interaction_matrix"):  # Prüft, ob ein Fehler mit dem 
                                                             #passenden Hinweis ausgelöst wird
        SimulationConfig(
            n_particles=100,
            n_types=4,
            interaction_matrix=matrix,  # Übergibt die falsche Matrixgröße
        )

def test_valid_interaction_matrix():
    matrix = np.zeros((4, 4))       # Erstellt eine gültige 4x4-Matrix für vier Partikeltypen

    config = SimulationConfig(
        n_particles=100,
        interaction_matrix=matrix,  # Übergibt die gültige Interaktionsmatrix
    )
    assert config.interaction_matrix.shape == (4, 4)  # Prüft, ob die Matrix die richtige Größe hat
