"""Génère les quatre ensembles bruts.  Usage : python -m src.data.generate"""
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .simulate import DT, lorenz, pas_rk4, simuler

DOSSIER = Path(__file__).parent / "artefacts"
FICHIER_BRUT = DOSSIER / "lorenz_raw.npz"

ENSEMBLES = {"train": (20, 5000, 0), "val": (5, 5000, 1),
             "test": (100, 1200, 2), "long": (1, 100_000, 3)}


def verifier_integrateur():
    """Compare RK4 à un intégrateur de référence sur 1 unité de temps."""
    s0 = simuler(1, 1, graine=5)[0, 0]
    s = s0.copy()
    for _ in range(100):
        s = pas_rk4(s)
    ref = solve_ivp(lambda t, u: lorenz(u), (0, 100 * DT), s0,
                    method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
    erreur = np.abs(s - ref).max()
    print(f"Erreur RK4 après 1 unité de temps : {erreur:.2e}")
    assert erreur < 1e-3, "intégrateur trop imprécis"


def main():
    verifier_integrateur()
    donnees = {nom: simuler(*cfg) for nom, cfg in ENSEMBLES.items()}
    DOSSIER.mkdir(exist_ok=True)
    np.savez_compressed(FICHIER_BRUT, **donnees, dt=DT,
                        graines=[cfg[2] for cfg in ENSEMBLES.values()])
    for nom, x in donnees.items():
        print(f"{nom:5s} {x.shape}")
    print(f"Enregistré : {FICHIER_BRUT}")


if __name__ == "__main__":
    main()
