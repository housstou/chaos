"""Normalise les données brutes et les vérifie.  Usage : python -m src.data.preprocess"""
import numpy as np

from .generate import DOSSIER, FICHIER_BRUT
from .normalize import (calculer_cibles, calculer_stats, denormaliser_etats,
                        etat_suivant, normaliser_etats)

FICHIER_PRET = DOSSIER / "lorenz_processed.npz"
NOMS = ("train", "val", "test", "long")


def verifier(nom, x, z, y, st):
    assert np.isfinite(z).all() and np.isfinite(y).all(), f"NaN ou infini : {nom}"
    for label, a in (("z", z), ("y", y)):
        m, e = a.mean(axis=(0, 1)), a.std(axis=(0, 1))
        print(f"{nom:5s} {label} : moyennes {m.round(4)}, écarts-types {e.round(4)}")
        if nom == "train":
            assert np.allclose(m, 0, atol=1e-8) and np.allclose(e, 1, atol=1e-8)
    x_suivant = denormaliser_etats(etat_suivant(z[:, :-1], y, st), st)
    assert np.allclose(x_suivant, x[:, 1:]), f"inversion incorrecte : {nom}"


def main():
    brut = np.load(FICHIER_BRUT)
    st = calculer_stats(brut["train"])
    sortie = dict(st)
    for nom in NOMS:
        x = brut[nom]
        z = normaliser_etats(x, st)
        y = calculer_cibles(z, st)
        verifier(nom, x, z, y, st)
        sortie[f"z_{nom}"] = z.astype(np.float32)
        sortie[f"y_{nom}"] = y.astype(np.float32)
    np.savez_compressed(FICHIER_PRET, **sortie, dt=brut["dt"])
    print(f"Enregistré : {FICHIER_PRET}")


if __name__ == "__main__":
    main()
