"""Fonctions de normalisation et leurs inverses."""
import numpy as np


def calculer_stats(x_train):
    """x_train : (N, L, 3). À appeler UNIQUEMENT sur l'entraînement."""
    mean = x_train.mean(axis=(0, 1))
    std = x_train.std(axis=(0, 1))
    d = np.diff((x_train - mean) / std, axis=1)
    return {"mean": mean, "std": std,
            "mean_d": d.mean(axis=(0, 1)), "std_d": d.std(axis=(0, 1))}


def normaliser_etats(x, st):
    return (x - st["mean"]) / st["std"]


def denormaliser_etats(z, st):
    return st["mean"] + st["std"] * z


def calculer_cibles(z, st):
    """z : (N, L, 3) -> y : (N, L-1, 3), incréments normalisés."""
    return (np.diff(z, axis=1) - st["mean_d"]) / st["std_d"]


def etat_suivant(z, y, st):
    """z(t+1) à partir de z(t) et de l'incrément normalisé y(t)."""
    return z + st["mean_d"] + st["std_d"] * y
