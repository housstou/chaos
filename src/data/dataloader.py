"""DataLoaders d'entraînement et de validation."""
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from .dataset import FenetresLorenz
from .preprocess import FICHIER_PRET


def creer_dataloaders(longueur=32, variables=(0, 1, 2), batch_size=64,
                      n_iterations=5000, graine=0):
    """train : n_iterations batchs aléatoires ; val : toutes les fenêtres."""
    train = FenetresLorenz("train", longueur, variables)
    val = FenetresLorenz("val", longueur, variables)
    generateur = torch.Generator().manual_seed(graine)
    tirage = RandomSampler(train, replacement=True,
                           num_samples=n_iterations * batch_size,
                           generator=generateur)
    train_loader = DataLoader(train, batch_size=batch_size, sampler=tirage)
    val_loader = DataLoader(val, batch_size=512, shuffle=False)
    return train_loader, val_loader


def verifier():
    st = np.load(FICHIER_PRET)
    for variables in [(0, 1, 2), (0,)]:
        for longueur in (1, 32):
            train_loader, val_loader = creer_dataloaders(longueur, variables)
            X, Y = next(iter(train_loader))
            assert X.shape == Y.shape == (64, longueur, len(variables))
            assert len(train_loader) == 5000
    print("Tous les tests sont passés.")


if __name__ == "__main__":
    verifier()
