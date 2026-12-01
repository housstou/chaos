"""Dataset PyTorch : fenêtres découpées à la demande dans les trajectoires."""
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import FICHIER_PRET


class FenetresLorenz(Dataset):
    """Chaque élément : entrée (longueur, D) et cible (longueur, D)."""

    def __init__(self, split, longueur=32, variables=(0, 1, 2), fichier=FICHIER_PRET):
        donnees = np.load(fichier)
        cols = list(variables)
        self.z = torch.from_numpy(donnees[f"z_{split}"][..., cols])
        self.y = torch.from_numpy(donnees[f"y_{split}"][..., cols])
        self.longueur = longueur
        self.par_traj = self.y.shape[1] - longueur + 1
        assert self.par_traj > 0, "fenêtre plus longue que la trajectoire"

    def __len__(self):
        return self.z.shape[0] * self.par_traj

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        traj, debut = divmod(index, self.par_traj)
        fin = debut + self.longueur
        return self.z[traj, debut:fin], self.y[traj, debut:fin]
