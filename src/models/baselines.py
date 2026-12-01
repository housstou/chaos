"""Modèles de référence : persistance, AR linéaire, MLP à fenêtre, LSTM.

Tous exposent predire_dernier(X) -> (B, 3) : l'incrément normalisé prédit pour
la dernière position de la fenêtre X (B, L, 3).
"""
import numpy as np
import torch
import torch.nn as nn


class Persistance(nn.Module):
    """x(t+1) = x(t). En espace normalisé, l'incrément nul vaut y = -mean_d / std_d."""

    sortie_par_position = True

    def __init__(self, st):
        super().__init__()
        y0 = -np.asarray(st["mean_d"]) / np.asarray(st["std_d"])
        self.register_buffer("y0", torch.tensor(y0, dtype=torch.float32))

    def forward(self, x):
        return self.y0.expand(x.shape[0], x.shape[1], 3)

    def predire_dernier(self, x):
        return self.y0.expand(x.shape[0], 3)


class ARLineaire(nn.Module):
    """y(t) ≈ A z(t) + b, ajusté par moindres carrés sur l'entraînement (12 paramètres)."""

    sortie_par_position = True

    def __init__(self, A=None, b=None):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(3, 3) if A is None else torch.as_tensor(A, dtype=torch.float32),
                              requires_grad=False)
        self.b = nn.Parameter(torch.zeros(3) if b is None else torch.as_tensor(b, dtype=torch.float32),
                              requires_grad=False)

    @classmethod
    def ajuster(cls, z_train, y_train):
        """z_train (N, L, 3), y_train (N, L-1, 3) -> modèle ajusté."""
        Z = np.asarray(z_train[:, :-1], dtype=np.float64).reshape(-1, 3)
        Y = np.asarray(y_train, dtype=np.float64).reshape(-1, 3)
        Z1 = np.hstack([Z, np.ones((Z.shape[0], 1))])
        coef, *_ = np.linalg.lstsq(Z1, Y, rcond=None)   # (4, 3)
        return cls(A=coef[:3].T, b=coef[3])

    def forward(self, x):
        return x @ self.A.T + self.b

    def predire_dernier(self, x):
        return self(x[:, -1, :])


class MLPFenetre(nn.Module):
    """Flatten(32*3) -> Linear(96, 68) -> GELU -> Linear(68, 3) : 6 803 paramètres.

    Une seule sortie : l'incrément de la dernière position.
    """

    sortie_par_position = False

    def __init__(self, longueur=32, n_vars=3, cache=68):
        super().__init__()
        self.reseau = nn.Sequential(
            nn.Flatten(), nn.Linear(longueur * n_vars, cache), nn.GELU(), nn.Linear(cache, n_vars))

    def forward(self, x):
        return self.reseau(x)

    def predire_dernier(self, x):
        return self(x)


class LSTMDynamique(nn.Module):
    """LSTM(3, 39) -> Linear(39, 3) : 6 984 paramètres, une sortie par position."""

    sortie_par_position = True

    def __init__(self, n_vars=3, cache=39):
        super().__init__()
        self.lstm = nn.LSTM(n_vars, cache, batch_first=True)
        self.tete = nn.Linear(cache, n_vars)

    def forward(self, x):
        h, _ = self.lstm(x)   # état caché initial nul
        return self.tete(h)

    def predire_dernier(self, x):
        return self(x)[:, -1, :]
