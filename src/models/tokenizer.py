"""Tokenizer continu : un token = l'état complet (normalisé) à un instant.
( Inspire de Wu et al. (2020), Deep Transformer Models for Time Series Forecasting )
Chaîne : (B, L, n_vars) -> Linear(n_vars, d_model) -> + position apprise -> (B, L, d_model).
Aucune quantification, aucun arrondi : la précision des états est conservée (Lotentz est sensible).
"""
import torch
import torch.nn as nn


class TokenizerVecteur(nn.Module):
    def __init__(self, n_vars=3, d_model=16, block_size=32):
        super().__init__()
        self.n_vars = n_vars
        self.block_size = block_size
        self.proj = nn.Linear(n_vars, d_model)          # 3*16 + 16 = 64 paramètres
        self.pos = nn.Embedding(block_size, d_model)    # 32*16 = 512 paramètres

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"entrée attendue (B, L, {self.n_vars}), reçu {tuple(x.shape)}")
        if x.shape[-1] != self.n_vars:
            raise ValueError(f"dernière dimension attendue {self.n_vars}, reçu {x.shape[-1]}")
        L = x.shape[1]
        if not 1 <= L <= self.block_size:
            raise ValueError(f"longueur {L} hors de [1, {self.block_size}]")
        positions = torch.arange(L, device=x.device)
        return self.proj(x) + self.pos(positions)
