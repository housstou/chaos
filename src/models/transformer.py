"""Transformer causal pour la dynamique de Lorenz-63.

Composants repris de nanoGPT (Andrej Karpathy, licence MIT, commit 3adf61e,
https://github.com/karpathy/nanoGPT, fichier model.py) : LayerNorm,
CausalSelfAttention, MLP, Block, et la logique d'initialisation (_init_weights,
initialisation réduite des c_proj).

Changements par rapport à nanoGPT :
- l'embedding de mots `wte` et les positions `wpe` sont remplacés par
  TokenizerVecteur (Linear 3 -> 16 + positions apprises) ;
- la tête `lm_head` vers le vocabulaire est remplacée par Linear(16, 3) sans
  partage de poids avec l'entrée ;
- forward renvoie la prédiction d'incrément normalisé à chaque position (pas de
  perte calculée dans le modèle, la perte MSE est dans train.py) ;
- pas de génération par échantillonnage (la boucle fermée est dans evaluate.py) ;
- attention : `flash=False` force le calcul manuel (utile pour les cartes
  d'attention) ; la version rapide est appelée avec is_causal=True.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from .tokenizer import TokenizerVecteur


class LayerNorm(nn.Module):
    """LayerNorm avec biais optionnel (repris de nanoGPT)."""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """Attention multi-têtes causale (repris de nanoGPT)."""

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.flash = config.flash and hasattr(F, "scaled_dot_product_attention")
        # Masque causal : la position i ne lit que les positions j <= i.
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if self.flash:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None,
                dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """MLP du bloc : D -> 4D -> D avec GELU (repris de nanoGPT)."""

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Bloc Pre-LN : x + Attn(LN(x)), puis x + MLP(LN(x)) (repris de nanoGPT)."""

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class Config:
    block_size: int = 32
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 16
    n_in: int = 3
    n_out: int = 3
    bias: bool = False
    dropout: float = 0.0
    flash: bool = True


class TransformerDynamique(nn.Module):
    """x (B, L, 3) -> tokenizer -> blocs -> LayerNorm -> Linear(16, 3) -> (B, L, 3)."""

    sortie_par_position = True

    def __init__(self, config=None):
        super().__init__()
        self.config = config = config or Config()
        self.tokenizer = TokenizerVecteur(config.n_in, config.n_embd, config.block_size)
        self.blocs = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(config.n_embd, bias=config.bias)
        self.tete = nn.Linear(config.n_embd, config.n_out, bias=False)
        # Initialisation de nanoGPT.
        self.apply(self._init_weights)
        for nom, p in self.named_parameters():
            if nom.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x):
        h = self.tokenizer(x)
        for bloc in self.blocs:
            h = bloc(h)
        return self.tete(self.ln_f(h))

    def predire_dernier(self, x):
        return self(x)[:, -1, :]
