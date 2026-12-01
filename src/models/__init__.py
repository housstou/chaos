"""Modèles : tokenizer, Transformer (nanoGPT adapté) et références."""


def n_parametres(modele):
    """Nombre total de paramètres (somme des numel)."""
    return sum(p.numel() for p in modele.parameters())
