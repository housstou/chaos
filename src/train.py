"""Entraînement d'un modèle.  Usage : python -m src.train --modele transformer --seed 0

Optimiseur (configure_optimizers) et planning du taux d'apprentissage (get_lr)
repris de nanoGPT (A. Karpathy, licence MIT, commit 3adf61e).
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data.dataloader import creer_dataloaders
from .models import n_parametres
from .models.baselines import LSTMDynamique, MLPFenetre, Persistance
from .models.transformer import Config, TransformerDynamique

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_CKPT = RACINE / "checkpoints"
DOSSIER_LOGS = RACINE / "results" / "logs"

N_ITERATIONS = 5000
LR_MAX, LR_MIN, WARMUP = 1e-3, 1e-4, 100
EVAL_INTERVALLE = 250


def fixer_graines(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def construire(nom_modele, longueur=32, n_vars=3):
    if nom_modele == "transformer":
        return TransformerDynamique(Config(block_size=longueur, n_in=n_vars, n_out=n_vars))
    if nom_modele == "mlp":
        return MLPFenetre(longueur, n_vars)
    if nom_modele == "lstm":
        return LSTMDynamique(n_vars)
    raise ValueError(f"modèle inconnu : {nom_modele}")


def chemin_checkpoint(nom_modele, seed, longueur=32):
    return DOSSIER_CKPT / f"{nom_modele}_L{longueur}_seed{seed}.pt"


def charger(nom_modele, seed, longueur=32):
    modele = construire(nom_modele, longueur)
    etat = torch.load(chemin_checkpoint(nom_modele, seed, longueur), map_location="cpu")
    modele.load_state_dict(etat["modele"])
    return modele.eval()


def configurer_optimiseur(modele, weight_decay=0.01, lr=LR_MAX, betas=(0.9, 0.95)):
    """Décroissance de poids sur les tenseurs de dimension >= 2 seulement (nanoGPT)."""
    params = [p for p in modele.parameters() if p.requires_grad]
    groupes = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
               {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
    return torch.optim.AdamW(groupes, lr=lr, betas=betas)


def get_lr(it, lr_max=LR_MAX, lr_min=LR_MIN, warmup=WARMUP, decay_iters=N_ITERATIONS):
    """Montée linéaire puis décroissance cosinus (nanoGPT)."""
    if it < warmup:
        return lr_max * (it + 1) / (warmup + 1)
    if it > decay_iters:
        return lr_min
    ratio = (it - warmup) / (decay_iters - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return lr_min + coeff * (lr_max - lr_min)


def perte(modele, X, Y):
    """MSE sur toutes les positions (Transformer, LSTM) ou sur la dernière (MLP)."""
    sortie = modele(X)
    if getattr(modele, "sortie_par_position", True):
        return F.mse_loss(sortie, Y)
    return F.mse_loss(sortie, Y[:, -1])


@torch.no_grad()
def perte_validation(modele, val_loader):
    modele.eval()
    total, n = 0.0, 0
    for X, Y in val_loader:
        total += perte(modele, X, Y).item() * X.shape[0]
        n += X.shape[0]
    modele.train()
    return total / n


def entrainer(nom_modele, seed, longueur=32, variables=(0, 1, 2), verbeux=True):
    fixer_graines(seed)
    train_loader, val_loader = creer_dataloaders(longueur, variables, batch_size=64,
                                                 n_iterations=N_ITERATIONS, graine=seed)
    modele = construire(nom_modele, longueur, len(variables))
    optimiseur = configurer_optimiseur(modele)
    historique = []
    meilleure, meilleure_it = float("inf"), -1
    chemin = chemin_checkpoint(nom_modele, seed, longueur)
    DOSSIER_CKPT.mkdir(exist_ok=True)
    DOSSIER_LOGS.mkdir(parents=True, exist_ok=True)
    debut, cumul, n_cumul = time.time(), 0.0, 0

    modele.train()
    for it, (X, Y) in enumerate(train_loader):
        for g in optimiseur.param_groups:
            g["lr"] = get_lr(it)
        l = perte(modele, X, Y)
        optimiseur.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        optimiseur.step()
        cumul += l.item()
        n_cumul += 1
        dernier = it == N_ITERATIONS - 1
        if (it + 1) % EVAL_INTERVALLE == 0 or dernier:
            pv = perte_validation(modele, val_loader)
            historique.append({"iteration": it + 1, "perte_train": cumul / n_cumul, "perte_val": pv})
            cumul, n_cumul = 0.0, 0
            if pv < meilleure:
                meilleure, meilleure_it = pv, it + 1
                torch.save({"modele": modele.state_dict(), "nom": nom_modele, "seed": seed,
                            "longueur": longueur, "iteration": it + 1, "perte_val": pv}, chemin)
            if verbeux:
                print(f"[{nom_modele} s{seed}] it {it + 1:5d}  train {historique[-1]['perte_train']:.5f}"
                      f"  val {pv:.5f}  ({time.time() - debut:.0f} s)", flush=True)

    resultat = {"modele": nom_modele, "seed": seed, "longueur": longueur,
                "n_parametres": n_parametres(modele), "meilleure_perte_val": meilleure,
                "meilleure_iteration": meilleure_it, "duree_s": time.time() - debut,
                "historique": historique}
    with open(DOSSIER_LOGS / f"{nom_modele}_L{longueur}_seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(resultat, f, indent=1)
    return resultat


@torch.no_grad()
def perte_validation_persistance(longueur=32, variables=(0, 1, 2)):
    """Perte de validation de la persistance, calculée comme pour le Transformer."""
    st = dict(np.load(RACINE / "src" / "data" / "artefacts" / "lorenz_processed.npz"))
    _, val_loader = creer_dataloaders(longueur, variables)
    return perte_validation(Persistance(st), val_loader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modele", default="transformer", choices=["transformer", "mlp", "lstm"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    r = entrainer(args.modele, args.seed)
    print(f"Meilleure perte de validation : {r['meilleure_perte_val']:.5f} (it {r['meilleure_iteration']})")
    print(f"Persistance (validation)      : {perte_validation_persistance():.5f}")
