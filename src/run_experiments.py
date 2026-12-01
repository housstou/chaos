"""Plan d'expériences complet.  Usage : python -m src.run_experiments [--sans-entrainement]

{Transformer, MLP, LSTM} x graines {0, 1, 2} + persistance et AR linéaire.
Écrit results/metrics.csv, results/summary.csv, puis les figures.
"""
import argparse

import numpy as np
import pandas as pd

from .evaluate import charger_donnees, evaluer_modele
from .models import n_parametres
from .models.baselines import ARLineaire, Persistance
from .train import RACINE, charger, chemin_checkpoint, entrainer

MODELES = ("transformer", "mlp", "lstm")
GRAINES = (0, 1, 2)
COLONNES = ["modele", "seed", "n_parametres", "rmse_x1", "rmse_x2", "rmse_x3", "rmse_moyenne",
            "horizon_pas", "horizon_lyapunov", "q25", "q75"]
DOSSIER = RACINE / "results"


def ligne(nom, seed, modele, donnees):
    r = evaluer_modele(modele, donnees)
    print(f"{nom:12s} seed {seed!s:4s} RMSE {r['rmse_moyenne']:.5f}  horizon {r['horizon_pas']:.0f} pas"
          f" = {r['horizon_lyapunov']:.2f} TL  [{r['q25']:.2f}, {r['q75']:.2f}]"
          f"  censurés {r['n_censures']}", flush=True)
    sortie = {k: r[k] for k in COLONNES[3:]}
    sortie.update(modele=nom, seed=seed, n_parametres=n_parametres(modele))
    return sortie, r["e"]


def main(entrainement=True):
    donnees = charger_donnees()
    lignes, erreurs = [], {}
    for nom in MODELES:
        for seed in GRAINES:
            if entrainement or not chemin_checkpoint(nom, seed).exists():
                entrainer(nom, seed, verbeux=False)
            l, e = ligne(nom, seed, charger(nom, seed), donnees)
            lignes.append(l)
            erreurs[f"{nom}_seed{seed}"] = e
    for nom, m in [("persistance", Persistance(donnees["st"])),
                   ("ar_lineaire", ARLineaire.ajuster(donnees["z_train"], donnees["y_train"]))]:
        l, e = ligne(nom, "-", m, donnees)
        lignes.append(l)
        erreurs[nom] = e

    metrics = pd.DataFrame(lignes)[COLONNES]
    DOSSIER.mkdir(exist_ok=True)
    metrics.to_csv(DOSSIER / "metrics.csv", index=False)
    np.savez_compressed(DOSSIER / "erreurs_boucle_fermee.npz", **erreurs)

    colonnes_num = ["rmse_x1", "rmse_x2", "rmse_x3", "rmse_moyenne", "horizon_pas", "horizon_lyapunov"]
    groupes = metrics.groupby("modele", sort=False)
    resume = groupes[colonnes_num].agg(["mean", "std"])
    resume.columns = [f"{c}_{s}" for c, s in resume.columns]
    resume.insert(0, "n_parametres", groupes["n_parametres"].first())
    resume.insert(1, "n_graines", groupes.size())
    resume.to_csv(DOSSIER / "summary.csv")
    assert len(metrics) == 11 and not metrics.isna().any().any(), "metrics.csv incomplet"
    print(resume.round(5).to_string())

    from .figures import main as figures
    figures()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sans-entrainement", action="store_true",
                        help="réutilise les checkpoints existants")
    args = parser.parse_args()
    main(entrainement=not args.sans_entrainement)
