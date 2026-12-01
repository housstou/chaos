"""Évaluation : RMSE à un pas, boucle fermée, horizon de prévision.

Usage : python -m src.evaluate   (évalue persistance, AR et les checkpoints présents)
"""
import numpy as np
import torch

from .data.preprocess import FICHIER_PRET

SEUIL = 0.4            # seuil de l'horizon, fixé avant de regarder les résultats
LAMBDA_MAX = 0.906     # exposant de Lyapunov maximal de Lorenz-63
LONGUEUR = 32


def charger_donnees(fichier=FICHIER_PRET):
    d = np.load(fichier)
    st = {k: d[k] for k in ("mean", "std", "mean_d", "std_d")}
    st["dt"] = float(d["dt"])
    return {"z_test": d["z_test"], "y_test": d["y_test"], "z_long": d["z_long"],
            "z_train": d["z_train"], "y_train": d["y_train"],
            "z_val": d["z_val"], "y_val": d["y_val"], "st": st}


def _tenseur(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float32))


@torch.no_grad()
def rmse_un_pas(modele, z_test, y_test=None, st=None, longueur=LONGUEUR, taille_lot=8192):
    """RMSE par variable en unités physiques sur x(t+1), entrées réelles.

    Fenêtres z[s:s+longueur], s = 0 .. T-longueur-1 ; cible x(s+longueur).
    """
    modele.eval()
    N, T, _ = z_test.shape
    debuts = np.arange(T - longueur)
    mean, std = _tenseur(st["mean"]), _tenseur(st["std"])
    mean_d, std_d = _tenseur(st["mean_d"]), _tenseur(st["std_d"])
    z = _tenseur(z_test)
    # Toutes les fenêtres : (N * n_debuts, longueur, 3)
    idx = torch.as_tensor(debuts)[:, None] + torch.arange(longueur)[None, :]
    fenetres = z[:, idx].reshape(-1, longueur, 3)
    cibles = z[:, debuts + longueur].reshape(-1, 3)
    somme = torch.zeros(3, dtype=torch.float64)
    for i in range(0, fenetres.shape[0], taille_lot):
        X = fenetres[i:i + taille_lot]
        y_hat = modele.predire_dernier(X)
        z_next = X[:, -1] + mean_d + std_d * y_hat
        err = (mean + std * z_next) - (mean + std * cibles[i:i + taille_lot])
        somme += (err.double() ** 2).sum(0)
    return torch.sqrt(somme / fenetres.shape[0]).numpy()


@torch.no_grad()
def boucle_fermee(modele, z_init, n_pas, st):
    """Simulation autonome. z_init (B, L, 3) -> (B, n_pas, 3) en espace normalisé."""
    modele.eval()
    mean_d, std_d = _tenseur(st["mean_d"]), _tenseur(st["std_d"])
    fenetre = _tenseur(z_init).clone()
    sortie = torch.empty(fenetre.shape[0], n_pas, 3)
    for k in range(n_pas):
        y_hat = modele.predire_dernier(fenetre)
        z_next = fenetre[:, -1] + mean_d + std_d * y_hat   # inversion avant addition
        sortie[:, k] = z_next
        fenetre = torch.cat([fenetre[:, 1:], z_next[:, None]], dim=1)
    return sortie.numpy()


def erreur_normalisee(z_pred, z_vrai):
    """e(k) = sqrt(mean_j (z_hat_j(k) - z_j(k))^2) ; forme (B, n_pas)."""
    return np.sqrt(np.mean((np.asarray(z_pred) - np.asarray(z_vrai)) ** 2, axis=-1))


def horizon(e, seuil=SEUIL):
    """Premier k (1 = premier pas prédit) tel que e > seuil ; n_pas si jamais (censuré)."""
    e = np.asarray(e)
    depasse = e > seuil
    n_pas = e.shape[-1]
    return np.where(depasse.any(-1), depasse.argmax(-1) + 1, n_pas)


def en_lyapunov(k, dt=0.01):
    return np.asarray(k) * dt * LAMBDA_MAX


def evaluer_modele(modele, donnees=None, longueur=LONGUEUR):
    """RMSE à un pas, horizon médian (pas, temps de Lyapunov), quartiles sur le test."""
    donnees = donnees or charger_donnees()
    st, z_test = donnees["st"], donnees["z_test"]
    rmse = rmse_un_pas(modele, z_test, donnees["y_test"], st, longueur)
    n_pas = z_test.shape[1] - longueur
    z_pred = boucle_fermee(modele, z_test[:, :longueur], n_pas, st)
    e = erreur_normalisee(z_pred, z_test[:, longueur:])
    h = horizon(e)
    q25, med, q75 = np.percentile(h, [25, 50, 75])
    return {
        "rmse_x1": rmse[0], "rmse_x2": rmse[1], "rmse_x3": rmse[2],
        "rmse_moyenne": rmse.mean(),
        "horizon_pas": med, "horizon_lyapunov": en_lyapunov(med, st["dt"]),
        "q25": en_lyapunov(q25, st["dt"]), "q75": en_lyapunov(q75, st["dt"]),
        "n_censures": int((h == n_pas).sum()),
        "e": e, "z_pred": z_pred,
    }


if __name__ == "__main__":
    from .models.baselines import ARLineaire, Persistance
    d = charger_donnees()
    for nom, m in [("persistance", Persistance(d["st"])),
                   ("ar_lineaire", ARLineaire.ajuster(d["z_train"], d["y_train"]))]:
        r = evaluer_modele(m, d)
        print(f"{nom:12s} RMSE {r['rmse_moyenne']:.4f}  horizon {r['horizon_pas']:.0f} pas "
              f"({r['horizon_lyapunov']:.2f} TL)")
