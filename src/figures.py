"""Figures du rapport.  Usage : python -m src.figures (après run_experiments)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluate import LAMBDA_MAX, SEUIL, boucle_fermee, charger_donnees, erreur_normalisee
from .train import RACINE, charger

DOSSIER = RACINE / "results"
FIG = DOSSIER / "figures"
# Couleur fixe par modèle (ordre catégoriel stable, jamais recyclé).
COULEURS = {"transformer": "#257de0", "mlp": "#f47230", "lstm": "#00b894",
            "persistance": "#f2a600", "ar_lineaire": "#ee7fac"}
NOMS = {"transformer": "Transformer", "mlp": "MLP", "lstm": "LSTM",
        "persistance": "Persistance", "ar_lineaire": "AR linéaire"}
VRAI = "#191919"
N_LONG = 10_000

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#999999", "font.size": 10, "lines.linewidth": 1.6})


def fig_pertes():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for nom in ("transformer", "mlp", "lstm"):
        h = json.load(open(DOSSIER / "logs" / f"{nom}_L32_seed0.json", encoding="utf-8"))["historique"]
        it = [r["iteration"] for r in h]
        axes[0].plot(it, [r["perte_train"] for r in h], color=COULEURS[nom], label=NOMS[nom])
        axes[1].plot(it, [r["perte_val"] for r in h], color=COULEURS[nom], label=NOMS[nom])
    for ax, titre in zip(axes, ("Entraînement (moyenne sur 250 it.)", "Validation")):
        ax.set_yscale("log")
        ax.set_xlabel("itération")
        ax.set_title(titre)
    axes[0].set_ylabel("perte MSE (incréments normalisés)")
    axes[1].legend(frameon=False)
    fig.suptitle("Pertes, graine 0 (MLP : dernière position ; autres : toutes les positions)")
    fig.tight_layout()
    fig.savefig(FIG / "01_pertes.png", dpi=150)
    plt.close(fig)


def fig_trajectoires(d, modeles, i=0):
    st, z = d["st"], d["z_test"][i:i + 1]
    t = np.arange(32, z.shape[1]) * st["dt"] * LAMBDA_MAX
    x1 = lambda zz: st["mean"][0] + st["std"][0] * zz[..., 0]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(t, x1(z[0, 32:]), color=VRAI, lw=2.2, label="vrai")
    for nom, m in modeles.items():
        zp = boucle_fermee(m, z[:, :32], z.shape[1] - 32, st)[0]
        ax.plot(t, x1(zp), color=COULEURS[nom], label=NOMS[nom])
    ax.set_xlabel("temps (temps de Lyapunov)")
    ax.set_ylabel("x1")
    ax.set_title(f"Boucle fermée, trajectoire de test n° {i} (graine 0)")
    ax.legend(frameon=False, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "02_trajectoires.png", dpi=150)
    plt.close(fig)


def fig_erreur(dt):
    erreurs = np.load(DOSSIER / "erreurs_boucle_fermee.npz")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for nom in COULEURS:
        cles = [k for k in erreurs.files if k == nom or k.startswith(nom + "_seed")]
        e = np.concatenate([erreurs[k] for k in cles])
        t = np.arange(1, e.shape[1] + 1) * dt * LAMBDA_MAX
        q25, med, q75 = np.percentile(e, [25, 50, 75], axis=0)
        ax.plot(t, med, color=COULEURS[nom], label=f"{NOMS[nom]} ({len(cles) * 100} traj.)")
        ax.fill_between(t, q25, q75, color=COULEURS[nom], alpha=0.15, lw=0)
    ax.axhline(SEUIL, color="#666666", ls="--", lw=1)
    ax.text(t[-1], SEUIL, f"seuil {SEUIL}", ha="right", va="bottom", color="#666666")
    ax.set_yscale("log")
    ax.set_xlabel("temps de prévision (temps de Lyapunov)")
    ax.set_ylabel("erreur normalisée e(k)")
    ax.set_title("Erreur en boucle fermée : médiane et quartiles (3 graines regroupées)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "03_erreur.png", dpi=150)
    plt.close(fig)


def fig_attracteur(d, modele):
    st = d["st"]
    z_long = d["z_long"]
    zp = boucle_fermee(modele, z_long[:, :32], N_LONG, st)[0]
    x_vrai = st["mean"] + st["std"] * z_long[0, 32:32 + N_LONG]
    x_sim = st["mean"] + st["std"] * zp
    fini = np.isfinite(x_sim).all(-1)
    stats = {"n_pas": N_LONG, "n_pas_finis": int(fini.sum()),
             "max_abs_sim": float(np.nanmax(np.abs(x_sim))),
             "moyenne_vrai": x_vrai.mean(0).tolist(), "ecart_type_vrai": x_vrai.std(0).tolist(),
             "moyenne_sim": x_sim[fini].mean(0).tolist(), "ecart_type_sim": x_sim[fini].std(0).tolist(),
             "e_final": float(erreur_normalisee(zp[-1], z_long[0, 32 + N_LONG - 1]))}
    json.dump(stats, open(DOSSIER / "attracteur_transformer_seed0.json", "w", encoding="utf-8"), indent=1)
    fig = plt.figure(figsize=(11, 5))
    for j, (x, titre, c) in enumerate([(x_vrai, "Vrai (RK4)", VRAI),
                                       (x_sim[fini], "Transformer, boucle fermée (graine 0)",
                                        COULEURS["transformer"])]):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        ax.plot(*x.T, color=c, lw=0.3)
        ax.set_title(f"{titre}\n{N_LONG} pas depuis z_long[0:32]")
        ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("x3")
    fig.tight_layout()
    fig.savefig(FIG / "04_attracteur.png", dpi=150)
    plt.close(fig)
    return stats


def fig_tableau():
    r = pd.read_csv(DOSSIER / "summary.csv", index_col=0)
    lignes = []
    for nom in ("persistance", "ar_lineaire", "mlp", "lstm", "transformer"):
        s = r.loc[nom]
        pm = lambda c, f: (f"{s[c + '_mean']:{f}}" if np.isnan(s[c + "_std"])
                           else f"{s[c + '_mean']:{f}} ± {s[c + '_std']:{f}}")
        lignes.append([NOMS[nom], f"{int(s['n_parametres'])}", pm("rmse_moyenne", ".5f"),
                       pm("horizon_lyapunov", ".2f")])
    tableau = pd.DataFrame(lignes, columns=["Modèle", "Paramètres", "RMSE à un pas (moy. x1,x2,x3)",
                                            "Horizon médian (temps de Lyapunov)"])
    tableau.to_csv(FIG / "05_tableau.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 2.4))
    ax.axis("off")
    t = ax.table(cellText=tableau.values, colLabels=tableau.columns, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.6)
    ax.set_title("Synthèse sur le test (± : écart-type entre 3 graines)")
    fig.tight_layout()
    fig.savefig(FIG / "05_tableau.png", dpi=150)
    plt.close(fig)
    return tableau


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = charger_donnees()
    modeles = {nom: charger(nom, 0) for nom in ("transformer", "mlp", "lstm")}
    fig_pertes()
    fig_trajectoires(d, modeles)
    fig_erreur(d["st"]["dt"])
    stats = fig_attracteur(d, modeles["transformer"])
    print("Simulation longue :", json.dumps(stats))
    print(fig_tableau().to_string(index=False))


if __name__ == "__main__":
    main()
