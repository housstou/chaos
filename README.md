# Transformer pour la prédiction de Lorenz-63

**Question.** Un Transformer causal, avec un tokenizer adapté aux données numériques, peut-il apprendre la dynamique du système chaotique de Lorenz-63 et simuler ses trajectoires en boucle fermée, par comparaison avec un MLP à fenêtre, un LSTM et deux références simples (persistance, AR linéaire) ?

## Installation

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Commandes (depuis la racine)

```
python -m src.data.generate        # données brutes (RK4, dt = 0,01)
python -m src.data.preprocess      # normalisation (statistiques de l'entraînement)
python -m src.data.dataloader      # tests des loaders
python -m pytest tests -q          # tests des modèles et de l'évaluation
python -m src.train --modele transformer --seed 0   # un entraînement
python -m src.run_experiments      # 9 entraînements + références + figures
python -m src.figures              # figures seules (après run_experiments)
```

Remarque : le code de données est dans `src/data/` (et non `data/` comme dans le cahier des charges) ; les commandes sont donc `python -m src.data.*`.

## Notebook de synthèse

`notebook.ipynb` résume le projet et compare les modèles en important le code de `src/` (aucune réimplémentation) : données, tokenizer, vérifications en direct (causalité, oracle), évaluation des 9 modèles et des références, figures, hypothèses. Il est livré exécuté. Pour le relancer (≈ 1 min 30 avec les checkpoints fournis) :

```
pip install jupyter
jupyter notebook notebook.ipynb
```

Mettre `ENTRAINER = True` dans la première cellule pour réentraîner les 9 modèles (≈ 15 min sur CPU).

## Structure

```
src/data/          simulation, génération, normalisation, dataset, dataloaders
src/models/        tokenizer.py, transformer.py (nanoGPT adapté), baselines.py
src/train.py       AdamW + get_lr de nanoGPT, validation toutes les 250 it.
src/evaluate.py    RMSE à un pas, boucle fermée, horizon
src/run_experiments.py, src/figures.py
tests/test_model.py
results/           metrics.csv, summary.csv, logs/, figures/, hypotheses.md
checkpoints/       {modele}_L32_seed{seed}.pt (versionnés, ≈ 30 Ko chacun)
notebook.ipynb     synthèse exécutable
```

## Résultats

Tous les chiffres viennent de `python -m src.run_experiments` (fichiers `results/metrics.csv`, `results/summary.csv`). Test : 100 trajectoires de 1 200 pas ; contexte 32 ; seuil d'horizon e(k) > 0,4 (fixé avant exécution, voir `results/hypotheses.md`).

| Modèle | Paramètres | RMSE à un pas (moyenne x1, x2, x3) | Horizon médian (temps de Lyapunov) |
|---|---|---|---|
| Persistance | 0 | 0,6227 | 0,07 (8 pas) |
| AR linéaire | 12 | 0,4226 | 0,07 (8 pas) |
| MLP | 6 803 | 0,00560 ± 0,00025 | 2,12 ± 0,36 |
| LSTM | 6 984 | 0,00087 ± 0,00010 | 4,59 ± 0,47 |
| Transformer | 6 848 | 0,00610 ± 0,00124 | 2,13 ± 0,60 |

± : écart-type entre les graines 0, 1, 2. RMSE en unités physiques. Horizon par graine (Transformer) : 1,99 / 2,79 / 1,61 ; (MLP) : 2,28 / 2,37 / 1,71 ; (LSTM) : 5,12 / 4,44 / 4,21.

Perte de validation (MSE sur les incréments normalisés, toutes positions) : Transformer graine 0 = 5,8e-5, persistance = 0,989.

**Simulation longue** (Transformer graine 0, 10 000 pas depuis `z_long[0:32]`) : pas de divergence numérique, la trajectoire reste sur l'attracteur. Moyennes simulées [0,03 ; 0,05 ; 23,53] contre [-0,27 ; -0,26 ; 23,61] pour la vraie trajectoire ; écarts-types [7,92 ; 9,05 ; 8,66] contre [7,92 ; 8,98 ; 8,57] (`results/attracteur_transformer_seed0.json`). Seul l'attracteur du Transformer a été simulé.

### Figures

| | |
|---|---|
| ![](results/figures/01_pertes.png) | ![](results/figures/02_trajectoires.png) |
| ![](results/figures/03_erreur.png) | ![](results/figures/04_attracteur.png) |

### Hypothèses

- **H1 (confirmée)** : le Transformer a un RMSE à un pas environ 100 fois plus petit que la persistance et 70 fois plus petit que l'AR linéaire.
- **H2 (partiellement rejetée)** : le Transformer et le MLP sont au même niveau (0,0061 contre 0,0056, différence inférieure à l'écart entre graines), mais le LSTM est environ 7 fois meilleur. Explication observée sur la validation (graine 0) : à la **dernière position**, la MSE du LSTM vaut 1,6e-6 contre 6,4e-5 (Transformer) et 6,7e-5 (MLP). Sa perte moyenne (~1e-4) est dominée par la position 0, où l'état caché est nul (MSE 3e-3). À capacité égale, la récurrence semble mieux adaptée à ce problème markovien et lisse que l'attention sur 32 pas.
- **H3 (confirmée)** : tous les modèles finissent par quitter la vraie trajectoire (une seule trajectoire sur 300, pour le LSTM, reste sous le seuil pendant les 1 168 pas). Le classement en horizon suit celui du RMSE à un pas : LSTM (4,6) > Transformer ≈ MLP (2,1) ≫ références (0,07). Le Transformer reproduit l'attracteur sur 10 000 pas.

### Différences de protocole à signaler

- Le MLP est entraîné sur la dernière position seulement (une seule sortie), le Transformer et le LSTM sur toutes les positions.
- La persistance et l'AR linéaire ont le même horizon (8 pas) : l'AR linéaire ne capture pas les termes non linéaires (RMSE sur x2 et x3 proche de la persistance).
- Horizon : `k` compté à partir de 1 (premier pas prédit) ; les quartiles `q25`, `q75` de `metrics.csv` sont en temps de Lyapunov.
- Checkpoint retenu : celui de la meilleure perte de validation (itération 4 750 ou 5 000 selon les cas).

## Limites et perspectives

Un seul système, un seul contexte (32), pas de bruit, 3 graines, une seule configuration d'hyperparamètres (aucun réglage par modèle). Le tokenizer est un embedding continu (`Linear(3, 16)` + positions apprises), pas un tokenizer discret : son adéquation reste à faire valider par l'enseignant. Perspectives : contexte 1, observation de x1 seul, bruit, tokenisation par patchs ou par quantification, cartes d'attention, recalcul de l'exposant de Lyapunov du modèle.

## Citations

1. Vaswani et al. (2017), *Attention Is All You Need*. https://arxiv.org/abs/1706.03762
2. Karpathy, nanoGPT (licence MIT, commit `3adf61e`). https://github.com/karpathy/nanoGPT — repris : `LayerNorm`, `CausalSelfAttention`, `MLP`, `Block`, initialisation, `configure_optimizers`, `get_lr`.
3. Tandeo et Drumetz, TP « RNN et Transformer sur Lorenz-63 », IMT Atlantique.
