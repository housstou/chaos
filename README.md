# Transformer pour la prédiction de Lorenz-63
 
Un Transformer causal peut-il apprendre la dynamique du système chaotique de Lorenz-63, puis simuler ses trajectoires seul (en boucle fermée) ? Le projet le compare à un LSTM de même taille et à un modèle AR linéaire.
 
## Installation
 
```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```
 
## Utilisation
 
Toutes les commandes se lancent depuis la racine du projet.
 
```
python -m src.data.generate        # simule les trajectoires (RK4, dt = 0,01)
python -m src.data.preprocess      # normalise les données
python -m pytest tests -q          # lance les tests
python -m src.train --modele transformer --seed 0   # entraîne un modèle
python -m src.run_experiments      # entraîne et évalue tous les modèles, puis trace les figures
```
 
## Notebook
 
`notebook.ipynb` présente le projet de bout en bout en réutilisant le code de `src/`. 
 
```
pip install jupyter
jupyter notebook notebook.ipynb
```
 
Pour réentraîner les modèles , mettre `ENTRAINER = True` dans la première cellule.
 
## Organisation
 
```
src/data/       simulation, normalisation, fenêtres et dataloaders
src/models/     tokenizer, Transformer (adapté de nanoGPT), LSTM et AR linéaire
src/train.py    boucle d'entraînement
src/evaluate.py RMSE à un pas, boucle fermée, horizon de prévision
tests/          tests des modèles et de l'évaluation
results/        métriques, figures et hypothèses
checkpoints/    modèles entraînés
```
 
## Bibliographie

1. Attention Is All You Need : https://arxiv.org/abs/1706.03762
2. Karpathy, nanoGPT https://github.com/karpathy/nanoGPT 
3. Deep Transformer Models for
  Time Series Forecasting: The Influenza Prevalence Case  https://arxiv.org/abs/2001.08317  
4. Decision Transformer: Reinforcement Learning
  via Sequence Modeling: https://arxiv.org/abs/2001.08317
