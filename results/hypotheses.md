# Hypothèses (écrites avant de lancer `run_experiments`)

Date : 2026-12-01. Seuil de l'horizon fixé à e(k) > 0,4 avant toute exécution des 9 entraînements.

- **H1** : le Transformer fait mieux que la persistance et que l'AR linéaire sur le RMSE à un pas.
- **H2** : à nombre de paramètres comparable (6 803 à 6 984), le Transformer, le MLP et le LSTM ont un RMSE à un pas du même ordre de grandeur.
- **H3** : en boucle fermée, tous les modèles divergent de la vraie trajectoire ; la différence porte sur l'horizon et sur la fidélité de l'attracteur.

Un résultat contraire est à discuter, pas à corriger.
