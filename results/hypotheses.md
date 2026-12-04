# Hypothèses (écrites avant de lancer `run_experiments`)

Date : 2026-12-01. Seuil de l'horizon fixé à e(k) > 0,4 avant toute exécution des 9 entraînements.

- **H1** : le Transformer fait mieux que l'AR linéaire sur le RMSE à un pas.
- **H2** : à nombre de paramètres comparable (6 848 et 6 984), le Transformer et le LSTM ont un RMSE à un pas du même ordre de grandeur.
- **H3** : en boucle fermée, tous les modèles divergent de la vraie trajectoire ; la différence porte sur l'horizon et sur la fidélité de l'attracteur.

Un résultat contraire est à discuter, pas à corriger.

Mise à jour du 2026-12-04 : comparaison réduite au LSTM et à l'AR linéaire (persistance et MLP à fenêtre retirés) ; les hypothèses ci-dessus en sont la restriction, sans autre changement de protocole.
