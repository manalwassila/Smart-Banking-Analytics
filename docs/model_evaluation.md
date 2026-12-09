# Évaluation des baselines — semaine 4

## Protocole exécuté

- Jeu synthétique local : 50 000 demandes ; `TARGET=1` dans 18,88 % des cas.
- Coupure : intake de demande. Partition sur les dates uniques, sans séparer une même date : train 30 085 lignes (2023-01-01–2024-10-18), validation 9 890 (2024-10-19–2025-05-25), test final 10 025 (2025-05-26–2025-12-30).
- Cibles par partition : train 5 683 défauts / 24 402 sans défaut ; validation 1 869 / 8 021 ; test 1 886 / 8 139.
- Même features en liste blanche et mêmes partitions pour les trois modèles. Imputation et encodage sont ajustés dans les pipelines sur le train ; normalisation numérique uniquement pour Logistic Regression.
- Seuil descriptif fixe à 0,5. Aucun seuil ni hyperparamètre n’est choisi à partir du test. Le diagnostic initial du Random Forest sur train/validation a signalé un fort écart ; son baseline a été régularisé par `max_depth=12` et `min_samples_leaf=5` avant l’évaluation finale.
- Temps d’entraînement mesuré sur cette machine ; ils ne sont pas des métriques de performance généralisables.

## Résultats test réellement obtenus

| Modèle | Accuracy | Precision défaut | Recall défaut | F1 défaut | ROC-AUC | PR-AUC (AP) | Entraînement (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0,7290 | 0,3579 | **0,5551** | 0,4353 | **0,7033** | 0,3675 | 0,148 |
| Random Forest | **0,7742** | **0,4119** | 0,4687 | **0,4385** | 0,6993 | **0,3790** | 1,909 |
| XGBoost | 0,7372 | 0,3655 | 0,5398 | 0,4359 | 0,7004 | 0,3728 | 2,171 |

Matrices au seuil 0,5, avec lignes = vraie classe `[0, 1]` et colonnes = classe prédite `[0, 1]` :

- Logistic Regression : `[[6261, 1878], [839, 1047]]`.
- Random Forest : `[[6877, 1262], [1002, 884]]`.
- XGBoost : `[[6372, 1767], [868, 1018]]`.

Logistic Regression détecte le plus de défauts à ce seuil (1 047 sur 1 886, soit 55,5 %), mais génère aussi 1 878 faux positifs. XGBoost en détecte 1 018 ; Random Forest en détecte 884. Le rappel de tous les modèles reste insuffisant pour considérer le résultat comme prêt à l’emploi. La précision plus élevée du Random Forest signifie moins de faux positifs parmi ses alertes, mais il manque 1 002 défauts.

## Surapprentissage préliminaire

| Modèle | ROC-AUC train | ROC-AUC validation | Écart train − validation | F1 train | F1 validation |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0,7000 | 0,6986 | 0,0014 | 0,4259 | 0,4311 |
| Random Forest | 0,8789 | 0,6977 | 0,1812 | 0,5282 | 0,4332 |
| XGBoost | 0,8168 | 0,6933 | 0,1235 | 0,5193 | 0,4335 |

Le diagnostic train/validation est un signal préliminaire, pas une estimation de généralisation indépendante. Le Random Forest reste le plus surajusté des trois malgré la régularisation baseline ; XGBoost présente aussi un écart notable. Logistic Regression a le plus petit écart.

## Lecture et limites

Au critère demandé de détection des défauts, **Logistic Regression est le choix préliminaire le plus intéressant**, grâce au meilleur rappel et ROC-AUC sur ce split. Ce n’est pas une sélection définitive : le Random Forest domine Accuracy, Precision, F1 et PR-AUC ; les priorités métier et les coûts d’erreur doivent être définis avant tout choix final.

Les données sont synthétiques, sans générateur documenté ; elles ne mesurent donc pas une performance sur des clients ou prêts réels. La disponibilité du snapshot financier à l’intake est une hypothèse faute de date as-of. Le seuil 0,5 n’est pas optimisé, les scores ne sont pas calibrés, et une seule période de test ne remplace pas une validation externe. Aucune optimisation avancée ni interprétabilité SHAP n’a été réalisée.

## Fichiers générés

- Métriques : [`model_metrics.csv`](../reports/model_metrics.csv), [`model_metrics.json`](../reports/model_metrics.json).
- Configuration et versions : [`training_config.json`](../reports/training_config.json).
- Courbes : [`roc_curves_test.png`](../reports/roc_curves_test.png), [`precision_recall_curves_test.png`](../reports/precision_recall_curves_test.png).
- Matrices et comparaison : [`confusion_matrices_test.png`](../reports/confusion_matrices_test.png), [`model_comparison.png`](../reports/model_comparison.png).
- Artefacts : `models/logistic_regression.joblib`, `models/random_forest.joblib`, `models/xgboost.joblib`.

