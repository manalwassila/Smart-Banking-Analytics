# Campagne avancée UCI Taiwan — semaine 9

Statut expérimental. Seules les 24 000 observations du développement contribuent aux plis, aux ajustements, à la sélection de variables et aux choix de seuil. Les 6 000 observations du holdout historique sont exclues (6000 lignes). Aucun entraînement ne remplace RF-B dans l'application.

## Protocole

Validation imbriquée StratifiedGroupKFold à trois plis externes et trois internes, groupes de profils identiques définis sans ID ni cible. Les seuils internes maximisent F1 sous FPR ≤ 20 %. Hyperparamètres optimisés avec Optuna et étude SQLite persistante par famille et pli externe. Chaque essai Optuna est isolé dans un processus et arrêté de force à 180 secondes. Les dépassements sont conservés comme échecs dans SQLite. Les résultats sont exploratoires et les plis ne constituent pas une validation indépendante.

## Comparaison des plis externes

| Candidat | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | Average Precision | FPR | TN/FP/FN/TP | Plis FPR >20 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BestBase+mutual_information | 0.7935 | 0.5321 | 0.5598 | 0.5453 | 0.5538 | 0.7827 | 0.5514 | 0.1401 | 16073/2618/2337/2972 | 0 |
| BestBase+rfe | 0.7941 | 0.5342 | 0.5596 | 0.5460 | 0.5539 | 0.7849 | 0.5542 | 0.1393 | 16088/2603/2338/2971 | 0 |
| BestBase+shap | 0.7851 | 0.5127 | 0.5817 | 0.5449 | 0.5664 | 0.7860 | 0.5564 | 0.1571 | 15754/2937/2221/3088 | 0 |
| CatBoost | 0.7883 | 0.5213 | 0.5711 | 0.5438 | 0.5595 | 0.7858 | 0.5528 | 0.1500 | 15888/2803/2277/3032 | 0 |
| LightGBM | 0.7840 | 0.5104 | 0.5898 | 0.5470 | 0.5718 | 0.7877 | 0.5602 | 0.1608 | 15685/3006/2178/3131 | 0 |
| RF-B | 0.7930 | 0.5314 | 0.5673 | 0.5480 | 0.5592 | 0.7852 | 0.5613 | 0.1429 | 16020/2671/2297/3012 | 0 |
| RandomForest | 0.7943 | 0.5345 | 0.5540 | 0.5436 | 0.5497 | 0.7843 | 0.5556 | 0.1374 | 16123/2568/2368/2941 | 0 |
| SoftVoting_equal | 0.7902 | 0.5394 | 0.5515 | 0.5354 | 0.5427 | 0.7884 | 0.5607 | 0.1419 | 16038/2653/2381/2928 | 1 |
| StackingClassifier | 0.7960 | 0.5384 | 0.5596 | 0.5481 | 0.5547 | 0.7883 | 0.5614 | 0.1369 | 16132/2559/2338/2971 | 0 |
| WeightedVoting | 0.7944 | 0.5343 | 0.5670 | 0.5494 | 0.5596 | 0.7881 | 0.5604 | 0.1410 | 16056/2635/2299/3010 | 0 |
| XGBoost | 0.7968 | 0.5405 | 0.5508 | 0.5451 | 0.5484 | 0.7874 | 0.5585 | 0.1333 | 16200/2491/2385/2924 | 0 |

## Cibles expérimentales

Cibles visées : Accuracy ≥ 0,85, Precision ≥ 0,60, Recall ≥ 0,70, F1 ≥ 0,65, ROC-AUC ≥ 0,82 et FPR ≤ 0,20. Les valeurs ne sont pas garanties.

## Artefacts

`comparative_metrics.csv`, `outer_fold_metrics.csv`, `feature_ensemble_outer_metrics.csv`, `paired_outer_fold_confidence_intervals.csv`, `trial_runtime_summary.csv`, `false_positive_false_negative_summary.csv`, `trials.jsonl`, bases Optuna SQLite, graphiques de compromis et matrices de confusion. Hyperparamètres détaillés dans les fichiers d’essais JSONL et les métriques par pli.

## Limites

Les seuils, pondérations, hyperparamètres, sélections de variables et combinaisons d’ensemble sont choisis sur les données internes. Les intervalles et écarts appariés sont calculés sur les trois plis externes, avec la loi t et 2 degrés de liberté. Ce petit nombre de plis donne des intervalles peu précis et ne remplace pas un bootstrap par groupe. Les résultats restent exploratoires, sans validation indépendante. Aucun holdout historique n'est réutilisé.

La sélection MI, RFE ou SHAP a été appliquée au modèle dont le F1 interne était le meilleur dans chaque pli externe. Le nom `BestBase+...` regroupe donc trois familles éventuellement différentes, indiquées dans `selected_base` de `outer_fold_metrics.csv`. Les paires de variables fortement corrélées déjà identifiées sur les mêmes données sont recensées dans `reports/week8/uci_taiwan/advanced/high_correlation_pairs.csv`.

Les essais Optuna terminés sont enregistrés dans les bases SQLite `*_bounded_v2_outer*.sqlite3`. Le premier pli Random Forest contient six essais terminés et un essai échoué pendant l'arrêt/reprise. Les autres études ont cinq essais terminés chacune. Les essais abandonnés des premiers tests de durée sont conservés dans leurs bases séparées.
