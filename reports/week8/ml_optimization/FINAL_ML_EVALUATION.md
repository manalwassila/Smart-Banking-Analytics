# Sélection et comparaison des modèles — semaine 8

## Résultats sur la même fenêtre de sélection validation (n=5467)

| Métrique | Semaine 5 (seuil 0,225) | Candidat A_logistic_plain | Différence |
|---|---:|---:|---:|
| accuracy | 0.7496 | 0.7463 | -0.0033 |
| precision | 0.3796 | 0.3754 | -0.0042 |
| recall | 0.5068 | 0.5106 | +0.0039 |
| f1 | 0.4341 | 0.4327 | -0.0013 |
| f2 | 0.4749 | 0.4763 | +0.0014 |
| roc_auc | 0.6934 | 0.6924 | -0.0011 |
| pr_auc | 0.3771 | 0.3782 | +0.0011 |
| brier | 0.1388 | 0.1387 | -0.0001 |
| log_loss | 0.4435 | 0.4435 | -0.0001 |
| tn | 3573.0000 | 3551.0000 | -22.0000 |
| fp | 858.0000 | 880.0000 | +22.0000 |
| fn | 511.0000 | 507.0000 | -4.0000 |
| tp | 525.0000 | 529.0000 | +4.0000 |

Seuil candidat 0.220; FPR 19.860% (plafond validation 20%). Modèle baseline chargé depuis l'artefact semaine 5, calibrateur sigmoid conservé. Le gain F2 +0.0014 est inférieur au gate préétabli de +0,01. L'app reste sur le modèle semaine 5.

## Test historique déjà consulté

Le score d'essai au test historique est archivé dans `final_test_metrics.csv`; cette fenêtre a déjà servi aux analyses précédentes et n'est pas une validation indépendante. Comparaison descriptive semaine 5 / candidat au test: F2 0.4851 / 0.4900, TP 982 / 996, FP 1596 / 1624, FN 904 / 890. Ces écarts ne déterminent pas la sélection.

Les tableaux exhaustifs, y compris Logistic Regression, Random Forest, XGBoost, pondération et ensembles A/B, sont dans `model_comparison.csv` et `validation_model_comparison.csv`.

## Conclusion opérationnelle

Aucune modification de l'application, de PostgreSQL ou de Power BI n'est déclenchée: le candidat ne franchit pas le gain F2 de 0,01 requis. Le modèle semaine 5 reste actif. SHAP LinearExplainer pour A_logistic_plain explique le score brut avant calibration sigmoid; il ne décompose pas la probabilité calibrée et ne prouve pas de causalité. Les métriques portent sur un dataset synthétique; aucune décision d'octroi automatisée n'est recommandée.
