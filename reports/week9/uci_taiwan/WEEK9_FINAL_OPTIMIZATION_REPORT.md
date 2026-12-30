# Rapport final — optimisation UCI Taiwan, semaine 9

Exécution isolée, développement seulement. Holdout historique de 6 000 lignes exclu. Données source inchangées. Split reproduit par graine 42, plis externes StratifiedGroupKFold(3, seed 2026), groupes définis par hash des 23 prédicteurs sources sans ID ni cible. Au sein de chaque pli externe, 3 plis groupés internes ont servi à optimiser les paramètres et à choisir un seuil maximisant le rappel avec FPR empirique ≤20 %. Le pli externe est utilisé seulement pour évaluer. Les seuils ne sont pas corrigés après mesure externe.

## Résumé du protocole

Cinq essais Optuna terminés par modèle et pli externe. RF-B a été réévalué avec ses paramètres fixes selon les mêmes plis internes et seuil. L’objectif Optuna est le rappel interne au seuil contraint. Optuna SQLite persistant par modèle et pli externe. Le holdout n’a pas été lu pour l’ajustement ni l’évaluation.

## Résultats groupés externes

| Candidat | Recall | IC95 groupé | FPR | IC95 groupé | Precision | F1 | F2 | ROC-AUC | AP | Accuracy | Specificity | TN | FP | FN | TP |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF-B | 0.6323 | [0.6188, 0.6450] | 0.1976 | [0.1922, 0.2036] | 0.4761 | 0.5432 | 0.5934 | 0.7852 | 0.5613 | 0.7648 | 0.8024 | 14997 | 3694 | 1952 | 3357 |
| RandomForest | 0.6319 | [0.6187, 0.6443] | 0.1962 | [0.1907, 0.2019] | 0.4778 | 0.5442 | 0.5936 | 0.7860 | 0.5601 | 0.7658 | 0.8038 | 15024 | 3667 | 1954 | 3355 |
| LightGBM | 0.6304 | [0.6173, 0.6433] | 0.1975 | [0.1918, 0.2033] | 0.4756 | 0.5422 | 0.5919 | 0.7872 | 0.5588 | 0.7645 | 0.8025 | 15000 | 3691 | 1962 | 3347 |
| XGBoost | 0.6325 | [0.6193, 0.6457] | 0.2026 | [0.1971, 0.2085] | 0.4700 | 0.5393 | 0.5916 | 0.7857 | 0.5591 | 0.7609 | 0.7974 | 14904 | 3787 | 1951 | 3358 |
| CatBoost | 0.6329 | [0.6197, 0.6455] | 0.2000 | [0.1944, 0.2060] | 0.4733 | 0.5416 | 0.5929 | 0.7878 | 0.5617 | 0.7630 | 0.8000 | 14952 | 3739 | 1949 | 3360 |

## Comparaison appariée au RF-B

| Candidat | Δ Recall | IC95 bootstrap groupé |
|---|---:|---|
| RandomForest | -0.0004 | [-0.0067, +0.0058] |
| LightGBM | -0.0019 | [-0.0081, +0.0042] |
| XGBoost | +0.0002 | [-0.0065, +0.0068] |
| CatBoost | +0.0006 | [-0.0048, +0.0057] |

## Dépassement de contrainte sur les plis externes

- RF-B: FPR externe moyen 0.1976; plis au-dessus de 0,20: 1. Les seuils internes ont été conservés sans ajustement post hoc.
- RandomForest: FPR externe moyen 0.1962; plis au-dessus de 0,20: 1. Les seuils internes ont été conservés sans ajustement post hoc.
- LightGBM: FPR externe moyen 0.1975; plis au-dessus de 0,20: 1. Les seuils internes ont été conservés sans ajustement post hoc.
- XGBoost: FPR externe moyen 0.2026; plis au-dessus de 0,20: 1, 2. Les seuils internes ont été conservés sans ajustement post hoc.
- CatBoost: FPR externe moyen 0.2000; plis au-dessus de 0,20: 1, 2. Les seuils internes ont été conservés sans ajustement post hoc.

## Temps et paramètres

La durée d’un essai inclut les trois fits internes du pli externe correspondant. Le refit final du pli externe est indiqué dans `outer_fold_metrics.csv`. Une durée RF isolée très longue a été observée durant la reprise (un essai enregistré à 15 851,8 s), les durées médianes par essai sont donc rapportées ci-dessous avec le total brut, sans exclure cette observation.

| Famille | Essais complétés | Durée médiane par essai (s) | Durée totale enregistrée (s) |
|---|---:|---:|---:|
| RandomForest | 15 | 110.7 | 17199.5 |
| LightGBM | 15 | 5.5 | 77.9 |
| XGBoost | 15 | 8.7 | 129.9 |
| CatBoost | 15 | 115.3 | 1954.1 |

Les meilleurs hyperparamètres par pli et les métriques internes de tous les essais sont dans les fichiers JSONL correspondants. Les études SQLite par pli permettent la reprise. Aucun budget supérieur à cinq essais par pli et famille n’a été lancé.

## Erreurs FP/FN

Les comptes globaux FP/FN figurent dans le tableau et les matrices dans `figures/confusion_outer.png`. Les profils descriptifs par âge, sexe, éducation, situation matrimoniale et limite de crédit sont dans `error_case_profile.csv`. Ils sont exploratoires et ne démontrent pas de causalité ni d’équité.

## Figures

- `figures/roc_pr_outer.png` — courbes externes, avec ROC-AUC et AP moyens des trois plis.
- `figures/confusion_outer.png` — matrices de confusion groupées aux seuils déterminés en interne.
- `figures/outer_recall_fpr.png` — compromis par pli et ligne de contrainte FPR.

## Conclusion scientifique

Le gain de rappel moyen contre RF-B est faible. Tous les intervalles bootstrap appariés de différence incluent zéro. Certains plis dépassent le FPR externe de 20 %, sans correction post hoc. Aucune amélioration robuste n’est démontrée, aucun candidat ne justifie le remplacement de RF-B. Aucun modèle actif n’a été remplacé ou exporté vers l’application. Les résultats sont propres à UCI Taiwan et ne valident pas le parcours synthétique marocain.

## Reproductibilité et limites

Smoke test : `pipeline_smoke_test.json`. Les essais et checkpoints sont persistés en SQLite/JSONL/CSV dans ce dossier. Le budget est resté à cinq essais par pli et famille en raison des durées observées, en particulier Random Forest et CatBoost. Le bootstrap rééchantillonne les groupes exacts au sein de chaque pli externe et compare les candidats de façon appariée. Aucun test prospectif ou validation externe indépendante n’est revendiqué.

La campagne semaine 9 a comparé les quatre familles demandées avec pondérations de classes et régularisation, puis RF-B. Elle n’a pas exécuté de stacking, de sélection de variables, ni de courbes d’apprentissage dédiées. Ces analyses ne sont donc pas revendiquées comme réalisées dans ce rapport.
