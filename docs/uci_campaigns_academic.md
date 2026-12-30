# Campagnes ML UCI Taiwan — résultats académiques

Les résultats ci-dessous sont conservés séparément par protocole. Les valeurs sont reprises des résumés archivés et ne sont pas fusionnées entre semaines. Elles proviennent du développement UCI et ne constituent pas une validation indépendante sur données externes. Aucun modèle n’est activé pour une décision bancaire opérationnelle.

## Semaine 8

RF-B · calibration comparée · OOF imbriqué groupé sur le développement de 24 000 observations.

Source des résultats : `reports/week8/uci_taiwan/rf_b_calibration/summary.json`.

Protocole RF-B avec comparaison de calibration sur les mêmes prédictions OOF imbriquées groupées, 24 000 observations de développement.

| Candidat | Accuracy | Précision | Recall | F1 | F2 | ROC-AUC | AP | FPR | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF-B · raw | 0.76538 | 0.47690 | 0.62611 | 0.54141 | 0.58924 | 0.78267 | 0.55458 | 0.19507 | 15045 | 3646 | 1985 | 3324 |
| RF-B · sigmoid | 0.76896 | 0.48277 | 0.62272 | 0.54388 | 0.58859 | 0.78278 | 0.55312 | 0.18950 | 15149 | 3542 | 2003 | 3306 |
| RF-B · isotonic | 0.76883 | 0.48247 | 0.61951 | 0.54247 | 0.58621 | 0.77932 | 0.54573 | 0.18875 | 15163 | 3528 | 2020 | 3289 |

Le seuil médian choisi dans les plis internes est enregistré dans `reports/week8/uci_taiwan/rf_b_calibration/summary.json` pour chaque méthode. Il n’est pas recalculé ici.

## Semaine 9

Optimisation semaine 9 · plis externes groupés imbriqués, développement uniquement. Résultats agrégés sur les plis de cette campagne.

Source des résultats : `reports/week9/uci_taiwan/pooled_outer_metrics.csv`.

Protocole de recherche nested groupée, RF-B réévalué dans le même protocole que les candidats. La cible était le rappel sous contrainte FPR ≤ 20 %. Les dépassements externes éventuels restent dans les résultats enregistrés.

Pour les essais Optuna, hyperparamètres et journaux complets : `reports/week9/uci_taiwan/`.

| Candidat | Accuracy | Précision | Recall | F1 | F2 | ROC-AUC | AP | FPR | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF-B | 0.76475 | 0.47610 | 0.63232 | 0.54320 | 0.59338 | 0.78521 | 0.56128 | 0.19764 | 14997 | 3694 | 1952 | 3357 |
| RandomForest | 0.76579 | 0.47778 | 0.63195 | 0.54416 | 0.59364 | 0.78604 | 0.56007 | 0.19619 | 15024 | 3667 | 1954 | 3355 |
| LightGBM | 0.76446 | 0.47556 | 0.63044 | 0.54216 | 0.59189 | 0.78719 | 0.55877 | 0.19747 | 15000 | 3691 | 1962 | 3347 |
| XGBoost | 0.76092 | 0.46998 | 0.63251 | 0.53926 | 0.59159 | 0.78573 | 0.55906 | 0.20261 | 14904 | 3787 | 1951 | 3358 |
| CatBoost | 0.76300 | 0.47331 | 0.63289 | 0.54159 | 0.59291 | 0.78783 | 0.56171 | 0.20004 | 14952 | 3739 | 1949 | 3360 |

RF-B de semaine 9 est repris comme ligne témoin de cette campagne, avec ses comptes de confusion agrégés. Les détails exacts par candidat sont conservés dans le CSV source.

## Semaine 10

Optimisation ciblée semaine 10 · experts et modèles globaux évalués sous protocole imbriqué groupé sur le développement. Résultats propres à cette campagne.

Source des résultats : `reports/week10/uci_taiwan/targeted_optimization/comparative_metrics.csv`.

Protocole ciblé sur profils difficiles, comparaison experts et modèles globaux avec mêmes plis groupés imbriqués. Les résultats sont exploratoires.

Pour détails des expériences et configurations : `reports/week10/uci_taiwan/targeted_optimization/`.

| Candidat | Accuracy | Précision | Recall | F1 | F2 | ROC-AUC | AP | FPR | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost Global | 0.78921 | 0.52258 | 0.57111 | 0.54488 | 0.56007 | 0.78556 | 0.55834 | 0.14884 | 15909 | 2782 | 2277 | 3032 |
| CatBoost TwoExperts | 0.78058 | 0.50659 | 0.50630 | 0.50619 | 0.50620 | 0.75707 | 0.53119 | 0.14151 | 16046 | 2645 | 2621 | 2688 |
| LightGBM Global | 0.78163 | 0.50577 | 0.58825 | 0.54374 | 0.56955 | 0.78637 | 0.55616 | 0.16345 | 15636 | 3055 | 2186 | 3123 |
| LightGBM TwoExperts | 0.74437 | 0.43959 | 0.54228 | 0.48511 | 0.51773 | 0.74225 | 0.50214 | 0.19823 | 14986 | 3705 | 2430 | 2879 |
| RF-B | 0.79300 | 0.53136 | 0.56734 | 0.54801 | 0.55924 | 0.78521 | 0.56128 | 0.14290 | 16020 | 2671 | 2297 | 3012 |
| RandomForest Global | 0.79329 | 0.53231 | 0.56697 | 0.54786 | 0.55886 | 0.78553 | 0.55911 | 0.14242 | 16029 | 2662 | 2299 | 3010 |
| RandomForest TwoExperts | 0.77517 | 0.49885 | 0.48689 | 0.48767 | 0.48612 | 0.74309 | 0.51084 | 0.14296 | 16019 | 2672 | 2724 | 2585 |
| XGBoost Global | 0.79833 | 0.54390 | 0.55284 | 0.54791 | 0.55075 | 0.78716 | 0.55920 | 0.13194 | 16225 | 2466 | 2374 | 2935 |
| XGBoost TwoExperts | 0.79417 | 0.53534 | 0.55887 | 0.54524 | 0.55292 | 0.78585 | 0.55797 | 0.13900 | 16093 | 2598 | 2342 | 2967 |

La semaine 10 a évalué trois plis externes groupés. La matrice de confusion ci-dessus est agrégée telle qu’archivée pour chaque candidat.

## Interprétation et limites

- Les métriques des semaines 8, 9 et 10 correspondent à des objectifs et protocoles différents. Une comparaison inter-semaines ne doit pas être interprétée comme une comparaison contrôlée.
- Les colonnes TN, FP, FN et TP sont les comptes archivés pour chaque ligne. Les définitions suivent l’ordre négatif/positif de la cible UCI.
- RF-B reste un candidat de référence UCI évalué dans l’application de démonstration UCI. Son usage démonstratif n’équivaut pas à un déploiement bancaire opérationnel.
- Les résultats complets, hyperparamètres et artefacts restent dans leurs chemins d’origine ci-dessus. Cette documentation les rend consultables sans supprimer ou réécrire les archives.
