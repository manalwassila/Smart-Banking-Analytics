# Rapport expérimental — UCI Default of Credit Card Clients

> **Mise à jour de la phase semaine 8 :** les essais avancés, leur sélection groupée OOF, le rééquilibrage, la calibration et les explications sont documentés dans [le rapport avancé](advanced/ADVANCED_OPTIMIZATION_REPORT.md). Les conclusions et le statut d’optimisation de ce rapport initial sont historiques ; son holdout de 6 000 lignes a déjà été consulté et n’est pas réutilisé.

**Phase :** amélioration de la semaine 8 uniquement  
**Statut :** expérimentation comparative terminée; aucun modèle activé  
**Date d'exécution :** 13 décembre 2026  
**Source officielle :** [UCI Machine Learning Repository, dataset 350](https://archive.ics.uci.edu/dataset/350/default)  
**Citation :** Yeh, I. (2009), *Default of Credit Card Clients*, UCI Machine Learning Repository, DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H). Licence indiquée par UCI : CC BY 4.0, attribution requise.

## Résumé de décision

Le dataset UCI est utilisable pour un benchmark académique isolé et mieux documenté que le dataset synthétique, mais il décrit le défaut de paiement de cartes de crédit à Taïwan, pas le défaut de crédit de clients marocains. Il ne remplace donc pas le jeu courant dans l'application et ses scores ne sont pas directement comparables à ceux du modèle actif.

Sur les 25 couples modèle/groupe de variables évalués en validation croisée, la meilleure AP est **0,5512** (forêt aléatoire, toutes les variables dérivées; écart-type entre plis 0,0233) et la meilleure ROC-AUC est **0,7836** (XGBoost, mêmes variables). Le holdout stratifié de 6 000 lignes donne au modèle retenu **ROC-AUC 0,7693** et **Average Precision 0,5487**. Le rappel élevé obtenu par seuil F2 entraîne un taux de faux positifs massif. Sous un plafond de 20 % de faux positifs choisi sur la validation, le holdout atteint rappel 61,57 %, précision 46,32 % et F2 0,5776; le FPR observé est 20,27 %.

Le résultat n'est pas suffisant pour une intégration. Le réglage fin n'a pas abouti : deux exécutions séquentielles de RandomizedSearchCV ont été interrompues après plusieurs minutes sans essai terminé. Le candidat évalué est le meilleur candidat du criblage avec ses hyperparamètres par défaut, et non un modèle optimisé. Aucun essai de rééchantillonnage ni CatBoost, LightGBM ou Optuna n'a été réalisé. Ces limites sont inscrites dans les artefacts, sans présenter une recherche inachevée comme une optimisation.

## 1. Acquisition et audit de données

L'archive officielle a été téléchargée depuis UCI et extraite localement. Archive ZIP : 5 539 494 octets, SHA-256 `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602`. Fichier XLS : 5 539 328 octets, SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`. Le fichier brut est conservé sans modification et exclu du suivi Git.

Le classeur contient 30 000 clients, un identifiant, 23 variables candidates et TARGET. TARGET vaut 1 pour le défaut de paiement du mois suivant : 6 636 positifs (22,12 %) et 23 364 négatifs (77,88 %). Le baseline « classe majoritaire » a donc 77,88 % d'accuracy, ROC-AUC 0,5 et AP égale à la prévalence, 0,2212. Aucune cellule n'est manquante. Les ID sont uniques (1–30 000) et exclus des prédicteurs, car un identifiant séquentiel pourrait fournir un proxy d'ordre. Il n'y a aucune ligne entièrement dupliquée; 35 clients ont une même combinaison de variables mais des ID distincts. Ces lignes ont été conservées.

Les variables couvrent limite de crédit, sexe, éducation, état matrimonial, âge, états de remboursement mensuels, montants de relevé et paiements antérieurs en dollars taïwanais (NT). UCI décrit six mois d'historique, d'avril à septembre 2005; TARGET porte sur le mois suivant. Les codes documentés et non documentés sont préservés comme catégories distinctes. Aucun sens n'a été inventé pour les codes non explicités. L'ID, TARGET et toute transformation de TARGET sont absents des variables d'entraînement.

### Audit de fuite

Les définitions UCI placent les états, relevés et remboursements historiques avant TARGET (« default payment next month »). Les transformations dérivées sont row-locales et n'utilisent que ces colonnes historiques. Les médianes d'imputation, l'encodage, la standardisation éventuelle et les modèles sont ajustés à l'intérieur de chaque pli par le pipeline scikit-learn. Le jeu test n'a participé ni au criblage, ni au choix des hyperparamètres, ni au calibrage, ni au choix du seuil.

La temporalité est établie au niveau des définitions de variables, mais pas par des timestamps attachés à chaque observation : UCI ne fournit pas de date individuelle de demande. Une validation chronologique ou une mesure de dérive calendaire n'est donc pas possible avec ces fichiers. Le découpage est stratifié aléatoire et mesure la généralisation à des lignes tirées de la même collection, pas la performance sur une cohorte future. C'est une limite importante, sans constituer une preuve de fuite directe.

## 2. Protocole expérimental

La graine est 42. Une partition stratifiée aléatoire a été créée avant toute sélection : 18 000 observations d'entraînement, 3 000 de calibrage, 3 000 pour le choix du seuil et 6 000 de test verrouillé. Les 18 000 lignes d'entraînement ont servi à un criblage de 3 plis stratifiés. La sélection du couple modèle/groupe repose uniquement sur la moyenne de l'Average Precision en validation croisée. Les métriques d'entraînement et de validation sont conservées pour diagnostiquer l'écart de généralisation.

Cinq familles scikit-learn/XGBoost ont été évaluées : régression logistique, Random Forest, XGBoost, HistGradientBoosting et ExtraTrees. CatBoost, LightGBM et Optuna n'étaient pas disponibles et n'ont pas été installés. Les cinq groupes étaient : profil démographique/limite (5 variables), états de remboursement (6), limite/relevés/paiements (13), 23 variables source et 67 variables brutes + dérivées. Cela donne 25 couples évalués. Pas de SMOTE, SMOTENC, suréchantillonnage ni sous-échantillonnage; le criblage repose sur les données intactes.

Le meilleur candidat du criblage a été ajusté avec les paramètres par défaut explicités dans `training_config.json` : RandomForest, 250 arbres, `max_features=sqrt`, `min_samples_leaf=5`, profondeur non limitée, poids de classes non pondérés, bootstrap activé, graine 42. Son calibrateur sigmoïde a été ajusté sur la partition dédiée de 3 000 lignes. Le calibrage sigmoïde a été choisi contre isotonic par score de Brier sur la partition de validation du seuil : Brier 0,13226 et AP 0,57357 pour sigmoid, contre Brier 0,13257 et AP 0,54363 pour isotonic. Deux seuils alternatifs ont ensuite été évalués : maximum F2 sur cette partition et meilleur F2 tout en maintenant le FPR de validation à 20 % au plus.

**Optimisation inachevée :** RandomizedSearchCV a été essayé puis interrompu deux fois faute de retour d'essai terminé dans le temps d'exécution disponible. `hyperparameter_trials.csv` est volontairement vide et `tuning_status.json` en explique la cause. Les hyperparamètres finaux ne sont pas issus d'une optimisation. Aucun résultat de test n'a été utilisé pour changer le modèle ou son seuil.

## 3. Comparaison des 25 expériences

| Rang | Groupe | Modèle | Variables | AP CV ± écart-type | ROC-AUC CV | Recall CV à 0,5 | F2 CV à 0,5 | AP entraînement |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Dérivées + brutes | Random Forest | 67 | 0,5512 ± 0,0233 | 0,7799 | 0,3606 | 0,3979 | 0,9209 |
| 2 | Dérivées + brutes | XGBoost | 67 | 0,5508 ± 0,0290 | **0,7836** | 0,3682 | **0,4049** | 0,6471 |
| 3 | Brutes, 23 variables | Random Forest | 23 | 0,5507 ± 0,0217 | 0,7798 | 0,3456 | 0,3829 | 0,8428 |
| 4 | Brutes, 23 variables | XGBoost | 23 | 0,5504 ± 0,0289 | 0,7804 | 0,3541 | 0,3910 | 0,6198 |
| 5 | Dérivées + brutes | ExtraTrees | 67 | 0,5490 ± 0,0217 | 0,7775 | 0,3606 | 0,3981 | 0,7818 |
| 6 | Dérivées + brutes | HistGradientBoosting | 67 | 0,5477 ± 0,0323 | 0,7802 | 0,3614 | 0,3978 | 0,7583 |
| 7 | Brutes, 23 variables | HistGradientBoosting | 23 | 0,5468 ± 0,0285 | 0,7775 | 0,3641 | 0,4003 | 0,7063 |
| 8 | Brutes, 23 variables | ExtraTrees | 23 | 0,5423 ± 0,0230 | 0,7696 | 0,3473 | 0,3852 | 0,6858 |
| 9 | Brutes, 23 variables | Régression logistique | 23 | 0,5422 ± 0,0297 | 0,7670 | 0,3581 | 0,3957 | 0,5544 |
| 10 | Dérivées + brutes | Régression logistique | 67 | 0,5365 ± 0,0294 | 0,7733 | 0,3591 | 0,3962 | 0,5599 |
| 11 | Statuts mensuels | XGBoost | 6 | 0,5283 ± 0,0254 | 0,7464 | 0,3472 | 0,3837 | 0,6054 |
| 12 | Statuts mensuels | Random Forest | 6 | 0,5238 ± 0,0255 | 0,7434 | 0,3350 | 0,3720 | 0,7239 |

Le groupe « relevés/paiements seulement » est moins performant (meilleure AP CV ≈ 0,44) que les groupes intégrant les statuts de remboursement. Le profil démographique/limite seul est le plus faible (meilleure AP CV ≈ 0,31; rappel au seuil 0,5 proche de zéro). Les indicateurs d'état de remboursement apportent donc un signal prédictif manifeste. L'ajout des 44 dérivées aux 23 sources ne procure qu'un gain AP minime au meilleur modèle (RF : 0,5507 à 0,5512), inférieur aux écarts-types entre plis; aucun gain robuste d'ingénierie n'est démontré.

Les résultats complets des 25 couples, avec AP, ROC-AUC, précision, rappel, F1, F2, écarts-types et écarts entraînement/CV, figurent dans `candidate_comparison_cv.csv` et `model_screening_cv.csv`.

## 4. Évaluation du candidat retenu sur le test verrouillé

Le candidat retenu pour le seul benchmark isolé est Random Forest sur les 67 variables dérivées et sources. Les métriques de classement sont les mêmes quel que soit le seuil; seules les métriques de décision changent.

| Seuil décidé sur validation | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC (AP) | FPR | Matrice [[TN, FP], [FN, TP]] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0,10382, maximum F2 | 49,07 % | 28,70 % | 87,79 % | 43,26 % | **62,19 %** | 0,7693 | 0,5487 | 61,93 % | [[1779, 2894], [162, 1165]] |
| 0,21223, FPR validation ≤ 20 % | 75,72 % | 46,32 % | 61,57 % | 52,86 % | 57,76 % | 0,7693 | 0,5487 | 20,27 % | [[3726, 947], [510, 817]] |
| 0,5, seuil conventionnel | 81,78 % | 65,77 % | 36,77 % | 47,17 % | 40,33 % | 0,7693 | 0,5487 | 5,44 % | [[4419, 254], [839, 488]] |

Au seuil maximum-F2, le rappel dépasse 75 %, mais précision et accuracy sont faibles et le F2 reste inférieur à l'objectif de 65 %. Le seuil sous contrainte de validation FPR donne un FPR holdout légèrement supérieur à 20 %, illustrant l'incertitude d'échantillonnage. Au seuil 0,5, l'accuracy n'atteint pas 82 % et le rappel est faible. Le modèle dépasse l'AP de la classe majoritaire et apprend un classement utile, mais ne satisfait pas simultanément les objectifs demandés. Les objectifs de rappel et de classification au seuil fixe sont différents; le seuil ne change ni ROC-AUC ni AP.

Le holdout est exploratoire, pas un test prospectif temporel; il ne justifie pas l'activation du modèle. Le score du dataset synthétique antérieur (F2 0,4749 communiqué dans le projet) ne peut pas être comparé directement à ces résultats UCI, car la population, la définition de défaut et la distribution diffèrent.

## 5. Signal, variables et stabilité

### Mutual Information et Information Value

Calculés sur les seules 18 000 lignes d'entraînement. La MI est l'estimation sklearn en nats; l'IV utilise des déciles calculés sur train pour variables continues, catégories natives pour variables catégorielles et lissage 0,5. Ce sont des statistiques univariées descriptives, pas une sélection automatique ni une preuve de causalité.

| Variable | MI (nats) | IV |
|---|---:|---:|
| Retards positifs récents (`latest_positive_delay_months`) | 0,0826 | 0,7000 |
| Nombre de mois en retard | 0,0801 | 0,6665 |
| `PAY_0` | 0,0762 | 0,8789 |
| Retard positif maximal | 0,0750 | 0,7415 |
| `PAY_2` | 0,0483 | 0,5396 |
| `PAY_3` | 0,0371 | 0,4128 |
| `PAY_4` | 0,0324 | 0,3599 |
| `PAY_5` | 0,0296 | 0,3282 |
| `PAY_6` | 0,0261 | 0,2896 |
| `LIMIT_BAL` | ≈ 0,0211 | ≈ 0,1992 |

Les statuts historiques concentrent le signal. La variable binaire « au moins un retard » a une MI de 0,0679, mais son IV apparaît nul parce que les coupures par quantiles se sont réduites à un seul intervalle pour cette variable binaire. C'est un artefact de discrétisation; il ne faut pas interpréter cet IV comme « aucun signal ».

### Importance par permutation et SHAP

L'importance par permutation est calculée sur la partition de choix du seuil, en AP, 5 répétitions; les premières variables sont `latest_positive_delay_months` (gain AP moyen 0,0181), `PAY_0` (0,0076), `PAY_2` (0,0066), `LIMIT_BAL` (0,0041) et le nombre de mois en retard (0,0036). Les importances SHAP globales de la forêt renforcent ce constat : retards récents, nombre/max de retards puis `PAY_0` dominent. SHAP explique ici la sortie du classifieur de base avant calibrage, sur 250 observations du holdout, sans participer à la sélection. Les valeurs SHAP ne sont pas causales et les variables dérivées corrélées se partagent le crédit.

Les fichiers `permutation_importance_validation.csv`, `shap_global_importance.csv` et les graphes SHAP sont joints. La procédure SHAP utilise TreeExplainer en mode interventional sur la forêt; 250 observations, 147 colonnes après encodage catégoriel.

### Courbe d'apprentissage et gap de généralisation

| Lignes utilisées dans le sous-ensemble d'apprentissage CV | AP train | AP CV ± écart-type |
|---:|---:|---:|
| 4 200 | 0,9252 | 0,5434 ± 0,0262 |
| 6 800 | 0,9215 | 0,5458 ± 0,0247 |
| 9 400 | 0,9211 | 0,5485 ± 0,0251 |
| 12 000 | 0,9223 | 0,5501 ± 0,0250 |

L'AP CV augmente légèrement, mais plafonne autour de 0,55 tandis que l'AP entraînement reste autour de 0,92 : le résultat indique surtout du surapprentissage de la forêt et une limite de généralisation. La courbe n'indique pas un besoin simple de davantage de lignes : le gain entre 4 200 et 12 000 reste modeste et le gap demeure. XGBoost, HistGradientBoosting et ExtraTrees ont des gaps train/CV plus réduits mais ne dépassent pas l'AP CV du meilleur candidat. Un budget raisonnable de réglage de régularisation pourrait encore aider, mais les essais ne sont pas achevés ici.

### Groupes et période

Les métriques par sexe, éducation et statut matrimonial sont dans `holdout_group_metrics.csv`. Les résultats agrégés par sexe ont ici des rappels voisins (~87–89 %) au seuil maximum-F2, mais des FPR très élevés (~59–66 %). Certains petits groupes ont moins de 30 observations : leurs mesures sont instables/non concluantes. Aucune tendance par période calendaire ne peut être calculée, faute de timestamp par client; les colonnes représentent des mois relatifs communs.

## 6. Graphiques et artefacts

- ROC : `figures/holdout_roc.png`
- Precision-Recall : `figures/holdout_precision_recall.png`
- Matrice de confusion au seuil maximum-F2 : `figures/holdout_confusion_matrix.png`
- Calibration : `figures/holdout_calibration.png`
- Learning curve : `figures/learning_curve.png`
- SHAP summary : `figures/shap_summary.png`
- SHAP importance globale : `figures/shap_global_importance.png`
- SHAP waterfall : `figures/shap_waterfall_example.png`
- Modèle sérialisé isolé : `models/uci_taiwan/uci_taiwan_selected.joblib`

Les artefacts du modèle ne sont pas référencés par l'application et ne doivent pas être confondus avec un modèle actif. Le fichier `training_config.json` donne versions de Python, pandas, scikit-learn, XGBoost, SHAP et xlrd; `feature_catalog.csv` répertorie les variables sources et les formules dérivées.

## 7. Limites et stratégie recommandée

1. **Ne pas activer ce modèle dans la version bancaire marocaine.** La variable cible, les clients, la devise et le contexte métier diffèrent. Aucune intégration app, PostgreSQL ou Power BI n'a été faite.
2. **Considérer ce résultat comme benchmark méthodologique.** Il montre que les historiques de remboursement sont nettement plus informatifs que les variables de profil seules; leur importance n'autorise pas à mélanger les données avec l'ancien dataset.
3. **Si l'objectif est d'améliorer le modèle métier marocain, obtenir des données historiques authentiques de ce même contexte**, avec identifiant client, date de demande/décision, fenêtres d'observation préalables, échéancier et définition opérationnelle du défaut après une fenêtre de performance. Ajouter ensuite une validation chronologique par cohortes.
4. **Pour poursuivre uniquement sur UCI**, reprendre les réglages à partir du meilleur criblage avec un budget adapté et une sauvegarde par essai : réduire la complexité de forêt, comparer pondération et rééchantillonnage dans chaque pli, tester calibration et seuils figés, puis conserver un test intact distinct. Toute conclusion restera limitée au défaut de carte de crédit taïwanais.
5. **Comparer au modèle actif uniquement sur un jeu de données commun et une définition/cible commune.** Cette condition n'est pas satisfaite; la valeur antérieure F2 0,4749 n'est donc pas une référence de comparaison statistique pour les métriques UCI.

## 8. Intégrité et portée

Aucun CSV brut n'a été modifié. L'ancien dataset reste en place; aucun dataset n'a été mélangé. TARGET est restée inchangée. Aucun téléchargement Home Credit/Taiwan alternatif n'a été effectué en dehors de l'acquisition autorisée du seul UCI dataset 350. Aucun modèle actif, application web, schéma PostgreSQL, vue SQL ou rapport Power BI n'a été modifié. Les 47 tests existants n'ont pas été exécutés ni modifiés dans cette phase. Aucun commit ni push n'a été réalisé.
