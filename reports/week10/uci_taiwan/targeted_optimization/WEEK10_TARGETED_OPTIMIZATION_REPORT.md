# Campagne ciblée UCI Taiwan — semaine 10

## Résumé exécutif

Une campagne de validation imbriquée groupée a comparé RF-B, quatre modèles globaux et quatre variantes à deux experts. Elle a exploité seulement les 24 000 lignes de développement. Les paramètres, l’encodage des statuts et les seuils ont été sélectionnés exclusivement dans les plis internes. Le holdout historique de 6 000 lignes est exclu.

Le modèle global LightGBM obtient le rappel moyen le plus élevé, à 58,82 %, avec une précision de 50,58 % et un F1 de 54,37 %. Son gain de rappel face à RF-B est de 2,09 points, avec un IC bootstrap apparié par profil de [1,45 ; 2,75] points. La précision baisse de 2,45 points et le gain de F1 n’est pas concluant. XGBoost global gagne 1,34 point de précision, mais perd 1,43 point de rappel. Aucun candidat n’améliore simultanément et de façon robuste précision, rappel et F1.

Les deux experts améliorent le rappel du segment sans retard positif pour Random Forest, LightGBM et CatBoost, mais au prix d’une baisse nette des performances globales. La variante LightGBM à deux experts dépasse le FPR externe de 20 % dans deux plis sur trois. Cette architecture n’est donc pas retenue comme remplacement de RF-B.

## Protocole

- Jeu source UCI inchangé. Empreinte SHA-256 vérifiée après l’expérience `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`, identique à l’audit semaine 8.
- 24 000 lignes de développement, split historique reproduit avec graine 42. 6 000 lignes de holdout exclues de l’ajustement, de la sélection, du choix de seuil et de l’évaluation.
- Trois plis externes `StratifiedGroupKFold`, graine 2026, groupés par profil exact des 23 prédicteurs sans ID ni cible. Trois plis internes groupés avec la graine 2026 plus le numéro du pli externe. RF-B est réévalué sur les mêmes plis et avec un seuil choisi dans les plis internes.
- Deux essais Optuna terminés par famille et par pli externe, soit 24 essais terminés. Les bases SQLite sont persistantes et permettent la reprise.
- L’objectif Optuna est la moyenne du F1 interne du modèle global et du modèle à deux experts. Chaque architecture a son propre seuil interne choisi pour maximiser le F1 sous FPR ≤ 20 %.
- L’expert sans retard reçoit les profils sans aucun code strictement positif parmi `PAY_0`, `PAY_2`–`PAY_6`. L’autre expert reçoit les profils comportant au moins un code strictement positif. La règle de routage ne dépend que des prédicteurs.
- Les IC à 95 % des différences sont calculés par 1 000 réplications bootstrap appariées de groupes de profils identiques. Ils sont conditionnels aux prédictions OOF et seuils déjà sélectionnés et ne comprennent pas l’incertitude de sélection parmi les candidats.

Le smoke test a vérifié le chargement du jeu, le split groupé sans intersection de profils, la transformation à 98 colonnes et des probabilités finies sur 1 200 observations d’apprentissage et 400 de validation. Les 98 colonnes correspondent aux 67 caractéristiques de base et 31 ajouts déterministes.

## Transformations évaluées

Le bloc ciblé ajoute aux 67 variables de base :

1. 13 transformations `sign(x) × log(1 + |x|)` pour `LIMIT_BAL`, les six montants de relevé et les six montants payés.
2. Des médianes et quantiles 25/75 des relevés et paiements, normalisés par la limite, ainsi que leurs écarts interquartiles normalisés.
3. Deux ratios robustes utilisant le paiement médian sur la valeur absolue médiane des relevés, et la somme des paiements sur la somme des valeurs absolues des relevés. Les dénominateurs sont bornés à 100.
4. Huit interactions entre utilisation ou capacité de paiement, limite, retards récents et nombre de mois en retard, ainsi que des médianes de variations mensuelles normalisées.
5. Trois encodages concurrents des statuts, choisis par les essais internes. `onehot` conserve les codes comme catégories, `ordinal` conserve les codes numériques, `severity` fusionne les codes non positifs à zéro et représente les retards par `1 + statut`.

Les variables sont calculées ligne par ligne et ne consultent pas la cible. Les médianes et quantiles utilisés ici sont des statistiques propres à chaque client sur ses six mois, pas des statistiques calculées sur l’ensemble des lignes.

## Résultats externes

Les métriques de performance sont les moyennes des trois plis externes. Les matrices de confusion additionnent les comptes des trois plis et suivent l’ordre `[[TN, FP], [FN, TP]]`. Les rappels de sous-groupe sont les moyennes des rappels par pli. `FPR > 20 %` indique combien de plis externes franchissent la contrainte malgré le seuil interne fixé, sans correction post hoc.

| Candidat | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | AP | FPR | Sans retard, Recall | FPR >20 % | Matrice externe agrégée |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| RF-B | 79,30 % | 53,14 % | 56,73 % | 54,80 % | 55,92 % | 0,7852 | 0,5613 | 14,29 % | 4,15 % | 0/3 | `[[16020,2671],[2297,3012]]` |
| Random Forest global | 79,33 % | 53,23 % | 56,70 % | 54,79 % | 55,89 % | 0,7855 | 0,5591 | 14,24 % | 4,39 % | 0/3 | `[[16029,2662],[2299,3010]]` |
| Random Forest, deux experts | 77,52 % | 49,88 % | 48,69 % | 48,77 % | 48,61 % | 0,7431 | 0,5108 | 14,30 % | 19,30 % | 0/3 | `[[16019,2672],[2724,2585]]` |
| LightGBM global | 78,16 % | 50,58 % | **58,82 %** | 54,37 % | **56,96 %** | 0,7864 | 0,5562 | 16,34 % | 8,57 % | 0/3 | `[[15636,3055],[2186,3123]]` |
| LightGBM, deux experts | 74,44 % | 43,96 % | 54,23 % | 48,51 % | 51,77 % | 0,7422 | 0,5021 | 19,82 % | **28,76 %** | **2/3** | `[[14986,3705],[2430,2879]]` |
| XGBoost global | **79,83 %** | **54,39 %** | 55,28 % | 54,79 % | 55,08 % | **0,7872** | 0,5592 | **13,19 %** | 1,65 % | 0/3 | `[[16225,2466],[2374,2935]]` |
| XGBoost, deux experts | 79,42 % | 53,53 % | 55,89 % | 54,52 % | 55,29 % | 0,7858 | 0,5580 | 13,90 % | 2,78 % | 0/3 | `[[16093,2598],[2342,2967]]` |
| CatBoost global | 78,92 % | 52,26 % | 57,11 % | 54,49 % | 56,01 % | 0,7856 | 0,5583 | 14,88 % | 1,11 % | 0/3 | `[[15909,2782],[2277,3032]]` |
| CatBoost, deux experts | 78,06 % | 50,66 % | 50,63 % | 50,62 % | 50,62 % | 0,7571 | 0,5312 | 14,15 % | 10,87 % | 0/3 | `[[16046,2645],[2621,2688]]` |

### Erreurs des experts sur les clients sans retard positif

Les 15 896 clients sans retard positif contiennent 1 830 défauts dans les prédictions externes groupées. Les matrices ci-dessous utilisent le même ordre `[[TN, FP], [FN, TP]]`.

| Candidat | TN | FP | FN | TP | Rappel défaut sans retard |
|---|---:|---:|---:|---:|---:|
| RF-B | 13 928 | 138 | 1 754 | 76 | 4,15 % |
| Random Forest global | 13 921 | 145 | 1 750 | 80 | 4,39 % |
| Random Forest, deux experts | 12 798 | 1 268 | 1 478 | 352 | 19,30 % |
| LightGBM global | 13 651 | 415 | 1 673 | 157 | 8,57 % |
| LightGBM, deux experts | 11 921 | 2 145 | 1 307 | 523 | 28,76 % |
| XGBoost global | 13 997 | 69 | 1 800 | 30 | 1,65 % |
| XGBoost, deux experts | 13 923 | 143 | 1 780 | 50 | 2,78 % |
| CatBoost global | 14 002 | 64 | 1 810 | 20 | 1,11 % |
| CatBoost, deux experts | 13 241 | 825 | 1 635 | 195 | 10,87 % |

Les experts Random Forest et LightGBM récupèrent davantage de défauts sans retard, mais augmentent aussi fortement les faux positifs de ce segment. Par exemple, les experts LightGBM récupèrent 523 des 1 830 défauts, mais produisent 2 145 faux positifs parmi les clients sans défaut de ce segment. Cette variante dépasse en plus la contrainte globale externe dans deux plis.

## Différences appariées avec RF-B

Les différences sont données en points de métrique, avec IC bootstrap par profils identiques. Une borne qui traverse zéro ne démontre pas un changement robuste pour la métrique concernée.

| Candidat | Δ Precision, IC95 | Δ Recall, IC95 | Δ F1, IC95 | Δ rappel sans retard, IC95 |
|---|---|---|---|---|
| Random Forest global | +0,08 [−0,42 ; +0,53] pt | −0,03 [−0,56 ; +0,49] pt | +0,02 [−0,42 ; +0,45] pt | +0,22 [−0,32 ; +0,75] pt |
| Random Forest, deux experts | −3,84 [−4,92 ; −2,80] pt | −8,03 [−9,31 ; −6,88] pt | −5,87 [−6,88 ; −4,90] pt | +15,06 [+13,44 ; +16,73] pt |
| LightGBM global | −2,45 [−3,09 ; −1,86] pt | **+2,09 [+1,45 ; +2,75] pt** | −0,43 [−0,95 ; +0,12] pt | +4,42 [+3,46 ; +5,38] pt |
| LightGBM, deux experts | −9,28 [−10,34 ; −8,22] pt | −2,53 [−3,75 ; −1,30] pt | −6,40 [−7,39 ; −5,43] pt | +24,40 [+22,35 ; +26,36] pt |
| XGBoost global | **+1,34 [+0,83 ; +1,82] pt** | −1,43 [−2,00 ; −0,84] pt | +0,01 [−0,46 ; +0,46] pt | −2,51 [−3,26 ; −1,76] pt |
| XGBoost, deux experts | +0,32 [−0,25 ; +0,87] pt | −0,85 [−1,48 ; −0,21] pt | −0,23 [−0,74 ; +0,30] pt | −1,41 [−2,34 ; −0,43] pt |
| CatBoost global | −0,85 [−1,39 ; −0,28] pt | +0,37 [−0,20 ; +0,95] pt | −0,29 [−0,77 ; +0,21] pt | −3,08 [−3,94 ; −2,31] pt |
| CatBoost, deux experts | −2,58 [−3,47 ; −1,66] pt | −6,10 [−7,13 ; −5,09] pt | −4,28 [−5,10 ; −3,45] pt | +6,52 [+4,83 ; +8,18] pt |

Les intervalles sont conditionnels aux sorties des trois plis et aux seuils internes. Le bootstrap ne corrige ni l’effet du faible nombre de plis, ni la sélection des candidats et des encodages.

## Encodages et stabilité

Les encodages gagnants ont varié entre plis. RF global a retenu `ordinal` au pli 1, `severity` aux plis 2 et 3. LightGBM global a retenu `ordinal`, `severity`, puis `ordinal`. XGBoost global a retenu `ordinal` puis `severity` pour les plis 2 et 3. CatBoost global a retenu `severity`, `onehot`, `ordinal`. Il n’y a donc pas d’encodage unique démontré supérieur.

Le budget était limité à deux essais achevés par famille et par pli. Deux essais RF échoués figurent dans l’étude SQLite du premier pli. Le premier échec est lié à une erreur d’appel de métrique détectée et corrigée pendant le développement du script. Les deux essais achevés de chaque pli ont bien été enregistrés et utilisés pour l’étude. Les échecs ne sont pas inclus dans les métriques finales. Les détails des essais achevés sont dans `trials.jsonl` et les bases `*_outer*.sqlite3`.

| Famille | Essais terminés | Temps cumulé des essais internes | Médiane par essai |
|---|---:|---:|---:|
| Random Forest | 6 | 616,4 s | 70,4 s |
| LightGBM | 6 | 145,3 s | 25,2 s |
| XGBoost | 6 | 154,5 s | 23,4 s |
| CatBoost | 6 | 549,0 s | 89,5 s |

Ces durées sont enregistrées par la boucle d’essai pour les fits OOF internes globaux et experts. Elles excluent les fits répétés pour reconstruire le seuil, l’ajustement sur les plis externes, RF-B et le post-traitement. Le premier lancement a aussi échoué avant les essais à cause d’un accès direct à un tuple renvoyé par `engineer`. Cette erreur a été corrigée avant la campagne reprise. Un autre essai RF a échoué sans diagnostic persistant dans SQLite. Il est compté comme échec et exclu des résultats.

## Figures et artefacts

- `targeted_outer_oof_curves.png` regroupe les courbes ROC et précision-rappel, le rappel sans retard positif et le compromis rappel/FPR externe.
- `confusion_outer_oof.png` regroupe les matrices de confusion agrégées des prédictions externes.
- `comparative_metrics.csv` contient les métriques moyennes, les confusions agrégées et les performances par segment.
- `outer_fold_metrics.csv` contient les seuils, métriques, paramètres, temps et erreurs pour chaque pli externe.
- `outer_predictions.csv` contient les probabilités OOF externes, les cibles et les seuils issus des partitions internes.
- `paired_group_bootstrap_ci.csv` contient les différences appariées et leurs IC à 95 %.
- `trials.jsonl` et les bases `*_outer*.sqlite3` documentent les essais et la reprise.
- `protocol.json` fixe les exclusions, plis et règles de seuil.

## Interprétation et décision

La spécialisation peut améliorer la détection du défaut chez les clients sans retard historique, particulièrement avec LightGBM, mais la hausse de faux positifs et la baisse des métriques générales rendent ce compromis défavorable pour une règle globale. La meilleure hausse de rappel général est obtenue par LightGBM global. Son rappel monte significativement, mais sa précision diminue et son F1 reste statistiquement indécis. XGBoost global augmente la précision avec une baisse de rappel. RF global reproduit pratiquement RF-B.

Les essais n’atteignent pas les objectifs expérimentaux précédemment définis pour la précision, le rappel, l’accuracy et le F1. Ils ne démontrent pas de plafond théorique. Les résultats sont exploratoires, limités à 24 essais terminés, à trois plis externes et à cette population UCI ancienne. Les courbes ROC et précision-rappel poolent les probabilités externes, elles servent à visualiser les tendances et ne remplacent pas les métriques moyennes par pli, car les échelles de probabilités peuvent varier entre ajustements.

RF-B est conservé comme référence. Aucun modèle actif, service web, rapport Power BI, dataset ou cible n’a été modifié. Aucune migration, activation ou substitution de modèle n’a été réalisée.
