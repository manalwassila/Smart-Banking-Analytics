# Semaine 8 — dernière expérimentation temporelle UCI Taiwan

**Décision :** conserver Random Forest régularisé B comme référence UCI et clôturer les optimisations UCI. Aucun candidat ne satisfait le critère préenregistré de gain d’AP ≥0,01 avec incertitude appariée favorable. Aucun modèle n’est activé; aucune migration n’est faite.

**Données et portée :** le seul dataset utilisé est UCI *Default of Credit Card Clients*, 30 000 lignes. Le holdout historique de 6 000 lignes, déjà consulté lors d’une phase antérieure, n’a été ni évalué ni utilisé pour la sélection. Toutes les métriques nouvelles proviennent des 24 000 lignes de développement et des trois plis groupés par profil identique. Les performances décrivent le classement sur cette collection; elles ne prédisent pas une performance temporelle future et ne sont pas une preuve sur la population marocaine.

## 1. Préenregistrement et protocole

Avant les fits, le protocole a fixé : RF-B comme référence; trois plis `StratifiedGroupKFold` (seed 2026) sans profil exact partagé; configurations précédemment retenues, un thread, aucun nouveau tuning; seuil principal choisi dans une partition groupée interne de l’entraînement pour FPR≤20 %; aucune opération sur le holdout. Pour D, les huit variables temporelles les plus informatives sont sélectionnées par Mutual Information exclusivement sur l’apprentissage de chaque pli. La sélection D est refaite sur le train du sous-pli de seuil, sans consulter les étiquettes de sa partition de calibration.

Règle de remplacement préenregistrée : gain moyen OOF d’AP d’au moins 0,010 face à RF-B, borne basse de l’IC apparié 95 % >0, ROC-AUC pas inférieur de plus de 0,005, Brier pas détérioré de plus de 0,005 et rappel sous politique FPR≤20 % pas inférieur de plus de 2 points. Les IC sont calculés par 1 000 bootstrap appariés de profils sources exacts; ils sont conditionnels aux plis et prédictions enregistrés, sans intégrer l’incertitude de sélection des modèles.

Le protocole de séparation est resté identique pour les quatre modèles et les quatre panels. Pour les seuils FPR, chaque pli externe a un seuil distinct; le FPR externe peut donc légèrement dépasser 20 % sans contredire la contrainte appliquée à la partition interne.

## 2. Vérification des conventions temporelles et nouvelles variables

La documentation officielle UCI ordonne les périodes ainsi : avril → septembre 2005 correspond à `PAY_6, PAY_5, PAY_4, PAY_3, PAY_2, PAY_0`, puis aux mêmes indices pour `BILL_AMT6..1` et `PAY_AMT6..1`. `PAY_0` est septembre; la série n’utilise pas de colonne `PAY_1`. UCI documente `-1` comme paiement à temps et les codes positifs comme nombre de mois de retard. Les définitions publiques résument moins clairement les codes zéro et certains codes négatifs. Dans les dérivées, **seuls les codes strictement positifs comptent comme retard**; les autres codes ne reçoivent pas de signification inventée. Les ordres et formules ont été contrôlés avec des exemples unitaires synthétiques, sans données de performance. [Documentation UCI](https://archive.ics.uci.edu/dataset/350/default).

Les 21 caractéristiques temporelles nouvelles, calculées ligne par ligne, sont :

- **Paiement :** pente linéaire des retards positifs; plus longue séquence de mois avec retard; nombre de changements de statut; hausses et baisses de sévérité; transitions vers un statut positif; mois depuis le dernier retard (valeur 6 en l’absence de retard); moyenne des retards pondérée davantage pour les mois récents.
- **Finances :** pentes des montants facturés et payés; volatilité des factures et paiements; pente et volatilité du ratio facture/limite; différence d’utilisation entre les trois mois récents et les trois précédents; pente et différence récente/ancienne du ratio paiement/facture; nombre de mois de paiement non positif; variations relatives des moyennes de facture et paiement sur les fenêtres récentes et précédentes; compteur de signes de dégradation (facture en hausse, paiement en baisse, utilisation en hausse, retard en hausse).

Les 21 nouvelles variables donnent 88 variables pour C. Les transformations D ajoutent huit variables à B dans chaque pli (neuf noms distincts sélectionnés au total entre les trois plis). Les ratios paiement/facture restent des descriptions statistiques et ne sont pas interprétés comme couverture contractuelle; les montants de relevé ne sont pas assimilés à des dépenses observées. Les dénominateurs nuls restent manquants puis sont imputés par un prétraitement ajusté dans le seul pli d’apprentissage. Aucun TARGET n’est utilisé pour créer les caractéristiques.

## 3. Résultats principaux

Les métriques à **seuil fixe 0,5** montrent le classement et le compromis de décision conventionnel. La seconde ligne de métriques présente les seuils appris uniquement dans les partitions internes au moyen de la contrainte FPR≤20 %. Matrices : `[[TN, FP], [FN, TP]]`.

| Configuration | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | AP | Brier | Matrice, seuil 0,5 | Accuracy FPR20 | Precision FPR20 | Recall FPR20 | F1 FPR20 | F2 FPR20 | FPR externe | Matrice FPR20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **RF-B référence** | 82,24 % | 69,33 % | 35,34 % | 46,81 % | 39,18 % | 0,78486 | 0,55759 | 0,13346 | `[[17861,830],[3433,1876]]` | 75,84 % | 46,64 % | 64,10 % | 53,99 % | 59,63 % | 20,83 % | `[[14798,3893],[1906,3403]]` |
| **RF-C, meilleur AP observé** | 82,15 % | 68,29 % | 36,01 % | 47,16 % | 39,77 % | 0,78490 | **0,55815** | 0,13336 | `[[17803,888],[3397,1912]]` | 76,14 % | 47,09 % | 63,68 % | 54,14 % | 59,49 % | 20,33 % | `[[14892,3799],[1928,3381]]` |
| RF-D, huit variables temporelles sélectionnées | 82,19 % | 68,53 % | 36,01 % | 47,22 % | 39,79 % | 0,78475 | 0,55781 | 0,13341 | `[[17813,878],[3397,1912]]` | 76,05 % | 46,96 % | 63,76 % | 54,08 % | 59,50 % | 20,46 % | `[[14867,3824],[1924,3385]]` |
| LightGBM-B | 82,13 % | 67,83 % | 36,54 % | 47,50 % | 40,26 % | 0,78762 | 0,55611 | 0,13335 | `[[17771,920],[3369,1940]]` | 76,40 % | 47,49 % | 63,40 % | 54,30 % | 59,42 % | 19,91 % | `[[14969,3722],[1943,3366]]` |
| LightGBM-C | 82,13 % | 67,48 % | 37,13 % | 47,90 % | 40,80 % | **0,78782** | 0,55718 | 0,13328 | `[[17741,950],[3338,1971]]` | 76,33 % | 47,39 % | 63,48 % | 54,27 % | 59,44 % | 20,01 % | `[[14950,3741],[1939,3370]]` |
| XGBoost-B | 82,16 % | 68,48 % | 35,88 % | 47,09 % | 39,66 % | 0,78589 | 0,55227 | 0,13358 | `[[17814,877],[3404,1905]]` | 75,52 % | 46,20 % | 64,83 % | 53,95 % | 59,99 % | 21,44 % | `[[14683,4008],[1867,3442]]` |
| HistGradientBoosting-B | 82,12 % | 67,80 % | 36,49 % | 47,44 % | 40,20 % | 0,78499 | 0,55172 | 0,13374 | `[[17771,920],[3372,1937]]` | 76,46 % | 47,60 % | 63,63 % | 54,46 % | 59,61 % | 19,90 % | `[[14972,3719],[1931,3378]]` |

Les 16 combinaisons complètes A–D × 4 modèles, avec chaque métrique et matrice de confusion aux deux politiques, sont dans [`temporal_ablation_summary.csv`](advanced/temporal_ablation_summary.csv). Les métriques de chaque pli, ses seuils internes, les seuils externes et les hyperparamètres/configurations sont dans [`temporal_ablation_fold_metrics.csv`](advanced/temporal_ablation_fold_metrics.csv).

### Ablation A–D

| Panel | Random Forest | LightGBM | XGBoost | HistGradientBoosting |
|---|---:|---:|---:|---:|
| A — sources brutes (23) | 0,55100 | 0,55795 | 0,55093 | 0,55360 |
| B — sources + dérivées existantes (67) | **0,55759** | 0,55611 | 0,55227 | 0,55172 |
| C — B + 21 dérivées temporelles | **0,55815** | 0,55718 | 0,54494 | 0,55592 |
| D — B + sélection MI temporelle par pli | 0,55781 | 0,55519 | 0,54892 | 0,55477 |

L’ingénierie déjà existante apporte à RF-B **+0,00659 AP** face à RF-A dans cette campagne. Le nouveau bloc temporel C n’ajoute que **+0,00056 AP** à RF-B; la sélection D n’ajoute que **+0,00022 AP**. LightGBM-C gagne +0,00107 AP sur LightGBM-B, tandis que LightGBM-D perd 0,00091 AP sur B. XGBoost-C baisse de 0,00733 AP face à XGBoost-B. Les effets ne sont donc pas robustes entre familles.

## 4. Différences appariées et incertitude

| RF-C moins RF-B | Différence observée | IC bootstrap apparié 95 % |
|---|---:|---:|
| AP | +0,00056 | [−0,00155 ; +0,00281] |
| ROC-AUC | +0,00005 | [−0,00090 ; +0,00107] |
| Brier (une différence négative favorise C) | −0,00010 | [−0,00030 ; +0,00010] |
| Rappel, seuil interne FPR≤20 % | −0,00414 | [−0,00851 ; +0,00019] |
| F2, seuil interne FPR≤20 % | −0,00144 | [−0,00514 ; +0,00232] |
| Rappel, seuil fixe 0,5 | +0,00677 | [+0,00354 ; +0,01004] |
| Precision, seuil fixe 0,5 | −0,01045 | [−0,01575 ; −0,00556] |

RF-C ne s’approche pas du gain AP préenregistré et l’IC de la différence AP inclut zéro. Son petit gain de rappel à 0,5 est obtenu au prix d’une précision plus basse; sous la politique FPR20, son rappel OOF est légèrement inférieur à RF-B. L’intervalle de Brier inclut zéro. Cela ne constitue pas une amélioration fiable.

Les plis demeurent instables relativement aux différences entre configurations : les AP de RF-B sont 0,56933, 0,54319 et 0,57133; RF-C donne 0,56988, 0,54562 et 0,57039. Les étiquettes de comparaison ont donc des écarts de plusieurs points selon le pli, alors que le delta moyen C−B est inférieur à 0,001. Les IC bootstrap par profil évaluent l’incertitude conditionnelle des prédictions OOF; ils ne corrigent pas la sélection parmi 16 configurations.

## 5. Faux positifs, faux négatifs et SHAP

Au seuil 0,5, RF-B classe à tort **1 826 des 1 830 défauts** du groupe sans aucun retard positif observé; RF-C en manque **1 829 sur 1 830**. Les états de retard historiques portent l’essentiel du signal : les profils sans retard sont difficiles à distinguer avec les variables disponibles. Au seuil interne FPR20, RF-B récupère 116 défauts dans ce groupe (rappel 6,3 %); RF-C en récupère 151 (8,3 %), mais manque encore 1 679 des 1 830.

Dans le groupe `PAY_0=2`, le seuil fixe RF-B produit 591 faux positifs sur 655 non-défaillants (FPR 90,2 %); RF-C en produit 596/655 (91,0 %). Sous le seuil FPR20 global, RF-B et RF-C classent tous les 655 non-défaillants de ce groupe comme positifs. La politique globale ne garantit donc pas une contrainte par sous-groupe. Ces constats ne démontrent ni bruit de cible ni causalité; ils localisent l’ambiguïté et le compromis de classement.

**SHAP**, calculé sur un réajustement RF B et C du seul développement, sur un échantillon de 250 lignes du développement : RF-B est dominé par retards récents/cumulés (`latest_positive_delay_months`, `max_positive_delay_months`, `positive_delay_month_count`). Dans RF-C, les premières caractéristiques restent le retard pondéré par récence (importance absolue SHAP moyenne 0,07495), le retard récent (0,03397), les mois depuis le dernier retard (0,01455) et la volatilité des montants facturés (0,01243). La nouvelle moyenne pondérée réexprime largement les mêmes statuts de retard; son importance SHAP élevée ne s’accompagne pas d’un gain d’AP. SHAP explique la sortie du modèle et ne constitue pas une preuve causale.

Artefacts SHAP : [`temporal_shap_before_after.csv`](advanced/temporal_shap_before_after.csv), [`temporal_shap_C_existing_plus_temporal.csv`](advanced/temporal_shap_C_existing_plus_temporal.csv), [graphique résumé](advanced/figures/temporal_ablation_shap_summary.png). Les sous-groupes d’erreurs sont dans [`temporal_ablation_error_subgroups.csv`](advanced/temporal_ablation_error_subgroups.csv).

## 6. Hyperparamètres et paramètres d’évaluation

Les paramètres sont ceux déjà sélectionnés par les expériences précédentes, sans nouveau tuning :

- **Random Forest :** `n_estimators=250`, `max_depth=6`, `min_samples_leaf=20`, `min_samples_split=10`, `max_features=0.6`, `class_weight=None`, seed modèle 42.
- **LightGBM :** `num_leaves=18`, `max_depth=-1`, `learning_rate=0.050247`, `n_estimators=200`, `min_child_samples=20`, `reg_alpha=0.003859`, `reg_lambda=3.220638`, `colsample_bytree=0.790451`, `subsample=0.730239`; arrêt anticipé dans le train extérieur par sous-pli groupé.
- **XGBoost :** `n_estimators=300`, `max_depth=3`, `learning_rate=0.081797`, `subsample=0.664453`, `colsample_bytree=0.783520`, `reg_alpha=0.043684`, `reg_lambda=1.912770`, `min_child_weight=7`, `scale_pos_weight=1`; arrêt anticipé dans le train extérieur par sous-pli groupé.
- **HistGradientBoosting :** `max_iter=350`, `learning_rate=0.04`, `max_leaf_nodes=7`, `min_samples_leaf=40`, `l2_regularization=10.0`, seed modèle 42.

Pour tous : médiane et indicateurs de valeurs manquantes numériques, mode et one-hot catégoriel, ajustés uniquement sur le pli d’entraînement; transformations mensuelles déterministes row-locales; aucun rééchantillonnage. Seuils internes FPR20 sélectionnés séparément pour chaque modèle/panel/pli. Les résultats regroupés incluent AP, ROC-AUC, Accuracy, Precision, Recall, F1, F2, Brier et confusions aux seuils 0,5 et FPR20.

## 7. Recommandation et clôture

1. RF-C est le meilleur AP observé, mais son amélioration (+0,00056) est environ 18 fois plus faible que le seuil préenregistré et son IC apparié inclut zéro. Aucun nouveau candidat n’est admissible.
2. Conserver **Random Forest régularisé B, 67 variables existantes**, comme meilleur candidat UCI de référence. Son artefact isolé et son manifeste déjà créés sont préservés; RF-C n’est pas sauvegardé comme candidat.
3. Conclure l’optimisation UCI de la semaine 8. Ne pas poursuivre de recherche d’hyperparamètres. L’option d’une future étude de tendances n’est pas justifiée par cette dernière ablation.
4. La validation par l’encadrant du changement de problématique reste préalable à toute migration. L’application, PostgreSQL, Power BI, les données et le modèle actifs ne sont pas modifiés.

## Intégrité et vérification

- Holdout historique : non utilisé.
- Données UCI supplémentaires : aucun téléchargement.
- TARGET et CSV bruts : inchangés.
- Modèle actif, PostgreSQL, Power BI, application web : inchangés.
- Candidat RF-B : préservé; aucun artefact de nouveau modèle créé.
- Tests existants : `pytest -q` — **47 passed**, 3 avertissements `PendingDeprecationWarning` provenant de SHAP, en 92,51 s.
- Commit/push : aucun.
