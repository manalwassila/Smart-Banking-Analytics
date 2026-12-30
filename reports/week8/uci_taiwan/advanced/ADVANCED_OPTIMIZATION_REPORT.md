# Rapport — optimisation avancée UCI Taiwan, semaine 8

**Périmètre :** benchmark isolé UCI Default of Credit Card Clients, 30 000 clients. Aucun changement au dataset actif, à PostgreSQL, Power BI ou l’application. Aucun commit/push.  
**Protocole de sélection :** validation croisée à 3 plis, stratifiée et groupée par profil exact, sur les 24 000 lignes de développement. Le holdout historique de 6 000 lignes a été consulté avant cette phase et est exclu de tous les nouveaux ajustements, choix, seuils et scores. Les résultats ci-dessous ne sont pas un test indépendant : les modèles et options ont été comparés sur les mêmes plis.

## Résumé et recommandation

Les expériences n’établissent pas de progrès prédictif fiable par rapport au meilleur modèle UCI antérieur. En OOF groupé, l’AP se situe autour de **0,552–0,558**, le ROC-AUC autour de **0,785–0,787**. Le meilleur classement OOF est Random Forest régularisé (AP 0,5576), mais son avance sur LightGBM de criblage (0,5571) n’est que de **0,0005**, très inférieure à la variabilité entre plis (~0,016–0,018). Le vote pondéré gagne 0,0007 d’AP face à LightGBM de criblage. Aucun de ces écarts ne justifie une migration ou une activation.

À seuil 0,5, la précision est voisine de 68–69 %, mais le rappel est d’environ 35–37 %. Sous un seuil choisi dans les seules partitions internes de développement pour respecter FPR ≤20 %, le rappel externe moyen est ~63,6 %, la précision ~47,4 % et F2 ~59,5 %. Maximiser F2 augmente le rappel à ~84,9 %, mais la précision tombe à ~32,3 %, l’accuracy à ~57,3 % et le FPR dépasse 50 %. Les objectifs ne sont donc pas satisfaits simultanément.

**Décision :** aucune amélioration suffisamment convaincante pour intégrer un modèle. Pour le seul benchmark UCI, RF régularisé et LightGBM restent statistiquement indifférenciés ; LightGBM est le choix opérationnel provisoire le plus simple/rapide, mais il ne constitue pas une amélioration démontrée. Le modèle actif du projet reste inchangé. Le dataset taïwanais n’est pas une preuve de performance pour la population marocaine.

## 1. Cause des interruptions et reprise

Les anciens journaux ne montrent ni exception Python, ni événement OOM, ni preuve de saturation mémoire. L’interruption connue était opérationnelle : la recherche bloquait dans `fit`, avec `n_jobs=3` au premier essai puis `n_jobs=1` au second, sans sauvegarde par pli/candidat ; elle a été manuellement arrêtée avant le retour de `RandomizedSearchCV.fit`. Les fichiers de résultats n’étaient écrits qu’après la recherche. L’ancien calcul des seuils recalculait aussi les métriques pour chaque seuil, soit une boucle coûteuse ; elle a été vectorisée.

Le nouveau runner utilise un seul thread, valide les plis et enregistre chaque pli, chaque candidat complété et chaque prédiction OOF. Les études Optuna sont stockées en SQLite ; les étapes screen, balance, feature-selection, OOF et permutation reprennent les enregistrements déjà présents. Les essais manuels ayant été démarrés puis arrêtés ne sont pas récupérables car aucune sauvegarde n’existait. Les essais nouveaux sont reprenables.

Ressources relevées avant la campagne : RAM totale 15,73 GiB, RAM disponible ~5,06 GiB, 12 processeurs logiques, un thread par fit. Pas de preuve que la RAM ou le CPU ait causé les interruptions précédentes. CatBoost 1.2.10, LightGBM 4.7.0, Optuna 5.1.0 et imbalanced-learn 0.14.2 ont été installés uniquement dans `.venv`; aucun manifeste de dépendances n’a été modifié.

## 2. Données, groupes et protocole

L’identité de groupe est calculée par hash des 23 variables sources, sans ID ni TARGET. Le fichier source contient 29 944 profils distincts ; 52 profils sont répétés (56 lignes au-delà de la première). Le nouvel ensemble de développement compte 24 000 lignes ; le holdout consulté de 6 000 lignes est explicitement exclu. Les trois plis groupés ont respectivement 16 000/8 000, 15 999/8 001 et 16 001/7 999 lignes train/validation, avec **zéro profil partagé**.

Une sensibilité par plis a comparé LightGBM de criblage, même développement et même graine. Le découpage stratifié par lignes partage 8, 13 et 8 profils entre apprentissage et validation ; AP OOF groupée par lignes = **0,56229**, contre **0,55709** avec séparation des profils. L’écart observé est de 0,0052 ; il ne s’attribue pas avec certitude aux seuls doublons puisque le partitionnement change aussi, mais il montre que la séparation naïve peut donner un résultat plus favorable. La validation groupée est retenue.

Le benchmark UCI ne fournit pas de timestamp individuel de demande. Les colonnes représentent des mois historiques communs et TARGET le défaut du mois suivant ; elles ne permettent ni découpage chronologique par clients ni mesure de dérive temporelle. Les variables historiques sont antérieures à la cible selon la documentation du dataset, mais pas datées au niveau de chaque dossier.

## 3. Classement complet du criblage

Tous les scores ci-dessous proviennent des 3 plis groupés, au seuil 0,5 pour les métriques de décision. AP/ROC-AUC sont des scores de classement et ne dépendent pas du seuil. L’écart AP est AP train moins AP validation.

| Rang | Groupe | Modèle | AP ± écart-type | ROC-AUC | Accuracy | Precision | Recall | F1 | F2 | AP train | Gap AP |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Dérivées + sources (67) | LightGBM | 0,5615 ± 0,0160 | 0,7882 | 82,16 % | 68,25 % | 36,20 % | 47,31 % | 39,95 % | 0,6331 | 0,0717 |
| 2 | Dérivées + sources (67) | Random Forest | 0,5601 ± 0,0162 | 0,7829 | 82,11 % | 67,85 % | 36,37 % | 47,36 % | 40,09 % | 0,9192 | 0,3591 |
| 3 | Sources brutes (23) | CatBoost | 0,5595 ± 0,0145 | 0,7829 | 82,28 % | 68,36 % | 37,07 % | 48,07 % | 40,80 % | 0,6208 | 0,0613 |
| 4 | Sources brutes (23) | LightGBM | 0,5593 ± 0,0104 | 0,7851 | 82,14 % | 68,11 % | 36,28 % | 47,33 % | 40,02 % | 0,6196 | 0,0603 |
| 5 | Dérivées + sources (67) | XGBoost | 0,5591 ± 0,0177 | 0,7865 | 82,15 % | 68,30 % | 36,09 % | 47,21 % | 39,84 % | 0,5974 | 0,0383 |
| 6 | Sources brutes (23) | HistGradientBoosting | 0,5566 ± 0,0110 | 0,7827 | 82,08 % | 67,56 % | 36,52 % | 47,41 % | 40,22 % | 0,6291 | 0,0726 |
| 7 | Sources brutes (23) | XGBoost | 0,5561 ± 0,0095 | 0,7832 | 82,08 % | 68,00 % | 35,90 % | 46,98 % | 39,64 % | 0,6051 | 0,0490 |
| 8 | Dérivées + sources (67) | ExtraTrees | 0,5559 ± 0,0141 | 0,7800 | 82,01 % | 67,59 % | 35,86 % | 46,86 % | 39,58 % | 0,7790 | 0,2230 |
| 9 | Dérivées + sources (67) | HistGradientBoosting | 0,5553 ± 0,0117 | 0,7861 | 82,12 % | 67,76 % | 36,62 % | 47,54 % | 40,32 % | 0,6368 | 0,0815 |
| 10 | Sources brutes (23) | Random Forest | 0,5534 ± 0,0112 | 0,7816 | 81,93 % | 67,54 % | 35,28 % | 46,35 % | 39,01 % | 0,8397 | 0,2863 |
| 11 | Sources brutes (23) | ExtraTrees | 0,5470 ± 0,0071 | 0,7724 | 82,00 % | 67,96 % | 35,28 % | 46,45 % | 39,03 % | 0,6808 | 0,1338 |
| 12 | Sources brutes (23) | Logistic Regression | 0,5442 ± 0,0130 | 0,7694 | 82,14 % | 68,45 % | 35,69 % | 46,92 % | 39,47 % | 0,5556 | 0,0114 |
| 13 | Dérivées + sources (67) | Logistic Regression | 0,5422 ± 0,0076 | 0,7761 | 82,06 % | 67,77 % | 36,07 % | 47,08 % | 39,79 % | 0,5612 | 0,0190 |

CatBoost sur 67 variables dérivées n’a pas été exécuté : le premier CatBoost (23 variables) a nécessité 252 secondes pour les trois plis ; ce coût et l’absence d’avantage de score n’en justifiaient pas la répétition sous le budget disponible. Les fichiers `screen_summary_ranked.csv` et `screen_fold_results.csv` contiennent tous les plis et temps d’ajustement.

## 4. Optimisation, surapprentissage et déséquilibre

### Méthodes de recherche

| Recherche | Budget fini | Meilleure AP moyenne CV | Paramètres principaux |
|---|---:|---:|---|
| GridSearchCV | 3 configurations | 0,56023 | profondeur 3, 7 feuilles, 250 arbres, lr 0,03, min_child_samples 40, L1 0,1, L2 10 |
| RandomizedSearchCV | 3 configurations | 0,55654 | profondeur 4, 18 feuilles, 150 arbres, lr 0,0818, min_child_samples 20 |
| Optuna TPE LightGBM | 10 essais | 0,56190 | voir hyperparamètres ci-dessous |
| Optuna Random Forest | 2 essais distincts terminés | 0,56128 | forêt régularisée ci-dessous |
| Optuna XGBoost | 5 essais | 0,55828 | XGBoost ci-dessous |

Deux configurations par famille restante ont aussi été comparées sur les mêmes plis groupés : Logistic Regression (`C=0.1` sans pondération ; `C=10`, class_weight balanced), HistGradientBoosting (réglage initial et configuration plus régularisée), ExtraTrees (deux niveaux de profondeur/feuille). Résultats complets, par pli et checkpointés : `targeted_sklearn_grid_results.csv` et `targeted_sklearn_grid_fold_metrics.csv`.

| Famille/configuration retenue | AP ± écart-type | ROC-AUC | Accuracy | Precision | Recall | F1 | F2 | Gap AP | Matrice agrégée [[TN, FP], [FN, TP]] | Paramètres principaux |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| ExtraTrees régularisé | 0,55900 ± 0,01251 | 0,78302 | 82,20 % | 68,65 % | 35,92 % | 47,16 % | 39,71 % | 0,0550 | [[17 820, 871], [3 402, 1 907]] | 300 arbres, profondeur 8, feuille 30, max_features 0,7 |
| HistGradientBoosting régularisé | 0,55550 ± 0,01432 | 0,78514 | 82,12 % | 67,83 % | 36,49 % | 47,44 % | 40,20 % | 0,0396 | [[17 771, 920], [3 372, 1 937]] | 350 itérations, lr 0,04, 7 feuilles, leaf 40, L2 10 |
| Logistic Regression, class_weight balanced | 0,54129 ± 0,01242 | 0,76943 | 77,55 % | 49,38 % | 58,20 % | 53,43 % | 56,19 % | 0,0125 | [[15 522, 3 169], [2 219, 3 090]] | C 10, pondération balanced |
| HistGradientBoosting, configuration initiale | 0,55534 ± 0,01167 | 0,78608 | 82,12 % | 67,76 % | 36,62 % | 47,54 % | 40,32 % | 0,0815 | [[17 765, 926], [3 365, 1 944]] | 250 itérations, lr 0,06, 15 feuilles, leaf 20, L2 1 |
| ExtraTrees, configuration moins régularisée | 0,55806 ± 0,01386 | 0,78332 | 82,15 % | 67,82 % | 36,75 % | 47,67 % | 40,46 % | 0,1390 | [[17 765, 926], [3 358, 1 951]] | 300 arbres, profondeur 12, feuille 15, max_features 0,6 |
| Logistic Regression, C 0,1 | 0,54146 ± 0,01114 | 0,77001 | 82,05 % | 68,06 % | 35,52 % | 46,68 % | 39,28 % | 0,0088 | [[17 806, 885], [3 423, 1 886]] | C 0,1, sans pondération |

La régularisation réduit le gap ExtraTrees de 0,139 à 0,055 tout en conservant l’AP (~0,559). HistGradientBoosting régularisé diminue aussi le gap (0,082 à 0,040) sans accroître l’AP. La pondération Logistic augmente le rappel et F2 au seuil 0,5, mais diminue l’accuracy et la precision ; le classement reste identique. Ces résultats sont de la même campagne CV et n’apportent pas d’avantage convaincant face aux meilleurs arbres.

La différence entre le meilleur LightGBM Optuna (0,56190) et le LightGBM de criblage (0,56146) n’est que 0,00043 contre un écart-type de pli d’environ 0,016. Le budget n’a donc pas été étendu à 30–50 essais : aucun signal de progrès ne le justifiait.

**LightGBM Optuna :** `num_leaves=18`, `max_depth=-1`, `learning_rate=0.05025`, `n_estimators=200`, `min_child_samples=20`, `reg_alpha=0.00386`, `reg_lambda=3.2206`, `colsample_bytree=0.79045`, `subsample=0.73024`.

**Random Forest régularisé :** `n_estimators=250`, `max_depth=6`, `min_samples_leaf=20`, `min_samples_split=10`, `max_features=0.6`, `class_weight=None`. L’AP train passe d’environ 0,697 à 0,624 et le gap d’AP de 0,136 à 0,063 entre le premier et le deuxième essai ; l’AP validation reste ~0,561. La régularisation réduit nettement le surapprentissage du RF, sans gain significatif de prédiction.

**XGBoost Optuna :** `n_estimators=300`, `max_depth=3`, `learning_rate=0.08180`, `subsample=0.66445`, `colsample_bytree=0.78352`, `reg_alpha=0.04368`, `reg_lambda=1.91277`, `min_child_weight=7`, `scale_pos_weight=1`. Arrêt anticipé : 87, 95 et 93 arbres effectifs selon les plis dans l’évaluation OOF. Le meilleur des cinq essais atteint AP CV moyen 0,55828, inférieur au LightGBM et au RF.

| Modèle OOF | PR-AUC / AP | ROC-AUC | Accuracy | Precision | Recall | F1 | F2 | Matrice [[TN, FP], [FN, TP]] | Gap AP train–OOF |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Random Forest régularisé Optuna | 0,55759 | 0,78486 | 82,24 % | 69,33 % | 35,34 % | 46,81 % | 39,18 % | [[17 861, 830], [3 433, 1 876]] | 0,0668 |
| LightGBM criblage | 0,55709 | 0,78724 | 82,19 % | 68,13 % | 36,64 % | 47,65 % | 40,37 % | [[17 781, 910], [3 364, 1 945]] | 0,0700 |
| LightGBM Optuna | 0,55611 | 0,78762 | 82,13 % | 67,83 % | 36,54 % | 47,50 % | 40,26 % | [[17 771, 920], [3 369, 1 940]] | 0,0783 |
| LightGBM, sur-échantillonnage aléatoire | 0,55653 | 0,78799 | 75,90 % | 46,73 % | 63,85 % | 53,97 % | 59,49 % | [[14 827, 3 864], [1 919, 3 390]] | 0,0782 |
| XGBoost Optuna | 0,55227 | 0,78589 | 82,16 % | 68,48 % | 35,88 % | 47,09 % | 39,66 % | [[17 814, 877], [3 404, 1 905]] | 0,0473 |

Les performances de ces cinq candidats sont calculées en combinant les prédictions OOF sur les 24 000 lignes de développement ; la recherche ayant comparé ces plis, elles ne constituent pas une estimation indépendante sans biais de sélection. Les métriques de décision de ce tableau utilisent 0,5.

### Rééquilibrage (moyenne des plis)

| Modèle | Traitement | AP ± écart-type | ROC-AUC | Recall à 0,5 | F2 à 0,5 | Gap AP |
|---|---|---:|---:|---:|---:|---:|
| LightGBM | pondération de classes | 0,55954 ± 0,01546 | 0,78722 | 64,25 % | 0,5982 | 0,0911 |
| LightGBM | Random Oversampling | 0,56261 ± 0,01701 | 0,78859 | 63,87 % | 0,5959 | 0,0728 |
| LightGBM | Random Undersampling | 0,55149 ± 0,01120 | 0,78511 | 66,17 % | 0,6035 | 0,0644 |
| LightGBM | SMOTENC | 0,54018 ± 0,01190 | 0,77407 | 51,84 % | 0,5214 | 0,0537 |
| Random Forest | pondération de classes | 0,55846 ± 0,01605 | 0,78627 | 58,88 % | 0,5710 | 0,1670 |
| Random Forest | Random Oversampling | 0,55933 ± 0,01745 | 0,78540 | 59,60 % | 0,5751 | 0,2179 |
| Random Forest | Random Undersampling | 0,55197 ± 0,01402 | 0,78501 | 65,72 % | 0,6025 | 0,0971 |
| Random Forest | SMOTENC | 0,54577 ± 0,01463 | 0,77865 | 54,85 % | 0,5433 | 0,1563 |
| XGBoost | `scale_pos_weight=2.53` | 0,55584 ± 0,01550 | 0,78538 | 55,36 % | 0,5496 | 0,0306 |

Tous les échantillonnages sont faits uniquement à l’intérieur du pli d’apprentissage. La correction locale de NaN requise par SMOTENC apprend ses médianes/modes sur ce seul pli ; les CSV bruts restent inchangés. Random Oversampling présente une légère hausse moyenne d’AP pour LightGBM (+0,0011 par rapport au criblage), inférieure à l’incertitude entre plis. SMOTENC n’aide pas. Le déséquilibre explique le compromis au seuil, mais le rééquilibrage ne relève pas de manière robuste le classement des clients.

## 5. Variables, signal et stabilité

- **Importance par permutation groupée OOF :** `latest_positive_delay_months` domine (baisse moyenne d’AP 0,0731, écart-type entre plis 0,0118), puis `max_positive_delay_months` (0,0387), `positive_delay_month_count` (0,0364), `payment_sum_to_bill_sum` (0,0092), `PAY_0` (0,0063), `BILL_AMT1` (0,0033) et `LIMIT_BAL` (0,0030). Permutation individuelle sur chaque pli externe, score AP ; les variables dérivées corrélées partagent le signal.
- **SHAP :** les trois indicateurs de retards occupent les premières places ; puis limite de crédit, remboursements et relevés. SHAP a été calculé sur 400 lignes du développement après ajustement LightGBM sur le développement complet, uniquement à titre d’explication, sans choix de modèle. 147 colonnes après prétraitement. SHAP décrit les sorties du modèle et n’est pas causal.
- **Mutual Information / IV :** le classement exploratoire existant, estimé sur l’ancien sous-ensemble train de développement, place retards récents et états `PAY_*` en tête. Voir `../mutual_information_information_value.csv`. Ces mesures univariées sont descriptives, pas des preuves causales.
- **Sélection progressive :** une régression logistique sur plis groupés, avec les 8 variables les plus informatives comme pool, atteint AP 0,4549 avec `PAY_0`, 0,5100 après ajout du nombre de retards, 0,5188 après `PAY_4` et 0,5233 après `any_delay_indicator`. Elle n’approche pas les modèles d’arbres et ne justifie pas un modèle plus parcimonieux.
- **Redondance :** `payment_sum_to_limit` et `payment_mean_to_limit` ont |Spearman|=1,000 ; les trois indicateurs de retards ont des corrélations entre 0,975 et 0,982. Les supprimer n’a pas été décidé sans ablation démontrant un gain de généralisation. La permutation et SHAP peuvent répartir leur importance.
- **Courbe d’apprentissage LightGBM :** de ~5 600 à ~16 000 lignes par pli, AP validation moyen monte de ~0,549 à ~0,562 ; AP train baisse d’environ 0,696 à 0,634, tandis qu’un gap subsiste (~0,073). Une quantité de données plus importante pourrait aider modestement, mais la pente est faible et les variables de retard concentrent déjà le signal ; l’expérience ne permet pas de conclure à un simple manque de lignes.
- **Stabilité :** les plis groupés ont AP 0,5730, 0,5397 et 0,5691 pour LightGBM criblage. Cette dispersion est plus importante que les écarts entre réglages. Une validation temporelle réelle est impossible sans dates individuelles.

## 6. Ensemble, calibration et seuils

Les probabilités OOF de LightGBM, RF et XGBoost ont une corrélation paire à paire moyenne de **0,9886**. Soft voting égalitaire : AP 0,55730, ROC-AUC 0,78731. Vote pondéré (0,5 LightGBM, 0,3 RF, 0,2 XGBoost) : AP 0,55775, ROC-AUC 0,78744. Ces gains sont négligeables et les poids ne sont pas appris sur un test indépendant. Le stacking n’a pas été entraîné : les prédictions sont trop similaires pour justifier un méta-modèle coûteux et un entraînement imbriqué ; l’absence de stacking est motivée par la corrélation et non présentée comme un résultat négatif mesuré.

Le calibrage croisé utilise, dans chaque pli externe, un sous-ensemble de calibration groupé par profil et séparé de l’apprentissage ; choix des seuils sur cette partition interne, mesure sur le pli externe. Résumés OOF descriptifs : brut AP 0,55508 / ROC 0,78553 ; sigmoid 0,55154 / 0,78547 ; isotonic 0,54627 / 0,78416. Isotonic ne donne pas un meilleur classement ; aucune calibration ne justifie de remplacer les probabilités brutes.

| Politique (seuil appris en interne) | Accuracy externe moyenne | Precision | Recall | F1 | F2 | FPR externe | Confusion agrégée [[TN, FP], [FN, TP]] |
|---|---:|---:|---:|---:|---:|---:|---|
| FPR ≤20 % en interne, brut | 76,32 % | 47,40 % | 63,63 % | 54,32 % | 59,54 % | 20,08 % | [[14 938, 3 753], [1 931, 3 378]] |
| Maximum F2 en interne, brut | 57,30 % | 32,35 % | 84,89 % | 46,86 % | 64,03 % | 50,54 % | [[9 245, 9 446], [802, 4 507]] |

Les seuils changent les métriques de classification, pas AP ni ROC-AUC. Le plafond 20 % est respecté sur les partitions de sélection internes, mais le FPR externe varie autour de 20 %. Maximiser F2 sacrifie fortement precision et accuracy. Les scores bruts de chacun des plis et des méthodes se trouvent dans `calibration_threshold_fold_metrics.csv`.

## 7. Artefacts

- Classement de criblage et métriques par pli : `screen_summary_ranked.csv`, `screen_fold_results.csv`.
- Recherche : `search_method_results.csv`, `optuna_lgbm_best.json`, `optuna_randomforest_trials.csv`, `optuna_xgboost_trials.csv`, bases SQLite `optuna_*_eng67.db`.
- OOF détaillé, matrices et hyperparamètres : `advanced_oof_model_ranking.csv`, `advanced_oof_fold_metrics.csv`, `advanced_oof_predictions.csv`.
- Déséquilibre : `imbalance_comparison.csv`, `imbalance_fold_checkpoints.csv`.
- Doublons et sensibilité : `profile_group_split_audit.json`, `duplicate_profile_sensitivity_folds.csv`.
- Variables : `advanced_permutation_importance_ranked.csv`, `advanced_shap_importance.csv`, `high_correlation_pairs.csv`, `sfs_selected_sequence.csv`.
- Seuils/calibration : `calibration_threshold_summary.csv`, `calibration_threshold_fold_metrics.csv`.
- Figures : `figures/advanced_oof_roc.png`, `figures/advanced_oof_precision_recall.png`, `figures/advanced_learning_curve.png`, `figures/advanced_shap_summary.png`.
- Protocole, versions et état machine : `optimization_diagnosis.json`; les configurations complètes et leurs checkpoints demeurent dans ce dossier.

## 8. Conclusion et limites

1. **Amélioration fiable : non démontrée.** Les variations d’AP entre configurations sont bien plus faibles que les écarts entre plis et ne soutiennent pas un meilleur modèle distinct.
2. **Techniques utiles :** régularisation RF réduit son gap train-validation ; le sur-échantillonnage aléatoire augmente légèrement le rappel à 0,5, au prix d’une precision/accuracy plus faibles. Aucun gain stable d’AP.
3. **Limites :** cible déséquilibrée, signal fortement concentré dans les retards historiques, profils répétés, pas d’horodatage individuel, contexte taïwanais de défaut de carte et non crédit marocain. Les historiques sont définis comme précédant TARGET, mais ne permettent pas une évaluation par cohortes temporelles.
4. **Stacking et migration :** stacking non justifié par une corrélation moyenne de 0,989 ; aucun composant de l’application, de PostgreSQL ou Power BI n’a été touché. Les scores ne se comparent pas directement à ceux du dataset synthétique.
5. **Suite raisonnable :** ne pas augmenter le budget Optuna pour cette cible. Pour progresser sur le projet bancaire, collecter des historiques authentiques avec date de demande, fenêtres d’observation préalables et définition de défaut après une période de performance, puis valider chronologiquement. Pour ce benchmark seul, conserver le résultat comme référence méthodologique, pas comme modèle actif.

**Intégrité :** TARGET n’a pas été modifiée ; aucun CSV brut touché ; aucun jeu de données mélangé ; toutes les lignes difficiles conservées ; `use_test=False` pour tous les nouveaux essais. Le holdout historique est exclu et n’est pas présenté comme nouvelle validation indépendante. Aucun commit ni push.

**Tests :** `.\.venv\Scripts\python.exe -m pytest -q` — **47 passed**, 3 avertissements SHAP PendingDeprecationWarning, 55,89 s. Aucun test n’a été modifié.
