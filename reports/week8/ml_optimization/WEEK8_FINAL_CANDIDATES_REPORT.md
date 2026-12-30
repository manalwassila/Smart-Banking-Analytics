# Semaine 8 — comparaison finale des candidats, ingénierie et décision

**Périmètre :** uniquement les 50 000 clients/demandes du dataset actuel. Aucun dataset externe téléchargé ou utilisé. `TARGET` et les CSV bruts sont inchangés. Les performances de la réserve chronologique historique ne sont pas utilisées pour choisir variables, hyperparamètres, seuils ou modèle.

## Décision

Les ensembles D et E atteignent les objectifs chiffrés sur la validation tardive, mais ils emploient des historiques dont les colonnes ont une date d’événement antérieure sans preuve de date de mise à disposition. L’ablation D/E confirme un signal fort dans ces tables, mais **ne certifie pas son admissibilité**. Les sources sont synthétiques et le générateur, les journaux d’ingestion/rectification, le champ `available_at` et le contrat d’observation sont absents. En conséquence, **aucun nouveau modèle n’est intégré ni activé**. Le modèle de semaine 5 reste actif comme repli.

## Candidats et métriques principales (plafond FPR ≤20 %)

Tous les scores ci-dessous sont sur la validation tardive commune (5 467 lignes, 25-01-2025 au 25-05-2025). Le seuil est choisi sur cette validation tardive par F2 sous FPR ≤20 %. La ligne strict intake est un sous-ensemble auxiliaire : seules les trois colonnes d’application documentées comme connues à l’intake.

| Ensemble / meilleur modèle par F2 | Nb vars | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC | Seuil | FPR | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Semaine 5 active — logistique | 12 | 0,7496 | 0,3796 | 0,5068 | 0,4341 | 0,4749 | 0,6934 | 0,3771 | 0,2250 | 0,1936 | 3573 | 858 | 511 | 525 |
| A — HGB | 12 | 0,7478 | 0,3778 | 0,5116 | 0,4346 | 0,4777 | 0,6960 | 0,3847 | 0,2127 | 0,1970 | 3558 | 873 | 506 | 530 |
| B — HGB | 22 | 0,7454 | 0,3743 | 0,5116 | 0,4323 | 0,4766 | 0,7004 | 0,3952 | 0,2130 | 0,2000 | 3545 | 886 | 506 | 530 |
| C* — logistique | 32 | 0,7457 | 0,3743 | 0,5087 | 0,4313 | 0,4746 | 0,7046 | 0,4066 | 0,2155 | 0,1988 | 3550 | 881 | 509 | 527 |
| D* — HGB | 58 | 0,8542 | 0,5785 | 0,8504 | 0,6886 | 0,7773 | 0,9281 | 0,8144 | 0,1632 | 0,1449 | 3789 | 642 | 155 | 881 |
| E — HGB (référence 48 vars) | 48 | 0,8447 | 0,5583 | 0,8649 | 0,6785 | 0,7793 | 0,9284 | 0,8130 | 0,1392 | 0,1600 | 3722 | 709 | 140 | 896 |
| Champs d’intake seuls — XGBoost | 3 | 0,7439 | 0,3706 | 0,5029 | 0,4267 | 0,4694 | 0,6759 | 0,3482 | 0,1962 | 0,1997 | 3546 | 885 | 515 | 521 |

`C*` et `D*` sont des ensembles expérimentaux. La définition stricte demandée pour C (A + variables financières supplémentaires à disponibilité démontrée) n’ajoute aucun champ : les suppléments du dictionnaire sont des snapshots sans date as-of ou des doublons déterministes. La définition stricte de D n’ajoute aucune historique : aucun historique n’a de preuve `available_at`. C et D stricts se réduisent donc à A; pour mesurer le plafond d’un schéma sémantiquement intake, le sous-ensemble de 3 champs a été évalué séparément.

Le fichier [week8_all_candidates_metrics.csv](week8_all_candidates_metrics.csv) contient **43 lignes** comparatives : 5 algorithmes pour A/B/C*/D*/E et le sous-ensemble strict, plus les expériences déjà terminées (XGBoost 30 trials, rééchantillonnements, votes, stacking) et le baseline actif. Il inclut Accuracy, Precision, Recall, F1, F2, ROC-AUC, PR-AUC, Brier, seuil, FPR/FNR, matrice de confusion, temps, variables, paramètres et AP de CV. Les paramètres/trials détaillés sont dans `week8_targeted_model_runs.csv` et `hyperparameter_search_results.csv`.

### Résumé des méthodes

- Sur A/B, les LR/RF/XGBoost précédemment exécutés restent autour de F2=0,47. HistGradientBoosting et ExtraTrees n’améliorent pas ce plateau.
- Le C* financier avec transformations et interactions n’améliore pas F2; son meilleur F2 est 0,4746. Il augmente légèrement l’AP de validation avec la logistique (0,4066), sans gain opérationnel sous le seuil choisi.
- D*/E sont tous deux très performants à travers les cinq familles. E/HGB gagne en F2 (0,7793); D*/HGB donne une Accuracy un peu supérieure (0,8542). Ces résultats sont strictement expérimentaux faute de preuve temporelle.
- Les 30 trials XGBoost B, ROS/RUS, Soft/Weighted Voting et stacking temporel ont été repris depuis leurs sorties terminées, sans les relancer. Aucun ne franchit le gate de semaine 5.
- HistGradientBoosting D* a comparé 2 configurations par AP sur les folds train; la configuration retenue est `max_iter=100`, `max_leaf_nodes=15`, `learning_rate=0.08`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=42`. La variante 150/31 feuilles à LR 0,05 a une AP CV plus basse (0,7742 contre 0,7782). ExtraTrees D* a utilisé un seul réglage borné; l’entraînement séquentiel a pris environ 63 s. Les autres modèles ont des réglages fixes ou réutilisent leurs recherches précédentes.

## Seuils et objectifs expérimentaux

Pour le meilleur modèle parmi les variantes expérimentales historiques :

| Plafond FPR | Modèle retenu par F2 | Seuil | Accuracy | Precision | Recall | F2 | FP | FN | FPR mesuré |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 % | D* HistGradientBoosting | 0,2509 | 0,8807 | 0,6526 | 0,7925 | 0,7599 | 437 | 215 | 9,86 % |
| 20 % | E HistGradientBoosting | 0,1392 | 0,8447 | 0,5583 | 0,8649 | 0,7793 | 709 | 140 | 16,00 % |
| 30 % | E HistGradientBoosting | 0,1392 | 0,8447 | 0,5583 | 0,8649 | 0,7793 | 709 | 140 | 16,00 % |

Le plafond 30 % ne change pas l’optimum de F2 ici : il est non contraignant, car le meilleur point se trouve déjà à FPR=16 %. Une baisse du seuil peut augmenter le rappel mais accroître les faux positifs; elle **ne modifie pas ROC-AUC**, qui dépend du classement des scores et non du seuil. Les points pour chaque modèle et les confusions complètes par plafond sont dans [week8_threshold_operating_points.csv](week8_threshold_operating_points.csv); le graphique est [week8_threshold_tradeoffs.png](figures/week8_threshold_tradeoffs.png).

Les objectifs Accuracy>82 %, ROC-AUC>80 %, Recall>75 %, Precision>50 %, F1>60 % et F2>65 % sont tous atteints par D*/E à FPR≤20 %, mais **aucun ensemble déclaré temporellement admissible ne les atteint**. Sur les trois champs intake seuls, le meilleur F2 est 0,4694 et ROC-AUC=0,6759.

## Disponibilité et sélection approfondie des variables

La table [feature_availability_audit_48.csv](feature_availability_audit_48.csv) classe chaque variable du candidat 48 : 3 champs d’application documentés intake, 35 variables au timing incertain et 10 indicateurs à haut risque de fuite sémantique. Les trois champs sont `CREDIT_TYPE`, `AMOUNT_REQUESTED_MAD`, `CREDIT_TERM_MONTHS`; leur justification est la sémantique du dictionnaire, pas un journal de production, car le dataset est synthétique.

Les 9 variables de profil financier du baseline n’ont pas de date as-of. Les 10 ratios B héritent du statut de ces entrées. Les six agrégats de crédit n’utilisent que dates d’ouverture, montant et durée mais n’ont pas de timestamp de publication. Bureau et remboursement ont des événements strictement antérieurs, mais aucun lien de prêt/available_at ou historique de correction ne démontre le moment où les valeurs étaient visibles.

Les dix variables de risque élevé sont : `bureau_latest_overdue_mad`, `bureau_latest_missed_payment_count_12m`, `bureau_overdue_change_prev_snapshot`, `prior_delay_mean_days`, `prior_delay_max_days`, `prior_late_count`, `prior_late_30_count`, `prior_late_rate`, `prior_partial_count`, `prior_amount_paid_to_due_ratio`. Elles ne sont pas déclarées comme fuites avérées; elles représentent des signaux de défaut très proches de l’issue et exigent une preuve d’antériorité/disponibilité et un audit du générateur de TARGET.

Le dictionnaire contient 102 variables. Les champs supplémentaires du profil — revenu foyer, total engagements, reste à vivre et ratio charges — sont des identités exactes/arrondies des variables existantes (0 désaccord sur 50 000 lignes); ils ont été écartés comme redondants. `SAVINGS_TO_MONTHLY_INCOME` reproduit `SAVINGS_MAD / HOUSEHOLD_MONTHLY_INCOME_MAD` dans les tolérances vérifiées et est testé seul comme supplément distinct. C* ajoute aussi logs sur montants non négatifs, `SAVINGS_TO_EXISTING_DEBT` (avec périodicité de dette non documentée) et trois interactions. La stabilité intra-client des revenus ne peut pas être calculée : aucune série datée de revenus n’existe. `BANK_TENURE_YEARS` reste exclue sans date de validité. Détails : [financial_redundancy_and_fe_audit.csv](financial_redundancy_and_fe_audit.csv).

## Validation, fuite et limites statistiques

- Masques temporels conservés : train 30 085 lignes (01-01-2023—18-10-2024); validation totale 9 890 (19-10-2024—25-05-2025); calibration sur les 4 423 dates/lignes les plus anciennes; sélection sur les 5 467 plus tardives (25-01-2025—25-05-2025). La réserve de 10 025 (26-05-2025—30-12-2025) est exclue des matrices de features, des boucles d’entraînement, d’évaluation, de seuil et de sélection. Le CSV source contenant les trois partitions est lu pour calculer les masques chronologiques, mais les lignes/étiquettes de la réserve sont filtrées avant la construction des matrices et aucun score n’est calculé dessus. Elle a déjà été consultée dans des phases antérieures; elle ne peut pas servir de confirmation indépendante.
- Trois folds expanding-window uniquement dans le train. Imputation, scaling, encodage et modèles sont refaits dans chaque fold. Sigmoid calibration sur la validation ancienne; seuil sur la validation tardive. Aucun rééchantillonnage ou ajustement n’a touché validation/test.
- Les jointures historiques sont par `SK_ID_CURR` unique pour la demande et les données de validation/train uniquement; filtres stricts `< APPLICATION_DATE`. TARGET sert uniquement à la supervision et aucun identifiant/date/scénario n’est une feature.
- Les scores D*/E sont très hauts et cohérents entre algorithmes. Pour HGB, AP train in-sample est 0,8168 (D*) et 0,8158 (E), proche de l’AP tardive (0,8144 et 0,8130); ExtraTrees a un écart train/validation plus grand (0,8576 vs 0,8016 pour D*). L’AP CV des familles D*/E est 0,754–0,779, avec écarts-types 0,036–0,043 et variation inter-fold visible. L’historique synthétique laisse une forte limite de provenance. Plusieurs groupes/modèles et le seuil ont été comparés sur la même validation tardive : le score est optimiste comme estimation de performance finale.
Une courbe d’apprentissage temporelle antérieure sur E/logistique (20–100 % du maximum d’entraînement permis dans les folds) montre une AP train d’environ 0,783→0,752 et validation de 0,741→0,770; le gap se referme sur cette plage. Elle ne correspond pas au nouveau HGB et ne lève pas la réserve de provenance. Voir `point_in_time_history_learning_curve.csv` et `figures/learning_curve_point_in_time_history.png`.


## SHAP et figures

Le beeswarm [shap_point_in_time_history.png](figures/shap_point_in_time_history.png) correspond au candidat **LogisticRegression E/48**, déjà calculé sur 350 lignes, sortie brute avant calibration. Les principales contributions moyennes sont le compte de retards antérieurs, le nombre de remboursements antérieurs et les signaux de retards bureau. Il ne s’agit pas d’une explication du meilleur modèle HGB E/D* et ne démontre ni causalité ni disponibilité. Aucun modèle nouveau n’étant admissible, SHAP d’intégration pour un HGB actif n’a pas été préparé.

Comparaison des métriques par ensemble : [week8_candidates_metrics.png](figures/week8_candidates_metrics.png). La comparaison historique du modèle 48 variables avant/après semaine 5 est également conservée dans `figures/before_after_point_in_time_candidate.png`.

## Décision d’intégration et informations requises

Le seul sous-ensemble appuyé par la sémantique d’intake (3 champs) n’améliore pas semaine 5; les variables financières supplémentaires n’ont pas de timestamp as-of; les historiques sont temporellement filtrés mais pas auditables quant à leur disponibilité réelle. **Application Web, simulation, historique des analyses, PostgreSQL et Power BI restent donc inchangés; semaine 5 reste active.** Le candidat E/48 et les résultats D*/E sont archivés comme références expérimentales uniquement.

Pour progresser vers une intégration fiable, demander au propriétaire du générateur/dataset :
1. le code/version de génération de TARGET et des historiques, plus la règle exacte de défaut et sa fenêtre d’observation;
2. pour chaque source et champ, `event_time`, `available_at`, date de snapshot, ingestion, publication et corrections rétrospectives;
3. l’identifiant de contrat/prêt qui prouve que les remboursements historiques ne sont pas ceux de la demande scorée;
4. les dates de validité des profils financiers et la périodicité de `EXISTING_DEBT_MAD` et `AVG_ACCOUNT_BALANCE_MAD`;
5. ensuite seulement, un nouvel export temporel documenté et une validation prospective/gelée, sans réutiliser la réserve historique consultée.

Le benchmark externe reste annulé. Aucun changement du modèle actif, de la base PostgreSQL ou de Power BI n’a été fait; aucun commit/push n’a été effectué.
