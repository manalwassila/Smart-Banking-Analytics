# Audit final du candidat point-in-time — semaine 8

**Décision : candidat non qualifié pour activation.** Le candidat n’est pas intégré aux routes de l’application web, à PostgreSQL ni au modèle sémantique Power BI. Le modèle/calibrateur de semaine 5 reste actif et constitue le repli. Le rapport confirme une amélioration descriptive importante sur la validation sélectionnée, mais la provenance synthétique et l’absence de preuves d’instantané/disponibilité ne permettent pas de certifier la disponibilité des historiques avant chaque décision ni d’exclure une fuite sémantique.

Aucun benchmark externe ne sera lancé; aucun jeu externe n’a été téléchargé. Les expérimentations Week 8 terminées n’ont pas été relancées. Aucun CSV brut ni TARGET n’a été modifié.

## 1. Résultats comparatifs

Même segment de validation tardive : 5 467 demandes, du 25 janvier au 25 mai 2025. Le baseline de semaine 5 utilise son seuil validé de 0,225; le candidat son seuil de 0,1419589. Le seuil candidat a été sélectionné sur ce même segment par maximisation du F2 sous la contrainte FPR ≤20 %. Ces résultats sont donc des métriques de sélection/validation, pas une estimation indépendante après gel de tous les choix.

| Métrique | Semaine 5 active | Semaine 8 candidat PIT |
|---|---:|---:|
| Accuracy | 0,74959 | 0,83483 |
| Precision | 0,37961 | 0,53970 |
| Recall | 0,50676 | 0,87259 |
| F1 | 0,43406 | 0,66691 |
| F2 | 0,47494 | 0,77677 |
| ROC-AUC | 0,69344 | 0,92301 |
| PR-AUC (Average Precision) | 0,37714 | 0,80759 |
| Brier (complément) | 0,13882 | 0,07365 |
| Seuil | 0,22500 | 0,14196 |

**Matrices de confusion, lignes = réel (0, 1), colonnes = prédit (0, 1)** :

- Semaine 5 : `[[3573, 858], [511, 525]]`.
- Candidat : `[[3660, 771], [132, 904]]`.

![Comparaison avant/après, métriques et matrices de confusion](figures/before_after_point_in_time_candidate.png)

ROC, PR et comparaison de matrices sous forme tabulaire sont conservées dans `figures/roc_point_in_time_history_validation.png`, `figures/pr_point_in_time_history_validation.png` et `confusion_point_in_time_history_validation.csv`.

## 2. Audit Data Leakage et disponibilité

### Contrôles effectués

- `TARGET` n’est utilisé que comme étiquette. `TARGET`, `TARGET_LABEL`, l’identifiant `SK_ID_CURR` et `APPLICATION_DATE` ne figurent pas parmi les variables du candidat. Aucun tableau de scénario décisionnel n’est joint.
- Les remboursements sont conservés uniquement si `DUE_DATE < APPLICATION_DATE` **et** `PAYMENT_DATE < APPLICATION_DATE`. Le retard, les indicateurs de paiement tardif et partiel sont recalculés à partir des dates et montants plutôt que de reprendre les indicateurs dérivés.
- Le bureau est limité à `MONTH_DATE < APPLICATION_DATE`; seules la dernière observation strictement antérieure et les différences avec l’observation précédente sont utilisées.
- L’historique de crédit est limité à `CREDIT_START_DATE < APPLICATION_DATE`; seuls le nombre, le montant initial, la durée et l’âge du crédit sont pris. `CREDIT_STATUS`, `OVERDUE_DAYS_MAX` et `OUTSTANDING_BALANCE_MAD` sont exclus.
- `assets` et `insurance` sont exclus faute de dates as-of/validité. Les profils financiers de base restent une hypothèse héritée, car ils ne comportent pas de timestamp as-of.

Ces tests prouvent le respect du **filtre sur les champs de date observés**, pas la disponibilité historique effective des valeurs dans le système source.

### Couverture événementielle mesurée

| Source | Lignes | Lignes datées strictement avant la demande | Clients avec ≥1 événement antérieur | Limite de preuve |
|---|---:|---:|---:|---|
| Historique de crédit | 82 500 | 82 424 | 40 381 | Date d’ouverture seulement; pas de date d’extraction ou d’observation des champs historiques. |
| Bureau mensuel | 300 000 | 274 569 | 49 647 | `MONTH_DATE` existe, mais pas de journal de création/publication du snapshot ni de définition as-of des indicateurs. |
| Remboursements | 600 000 | 447 927 | 49 958 | Dates d’échéance et paiement filtrées; pas de journal de chargement/rectification ni de preuve que ces lignes concernent uniquement des prêts déjà connus à l’intake. |
| Profil financier | 50 000 | Sans date as-of | 50 000 | Snapshot supposé disponible à l’intake, non vérifiable depuis les fichiers. |
| Actifs / assurance | 50 000 chacune | Non applicable | — | Exclues du modèle. |

Le champ `PAYMENT_DELAY_DAYS` ne correspond pas au délai recalculé à partir des deux dates pour **365 716** lignes sur 600 000; les features du candidat évitent ce champ. L’indicateur `IS_LATE_PAYMENT` correspond au recalcul sur les lignes retenues, mais cela ne documente pas la date à laquelle cet indicateur pré-calculé a été rendu disponible.

### Ce qui bloque la certification

Le dépôt décrit le dataset comme entièrement synthétique. Le script ou contrat ayant généré les historiques et `TARGET` est absent; aucun journal d’événements, `created_at`, `available_at`, date de capture, historique des corrections ou définition fiable des fenêtres d’observation n’est fourni. Le fait qu’un événement porte une date antérieure à la demande ne prouve pas à lui seul que la valeur du champ était enregistrée et accessible au système à cette date. En particulier, l’horizon de `MISSED_PAYMENT_COUNT_12M`, les snapshots du bureau et les profils financiers ne sont pas documentés au niveau de la disponibilité. On ne peut pas non plus vérifier si les événements agrégés sont liés à des prêts antérieurs distincts de la demande évaluée, ni auditer le mécanisme de génération de TARGET contre ces événements.

**Conclusion leakage :** aucune fuite directe par les colonnes explicitement interdites n’a été détectée et les filtres événementiels sont stricts; cependant l’absence de fuite opérationnelle/sémantique **n’est pas suffisamment démontrée**. Le gain spectaculaire peut être un véritable signal des historiques synthétiques, mais peut aussi refléter leur génération ou une relation avec TARGET que les artefacts disponibles ne permettent pas d’auditer. Cela interdit l’activation.

## 3. Entraînement et reproductibilité

- Population : 50 000 applications synthétiques, une application par client. Cible binaire `TARGET`; prévalence globale documentée : 18,88 %.
- Découpage temporel par dates distinctes : train 30 085 demandes (01-01-2023 au 18-10-2024); validation totale 9 890 (19-10-2024 au 25-05-2025); réserve temporelle postérieure 10 025 (26-05-2025 au 30-12-2025). Cette réserve n’a pas été chargée pour la sélection Week 8; elle avait déjà été consultée antérieurement et ne constitue pas un test indépendant propre.
- Dans la validation, les 45 % de dates les plus anciennes (4 423 lignes, jusqu’au 24-01-2025) calibrent les probabilités par sigmoid/Platt; les 55 % suivants (5 467 lignes) servent à la sélection du seuil et aux métriques présentées.
- Algorithme : `LogisticRegression`, `C=10`, `solver=liblinear`, `max_iter=600`, `class_weight=None`, `random_state=42`; aucun rééchantillonnage.
- Prétraitement, ajusté dans le pipeline sur le train : numériques — imputation médiane avec indicateurs de valeurs manquantes puis StandardScaler; catégorielles — imputation par modalité la plus fréquente puis OneHotEncoder (`handle_unknown=ignore`, `min_frequency=10`).
- 3 folds CV temporels expanding-window sur le train pour l’évaluation des familles de variables; AP candidat moyen 0,77225, écart-type 0,03747, folds 0,73225 / 0,77796 / 0,80654. L’entraînement complet du refit de groupe a duré 2,63 s; le package candidat sérialisé indique environ 2,01 s pour son fit. Ces temps dépendent de l’environnement.
- Aucune Optuna pour ce candidat. Les hyperparamètres ne sont pas le résultat d’un sweep : C=10 a été utilisé pour les comparaisons temporelles contrôlées. Le seuil n’est pas un hyperparamètre du classifieur; il est sélectionné sur validation tardive avec FPR ≤20 %.

## 4. Variables utilisées

48 entrées : 12 variables de demande/profil de base; 10 ratios financiers déterministes; 6 agrégats de crédits antérieurs; 10 agrégats du snapshot bureau antérieur; 10 agrégats de remboursements antérieurs.

- **Base (12)** : `CREDIT_TYPE`, `AMOUNT_REQUESTED_MAD`, `CREDIT_TERM_MONTHS`, `MONTHLY_INCOME_MAD`, `MONTHLY_EXPENSES_MAD`, `EXISTING_DEBT_MAD`, `OTHER_MONTHLY_PAYMENTS_MAD`, `SAVINGS_MAD`, `AVG_ACCOUNT_BALANCE_MAD`, `INCOME_SOURCE`, `MONTHLY_FAMILY_EXPENSES_MAD`, `ADDITIONAL_MONTHLY_INCOME_MAD`.
- **Ratios/identités (10)** : `HOUSEHOLD_INCOME_MAD`, `TOTAL_COMMITMENTS_MAD`, `DISPOSABLE_INCOME_MAD`, `DEBT_TO_HOUSEHOLD_INCOME`, `COMMITMENTS_TO_HOUSEHOLD_INCOME`, `LOAN_TO_ANNUAL_HOUSEHOLD_INCOME`, `SAVINGS_TO_LOAN`, `BALANCE_TO_HOUSEHOLD_INCOME`, `ADDITIONAL_INCOME_SHARE`, `EXPENSE_TO_HOUSEHOLD_INCOME`.
- **Crédit (6)** : `prior_credit_count`, `prior_credit_orig_amount_sum`, `prior_credit_orig_amount_mean`, `prior_credit_term_mean`, `prior_credit_age_days_mean`, `prior_credit_age_days_min`.
- **Bureau (10)** : `bureau_prior_snapshot_count`, `bureau_latest_snapshot_age_days`, `bureau_latest_utilization`, `bureau_latest_balance_mad`, `bureau_latest_overdue_mad`, `bureau_latest_active_credit_count`, `bureau_latest_missed_payment_count_12m`, `bureau_utilization_change_prev_snapshot`, `bureau_balance_change_prev_snapshot`, `bureau_overdue_change_prev_snapshot`.
- **Remboursements (10)** : `prior_repayment_count`, `prior_amount_due_sum_mad`, `prior_amount_paid_sum_mad`, `prior_delay_mean_days`, `prior_delay_max_days`, `prior_late_count`, `prior_late_30_count`, `prior_late_rate`, `prior_partial_count`, `prior_amount_paid_to_due_ratio`.

## 5. SHAP et comparaison avant/après

Le graphique SHAP global est `figures/shap_point_in_time_history.png`; les valeurs agrégées sont dans `point_in_time_history_shap_importance.csv`. Explication calculée avec `LinearExplainer` pour 350 lignes de validation, sur la sortie brute du modèle logistique avant calibration sigmoid (échelle de sortie/log-odds), et non sur la probabilité calibrée. Les premières importances absolues moyennes : `prior_late_count` 1,2188; `prior_repayment_count` 1,0319; `bureau_latest_missed_payment_count_12m` 0,6728; `bureau_latest_utilization` 0,4645; `bureau_latest_overdue_mad` 0,2654. SHAP décrit le comportement du modèle, ne démontre ni causalité ni disponibilité temporelle.

La figure avant/après et matrices de confusion : `figures/before_after_point_in_time_candidate.png`. Courbe d’apprentissage AP (20–100 % du maximum permis dans les folds CV) : train 0,783 → 0,752 et validation 0,741 → 0,770; le gap diminue, sans plateau manifeste sur cette plage. Ce diagnostic concerne les features du candidat synthétique et ne lève pas le blocage de provenance.

## 6. État des intégrations et décision finale

- Application web : aucun endpoint semaine 8 n’est exposé; routes et sélection actives restent semaine 5.
- PostgreSQL : aucune modification ni migration semaine 8 exécutée; le fichier SQL de proposition, s’il est conservé dans le workspace, est un brouillon non appliqué.
- Power BI : aucune table/visualisation semaine 8 n’est conservée dans le modèle sémantique; état antérieur restauré.
- Artefact : `models/week8_optimized/week8_pit_candidate.joblib` reste un artefact de recherche inactif pour reproductibilité; le modèle semaine 5 reste le repli actif.
- Benchmark externe : annulé à la demande; aucun dataset externe téléchargé.

Pour lever le blocage, il faudrait une spécification ou des traces de génération qui démontrent, pour chaque feature source, sa date `available_at`/snapshot, son lien à des contrats antérieurs, le traitement des corrections et la définition de TARGET, puis une nouvelle évaluation temporelle prospective avec caractéristiques et seuil gelés. Sans ces éléments, la phase peut être clôturée comme **candidat prometteur non validé pour intégration**, et non comme amélioration déployable.
