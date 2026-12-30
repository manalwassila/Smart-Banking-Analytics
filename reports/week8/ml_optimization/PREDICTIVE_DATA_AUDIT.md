# Audit prédictif — phase complémentaire de la semaine 8

## Portée et données

Dataset synthétique local, 50,000 demandes, 12 features du baseline et 102 définitions documentées; taux TARGET=1: 18.876%. Aucun CSV brut ni TARGET n'a été modifié. Les neuf CSV ont été profilés séparément (volumes, valeurs manquantes, doublons, cardinalités, constantes, valeurs négatives et valeurs IQR extrêmes). Voir `data_quality_summary.json` et `feature_audit.csv`.

Les fichiers historiques (`credit_history`, `repayments`, `bureau_monthly`) sont lus et audités mais exclus: leur granularité/timing ne démontre pas une disponibilité point-in-time, et les remboursements couvrent nécessairement des événements après demande. Les instantanés clients, actifs et assurance n'ont pas non plus de date as-of. Le baseline financier reste conditionnel à l'hypothèse inscrite au dictionnaire. Les champs de décision, TARGET_LABEL, identifiants, taux/mensualités et ratios dont les formules/timing sont inconnus sont interdits.

## Qualité et limites

Contrôles d'identités financières vérifiés sur les snapshots actuels: `{'household_income_mismatch': 0, 'commitments_mismatch': 0, 'disposable_income_mismatch': 0}`. Les extrêmes sont signalés, jamais supprimés. Une anomalie IQR n'implique pas une erreur métier. Le dataset étant synthétique sans générateur ni provenance documentée, l'effet de bruit dans TARGET ne peut pas être isolé causalement. La prévalence de base est 18.88%; les distributions temporelles par split sont dans `data_quality_summary.json`.

## Audit de disponibilité et leakage

La liste variable par variable, définition, disponibilité, risque et décision est dans `feature_audit.csv`. Les scores supervisés ne sont calculés que sur train. L'allowlist A est exactement celle du modèle semaine 5. Les nouveaux indicateurs B sont déterministes à partir des mêmes champs: revenu du ménage, engagements, reste disponible, dette/revenu annuel, engagements/revenu, montant demandé/revenu annuel, épargne/montant, solde/revenu, revenu additionnel/revenu total et dépenses/revenu. Division par zéro => valeur manquante puis imputation apprise dans le pipeline. Aucun taux hypothétique utilisé.

## Validation et lecture

Partitions chronologiques: `{"train": {"rows": 30085, "positives": 5683, "positive_rate": 0.1888981219877015, "from": "2023-01-01", "to": "2024-10-18"}, "validation": {"rows": 9890, "positives": 1869, "positive_rate": 0.18897876643073813, "from": "2024-10-19", "to": "2025-05-25"}, "historical_test": {"rows": 10025, "positives": 1886, "positive_rate": 0.18812967581047382, "from": "2025-05-26", "to": "2025-12-30"}}`. Validation croisée expanding-window à 3 plis dans train; aucune sélection issue du test. Calibration sigmoid sur le premier segment temporel de validation et choix du seuil sur son segment ultérieur, F2 sous FPR<=20%; les paramètres sont verrouillés avant la lecture du test. Les paramètres, trials, scores par pli et temps sont dans `hyperparameter_search_results.csv`.

Le test historique a déjà été consulté aux semaines précédentes : ses résultats restent descriptifs et ne constituent pas une validation indépendante. Tous les nouveaux résultats du test figurent dans `final_test_metrics.csv`.

Feature set A/B comparé à modèle de semaine 5 sur la même population de sélection: `A_logistic_plain` retenu comme candidat de validation. Gate d'amélioration stricte (F2 +0.01, PR-AUC supérieur, Brier au plus +0.005, FPR<=20%) : **False**. L'application conserve donc son modèle actuel si cette condition est fausse.
