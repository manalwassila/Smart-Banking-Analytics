# Modèle sémantique Power BI

## Granularités et relations

| Objet | Grain | Clé | Relations conseillées |
|---|---|---|---|
| `dim_client` | un client | `sk_id_curr` | 1:* vers chaque fait client, filtre à sens unique |
| `fact_credit_application` | une demande | `sk_id_curr` | *:1 vers `dim_client`; date demande vers calendrier |
| `fact_credit_prediction` | une demande × modèle × contexte | `prediction_id` | *:1 vers client et `dim_model`; date demande vers calendrier |
| `dim_model` | une version de modèle | `model_id` | 1:* vers prédictions, métriques et explications |
| `fact_model_metrics` | modèle × partition évaluée | `metric_id` | *:1 vers modèle; partition reste un attribut de dimension |
| `fact_prediction_explanation` | une variable expliquante × prédiction enregistrée | `explanation_id` | *:1 vers modèle; *:1 prédiction par `prediction_id` |
| `fact_repayment` | une échéance/paiement | `sk_id_instalment` | *:1 vers client; dimension calendrier de paiement distincte |
| `fact_credit_history` | un ancien crédit | `sk_id_bureau` | *:1 vers client; date historique séparée |
| `fact_bureau_monthly` | une observation client/mois | `sk_id_month` | *:1 vers client; calendrier mensuel |

Créer une dimension calendrier DAX avec `CALENDAR(MIN(fact_credit_application[application_date]), MAX(fact_credit_application[application_date]))`; ajouter année, trimestre, mois et `YearMonth`. Relier sa date à `fact_credit_application[application_date]` et `fact_credit_prediction[application_date]`. Pour paiements et historiques, dupliquer la dimension calendrier en rôles distincts ou utiliser des relations inactives explicitement activées par mesure. Éviter les relations bidirectionnelles et tout lien direct entre faits. `fact_credit_application` ne joint que des tables 1:1. Paiements, bureau mensuel, historiques et SHAP restent des faits séparés.

Les 50 000 demandes globales sont dans `fact_credit_application`; seules 15 492 lignes de prédictions sont dans `fact_credit_prediction`. Un même dossier peut apparaître dans des contextes différents, et le modèle/version sont des clés de segmentation. Validation (5 467) et test (10 025) ne doivent pas être additionnés comme dossiers uniques sans distinct count.

La cible observée `target` provient du scénario synthétique; `predicted_class` et `probability_default` sont la sortie du modèle. Ne jamais les représenter sous un libellé commun « défaut » sans préciser observé/prédit.

Les paiements et historiques de crédit sont des faits historiques; ils ne constituent pas des caractéristiques as-of du modèle final. Les dimensions démographiques sont descriptives/audit et ne commandent aucune décision de crédit.

## Sources de métriques

La base ML contient actuellement les métriques du seul modèle final Logistic Regression, en partitions validation et test. Les tableaux de comparaison avant/après, les calibrations des trois modèles et la recherche CV restent dans les artefacts `reports/week5/*.csv|json`; les charger séparément dans Power BI depuis un chemin local ou intégrer ultérieurement par un processus d'import versionné. Ne pas prétendre que `fact_model_metrics` fournit les métriques des trois algorithmes.

Les contributions SHAP stockées en PostgreSQL ne couvrent que 60 lignes. Les vues exposent uniquement les explications présentes; ne pas synthétiser/compléter celles manquantes.
