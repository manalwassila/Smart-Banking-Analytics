# Power Query — connexion PostgreSQL

Dans Power BI Desktop, utilisez **Obtenir des données > Base de données PostgreSQL**, serveur `127.0.0.1:5433`, base `smart_banking_db`. Choisir Import pour ce volume. Authentifiez-vous avec un compte PostgreSQL en lecture seule créé par l'administrateur; ne stockez pas le mot de passe dans le projet. Les requêtes ci-dessous supposent que le schéma `bi` et les vues de `../sql/bi_analytics.sql` ont été créés.

Pour chaque requête, créer une requête vide, ouvrir l'éditeur avancé, coller le code M correspondant et nommer la requête comme le nom de table indiqué. Activer les chargements des dimensions/faits nécessaires, puis régler les relations selon `../model/semantic_model.md`. Le port local doit être disponible; pour l'actualisation sur une autre machine, remplacer hôte/port et fournir une passerelle PostgreSQL si Power BI Service est utilisé.

## Requête type

```powerquery
let
    Source = PostgreSQL.Database("127.0.0.1:5433", "smart_banking_db", [CreateNavigationProperties=false]),
    Table = Source{[Schema="bi", Item="fact_credit_application"]}[Data]
in
    Table
```

Créer les requêtes suivantes en remplaçant le nom de l'objet:

| Nom de requête | Objet PostgreSQL |
|---|---|
| `dim_client` | `dim_client` |
| `dim_model` | `dim_model` |
| `fact_credit_application` | `fact_credit_application` |
| `fact_credit_prediction` | `fact_credit_prediction` |
| `fact_model_metrics` | `fact_model_metrics` |
| `fact_repayment` | `fact_repayment` |
| `fact_credit_history` | `fact_credit_history` |
| `fact_bureau_monthly` | `fact_bureau_monthly` |
| `fact_prediction_explanation` | `fact_prediction_explanation` |
| `v_portfolio_overview` | `v_portfolio_overview` |
| `v_default_by_credit_type` | `v_default_by_credit_type` |
| `v_prediction_by_credit_type` | `v_prediction_by_credit_type` |
| `v_customer_financial_profile` | `v_customer_financial_profile` |
| `v_repayment_monthly` | `v_repayment_monthly` |

Modèle de requête M paramétrable (remplacer `OBJECT_NAME`):

```powerquery
let
    Source = PostgreSQL.Database("127.0.0.1:5433", "smart_banking_db", [CreateNavigationProperties=false]),
    Table = Source{[Schema="bi", Item="OBJECT_NAME"]}[Data]
in
    Table
```

## Comparaison des modèles (artefacts locaux)

La base PostgreSQL ne stocke pas les métriques de Random Forest et XGBoost pour la semaine 5; elles restent dans les rapports locaux. Dans Power BI, créer un paramètre texte `ProjectRoot` contenant le chemin local du dépôt, puis importer séparément la comparaison validation et la sélection. Exemple pour `before_after_validation` :

```powerquery
let
    Source = Csv.Document(
        File.Contents(ProjectRoot & "\reports\week5\before_after_validation.csv"),
        [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]
    ),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    Types = Table.TransformColumnTypes(Headers, {
        {"threshold", type number}, {"accuracy", type number},
        {"precision_default", type number}, {"recall_default", type number},
        {"f1_default", type number}, {"f2_default", type number},
        {"roc_auc", type number}, {"pr_auc", type number},
        {"brier_score", type number}, {"false_positive_rate", type number}
    })
in
    Types
```

Nommer la requête `ModelComparisonValidation`. Reprendre le modèle pour `model_selection_validation.csv` (`ModelSelectionValidation`) et `calibration_validation.csv` (`ModelCalibrationValidation`). Ces données locales doivent être importées sur la même révision des rapports et leur période/partition doit être affichée dans les visuels. Les chemins utilisent `ProjectRoot` plutôt qu'un chemin d'utilisateur figé.

## Mode de stockage

**Import Mode est recommandé**: 50 000 demandes, 15 492 prédictions, 600 000 paiements et 300 000 observations mensuelles restent un volume raisonnable pour un prototype, les visuels gagnent en réactivité, et l'actualisation locale est contrôlable. Les paiements/historiques peuvent être volumineux mais restent modestes à cette échelle. DirectQuery est à considérer uniquement si l'actualisation quasi temps réel devient un besoin, après mesure réelle de latence et optimisation des vues/index. Il impose un cluster disponible en continu et augmente la dépendance aux performances PostgreSQL.

Cette connexion et ces requêtes sont préparées, mais aucune actualisation Power BI n'a été exécutée ici (Power BI Desktop absent/non détecté).
