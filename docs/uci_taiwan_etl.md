# UCI Taiwan: ETL isolé

Le pipeline `src/data_pipeline/uci_taiwan_etl.py` lit uniquement le classeur officiel déjà présent sous `data/external/uci_default_credit_card/`. Il n'altère pas le classeur, les CSV synthétiques ni leurs schémas. Il écrit des extractions dérivées dans `data/processed/uci_taiwan/`.

## Source et contrôle

Le classeur contient 30 000 observations, 23 prédicteurs bruts, un identifiant et `default payment next month` (renommé `TARGET`). L'ETL exige exactement ces colonnes, aucune valeur manquante, 30 000 lignes, ID unique, cible binaire et 35 profils identiques hors ID. Les profils identiques sont conservés. La cible compte 23 364 zéros et 6 636 uns. Le SHA-256 source est enregistré dans `quality_report.json`.

## Dérivations

Le fichier `uci_taiwan_features.csv` porte les 67 colonnes d'entrée du RF-B dans l'ordre lu depuis l'artefact sérialisé. Il conserve une colonne ID de jointure, mais exclut ID et TARGET des prédicteurs. Les transformations sont déterministes, ligne par ligne : ratios facture/limite, paiement/limite, paiement/facture de même indice, agrégats sur six mois, comptes de retards positifs et différences adjacentes de factures/paiements. Dénominateurs d'amplitude au plus 1 produisent une valeur manquante; aucune ligne n'est éliminée. Les imputations et l'encodage du modèle restent dans le pipeline sklearn ajusté pendant l'entraînement.

`uci_taiwan_monthly_history.csv` dénormalise les six observations d'avril à septembre 2005 selon l'ordre UCI documenté (`6,5,4,3,2,1`, avec `PAY_0` pour le dernier statut). Le champ `period_label` et l'indice de mois désignent des périodes déclarées par la documentation, pas des dates individuelles inventées.

## Tables dérivées

- `uci_taiwan_clients.csv`: identifiant, limite et variables démographiques fournies.
- `uci_taiwan_monthly_history.csv`: statut, facture et paiement par période UCI.
- `uci_taiwan_target.csv`: cible séparée afin d'éviter son entrée accidentelle dans les features.
- `uci_taiwan_features.csv`: prédicteurs conformes au RF-B.
- `quality_report.json`: compteurs, distribution cible, empreinte source, features et volumes générés.

La cible est « défaut de paiement le mois suivant » telle que publiée par UCI; elle n'est pas une décision d'octroi. Les observations ne sont pas temporellement datées individuellement. Les performances OOF ne sont pas une validation temporelle future; le holdout historique a été consulté dans une phase antérieure.

## Exécution

```powershell
.\.venv\Scripts\python.exe src\data_pipeline\uci_taiwan_etl.py
.\.venv\Scripts\python.exe -m pytest tests\test_uci_taiwan_etl.py -q
```

Le DDL isolé est `database/uci_taiwan_schema.sql`. L'import live n'a pas été effectué si PostgreSQL n'est pas joignable; il ne faut pas exécuter le DDL de production sans vérifier la cible et les droits de connexion.

## Import PostgreSQL

`src/data_pipeline/import_uci_postgres.py` cible explicitement `smart_banking_db`, utilise une transaction SQLAlchemy, charge d'abord des tables temporaires, compare les clés existantes et refuse toute divergence. Les lignes identiques sont ignorées à la réexécution. Le script ne produit aucune ligne de prédiction ou de métrique. Il enregistre uniquement les métadonnées/hash du RF-B expérimental. Exécution validée sur PostgreSQL 18, port 5432: 30 000 clients, 180 000 mois, 30 000 outcomes, 30 000 lignes JSONB de features; second passage sans croissance des comptes. Quatorze tables du schéma public et les 50 000 clients synthétiques ont été préservés. Huit vues ont été vérifiées. Les tests live sont dans `tests/test_uci_postgres_integration.py`.
