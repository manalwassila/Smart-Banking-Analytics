# Vérifications de la semaine 6

## PostgreSQL et Python — réussis

Contrôle exécuté sur la base locale `smart_banking_db` via PostgreSQL 18.4 et SQLAlchemy/psycopg, hôte local, port 5433.

| Contrôle | Résultat vérifié |
|---|---:|
| Tables source attendues | 9 |
| Clients | 50 000 |
| Demandes | 50 000, 50 000 clés distinctes |
| Profils financiers | 50 000 |
| Actifs | 50 000 |
| Assurances | 50 000 |
| Scénarios de décision | 50 000 |
| Historique crédits | 82 500 |
| Remboursements | 600 000 |
| Bureau mensuel | 300 000 |
| Clés étrangères dans public | 12 |
| Vues du schéma `bi` | 14 |
| Prédictions | 15 492 ID distincts (10 025 test, 5 467 validation) |
| Explications SHAP | 60 ID distincts |

La vue de demande garde exactement une ligne par dossier; la vue prédiction garde une ligne par `prediction_id`; le KPI portefeuille retourne exactement 50 000 demandes et 15 492 prédictions. L'agrégat des remboursements mensuels reconstitue 600 000 lignes. Ces assertions sont exécutables avec `src/bi/validate_bi.py`.

Les vues SQL ont été exécutées avec `ON_ERROR_STOP=1`. Le rôle `bi_powerbi_reader` a été créé sans LOGIN et reçoit CONNECT à la base, USAGE sur `bi` et SELECT sur les vues. Aucun mot de passe n'a été créé ou enregistré. Les contraintes existantes restent en place; leur vérification précédente et le contrôle live ont trouvé 12 clés étrangères. Les clés primaires des neuf tables source passent les tests de nullité/unicité.

## Tests automatisés

Commande : `\.venv\Scripts\python.exe -m pytest -q`

Résultat : **22 passed, 3 warnings in 21.07s**. Les trois tests BI ajoutés vérifient le contrat des vues sans instruction destructive, la présence des trois algorithmes et des deux versions dans le rapport de comparaison, et la documentation de la couverture/SHAP. Les avertissements proviennent de fonctions de couleurs SHAP dépréciées dans une dépendance.

Le thème JSON est valide. Les requêtes DAX/M, relations sémantiques et interactions visuelles n'ont pas pu être exécutées ou validées dans Power BI Desktop.

## À faire manuellement

Power BI Desktop n'a pas été trouvé par `where PBIDesktop.exe` ni dans les emplacements d'installation usuels vérifiés. L'interrogation AppX a été refusée par Windows, ce qui laisse une incertitude sur une installation Store. Aucun PBIX/PBIP ni capture d'écran n'est donc livré.

Pour préparer un accès Power BI dédié, en tant qu'administrateur PostgreSQL, ouvrir `psql` et exécuter:

```sql
CREATE ROLE pbi_local LOGIN;
```

Puis exécuter `\password pbi_local` dans psql afin de saisir le mot de passe de manière interactive et non affichée, puis:

```sql
GRANT bi_powerbi_reader TO pbi_local;
```

Ne pas inscrire ce mot de passe dans le dépôt. Dans Power BI Desktop, choisir PostgreSQL, entrer `127.0.0.1:5433` et `smart_banking_db`, choisir authentification base de données avec `pbi_local`, puis Import Mode. Les instructions de connexion, les six pages et la validation interactive figurent dans `power_query/README.md` et `guide/pages_power_bi.md`.
