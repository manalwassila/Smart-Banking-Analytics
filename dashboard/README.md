# Dossier Power BI — semaine 6

Ce dossier prépare la couche BI PostgreSQL et le rapport Power BI. La couche SQL a été appliquée à `smart_banking_db` et les vues testées. Le fichier PBIX/PBIP n'a pas pu être créé ici : Power BI Desktop n'est pas détecté dans cet environnement; aucun faux fichier n'est fourni.

## Contenu

- `sql/bi_analytics.sql` : vues analytiques PostgreSQL, sans écriture dans les faits sources.
- `sql/readonly_access.sql` : rôle groupé de lecture seule, à attribuer à un compte local.
- `model/semantic_model.md` : grain, clés, relations et limites.
- `dax/measures.dax`, `dax/measure_catalog.md` : mesures et définitions.
- `power_query/README.md` : requêtes M de connexion et recommandation Import Mode.
- `theme/smart_banking_theme.json` : thème bancaire accessible avec couleurs de risque.
- `guide/pages_power_bi.md` : spécification des six pages et procédure de création manuelle.

## Exécution SQL et connexion

Dans un environnement où le serveur est joignable, exécuter depuis la racine :

```powershell
psql -h 127.0.0.1 -p 5433 -U postgres -d smart_banking_db -v ON_ERROR_STOP=1 -f dashboard/sql/bi_analytics.sql
```

Créer/attribuer le rôle de lecture seule comme décrit dans `sql/readonly_access.sql`, puis dans Power BI connecter `127.0.0.1:5433` à `smart_banking_db`. Les vues sont dans le schéma PostgreSQL `bi`.

Les prédictions portent 15 492 lignes (10 025 test et 5 467 validation), face aux 50 000 demandes totales. Le dashboard doit montrer cette couverture et partition; ne pas présenter le sous-ensemble comme le portefeuille complet. La base ne contient en métriques ML que le modèle final et ses deux partitions. La comparaison complète des algorithmes avant/après est dans les CSV localisés sous `reports/week5/` et reste un import Power BI local à configurer.

PostgreSQL utilisait un démarrage ponctuel sur le port 5433. Vérifier sa disponibilité avant connexion/actualisation. Aucun secret ne doit être stocké dans ces fichiers.
