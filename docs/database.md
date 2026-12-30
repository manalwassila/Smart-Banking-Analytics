# PostgreSQL — schéma et import

## Schéma de référence

`database/schema.sql` est le schéma de référence local : neuf tables, neuf clés primaires, huit clés étrangères vers `clients.SK_ID_CURR`, onze index et contraintes binaires. Les clés et les types des colonnes ont été comparés aux neuf en-têtes CSV et à la base locale existante. Les indicateurs `IS_LATE_PAYMENT` et `IS_PARTIAL_PAYMENT` sont stockés en `BOOLEAN` dans PostgreSQL; l'importeur convertit leurs valeurs CSV `0/1` en booléens sans altérer les données déjà présentes.

`data/raw/schema.sql` est conservé comme fichier historique : il ne déclare que six tables complètes et laisse les contraintes des trois tables d'historique en commentaire. Ne l'utilisez pas pour créer une nouvelle base ; le schéma complet de référence est `database/schema.sql`.

## Import non destructif

`src/data_pipeline/import_to_postgres.py` vérifie hors ligne le nombre de tables, les colonnes, les clés primaires uniques et les références vers les clients. Le mode `--load` exécute la création idempotente des tables/index manquants, contrôle les colonnes/types présents puis importe dans une transaction. Les clés existantes au contenu différent font échouer la transaction ; les lignes existantes identiques sont ignorées et seules les nouvelles clés sont ajoutées. Le script n'inclut ni suppression, ni troncature, ni mise à jour.

La date de demande, les dates de crédit, de paiement et d'observation sont converties en dates avant import. Les contraintes de clés et de valeurs binaires sont appliquées dans le schéma PostgreSQL de référence.

## État après vérification de la semaine 5

Un cluster PostgreSQL 18.4 existant a été trouvé dans `C:\Program Files\PostgreSQL\18\data`. Il était arrêté. Son démarrage sur le port 5432 a échoué parce que PostgreSQL n'a pas pu lier les sockets; le cluster a été démarré sur le port 5433 avec une option de lancement ponctuelle, sans réinitialiser les données ni modifier `postgresql.conf`. Une vérification locale a confirmé qu'il acceptait des connexions sur 5433.

La base existante `smart_banking_db` contenait déjà les neuf tables et 50 000 clients. Une différence de type a été détectée : les deux indicateurs de remboursement sont `BOOLEAN` dans cette base et étaient `SMALLINT` dans le schéma local. Pour préserver le schéma et les données déjà présents, `database/schema.sql` déclare maintenant ces champs `BOOLEAN` et l'importeur transforme les valeurs CSV `0/1` en booléens. Les 50 000 lignes clients existantes ont été vérifiées identiques; aucune n'a été mise à jour. Import append-only réellement réussi :

| Table | Lignes importées | Lignes identiques conservées |
|---|---:|---:|
| clients | 0 | 50 000 |
| financial_profiles | 50 000 | 0 |
| credit_applications | 50 000 | 0 |
| assets | 50 000 | 0 |
| insurance | 50 000 | 0 |
| decision_scenarios | 50 000 | 0 |
| credit_history | 82 500 | 0 |
| repayments | 600 000 | 0 |
| bureau_monthly | 300 000 | 0 |

Le stockage semaine 5 a ensuite appliqué `database/week5_ml_schema.sql` et inséré le registre de modèle, les métriques validation/test, les prédictions contextualisées et les contributions SHAP dans la même transaction. Les requêtes de lecture après commit confirment : **1 modèle, 2 partitions métriques, 5 467 prédictions validation, 10 025 prédictions test et 60 explications**. Le script a aussi validé ces comptes avant commit.

Le `DATABASE_URL` a été fourni uniquement en mémoire pendant les imports; aucun `.env` contenant des identifiants n'a été créé. Pour reproduire les connexions depuis le projet, copier `.env.example` vers `.env`, renseigner le mot de passe PostgreSQL si nécessaire, et vérifier que le cluster écoute sur 5433. Le lancement sur 5433 n'est pas persistant : après arrêt ou redémarrage de l'ordinateur, redémarrer le cluster avec `pg_ctl -D "C:\Program Files\PostgreSQL\18\data" -o "-p 5433" start`, ou demander à l'administrateur de résoudre l'occupation de 5432 et configurer le service de façon persistante.


## Vérification locale du suivi — 12 décembre 2026

PostgreSQL 18.4 répond sur `127.0.0.1:5433`; `smart_banking_db` est accessible via le `.env` local (ignoré par Git). L'utilisateur a déjà appliqué la migration additive `database/week7_web_history.sql`; elle n'a pas été rejouée. Le vérificateur BI en lecture seule confirme neuf tables source aux volumes attendus, 13 clés étrangères publiques, 14 vues `bi`, 50 000 demandes et 15 492 prédictions. Une analyse et une simulation Web ont été écrites dans `public.web_analysis_history`, relues en SQL et retrouvées via `/api/history` après redémarrage. Aucun réimport des CSV n'a été effectué dans ce suivi.

## Configuration confirmée — 15 décembre 2026

Le service Windows PostgreSQL 18 est confirmé actif par l'administrateur sur le port 5432; 5433 n'écoute pas. Le fichier de configuration local `.env` utilise maintenant le même hôte, port et base `smart_banking_db`; seul le port a été modifié. Les anciens paragraphes ci-dessus relatent l'état historique de décembre 2026 et ne décrivent plus le port courant.

Le schéma séparé `uci_taiwan` est désormais créé dans cette base. Le script transactionnel `src/data_pipeline/import_uci_postgres.py` est idempotent et protège contre les collisions de clés dont le contenu diffère. Deux exécutions ont confirmé les mêmes volumes: 30 000 clients, 180 000 historiques mensuels, 30 000 cibles et 30 000 enregistrements de features. Les tables `predictions` et `metrics` sont vides, car aucune prédiction ni métrique factice n'a été chargée. Huit vues analytiques existent; les 14 tables du schéma `public` sont inchangées.
