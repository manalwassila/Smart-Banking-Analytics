# Smart Banking Analytics — Analyse du risque de crédit

Prototype pédagogique de classification du défaut sur des données marocaines entièrement synthétiques. Le projet ne prend pas de décision de crédit et ne démontre pas une performance bancaire réelle.

## Dataset, périmètre et limite de provenance

Les neuf tables de `data/raw/` contiennent 50 000 clients/demandes, 82 500 lignes d'historique, 600 000 remboursements, 300 000 observations mensuelles et les tables d'actifs, d'assurance et de scénarios. `TARGET=1` indique un défaut observé dans le scénario synthétique ; `TARGET=0` indique qu'aucun défaut n'y est observé.

La documentation locale indique que le jeu est synthétique. Le dépôt ne contient ni générateur, ni graine, ni source publique/académique d'origine. Si le cahier des charges impose des données publiques/empiriques, ce choix synthétique doit être signalé à l'encadrant ; ce projet ne remplace pas le jeu de données.

Voir [le cadrage](docs/project_charter.md), [le dictionnaire des 102 colonnes](docs/data_dictionary.csv) et [la documentation des données](data/raw/README.md). Le profil financier est traité comme une photographie déclarée à l'intake pour le baseline, mais les CSV n'ont pas de date de validité : c'est une hypothèse du dataset, pas une disponibilité vérifiable par observation.

Les résultats d'entraînement réellement obtenus sont résumés dans [l'évaluation des modèles](docs/model_evaluation.md).

## Architecture

- `data/raw/` : neuf CSV sources et documentation.
- `data/processed/` : exports analytiques existants.
- `src/data_pipeline/audit_data.py` : contrôles qualité, relations, valeurs extrêmes, ratios, cible et graphiques.
- `notebooks/prepare_week3.py` : préparation reproductible des exports ; les chemins d'entrée/sortie sont paramétrables.
- `src/data_pipeline/import_to_postgres.py` : vérification hors ligne du schéma/données et import transactionnel append-only.
- `database/schema.sql` : schéma PostgreSQL de référence à neuf tables. `data/raw/schema.sql` est un ancien schéma partiel conservé pour traçabilité.
- `docs/database.md` : comparaison des schémas et état de l'import PostgreSQL.
- `src/ml/train_model.py` : Logistic Regression, Random Forest et XGBoost dans des pipelines scikit-learn.
- `models/` : pipelines sérialisés par joblib.
- `reports/` : contrôles, métriques, configuration et graphiques générés.
- `tests/` : tests unitaires et d'intégration locale des semaines 1 à 4.

Les feature sets excluent la cible, ses libellés, les identifiants, le taux et la mensualité estimée de disponibilité incertaine, les ratios dont la formule n'est pas établie, les scénarios de décision et les événements d'historique non agrégés as-of. Les champs bruts du profil financier sont inclus sous l'hypothèse déclarée ci-dessus. Les transformations sont ajustées dans chaque pipeline à partir du train uniquement.

Les sorties pré-enregistrées dans les notebooks sont historiques ; les contrôles/reports courants sont générés par `audit_data.py` et `train_model.py`.

## Installer l'environnement isolé

Prérequis : Python 3.11 et, pour les imports, un serveur PostgreSQL existant.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

`requirements.txt` porte les plages de versions supportées ; `requirements-lock.txt` épingle l'environnement effectivement installé et testé avec Python 3.11.9.

Les environnements `.venv`, caches, checkpoints et secrets `.env` sont ignorés par Git. Pour configurer PostgreSQL, copiez `.env.example` vers `.env` et remplacez la valeur factice par votre URL privée. Ne publiez jamais `.env`.

## Reproduire les semaines 1 à 4

Depuis la racine du projet :

```powershell
# Générer le dictionnaire à partir des neuf CSV et du schéma de référence
.\.venv\Scripts\python.exe src/data_pipeline/build_data_dictionary.py

# Auditer les CSV; les valeurs extrêmes sont signalées, jamais supprimées automatiquement
.\.venv\Scripts\python.exe src/data_pipeline/audit_data.py

# Valider les 9 tables, clés, relations et la compatibilité CSV/SQL sans se connecter à PostgreSQL
.\.venv\Scripts\python.exe src/data_pipeline/import_to_postgres.py

# Préparer dans un dossier temporaire afin de préserver les exports déjà présents
.\.venv\Scripts\python.exe notebooks/prepare_week3.py --output-dir $env:TEMP/smart-banking-processed-check

# Entraîner et évaluer les baselines temporelles communes
.\.venv\Scripts\python.exe src/ml/train_model.py

# Lancer les tests unitaires et d'intégration locale
.\.venv\Scripts\python.exe -m pytest -q
```

Pour charger les CSV dans une base **déjà existante**, après validation locale et configuration de `.env` :

```powershell
.\.venv\Scripts\python.exe src/data_pipeline/import_to_postgres.py --load
```

L'import ne contient aucune commande `DROP`, `TRUNCATE` ou `UPDATE`. Il crée les tables manquantes selon le schéma de référence, refuse les colonnes incompatibles et ne fait qu'insérer les nouvelles clés. Les lignes existantes identiques sont ignorées ; une clé existante avec un contenu différent annule la transaction.

## Protocole ML de semaine 4

Les dates uniques sont séparées chronologiquement en 60 % train, 20 % validation et 20 % test final, sans répartir une même date entre deux ensembles. Les trois modèles partagent les mêmes partitions. Le test n'est pas utilisé pour choisir les hyperparamètres ou le seuil ; aucun réglage avancé n'est fait.

Les métriques au seuil de référence 0,5 incluent Accuracy, précision/rappel/F1 de la classe défaut, ROC-AUC, PR-AUC, matrice de confusion et durée d'entraînement. Les diagnostics train/validation donnent un signal préliminaire d'overfitting. Une priorité au rappel ne suffit pas, seule, à sélectionner un modèle.

Fichiers produits : `models/{logistic_regression,random_forest,xgboost}.joblib`, `reports/model_metrics.{csv,json}`, `reports/training_config.json`, quatre graphiques d'évaluation et les rapports de qualité. Les résultats sont expérimentaux et propres à ces données synthétiques.

## Semaine 5 — optimisation, calibration et SHAP

Les résultats de semaine 4 restent conservés dans `models/` et `reports/`. Les nouvelles sorties sont séparées dans `models/week5/` et `reports/week5/`. La méthode, les limites, le modèle retenu et les commandes sont décrits dans [la méthodologie semaine 5](docs/week5_methodology.md) et [les résultats semaine 5](docs/week5_results.md).

```powershell
# Recherche RandomizedSearchCV (six candidats par modèle par défaut), CV expanding-window temporelle
.\.venv\Scripts\python.exe src/ml/train_week5.py --n-iter 6

# Explications SHAP et analyse descriptive des erreurs sur validation uniquement
.\.venv\Scripts\python.exe src/ml/explain_week5.py

# Vérifier puis exporter le paquet des résultats de semaine 5, sans connexion
.\.venv\Scripts\python.exe src/ml/store_week5_results.py

# Tests semaine 1 à 5
.\.venv\Scripts\python.exe -m pytest -q
```

Le seuil enregistré maximise F2 sur validation tardive sous un plafond expérimental de 20 % de faux positifs; ce plafond est une hypothèse de travail et non un seuil bancaire. Le test de semaine 4 ayant déjà été consulté, les chiffres finaux ne constituent pas une validation indépendante. Le service local `src/ml/prediction_service.py` est un outil d'aide humaine; il ne prend aucune décision d'octroi. PostgreSQL doit être déjà installé/configuré pour le stockage optionnel `src/ml/store_week5_results.py --load`.

## PostgreSQL et limites d'exécution

L'importeur utilise SQLAlchemy avec le pilote psycopg 3 (`postgresql+psycopg://`). Il n'essaie jamais de réinitialiser une base existante. Le mode par défaut valide uniquement les fichiers locaux ; `--load` nécessite un serveur actif et un `DATABASE_URL` fourni localement.

Voir [les limites, la définition temporelle et les critères](docs/project_charter.md) avant d'interpréter une métrique.

## Semaine 6 — Business Intelligence et Power BI

La couche analytique additive PostgreSQL et son modèle sémantique sont décrits dans [`dashboard/`](dashboard/README.md). Les vues `bi` séparent le fait demande, les prédictions par partition, les métriques, remboursements, historiques et contributions SHAP afin de préserver leur granularité. Les mesures DAX, requêtes Power Query, thème, spécification des six pages et procédure de création Desktop y sont documentés. Les prédictions stockées couvrent 15 492 dossiers parmi 50 000; la base ne contient pour l'instant les métriques ML que pour le modèle final, tandis que les comparaisons des trois modèles sont conservées dans `reports/week5/`.

Power BI Desktop doit être installé localement pour créer le PBIX/PBIP, établir les relations, appliquer le thème et valider les interactions. PostgreSQL doit être joignable sur l'hôte/port configuré. Voir [`dashboard/guide/pages_power_bi.md`](dashboard/guide/pages_power_bi.md).
# Application locale de démonstration

Une interface web locale est disponible pour explorer les profils synthétiques, lancer les trois modèles semaine 5 existants, consulter l'explication SHAP du modèle final et simuler des calculs financiers transparents. Elle utilise le serveur HTTP standard Python et n'ajoute aucune dépendance.

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.web.app
```

Puis ouvrir <http://127.0.0.1:8000>. L'architecture, le contrat des variables, les formules financières, les limites, les routes API et les tests sont détaillés dans [docs/web_platform.md](docs/web_platform.md). Cette application est une démonstration académique locale sur des données synthétiques : elle ne prend aucune décision bancaire, n'écrit pas dans PostgreSQL et ne doit pas recevoir de données réelles.
