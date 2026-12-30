# Smart Banking Analytics — Analyse du risque de crédit

## État courant du projet — parcours UCI expérimental

Le dépôt conserve deux parcours isolés : le prototype synthétique historique (racine `/`) et le parcours expérimental UCI Taiwan (`/uci`). Le dataset UCI contient 30 000 clients et six périodes mensuelles; le candidat Random Forest B utilise 67 features. Il n'a pas été activé comme modèle métier et le périmètre attend encore la validation de l'encadrant. Les probabilités UCI affichées sont brutes, non calibrées; le seuil exploratoire ne constitue pas une politique de décision.

Dernière vérification navigateur (15 décembre 2026) : après redémarrage du serveur par l'utilisateur, l'historique UCI affiche les analyses persistées et le détail d'une analyse s'ouvre; PostgreSQL répond aux requêtes servies par l'application. La capture corrigée est `docs/screenshots/uci_07_history.jpg`. La suite complète a été exécutée manuellement par l'utilisateur avec `.venv\Scripts\python.exe -m pytest -q` : **69 passed, 7 warnings in 37.49s**, sans échec ni test ignoré. Ce résultat est rapporté de l'exécution locale confirmée par l'utilisateur et n'a pas été relancé ici. Le rapport [de vérification finale](docs/FINAL_HANDOFF_UCI.md) précise les niveaux de preuve et les limites.

Lancement local du parcours UCI : configurez `UCI_DEMO_ENABLED=1` dans votre `.env` privé, assurez-vous que PostgreSQL est disponible, puis lancez `\.venv\Scripts\python.exe -m src.web.app` et ouvrez `http://127.0.0.1:8000/uci`. Ne rendez pas le serveur accessible depuis un réseau public. Le [guide de démonstration](docs/uci_web_demo.md) décrit le parcours et les limites. L'inspection visuelle Power BI a couvert les huit pages; les avertissements de tables incomplètes et un écart entre KPI et rapport RF-B sont documentés dans [la préparation de publication](docs/RELEASE_PREPARATION.md).

Pour préparer la soutenance, suivre le [guide de démonstration UCI](docs/uci_web_demo.md) et utiliser les captures de `docs/screenshots/uci_*.jpg`; `uci_07_history_before_restart.jpg` est uniquement une trace diagnostique et ne doit pas être présentée.

### Attribution du dataset UCI

Le parcours UCI utilise le dataset **Default of Credit Card Clients** du dépôt UCI Machine Learning Repository, décrit comme 30 000 instances et 23 variables, sous licence **CC BY 4.0**. Toute redistribution du jeu ou de ses dérivés doit conserver l'attribution et respecter les termes de cette licence : [fiche officielle UCI](https://archive.ics.uci.edu/dataset/350/default). Les données décrivent des clients de cartes de crédit à Taïwan; elles ne sont ni des données marocaines ni représentatives, à elles seules, d'une population bancaire générale.

Les sections ci-dessous décrivent principalement la version synthétique historique; leurs volumes et résultats ne décrivent pas UCI. Les artefacts et schémas UCI restent séparés sous `data/`, `models/uci_taiwan/`, `database/uci_taiwan*` et `dashboard/Smart_Banking_Analytics_UCI_Project/`.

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
- `tests/` : tests unitaires, intégration web, contrats PBIP et validations semaines 1 à 5.

Les feature sets excluent la cible, ses libellés, les identifiants, le taux et la mensualité estimée de disponibilité incertaine, les ratios dont la disponibilité/formule n'est pas justifiée, les scénarios de décision et les événements d'historique non agrégés as-of. `HOUSEHOLD_EXPENSE_RATIO` est documenté comme engagements mensuels totaux / revenu du foyer, arrondi à quatre décimales; il est exclu des features des modèles semaine 5. Les champs bruts du profil financier sont inclus sous l'hypothèse déclarée ci-dessus. Les transformations sont ajustées dans chaque pipeline à partir du train uniquement.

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

La couche analytique PostgreSQL expose 14 vues `bi`; son modèle sémantique PBIP contient six pages et 53 visualisations. Les prédictions stockées couvrent 15 492 dossiers parmi 50 000; les métriques comparatives des modèles sont aussi documentées dans `reports/week5/`. L’utilisateur a actualisé manuellement le PBIP dans Power BI Desktop. L’assistant n’a pas inspecté visuellement les pages après cette actualisation.

Le PBIP existant se trouve dans `dashboard/Smart_Banking_Analytics_Project/Smart_Banking_Analytics.pbip`; le PBIX original reste préservé. PostgreSQL doit être joignable sur l’hôte/port configuré. Voir [`dashboard/guide/pages_power_bi.md`](dashboard/guide/pages_power_bi.md) et le rapport final pour les réserves sur la validation visuelle.
# Application locale de démonstration

Une interface web locale est disponible pour explorer les profils synthétiques, lancer les trois modèles semaine 5 existants, consulter l'explication SHAP du modèle final et simuler des calculs financiers transparents. Elle utilise le serveur HTTP standard Python et n'ajoute aucune dépendance.

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.web.app
```

Puis ouvrir <http://127.0.0.1:8000>. L'architecture, le contrat des variables, les formules financières, les limites, les routes API et les tests sont détaillés dans [docs/web_platform.md](docs/web_platform.md). Cette application est une démonstration académique locale sur des données synthétiques : elle ne prend aucune décision bancaire. La persistance des résumés PostgreSQL est facultative; la configuration est décrite ci-dessous. N'envoyez jamais de données réelles à cette application.

## Historique web facultatif dans PostgreSQL

Par défaut, sans `DATABASE_URL`, les rapports restent en mémoire pendant la session. Pour activer leur historique après vérification de la base, copiez `.env.example` vers `.env`, configurez l'URL locale sans la publier, puis appliquez la migration additive :

```powershell
$env:PGHOST = '127.0.0.1'
$env:PGPORT = '5432'
$env:PGDATABASE = 'smart_banking_db'
$env:PGUSER = 'postgres'
psql -W --set ON_ERROR_STOP=on --file database/week7_web_history.sql
```

`psql -W` demande le mot de passe sans l'écrire dans la commande. Dans la base locale vérifiée pour ce projet, la migration a déjà été appliquée : ne pas la réexécuter. Sur une nouvelle base seulement, elle crée uniquement `public.web_analysis_history` et ses index avec `CREATE ... IF NOT EXISTS`; elle ne supprime ni ne remplace de table existante. L'API indique l'état dans `GET /api/health`. Une erreur SQL n'est jamais présentée comme une persistance réussie.

Les captures authentiques de l'application sont dans `docs/screenshots/`. Voir [FINAL_PROJECT_AUDIT.md](FINAL_PROJECT_AUDIT.md), [PROJECT_STATUS.md](PROJECT_STATUS.md), [TEST_REPORT.md](TEST_REPORT.md) et [ARCHITECTURE.md](ARCHITECTURE.md) pour les résultats et limites de cet audit.


## Clôture technique et démonstration de soutenance

La clôture technique antérieure indiquait le port 5433. Le diagnostic confirme PostgreSQL 18.4 sur `127.0.0.1:5432`; le port 5433 ne répond pas. Le service Windows `postgresql-x64-18` est actif. Le bilan de recette du 21 décembre, les résultats exacts RF-B, les tests, figures et vérifications manuelles sont consignés dans [le rapport final de recette](docs/FINAL_REHEARSAL_2026-12-21.md) et [l’index des figures](rapport_figures/final/FIGURES_INDEX.md). Les 14 vues synthétiques `bi` et les 18 vues UCI sont interrogeables et non vides. La validation structurelle des PBIP passe, mais leur actualisation et leur inspection visuelle restent à réaliser dans Power BI Desktop.

Pour la démonstration locale, depuis PowerShell à la racine :

```powershell
.\.venv\Scripts\python.exe -m src.web.app
```

Ouvrir `http://127.0.0.1:8000`, choisir **Clients**, rechercher `100001`, puis sélectionner **Demande de crédit** et **Charger** le dossier. Cliquer **Analyser avec les modèles réels**; présenter les trois scores dans **Prédictions ML**, les calculs dans **Calculs financiers**, puis les contributions individuelles et globales dans **IA explicable**.

Pour le scénario reproductible documenté, ouvrir **Simulation what-if** et saisir un financement de 3 501 MAD sur 84 mois; utiliser 8 % annuel, 600 MAD de revenu mensuel, 500 MAD de dépenses et 200 MAD de paiements mensuels existants, avec le revenu additionnel source conservé. Cliquer **Recalculer scénario**. Enfin ouvrir **Rapports**, sélectionner la fiche du scénario et cliquer **Imprimer / PDF**. Les propositions sont expérimentales et requièrent une validation humaine.

Captures PNG disponibles, 1536 × 816 : scoring, SHAP, indicateurs financiers, simulation et fiche imprimable sous `reports/week7/screenshots/` et `docs/screenshots/`. La suite finale a été confirmée par l’utilisateur : 43 tests réussis, 3 warnings, 20,15 s. Aucun commit/push n’a été réalisé.
