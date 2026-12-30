# Préparation de publication GitHub

État au 15 décembre 2026. Cette note prépare une revue humaine; aucun staging, commit ou push n'a été exécuté.

## Décision de publication

Le dépôt est sur `feature/uci-taiwan-validation`, HEAD `94e21bb` (`Finalize Smart Banking Analytics`). `git status` présente 43 entrées modifiées ou non suivies. Les travaux locaux préexistants sont mélangés aux ajouts de transition UCI; examiner chaque différence avant d'envisager une publication. Ne pas utiliser `git add .` ni `git add -A`.

`git diff --check` passe. Le `.env` local est ignoré par la règle `.gitignore:11` et n'est pas indexé. `.env.example` est déjà suivi; sa valeur est un placeholder, à relire avant publication. Aucune valeur secrète n'est reproduite dans ce rapport. L'analyse des commits pour les chemins `.env` ne remplace pas un scan exhaustif des blobs historiques; le scan historique de motifs de secrets est resté incomplet sous Windows. Ne pas déclarer l'historique propre avant cette vérification.

## Fichiers à examiner pour un staging sélectif

Ce sont les chemins de code et de documentation concernés par la transition UCI, sous réserve de revue du diff et de conformité académique :

```text
.env.example
.gitignore
README.md
dashboard/scripts/validate_tmdl.py
dashboard/scripts/build_uci_powerbi.py
dashboard/scripts/validate_uci_powerbi.py
dashboard/guide/uci_powerbi_guide.md
dashboard/Smart_Banking_Analytics_UCI_Project/   # projet PBIP textuel; contrôler ses métadonnées
database/uci_taiwan_bi.sql
database/uci_taiwan_schema.sql
docs/database.md
docs/FINAL_HANDOFF_UCI.md
docs/RELEASE_PREPARATION.md
docs/uci_taiwan_etl.md
docs/uci_web_demo.md
docs/screenshots/uci_01_dashboard.jpg
docs/screenshots/uci_02_clients.jpg
docs/screenshots/uci_03_client_detail.jpg
docs/screenshots/uci_04_scoring_shap.jpg
docs/screenshots/uci_05_explainable_ai.jpg
docs/screenshots/uci_06_performance.jpg
docs/screenshots/uci_07_history.jpg
docs/screenshots/uci_08_about.jpg
src/data_pipeline/import_uci_postgres.py
src/data_pipeline/uci_taiwan_etl.py
src/ml/uci_taiwan_service.py
src/web/app.py
src/web/uci_api.py
tests/test_uci_postgres_integration.py
tests/test_uci_powerbi_project.py
tests/test_uci_rf_b_calibration.py
tests/test_uci_taiwan_etl.py
tests/test_uci_web_api.py
```

Le staging de `src/ml/week8_*`, `src/ml_optimization/`, `database/week8_pit_candidate.sql`, `models/`, `data/processed/`, `reports/week8/` et des anciens fichiers synthétiques n'est pas recommandé par défaut : examiner d'abord les données ligne par ligne, la taille, la provenance, l'utilité et la licence de chaque fichier. Ne pas inclure `docs/screenshots/uci_07_history_before_restart.jpg` dans les supports finaux; c'est une image diagnostique. Aucun fichier image Power BI n'a été exporté dans le dépôt.

## Taille et données

Les chemins suivis de plus de 10 MiB au moment du contrôle :

| Chemin | Taille approx. | Recommandation |
|---|---:|---|
| `dashboard/Smart_Banking_Analytics.pbix` | 40,8 MiB | Ancien dashboard synthétique; exclure d'une nouvelle livraison sauf besoin et autorisation. |
| `data/raw/repayments.csv` | 35,3 MiB | Données historiques ligne par ligne; auditer licence et besoin, exclure par défaut. |
| `models/random_forest.joblib` | 26,7 MiB | Artefact historique; vérifier le besoin et les données incorporées avant diffusion. |
| `models/week5/random_forest_optimized.joblib` | 21,6 MiB | Artefact historique; idem. |
| `data/raw/bureau_monthly.csv` | 14,2 MiB | Données ligne par ligne; exclure par défaut. |

Les fichiers UCI dérivés contenant des lignes d'observations sont ignorés/exclus par les règles actuelles. Les exports de logs, les caches, `.venv`, `.env`, fichiers temporaires et les artefacts de travail volumineux ne doivent pas être ajoutés. Une capture d'écran peut aussi contenir des identifiants clients; vérifier visuellement chaque capture avant diffusion publique.

## Secrets et mot de passe PostgreSQL

Avant publication, exécuter un scanner de secrets local couvrant l'index, tous les fichiers suivis et tous les commits/refs Git; produire uniquement les chemins et types d'alertes, jamais les valeurs détectées. Examiner également l'historique GitHub si le dépôt a déjà été publié. Si le mot de passe PostgreSQL précédemment exposé est encore valide, son propriétaire doit le renouveler depuis `psql` avec la commande interactive `\\password` ou via pgAdmin, sans l'inclure dans une ligne de commande, puis mettre à jour `.env` local et les credentials enregistrés dans Power BI Desktop. Vérifier la connexion après renouvellement. Ce dépôt n'effectue pas la rotation.

## Licences

- Les fichiers UCI doivent garder l'attribution du jeu **Default of Credit Card Clients**, UCI Machine Learning Repository, Taiwan, **CC BY 4.0** : <https://archive.ics.uci.edu/dataset/350/default>.
- Le code n'a pas de licence racine. Une licence MIT est une proposition possible pour le code uniquement, à confirmer par les auteurs et l'encadrant avant toute création de `LICENSE`. Elle ne concède aucun droit supplémentaire sur le dataset.
- Les licences des dépendances directes et transitives n'ont pas toutes été établies dans les métadonnées locales; effectuer la revue complète des notices et obligations avant une distribution publique.

## Cohérence des métriques Power BI

Cause maintenant établie : les cartes utilisaient la moyenne arithmétique des trois scores par pli au lieu de la métrique pooled calculée sur les 24 000 prédictions OOF. Les mesures DAX et le générateur ont été corrigés; le test de régression et le validateur PBIP passent. L'application effective dans Power BI Desktop attend le rechargement des fichiers externes et un rafraîchissement réussi. Voir [le rapport de réconciliation](POWERBI_FINAL_RECONCILIATION.md) pour les valeurs par pli et globales, les seuils et la cause séparée de l'avertissement d'actualisation.

La revue des licences directes est documentée dans [dependency_licenses.md](dependency_licenses.md). Les avis natifs/transitifs restent à inclure dans un SBOM/NOTICE avant distribution empaquetée.

## Commandes proposées après revue et autorisation

Ces commandes sont à exécuter par le propriétaire après validation de la liste. Elles n'ont pas été exécutées :

```powershell
git status --short --branch
git diff --check
git diff
# Ajouter seulement les chemins revus un à un, par exemple :
git add README.md .gitignore .env.example docs/FINAL_HANDOFF_UCI.md docs/RELEASE_PREPARATION.md docs/uci_web_demo.md
# Vérifier ce qui est exactement indexé et rechercher des secrets/données :
git diff --cached --stat
git diff --cached --name-status
git diff --cached
# Après accord explicite seulement :
git commit -m "Prepare UCI Taiwan project handoff"
git push -u origin feature/uci-taiwan-validation
```

Ne créer aucun tag ou dépôt public avant l'accord de l'encadrant sur le périmètre UCI, l'attribution, les licences, le modèle expérimental et les données pouvant être redistribuées.
