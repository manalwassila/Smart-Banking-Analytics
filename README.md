# Smart Banking Analytics

Prototype pédagogique d'analyse du risque de crédit au Maroc, basé sur des données entièrement synthétiques. Il aide à étudier le risque et ne prend aucune décision de financement réelle.

## État du projet

- `data/raw/` contient les tables synthétiques enrichies (clients, demandes, profils financiers, historique et scénarios illustratifs).
- `notebooks/` contient l'analyse exploratoire et les travaux de préparation.
- `src/ml/train_model.py` entraîne et évalue un premier modèle de risque sur les demandes et profils financiers.
- `models/` reçoit le pipeline entraîné ; `reports/` reçoit ses métriques.
- `database/` contient le schéma PostgreSQL proposé.

Les scénarios dans `decision_scenarios.csv` sont des exemples générés par des règles fictives. `DEMO_RISK_SCORE` n'est pas une probabilité calibrée. Les sorties du modèle sont également exploratoires et ne doivent pas servir à une décision automatique.

## Environnement

Python 3.10 ou supérieur est recommandé.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Entraîner et évaluer

Depuis la racine du dépôt :

```powershell
python src/ml/train_model.py
```

Le script joint `credit_applications.csv` à `financial_profiles.csv` par `SK_ID_CURR`, puis réserve les dates les plus récentes comme jeu de test. Les transformations sont apprises dans le pipeline sur les seules données d'entraînement. L'identifiant, la date brute, `TARGET_LABEL`, les tables de remboursements postérieurs et les scénarios de décision sont exclus des variables.

Résultats générés :

- `models/risk_pipeline.joblib` : pipeline de prétraitement et classifieur ajusté ;
- `reports/model_evaluation.json` : dates de séparation, distribution de la cible et métriques sur le jeu temporel de test.

Les métriques incluent précision, rappel de la classe défaut, F1, ROC-AUC, PR-AUC et matrice de confusion. Une seule séparation temporelle ne remplace pas une validation robuste, une analyse d'équité, une calibration ni une revue métier/juridique.

Options disponibles : `--data-dir`, `--models-dir`, `--reports-dir`, `--test-size` et `--random-state`.

## Données et limites

Consulter [`data/raw/README.md`](data/raw/README.md) pour le dictionnaire, les enrichissements, les règles de prévention des fuites et les limites du dataset. Les montants sont en MAD ; aucune donnée bancaire réelle n'est incluse.
