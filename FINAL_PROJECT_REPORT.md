# Rapport final — Smart Banking Analytics

**Projet de Fin d’Année (PFA)**  
**Intitulé :** Analyse et prédiction expérimentale du risque de crédit  
**État de clôture :** 12 décembre 2026

> Ce rapport s’appuie sur les artefacts du dépôt, les validations locales réalisées pendant le développement et les résultats finaux communiqués par l’utilisateur. L’actualisation Power BI ci-dessous a été réalisée manuellement par l’utilisateur; l’assistant n’a pas inspecté visuellement les pages après cette actualisation.

## 1. Présentation du projet

Smart Banking Analytics est un prototype académique d’analyse du risque de défaut de remboursement. Il réunit un jeu de données synthétique marocain, des traitements Data Science, trois pipelines de classification, une couche PostgreSQL/BI, un rapport Power BI PBIP et une application web locale d’aide à la décision.

La cible `TARGET` décrit un défaut dans le scénario synthétique : `1` signifie défaut observé et `0` absence de défaut observé. Il ne s’agit ni d’une décision bancaire ni d’une preuve de performance sur des emprunteurs réels. La provenance publique ou académique, la méthode de génération et la représentativité du dataset ne sont pas établies dans le dépôt.

## 2. Architecture finale

```text
Neuf CSV synthétiques (data/raw/)
  ├─ audit_data.py et notebooks → qualité, EDA, dictionnaire, tables préparées
  ├─ import_to_postgres.py → PostgreSQL public (9 tables sources)
  │    └─ dashboard/sql/bi_analytics.sql → 14 vues du schéma bi
  └─ train_model.py / train_week5.py → pipelines ML semaine 4/5
       └─ artefacts Joblib + métriques + SHAP sous models/ et reports/

Power BI Desktop ← PBIP/PBIR/TMDL ← vues bi PostgreSQL
  6 pages / 53 visualisations; actualisation effectuée manuellement par l’utilisateur

Navigateur local → web/index.html, app.js, styles.css
  ↕ HTTP loopback 127.0.0.1:8000
  src/web/app.py → scoring 3 modèles + finance + SHAP + simulation
      └─ src/web/storage.py → public.web_analysis_history (JSONB)
```

Le modèle de scoring emploie 12 variables définies explicitement dans la configuration semaine 5. Les identifiants, `TARGET`, `TARGET_LABEL`, les événements postérieurs à l’octroi et les variables exclues de l’allowlist ne sont pas utilisés par le service de prédiction. Les transformations apprises sont conservées dans les pipelines sauvegardés.

## 3. Technologies utilisées

- Python 3.11, pandas, NumPy, scikit-learn, XGBoost, SHAP, Joblib.
- PostgreSQL 18.4, SQL, SQLAlchemy, psycopg 3.
- Power BI Desktop : PBIP, PBIR, TMDL, DAX et Power Query M.
- Application web : HTML, CSS, JavaScript natif et serveur HTTP Python standard.
- pytest pour les validations automatisées.

Aucune nouvelle technologie n’a été introduite pour cette clôture.

## 4. Fonctionnalités réalisées

- Contrôle des neuf tables de données, des clés et des relations; génération d’un dictionnaire documentant 102 variables.
- EDA et préparation reproductible; détection des valeurs manquantes, doublons, valeurs extrêmes et incohérences sans suppression automatique des valeurs extrêmes.
- Import append-only des CSV dans PostgreSQL réalisé antérieurement; schémas et vues analytiques conservés.
- Logistic Regression, Random Forest et XGBoost entraînés, optimisés/calibrés et sauvegardés; modèle final expérimental Logistic Regression calibrée Sigmoid, seuil 0,225.
- Explications globales et locales SHAP, analyse des erreurs et rapport d’évaluation semaine 5.
- Rapport Power BI avec six pages et 53 visualisations. L’utilisateur confirme l’actualisation manuelle; aucune inspection visuelle indépendante des visuels après actualisation n’est revendiquée ici.
- Application web avec recherche client, analyse, comparaison des trois modèles, calculs de capacité, explication SHAP, scénario what-if, fiche imprimable et historique PostgreSQL.
- Correction documentaire et analytique de `HOUSEHOLD_EXPENSE_RATIO` : le champ correspond à `round(TOTAL_MONTHLY_COMMITMENTS_MAD / HOUSEHOLD_MONTHLY_INCOME_MAD, 4)`. L’identité a été vérifiée sur 50 000 profils. Le ratio n’est pas une feature des modèles finaux; aucun réentraînement n’a été nécessaire.

## 5. Résultats Machine Learning réels

### Validation semaine 5 — modèles optimisés

Les métriques suivantes viennent de `reports/week5/model_selection_validation.csv`. Les seuils ont été déterminés sur validation; le jeu de test n’a pas servi à sélectionner les hyperparamètres ou seuils.

| Modèle | Seuil | Accuracy | Precision défaut | Recall défaut | F1 | F2 | ROC-AUC | PR-AUC | Brier | Matrice [[TN,FP],[FN,TP]] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression + Sigmoid | 0,225 | 0,7496 | 0,3796 | 0,5068 | 0,4341 | 0,4749 | 0,6934 | 0,3771 | 0,1388 | [[3573,858],[511,525]] |
| XGBoost + Sigmoid | 0,205 | 0,7483 | 0,3777 | 0,5068 | 0,4328 | 0,4743 | 0,6988 | 0,3842 | 0,1379 | [[3566,865],[511,525]] |
| Random Forest + Sigmoid | 0,195 | 0,7470 | 0,3749 | 0,5019 | 0,4292 | 0,4701 | 0,6959 | 0,3828 | 0,1382 | [[3564,867],[516,520]] |

La Logistic Regression a été retenue dans les artefacts finaux avec le critère F2, sa stabilité et son interprétabilité. XGBoost présente un ROC-AUC et un PR-AUC légèrement supérieurs en validation; la régression logistique ne domine donc pas toutes les métriques. L’overfitting mesuré par l’écart F2 train/validation est plus marqué pour Random Forest (0,1879) et XGBoost (0,0728) que pour Logistic Regression (0,0169).

### Test final du modèle sélectionné

Résultats issus de `reports/week5/final_test_metrics.csv` : Accuracy **0,7506**, précision défaut **0,3809**, rappel défaut **0,5207**, F1 **0,4400**, F2 **0,4851**, ROC-AUC **0,7033**, PR-AUC **0,3675**, Brier **0,1380**, log-loss **0,4400**. Matrice de confusion `[[TN, FP], [FN, TP]]` : **[[6543, 1596], [904, 982]]**.

Ce test a déjà été consulté pendant la semaine 4. Il ne s’agit donc pas d’une validation externe indépendante. La population source reste synthétique.

### Calibration et SHAP

Les artefacts semaine 5 retiennent le calibrateur Sigmoid pour les trois modèles sur la base du Brier Score de validation : LR 0,1388, RF 0,1382, XGBoost 0,1379. Le seuil final de Logistic Regression est 0,225, sélectionné sur validation sous un plafond expérimental de 20 % de faux positifs; ce seuil n’est pas une règle métier ou bancaire validée.

Selon `reports/week5/shap_summary.json`, les cinq plus fortes importances globales moyennes rapportées sont : `CREDIT_TYPE` (0,0727), revenu mensuel (0,0305), dette existante (0,0250), montant demandé (0,0197) et durée (0,0186). Ces contributions sont approximatives et associatives; elles ne démontrent pas de causalité.

## 6. Intégration PostgreSQL

PostgreSQL 18.4 répond sur `127.0.0.1:5433` à la base `smart_banking_db`. Les comptes de la couche BI contrôlés sont 50 000 clients et demandes, 15 492 prédictions, 60 explications et 14 vues SQL dans `bi`. La base comptait initialement 13 tables publiques; la migration additive appliquée antérieurement par l’utilisateur a ajouté `public.web_analysis_history` comme table supplémentaire.

L’API `/api/health` indique que les modèles sont chargés et que le stockage PostgreSQL est disponible; `/api/history` lit l’historique. Une analyse et une simulation du client synthétique 100001 ont été insérées, lues en SQL puis retrouvées après redémarrage de l’application. Aucune migration ni réimport n’a été rejoué pendant la clôture. Le `.env` local contient la configuration et reste ignoré par Git; aucun identifiant ou mot de passe n’est inclus dans ce rapport.

## 7. Intégration Power BI

Le PBIP est situé sous `dashboard/Smart_Banking_Analytics_Project/`. Le modèle référence PostgreSQL sur `127.0.0.1:5433`, base `smart_banking_db`, et les vues du schéma `bi`. Les six pages portent les titres : Vue globale bancaire, Analyse des clients, Risque de crédit, Performance Machine Learning, Explainable AI SHAP et Analyse des remboursements. Le projet comporte 53 visualisations; les contrôles structurels PBIP/TMDL/PBIR et les références ont été couverts par les tests du dépôt.

L’utilisateur confirme avoir actualisé manuellement le rapport dans Power BI Desktop. Cette actualisation est consignée comme vérification manuelle. L’assistant n’a pas ouvert le rapport ni vérifié visuellement le contenu, le chargement de chaque graphique ou le comportement de chaque filtre après actualisation.

## 8. Tests et validation

Résultat final communiqué par l’utilisateur : **43 passed, 3 warnings in 20.15s**. Les deux tests précédemment bloqués par manque d’espace ont réussi : **2 passed in 7.80s**. Les trois avertissements proviennent de dépréciations SHAP/Matplotlib et ne constituent pas des échecs.

Les tests couvrent entre autres les pipelines et artefacts, prédictions et probabilités, SHAP, validation des entrées, calculs financiers, cohérence métrique, historique, contrat des vues BI et structures du PBIP. L’actualisation Power BI reste une opération manuelle confirmée par l’utilisateur, distincte de la suite pytest.

## 9. Scénario de démonstration pour la soutenance

### Démarrage

1. Vérifier que PostgreSQL est démarré sur le port 5433. Le `.env` existant est local et ne doit pas être copié dans un rapport ou partagé.
2. Depuis PowerShell, à la racine du dépôt, lancer :

```powershell
.\.venv\Scripts\python.exe -m src.web.app
```

3. Ouvrir `http://127.0.0.1:8000`. Contrôler `GET /api/health` si nécessaire. Arrêter le serveur avec `Ctrl+C`.

### Parcours client 100001

1. Dans la navigation, ouvrir **Clients**, rechercher `100001` et sélectionner le résultat.
2. Ouvrir **Demande de crédit** et cliquer **Charger** pour préremplir la demande. Le profil synthétique observé est : Automobile, 5 000 MAD, 60 mois; revenu mensuel 532 MAD, revenu additionnel 1 772 MAD, dépenses 0 MAD, autres paiements mensuels 70 MAD, dette déclarée 133 MAD, épargne 1 652 MAD et solde moyen −960 MAD.
3. Laisser le profil source inchangé, fixer le taux annuel hypothétique à 8 % et le plafond DTI de démonstration à 35 %, puis cliquer **Analyser avec les modèles réels**. Dans une analyse réellement enregistrée pendant les tests, les probabilités de défaut étaient LR **27,76 %**, RF **35,49 %**, XGBoost **29,59 %**. Ce sont des résultats de cette exécution sur données synthétiques, pas des valeurs universelles.
4. Afficher **Prédictions ML**, **Calculs financiers** et **IA explicable** : scores, indicateurs et SHAP individuel. Expliquer que les contributions SHAP ne sont pas causales.
5. Dans **Simulation what-if**, modifier le montant à **3 501 MAD**, la durée à **84 mois**, le revenu mensuel à **600 MAD**, les dépenses à **500 MAD** et les paiements mensuels existants à **200 MAD**; conserver le revenu additionnel du profil et utiliser 8 % annuel. Cliquer **Recalculer scénario**. Une exécution enregistrée a renvoyé une proposition `FINANCEMENT_COMPLET_A_ETUDIER`, une mensualité estimée de **54,57 MAD** et les probabilités LR **27,18 %**, RF **25,09 %**, XGBoost **24,32 %**. La revue humaine reste requise.
6. Ouvrir **Rapports**, sélectionner la fiche, puis cliquer **Imprimer / PDF**. Ouvrir ensuite l’historique pour illustrer la persistance PostgreSQL.

### Captures PNG disponibles

Toutes les images ci-dessous sont présentes, décodées comme PNG et mesurent 1536 × 816 pixels :

- Figure 3 — scores : `reports/week7/screenshots/figure_3_scoring.png`
- Figure 3 — SHAP : `reports/week7/screenshots/figure_3_shap.png`
- Figure 3 — indicateurs financiers : `reports/week7/screenshots/figure_3_indicateurs_financiers.png`
- Figure 4 — simulation : `reports/week7/screenshots/figure_4_simulation.png`
- Figure 4 — fiche : `reports/week7/screenshots/figure_4_fiche_synthese.png`

Copies éditoriales et descriptions : `docs/screenshots/`.

## 10. Limites et bilan final

Le produit est un outil de démonstration et d’aide à la décision humaine, pas un système d’octroi. Les scores et bandes sont expérimentaux; les jeux sont synthétiques; la représentativité et les biais dans la population bancaire ne peuvent pas être inférés. Le jeu de test avait déjà été consulté lors de la semaine 4. L’application locale ne dispose pas d’une authentification multi-utilisateur et doit rester sur loopback. La validation visuelle indépendante de Power BI après actualisation n’a pas été réalisée par l’assistant.

Les objectifs de développement des semaines 1 à 7 sont clôturés selon les vérifications locales et manuelles rapportées. Les réserves méthodologiques et de déploiement ci-dessus demeurent à présenter au jury. Le dépôt est sur `main`, avec modifications locales non commitées; aucun commit ni push n’a été effectué.

## Sources locales principales

- Métriques baseline : `reports/model_metrics.csv`.
- Comparaison semaine 5 validation : `reports/week5/model_selection_validation.csv`.
- Test final : `reports/week5/final_test_metrics.csv`.
- Configuration, hyperparamètres et seuil : `reports/week5/week5_config.json`.
- Analyse XAI : `reports/week5/shap_summary.json` et artefacts associés.
- Détails des pages BI : `dashboard/Smart_Banking_Analytics_Project/`.
- Rapport de tests : `TEST_REPORT.md`; état projet : `PROJECT_STATUS.md`; architecture : `ARCHITECTURE.md`.
