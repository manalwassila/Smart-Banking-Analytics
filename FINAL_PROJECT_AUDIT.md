# Audit final — Smart Banking Analytics

**Audit initial : 12 décembre 2026; compléments vérifiés : 12 décembre 2026**  
**Périmètre :** code, données locales, artefacts ML, PBIP/PBIX, tests et configuration accessibles dans le checkout présent. Aucun commit, push, réentraînement, changement de données brutes ou remise à zéro de base n'a été effectué.

## Résumé exécutif

Le dépôt contient une chaîne de données locale, trois familles de modèles de risque sauvegardées, des résultats documentés de semaine 5, un projet Power BI PBIP/PBIX et une application web de démonstration. Les traitements Python des données, les modèles, le scoring web sur les trois artefacts, les explications SHAP, les contrôles du projet PBIP avec les parseurs Microsoft et les tests automatisés fonctionnent dans cet environnement.

PostgreSQL a été validé en local : PostgreSQL 18.4 sur `127.0.0.1:5433`, base accessible, migration additive appliquée antérieurement par l’utilisateur, deux enregistrements d’essai lus en SQL et retrouvés après redémarrage. Le contrôle confirme les 14 vues BI et les volumes ci-dessous. L’utilisateur confirme que Power BI Desktop a été actualisé manuellement; l’assistant n’a pas inspecté visuellement les pages après cette actualisation. Les données restent synthétiques et leur représentativité bancaire n’est pas établie.

## État Git et protection

- Au début de l'audit, `main` était alignée sur `origin/main` au commit `8fb877f` (`Complete credit risk analytics project`, 9 décembre 2026). Les captures préexistantes sous `reports/week7/` étaient non suivies et ont été préservées.
- Historique visible : trois commits principaux seulement (initialisation, baseline temporelle, complétion analytics). Il n'y a pas de marqueurs permettant d'attribuer de manière fiable chaque modification à une « semaine 7 » chronologique.
- Les copies de sauvegarde des fichiers retouchés sont sous `reports/audit_backups/2026-12-12/`.
- Aucun commit ni push n'a été réalisé. Les corrections et documents de cet audit sont des modifications locales non commitées.

## Données et ETL

`data/raw/` contient neuf CSV, soit **1 282 500 lignes** : clients 50 000; profils financiers 50 000; demandes 50 000; historiques de crédit 82 500; remboursements 600 000; observations mensuelles bureau 300 000; actifs 50 000; assurances 50 000; scénarios de décision 50 000.

Contrôles exécutés : validation CSV/DDL sur les neuf tables; clés primaires uniques et non nulles; zéro doublon de ligne détecté; zéro référence client orpheline sur les huit relations contrôlées; préparation semaine 3 dans un dossier temporaire; audit de qualité dans un dossier temporaire. Les données brutes et rapports déjà présents ont été conservés.

Observations importantes de `reports/data_audit.json` :

- `TARGET=1` : 9 438 lignes (18,876 %); `TARGET=0` : 40 562 (81,124 %), soit environ 4,30 exemples majoritaires par exemple minoritaire.
- Les neuf tables présentent zéro cellule manquante sauf `decision_scenarios.PROPOSED_ANNUAL_INTEREST_RATE_PCT`, manquante sur 18 009 lignes. Cette colonne est un scénario descriptif et n'est pas une feature du modèle.
- Trois revenus mensuels sont nuls ou non positifs; le calcul de capacité de l'application demande un revenu positif et doit donc refuser ces cas avec une erreur explicite.
- Le premier audit comparait à tort `HOUSEHOLD_EXPENSE_RATIO` aux seules dépenses (`MONTHLY_EXPENSES_MAD / HOUSEHOLD_MONTHLY_INCOME_MAD`). L'identité vérifiée sur les 50 000 lignes est `round(TOTAL_MONTHLY_COMMITMENTS_MAD / HOUSEHOLD_MONTHLY_INCOME_MAD, 4)`; les engagements totaux égalent `MONTHLY_EXPENSES_MAD + OTHER_MONTHLY_PAYMENTS_MAD`. Les CSV n'ont pas été modifiés. Le contrôle erroné a été remplacé et un test protège cette identité. Le ratio ne figure pas dans les features des artefacts finaux ni dans la configuration d'entraînement/SHAP; aucun réentraînement n'est requis.
- Les seuils IQR déclenchent des signalements uniquement; aucune suppression automatique des extrêmes n'est effectuée. Les revenus, soldes négatifs et ratios extrêmes doivent rester interprétés avec prudence.
- `notebooks/prepare_week3.py` a été exécuté vers `%TEMP%` : base candidate 50 000 × 26, matrice X 50 000 × 22, prévalence de cible 18,88 %. Les 9 tables ont été vérifiées et aucun doublon exact ou FK orpheline n'a été détecté.

Les CSV sont décrits comme synthétiques marocains. Aucun générateur, graine ni source publique/académique n'est traçable dans le dépôt. Ils ne démontrent ni représentativité ni performance bancaire réelle.

## PostgreSQL et couche décisionnelle

- Schéma de référence : `database/schema.sql` (neuf tables sources); `database/week5_ml_schema.sql` (registre modèles, métriques, prédictions et explications); 14 vues prévues/définies dans `dashboard/sql/bi_analytics.sql`.
- La connexion est vérifiée : `.env` présent et ignoré par Git, `DATABASE_URL` configuré vers `127.0.0.1:5433/smart_banking_db` (aucun secret affiché), PostgreSQL 18.4 joignable. `src/bi/validate_bi.py` passe en lecture seule : neuf tables source avec leurs volumes, 50 000 demandes distinctes, 15 492 prédictions distinctes, 60 explications, 13 clés étrangères publiques et 14 vues BI.
- L'utilisateur a appliqué `database/week7_web_history.sql`; la table `public.web_analysis_history` existe. Sans réexécuter la migration, les routes GET `/api/health` et `/api/history` ont été testées, puis un véritable POST d'analyse et un POST de scénario avec le client synthétique 100001 ont été relus en SQL. Deux lignes (une `analysis`, une `scenario`) étaient présentes; après redémarrage du processus web, le health check annonçait PostgreSQL disponible et l'historique retournait encore ces deux résultats. Aucun import ni autre écriture n'a été relancé. La table persiste des valeurs de caractéristiques financières et SHAP : garder l'application liée à loopback et aux seules données synthétiques.
- Le stockage historique existant `ml/` peut contenir les données de semaine 5 décrites dans `docs/week5_results.md`; leur état courant dans une instance de base n'a pas été vérifié ici.

## Machine Learning et XAI

Les pipelines semaine 4 sont conservés dans `models/`; les trois pipelines optimisés et le final dans `models/week5/`. Le service utilise Logistic Regression calibrée Sigmoid comme modèle final, seuil de validation 0,225, et conserve les versions et variables dans l'artefact. Les 12 variables d'entrée sont définies par l'artefact; `TARGET`, `TARGET_LABEL`, l'identifiant et la date ne sont pas acceptés. Les transformations vivent dans les pipelines scikit-learn; le jeu de test final avait déjà été consulté en semaine 4 et n'est pas une validation externe indépendante.

Scores issus de `reports/week5/model_selection_validation.csv` (partition de validation optimisée, seuil fixé sur validation) :

| Modèle | Accuracy | Précision défaut | Recall défaut | F1 | F2 | ROC-AUC | PR-AUC | Brier | Seuil |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression + Sigmoid | 0,7496 | 0,3796 | 0,5068 | 0,4341 | 0,4749 | 0,6934 | 0,3771 | 0,1388 | 0,225 |
| XGBoost + Sigmoid | 0,7483 | 0,3777 | 0,5068 | 0,4328 | 0,4743 | 0,6988 | 0,3842 | 0,1379 | 0,205 |
| Random Forest + Sigmoid | 0,7470 | 0,3749 | 0,5019 | 0,4292 | 0,4701 | 0,6959 | 0,3828 | 0,1382 | 0,195 |

La régression logistique est sélectionnée dans les artefacts comme modèle final de validation selon l'objectif F2 sous contrainte expérimentale de faux positifs. XGBoost a un ROC-AUC/PR-AUC légèrement supérieur sur cette partition; il n'est donc pas correct de dire que la LR gagne sur chaque métrique.

`reports/week5/final_test_metrics.csv` pour le modèle final (test consulté antérieurement) : Accuracy 0,7506; précision défaut 0,3809; rappel défaut 0,5207; F1 0,4400; F2 0,4851; ROC-AUC 0,7033; PR-AUC 0,3675; Brier 0,1380; log-loss 0,4400; matrice au seuil 0,225 : TN=6 543, FP=1 596, FN=904, TP=982. Ces métriques sont rapportées avec la réserve méthodologique précédente.

Les trois prédicteurs optimisés/calibrés sont exécutés par l'API web; le final fournit SHAP local via `PermutationExplainer`, et les imports SHAP globaux viennent des vrais artefacts de semaine 5. SHAP est approximatif et descriptif, pas causal.

## Application web

Architecture actuelle : serveur HTTP standard Python sur loopback, UI HTML/CSS/JavaScript, API JSON (`src/web/app.py`), calculs audités (`src/web/finance.py`), service de prédiction (`src/ml/prediction_service.py`), artefacts Joblib et CSV synthétiques en lecture. Aucun réentraînement ne s'exécute à l'inférence.

Parcours réellement couvert par tests : santé/modèles chargés, recherche d'un client sans cible exposée, analyse via les trois artefacts, accès au rapport de session et à l'historique. Les tests existants couvrent aussi les limites financières, les probabilités et la sortie SHAP. Une simulation réexécute les trois modèles avec les paramètres alternatifs; la proposition financière demeure une aide expérimentale et exige une revue humaine.

La fiche imprimable utilise `window.print()`; aucun PDF signé ou archivage officiel n'est généré. La persistance PostgreSQL dépend de la base et migration mentionnées plus haut. L'application n'a ni authentification, ni contrôle multi-utilisateur, ni chiffrement applicatif; elle doit rester sur `127.0.0.1`, être utilisée uniquement avec ces données synthétiques et ne pas être exposée en réseau.

## Power BI

Le dépôt contient `dashboard/Smart_Banking_Analytics_Project/Smart_Banking_Analytics.pbip`, son modèle sémantique TMDL, le PBIR et `dashboard/Smart_Banking_Analytics.pbix` (préservé, non édité). Vérifications effectuées avec les assemblages présents dans Power BI Desktop : désérialisation TMDL Microsoft réussie (29 tables, 28 relations); validation TOM réussie; colonnes TOM reconnues (187 `DataColumn`, 75 `CalculatedColumn`, 52 `CalculatedTableColumn`); relations actives 23, inactives 5, bidirectionnelles 3, many-to-many 0; parseur DAX Microsoft : 142 expressions valides. La suite PBIR valide six pages, 53 visualisations, les références aux tables/champs et l'absence de chevauchement détecté par le test.

Le contrôle SQL des vues BI réussit. La structure PBIP est couverte par les tests (six pages, 53 visualisations) et les parseurs Microsoft. L’utilisateur a ensuite actualisé le rapport manuellement dans Power BI Desktop. Cette actualisation est rapportée par l’utilisateur; aucune inspection visuelle post-actualisation par l’assistant ni exécution DAX indépendante sur le moteur Desktop n’est revendiquée.

## Corrections de cet audit

1. Le générateur PBIP détecte maintenant les colonnes numériques déclarées dans `DATATABLE` même si le type n'est pas répété dans la section TMDL de la colonne; les champs texte ne sont toujours pas agrégés automatiquement.
2. Le validateur TOM normalise la notation sérialisée `[sourceColumn]` avant de la comparer au nom de colonne; le parseur Microsoft ne rejetait plus à tort ces métadonnées valides.
3. L'application web possède désormais une route d'historique, un stockage PostgreSQL optionnel et une réponse explicite sur la persistance. La migration est additive et l'échec de connexion n'empêche pas l'analyse en mémoire.
4. Le message de la page Rapports et les notifications distinguent désormais l'enregistrement durable du mode mémoire.
5. Ajout de tests de régression pour la projection numérique DATATABLE, le stockage non configuré et un parcours HTTP local.
6. Création de ce dossier, de la documentation technique et copie de cinq captures authentiques déjà prises depuis l'application vers `docs/screenshots/`.

## État final et limites restantes

| Domaine | État de clôture | Réserve |
|---|---|---|
| Tests | 43 réussis, 3 warnings en 20,15 s | Résultat final communiqué par l’utilisateur; deux tests auparavant bloqués ont aussi été confirmés réussis (2 passed in 7.80s). |
| PostgreSQL et historique | Opérationnels | La migration et les données étaient déjà présentes; aucune migration ni aucun import rejoué à la clôture. |
| Power BI | Actualisation manuelle réalisée par l’utilisateur | L’assistant n’a pas inspecté visuellement les graphiques après actualisation. Six pages et 53 visuels restent confirmés structurellement. |
| Dataset | Synthétique | Provenance, méthode de génération et représentativité non établies; discuter l’adéquation au cahier des charges académique. |
| Sécurité | Démonstration locale | Pas d’authentification multi-utilisateur; ne pas exposer sur le réseau ni utiliser de données bancaires réelles. |

Le travail technique du périmètre PFA est clôturé sous ces réserves. Aucun commit ni push n’a été effectué.

## Complément de validation — 12 décembre 2026

- `HOUSEHOLD_EXPENSE_RATIO` : identité empirique confirmée sur 50 000 lignes, dictionnaire, notebook et audit corrigés; CSV bruts et modèles inchangés.
- PostgreSQL : une analyse et un scénario persistés puis retrouvés après redémarrage; aucun réimport ni rejeu de migration.
- Tests finaux : 43 passed, 3 warnings, 20,15 s selon le résultat communiqué par l’utilisateur.
- Power BI : actualisé manuellement par l’utilisateur; pas d’inspection visuelle post-actualisation par l’assistant.
- Captures de démonstration disponibles et validées comme PNG 1536 × 816.

## Démonstration et captures

Captures réelles de la démo disponibles (prises le 9 décembre 2026) :

- [Scoring et comparaison des trois modèles](docs/screenshots/week7_scoring_three_models.png)
- [Importance SHAP globale](docs/screenshots/week7_shap_global_importance.png)
- [Indicateurs financiers](docs/screenshots/week7_financial_indicators.png)
- [Simulation what-if](docs/screenshots/week7_scenario_simulation.png)
- [Fiche imprimable](docs/screenshots/week7_printable_summary.png)

Elles proviennent de l'application locale et sont également disponibles dans `reports/week7/screenshots/`. Le test HTTP automatisé confirme les routes backend; les captures sont de la démonstration préexistante (9 décembre 2026), pas des images de données bancaires réelles.

Voir aussi [le rapport final du projet](FINAL_PROJECT_REPORT.md).
