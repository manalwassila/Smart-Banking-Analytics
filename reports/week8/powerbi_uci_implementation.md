# Implémentation Power BI UCI — Semaine 8

Date : 15 décembre 2026

## Résultat

Un projet PBIP UCI séparé a été créé sous `dashboard/Smart_Banking_Analytics_UCI_Project/`. Le projet synthétique historique n'a pas été édité dans le cadre de ce travail. Le PBIP UCI s'ouvre dans Power BI Desktop après correction des fichiers PBIP/PBIR requis et présente huit onglets de page ainsi que les visuels liés aux données. Le schéma de données et les expressions DAX passent les validateurs Microsoft locaux.

L'actualisation Desktop a atteint le connecteur PostgreSQL local et a demandé des identifiants pour `127.0.0.1:5432`, base `smart_banking_db`. Aucun identifiant n'a été saisi. Les cartes et graphiques restent donc non renseignés dans Desktop; les chiffres SQL ci-dessous ne doivent pas être interprétés comme une validation visuelle après actualisation. Aucune capture d'écran avec des données actualisées n'a été conservée.

## Architecture générée

- 18 sources Power Query/Power BI dans `uci_taiwan`, exclusivement à partir de tables et vues UCI existantes.
- 20 tables sémantiques, dont `Client Profile` (grain client), `Monthly History` (grain client-période), `OOF Predictions` (grain client-variante), les métriques, SHAP et les agrégats analytiques.
- 4 relations actives unidirectionnelles : historique → client, OOF → client, OOF → registre de modèles et métriques → registre. Les tables de faits ne sont pas reliées entre elles.
- 31 mesures DAX : volumes/taux du portefeuille, limites et flux financiers, retards, TP/TN/FP/FN, Accuracy, Precision, Recall, F1, F2, FPR, Specificity, ROC-AUC, Average Precision, Brier, Log Loss, seuil et contrôles de qualité.
- 8 pages × 5 visuels = 40 visuels, slicers compris. La navigation utilise les onglets natifs du rapport; pas de navigation latérale ni de drill-through individuel SHAP.
- Thème personnalisé UCI avec la palette bleu nuit, bleu royal, cyan, vert, blanc et gris clair demandée. Aucun montant n'est étiqueté en MAD.

Pages : Executive Banking Overview; Customer Analytics; Financial Analytics; Payment Behavior Analytics; Credit Risk Analytics; Machine Learning Performance; Explainable AI and Error Analysis; Data Quality and Governance.

## Vérifications de données et métriques enregistrées

Le générateur a interrogé PostgreSQL en lecture et confirmé : 30 000 clients, 6 636 défauts observés (22,12 %), 180 000 lignes mensuelles et 72 000 prédictions OOF (24 000 par méthode). Les résumés des trois variantes sont les valeurs réellement présentes dans les résultats enregistrés :

| Variante | ROC-AUC | Average Precision | Brier | Log Loss | Seuil médian interne |
|---|---:|---:|---:|---:|---:|
| RF brut | 0,78267 | 0,55458 | 0,13395 | 0,42737 | 0,22678 |
| RF sigmoid | 0,78278 | 0,55312 | 0,13395 | 0,42747 | 0,23788 |
| RF isotonic | 0,77932 | 0,54573 | 0,13492 | 0,44615 | 0,24000 |

Les mesures de confusion utilisent les seuils internes par pli enregistrés avec les prédictions brutes; les résumés du tableau utilisent la synthèse OOF et son seuil médian interne. Cette différence de base de seuil est exposée dans le modèle et le guide. Ces résultats sont issus de validation imbriquée groupée OOF, pas d'une validation externe indépendante. Aucun modèle actif n'a été remplacé.

## Tests et validation technique

- `python dashboard/scripts/validate_uci_powerbi.py` : structure PBIP/PBIR OK (8 pages, 40 visuels, 31 mesures); sérialiseur Microsoft TMDL OK (20 tables, 4 relations); validation TOM colonnes OK (176 colonnes); relations actives et unidirectionnelles OK; parseur DAX Microsoft OK (31 expressions).
- `.venv\Scripts\python.exe -m pytest -q` : **63 passed**, 7 avertissements de dépendances (xlrd et API de couleurs SHAP); aucun échec.
- L'assertion historique d'intégration `metrics=3` a été corrigée : la base contient 12 lignes attendues, soit 3 méthodes × (3 plis + 1 résumé OOF). Les 3 résumés `nested_grouped_oof` restent contrôlés séparément.
- Power BI Desktop : ouverture et inspection visuelle des pages confirmées. Le rafraîchissement réel reste bloqué par l'authentification du connecteur PostgreSQL; les filtres et totaux ne sont pas certifiés visuellement avec les données chargées.

## Fichiers associés

- Projet : `dashboard/Smart_Banking_Analytics_UCI_Project/Smart_Banking_Analytics_UCI.pbip`.
- Générateur : `dashboard/scripts/build_uci_powerbi.py`.
- Validateur : `dashboard/scripts/validate_uci_powerbi.py`.
- Guide d'ouverture, mesures, grains, pages et limites : `dashboard/guide/uci_powerbi_guide.md`.
- Vue/DDL BI additive : `database/uci_taiwan_bi.sql`.
- Tests : `tests/test_uci_powerbi_project.py`, assertion de volumes dans `tests/test_uci_postgres_integration.py`.

## Étapes manuelles restantes

Dans Power BI Desktop, choisir **Actualiser**, fournir les identifiants PostgreSQL existants au niveau de la source `127.0.0.1:5432`, puis vérifier les KPI et interactions des huit pages. Produire des captures après ce rafraîchissement. Pour publication Power BI Service, configurer une passerelle PostgreSQL et les identifiants hors du fichier PBIP. La navigation latérale et le drill-through SHAP individuel restent des améliorations de présentation non implémentées.

Pas d'entraînement, de modification de modèle actif, de modification frontend, de changement du PBIP synthétique, de commit ni de push.
