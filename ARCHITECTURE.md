# Architecture technique

## Vue d'ensemble

```text
CSV synthétiques (data/raw, 9 tables)
  ├─ audit_data.py ───────────────→ reports qualité/EDA
  ├─ prepare_week3.py ────────────→ data/processed (features candidates)
  ├─ import_to_postgres.py ──────→ PostgreSQL public (DDL de référence, append-only)
  │                                  └─ dashboard/sql/bi_analytics.sql → 14 vues bi
  └─ train_model.py / train_week5.py
       ├─ models/*.joblib (baselines)
       ├─ models/week5/*.joblib (modèles optimisés/calibrés)
       └─ reports/{,week5}/ (métriques, évaluations et SHAP)

Power BI Desktop
  └─ dashboard/Smart_Banking_Analytics_Project (.pbip, PBIR, TMDL)
      └─ 6 pages / 53 visuels → vues bi (actualisation effectuée manuellement par l’utilisateur; contrôle visuel indépendant non effectué par l’assistant)

Navigateur local
  └─ web/index.html + app.js + styles.css
       ↕ same-origin HTTP / JSON, loopback 127.0.0.1:8000
     src/web/app.py
       ├─ CSV bruts en lecture seule → recherche / dashboard / remboursements
       ├─ prediction_service.py + pipelines Joblib → score LR/RF/XGBoost
       ├─ PermutationExplainer → SHAP local
       ├─ finance.py → capacité et scénarios d'aide à la décision
       └─ storage.py → historique JSONB optionnel
             └─ public.web_analysis_history (migration additive semaine 7)
```

## Technologies

Python 3.11, pandas, NumPy, scikit-learn, XGBoost, SHAP, Joblib, SQLAlchemy, psycopg 3, PostgreSQL, SQL, Power BI PBIP/PBIR/TMDL/DAX, HTML/CSS/JavaScript natif, pytest. La démo web utilise `http.server` de la bibliothèque standard; elle n'introduit aucun serveur applicatif externe.

## ML et protocole

Les partitions suivent l'ordre de date : 60 % entraînement, 20 % validation, 20 % test final, sans partager la même date entre partitions. Les pipelines embarquent leurs transformations. L'artefact final est Logistic Regression avec calibration Sigmoid, seuil de validation 0,225. Le service web relance les trois pipelines optimisés pour une demande et demande SHAP pour le final; il n'entraîne pas de modèle. `TARGET`, identifiants, dates et événements après décision sont exclus du scoring.

## Stockage

Les CSV sont lus en mémoire et restent non modifiés par l'application. L'importeur DWH est distinct de l'API web et a un mode de validation sans base. L'historique web écrit le résumé calculé et les contributions SHAP en JSONB (UUID, date, type analyse/scénario, client). Le JSON contient des caractéristiques financières persistées. La migration additive a été exécutée par l'utilisateur et PostgreSQL vérifié le 12 décembre 2026 : une analyse et un scénario ont été relus en SQL puis retrouvés via l'API après redémarrage. Ces résultats sont distincts des 15 492 prédictions expérimentales antérieures.

## Limites de sécurité

Le serveur web est fixé à loopback et n'est pas un système bancaire, ne possède pas d'authentification ni d'autorisation multi-utilisateur et ne doit pas être exposé au réseau. Le jeu est synthétique. Aucun secret ne se trouve dans `.env.example`; `.env` est ignoré par Git. La connexion locale vers `127.0.0.1:5433/smart_banking_db` fonctionne (aucun secret divulgué).

## Démarrage

```powershell
.\.venv\Scripts\python.exe -m src.web.app
```

Puis accéder à `http://127.0.0.1:8000`. La suite finale communiquée par l’utilisateur est de 43 tests réussis et 3 warnings. PostgreSQL local du projet vérifié sur `127.0.0.1:5433`; `.env` est configuré et la migration historique déjà exécutée. Pour une autre base uniquement, configurer `.env` et appliquer la migration additive si la table n’existe pas; ne pas rejouer la migration sur la base actuelle.
