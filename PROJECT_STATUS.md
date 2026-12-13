# État final — Smart Banking Analytics

État de clôture au 12 décembre 2026. Les contrôles techniques et manuels sont distingués : les résultats de tests et l’actualisation Power BI ci-dessous ont été communiqués par l’utilisateur.

| Domaine | État | Résultat / limite |
|---|---|---|
| Semaines 1–2 — cadrage, dictionnaire, EDA, qualité | ✅ Terminé | Neuf tables synthétiques; dictionnaire de 102 variables; ratio des engagements vérifié sur 50 000 profils; provenance publique/académique non établie. |
| Semaine 3 — ETL et PostgreSQL | ✅ Terminé et vérifié | PostgreSQL 18.4 sur le port 5433; 50 000 clients et demandes, 15 492 prédictions, 14 vues `bi`; migration web déjà appliquée et aucune réimport effectuée à la clôture. |
| Semaine 4 — modèles de référence | ✅ Terminé | Logistic Regression, Random Forest et XGBoost enregistrés; protocole temporel et rapports conservés. |
| Semaine 5 — optimisation et XAI | ✅ Terminé | Recherche temporelle, calibration, sélection expérimentale Logistic Regression Sigmoid au seuil 0,225, SHAP et analyse d’erreurs documentés. Aucun réentraînement pendant la clôture. |
| Semaine 6 — Power BI | ✅ Actualisation manuelle confirmée par l’utilisateur | Le PBIP contient six pages et 53 visualisations; ses sources SQL ont été contrôlées. Power BI Desktop a été actualisé manuellement par l’utilisateur. L’assistant n’a pas inspecté visuellement les visuels après actualisation. |
| Semaine 7 — application web | ✅ Terminé dans le périmètre PFA | Recherche, scoring, calculs financiers, SHAP, simulation, fiche imprimable et persistance PostgreSQL opérationnels pour le dataset synthétique. |
| Tests | ✅ Suite complète réussie (résultat utilisateur) | 43 passed, 3 warnings, 20,15 s; les deux tests bloqués précédemment ont passé en 7,80 s. |

## Fonctionnalités finales

- Recherche de clients synthétiques et préremplissage d’une demande.
- Inférence par les trois pipelines semaine 5, avec probabilité de défaut distincte d’une garantie de remboursement.
- Explication SHAP individuelle du modèle final et importance globale issue des artefacts existants.
- Indicateurs financiers et simulation what-if recalculant les modèles.
- Fiche d’analyse imprimable via le navigateur.
- Historique JSONB durable dans `public.web_analysis_history`; une analyse et une simulation ont été relues en SQL et retrouvées après redémarrage.
- Rapport Power BI actualisé manuellement par l’utilisateur; contrôle visuel indépendant par l’assistant non effectué.

## Limites restantes

Le dataset est entièrement synthétique et sa provenance, sa méthode de génération ainsi que sa représentativité ne sont pas démontrées. Le test temporel final a déjà été consulté lors de la semaine 4; ce n’est pas une validation externe indépendante. Les décisions et seuils restent expérimentaux et nécessitent une revue humaine. L’application n’a pas d’authentification multi-utilisateur et ne doit pas être exposée au réseau ni recevoir des données bancaires réelles.

## Avancement et Git

La clôture technique du périmètre PFA est déclarée achevée sous les limites ci-dessus. Git reste sur `main`, commit de base `8fb877f`; les changements locaux ne sont pas commités. Aucun push n’a été effectué. Les sauvegardes d’audit, `.env`, environnements et caches ne sont pas à ajouter à Git.
