# Bilan de finalisation technique — 20 décembre 2026

## Portée et intégrité

La vérification a conservé RF-B comme référence expérimentale UCI et les parcours synthétique et UCI. Aucun entraînement n'a été lancé. Aucun dataset, artefact de modèle, cible ou historique métier n'a été modifié. Aucun commit, push ni migration SQL n'a été effectué. Pour les essais HTTP de scoring, les fonctions de persistance ont été neutralisées uniquement dans le processus de test.

## PostgreSQL

Le premier contrôle depuis le bac à sable ne pouvait pas interroger le gestionnaire de services Windows. Le diagnostic autorisé en accès local a ensuite confirmé que le service `postgresql-x64-18` est actif, que PostgreSQL 18.4 accepte les connexions sur `127.0.0.1:5432` et que le port 5433 ne répond pas. La base `smart_banking_db` est joignable. `.env` et `.env.example` utilisent déjà 5432. Il s'agissait donc d'une restriction de l'environnement d'exécution lors du premier contrôle, et d'une ancienne documentation incohérente, pas d'une panne PostgreSQL. Le README a été corrigé pour utiliser le port vérifié.

Inventaire en lecture seule :

| Schéma | Objets vérifiés | Volumes observés |
|---|---:|---|
| `public` | 14 tables de base | 50 000 clients, 50 000 demandes, 15 492 prédictions; 4 analyses dans `app_analyses` et 2 dans `web_analysis_history` |
| `bi` | 14 vues | Toutes les vues interrogées contiennent des lignes; notamment 600 000 remboursements, 300 000 périodes bureau, 82 500 historiques de crédit, 60 explications et 15 492 prédictions |
| `uci_taiwan` | 9 tables de base, 18 vues | 30 000 clients, 72 000 lignes de prédictions OOF; toutes les 18 vues contiennent des lignes |

Les volumes de tables et de vues décrivent des grains analytiques différents. Ils ne doivent pas être additionnés comme s'il s'agissait de clients distincts. Le détail des vues est vérifiable par `SELECT COUNT(*)` dans PostgreSQL. La connexion et les données ont été contrôlées sans écriture.

## Modèles, scoring et erreurs d'affichage corrigées

Le manifeste UCI et son empreinte SHA-256 sont contrôlés au chargement par `src/ml/uci_taiwan_service.py`. L'artefact actuellement référencé est RF-B brut, avec probabilités non calibrées et statut expérimental non activé. Le nom technique historique `uci-rf-b-calibrated-candidate` était trompeur, même si le manifeste indique `selected_method: raw` et `probability_calibrated: false`. Pour préserver les clés de l'historique PostgreSQL, cette clé persistée n'a pas été changée. L'API fournit maintenant `model_display_name`, `candidate_status` et `calibration_method`, et l'interface utilise ces libellés explicites. Les éléments de performance classent RF-B brut avant les autres variantes et choisissent sa matrice de confusion par clé exacte. Ces corrections sont dans `src/ml/uci_taiwan_service.py` et `web/uci/app.js`.

Le scoring synthétique utilise les modèles déjà empaquetés dans `models/week5/`. Le scoring UCI se sert du candidat RF-B enregistré et expose SHAP local. Les appels vérifiés n'activent aucun modèle et ne modifient pas les artefacts. Une analyse SHAP explique les contributions du modèle, pas des causes ni une décision de crédit.

Les résultats expérimentaux consolidés restent dans leurs dossiers de provenance :

- Semaine 8 : `reports/week8/uci_taiwan/rf_b_calibration/`. Les scores OOF bruts concaténés donnent ROC-AUC 0,78267356 et Average Precision 0,55458347. Au seuil descriptif soumis à FPR ≤ 20 %, Recall 0,62611, Precision 0,47690, F1 0,54141, F2 0,58924, FPR 0,19507 et matrice `[[15045, 3646], [1985, 3324]]`.
- Semaine 9 : `reports/week9/uci_taiwan/WEEK9_FINAL_OPTIMIZATION_REPORT.md`. Avec le même protocole groupé imbriqué, RF-B atteint Recall 0,6323, Precision 0,4761, F1 0,5432, FPR 0,1976 et matrice `[[14997, 3694], [1952, 3357]]`. Les gains appariés des candidats incluent zéro dans leurs intervalles à 95 %. Des plis externes dépassent parfois la limite FPR, sans ajustement post hoc.
- Semaine 9 étendue : résultats dans `reports/week9/uci_taiwan/extended_optimization/`. Ces résultats exploratoires et leur budget effectivement terminé doivent être lus avec `WEEK9_EXTENDED_OPTIMIZATION_REPORT.md` et `protocol.json`.
- Semaine 10 : `reports/week10/uci_taiwan/targeted_optimization/WEEK10_TARGETED_OPTIMIZATION_REPORT.md`. LightGBM global augmente le Recall moyen à 58,82 % contre 56,73 % pour RF-B, avec une baisse de Precision à 50,58 % contre 53,14 %. Son gain de Recall apparié annoncé est de 2,09 points, IC 95 % [1,45; 2,75], tandis que le gain F1 n'est pas concluant. Les architectures à deux experts diminuent les résultats globaux; LightGBM spécialisé dépasse FPR 20 % sur deux plis sur trois. Aucun candidat n'améliore robustement Precision, Recall et F1 simultanément. RF-B demeure la référence.

Ces protocoles, seuils et agrégations diffèrent entre semaines. Ne comparez pas des chiffres de semaines différentes comme s'ils provenaient d'une même évaluation. L'historique du holdout UCI a déjà été consulté dans les travaux antérieurs; les campagnes sont donc exploratoires et ne constituent pas une validation indépendante. Le holdout n'a pas été réutilisé pour les campagnes semaine 9 et 10 décrites dans leurs protocoles.

## Parcours web et API

Le serveur local `src/web/app.py` expose le parcours synthétique et sert les fichiers `web/`. Le parcours UCI est servi depuis `web/uci/` et l'API de lecture/scoring depuis `src/web/uci_api.py`. Un contrôle HTTP sur serveur éphémère a reçu HTTP 200 pour les ressources, la santé, le tableau de bord, les modèles, options, SHAP global, remboursements, clients et historique synthétiques. Pour UCI, les ressources, l'image ROC, santé, tableau de bord, liste et profil client, scoring d'un client avec SHAP, SHAP global, performances, erreurs et historique ont répondu HTTP 200. Le POST `/api/uci/score` a également produit un score RF-B et des contributions SHAP.

Lors du test, `persist_analysis` a été remplacé en mémoire par une fonction sans écriture. Les historiques consultés proviennent donc de la base existante. Le POST synthétique `/api/analyze` n'a pas été confirmé dans ce contrôle final; il est couvert par la suite pytest, mais une validation fonctionnelle de navigateur reste recommandée. La simulation est également couverte par les tests automatisés. L'inspection visuelle de l'interface n'a pas pu être exécutée, car l'outil d'automatisation du navigateur n'a pas pu initialiser son noyau dans cet environnement.

## Power BI

Les validateurs locaux rapportent pour UCI 8 pages, 36 visuels de données, 4 visuels image, 64 boutons de navigation, 20 tables sémantiques et 3 tables automatiques de dates. Le modèle TMDL contient 23 tables au total. Les 61 expressions DAX du modèle ont été acceptées par le parseur Microsoft, les six relations sont actives et les contrôles TMDL/TOM passent. Le projet synthétique passe le validateur TMDL avec 29 tables, 28 relations et 142 expressions DAX acceptées. Les 14 vues `bi` et 18 vues UCI ont été interrogées et sont non vides.

Cela confirme le modèle et la disponibilité des sources PostgreSQL. Cela ne prouve pas une actualisation complète ni le rendu de chaque visuel dans Power BI Desktop. Le rapport `docs/POWERBI_FINAL_RECONCILIATION.md` relate l'erreur historique de référence cyclique `SHAP Global`, la correction locale vers la table source et l'absence de rafraîchissement concluant après rechargement des fichiers externes. Une actualisation Desktop et une inspection visuelle restent obligatoires avant de présenter les captures comme définitives.

## Tests et contrôles exécutés

- Suite complète pytest après les changements d'étiquetage : 73 tests réussis, 7 avertissements, 46,18 secondes.
- HTTP local : 25 routes GET/POST contrôlées, réponses 200, incluant le scoring UCI et SHAP. Les écritures étaient neutralisées en mémoire.
- Comptage de toutes les lignes des 14 vues synthétiques et 18 vues UCI : réussite, aucune vue vide.
- `dashboard/scripts/validate_uci_powerbi.py` : réussite, 8 pages et 36 visuels de données.
- Validateurs TMDL/TOM synthétiques : réussite, 29 tables, 28 relations et 142 expressions DAX acceptées.
- Les avertissements pytest antérieurs concernent la dépréciation du moteur `xlrd` par pandas et une dépréciation SHAP. Ils ne sont pas des échecs.

La suite complète ci-dessus a bien été exécutée après les assertions ajoutées à `tests/test_uci_web_api.py`. Le navigateur et Power BI Desktop restent à inspecter manuellement.

## Travail manuel restant avant la soutenance

1. Depuis la session Windows de l'utilisateur, lancer `.\.venv\Scripts\python.exe -m pytest -q` et conserver la sortie datée.
2. Ouvrir `dashboard/Smart_Banking_Analytics_UCI_Project/Smart_Banking_Analytics_UCI.pbip` dans Power BI Desktop, recharger les modifications externes si demandé, puis actualiser. Vérifier qu'aucune erreur de source ne persiste, en particulier pour SHAP Global.
3. Vérifier les huit pages UCI et les pages du rapport synthétique, les filtres, les cartes, les interactions et les valeurs après actualisation. Capturer seulement les pages visibles et chargées.
4. Lancer l'application web dans un navigateur ordinaire et parcourir les deux parcours. Vérifier visuellement la cohérence des libellés, le scoring, l'explication, la simulation et l'ouverture des détails de l'historique. Confirmer que les nouvelles évaluations de démonstration sont identifiées comme expérimentales.
5. Avant soutenance, conserver des captures datées et noter la version des PBIP et l'heure d'actualisation. Ne pas présenter RF-B comme activé en production, calibré ou validé indépendamment.

## Fichiers concernés par cette clôture

- `README.md` : port PostgreSQL et statut de clôture rectifiés.
- `src/ml/uci_taiwan_service.py` : libellé descriptif du candidat dans la réponse de scoring, clé historique inchangée.
- `web/uci/app.js` : présentation exacte du statut, ordre des modèles et matrice RF-B brute.
- `tests/test_uci_web_api.py` : assertions sur le statut et la probabilité non calibrée.
- Les artefacts expérimentaux, datasets, modèles actifs, bases de données et projets Power BI n'ont pas été entraînés, remplacés ou actualisés par ce contrôle.
