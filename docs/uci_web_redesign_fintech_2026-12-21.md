# Interface métier UCI — état après refonte du 21 décembre 2026

## Identité et navigation

La dernière identité visuelle Rose & Amethyst utilise prune `#48234F`, améthyste `#9464C5`, rose poudré `#D88BA7`, lilas `#EBDDF5`, rose nacré `#FCF6FA`, blanc `#FFFFFF`, framboise `#B94D71` et texte prune noire `#32273B`. Les accents bleus ont été retirés. Le menu est clair et réduit à des libellés métier. « Supervision & gouvernance » est remplacé par « Performances du modèle ».

## Performances du modèle

La page priorise les métriques du RF-B de semaine 8, sa matrice OOF lisible et un résumé métier. Les courbes ROC, précision-rappel et calibration, les détails par pli et les erreurs sont repliés dans une section technique. Les explications des courbes sont en français. Les campagnes des semaines 8, 9 et 10 sont documentées dans `docs/uci_campaigns_academic.md` avec les tables de métriques et matrices archivées séparément. Leurs sources sous `reports/week8`, `reports/week9` et `reports/week10` sont préservées. Le détail n’est plus exposé dans l’interface.

RF-B reste un candidat de référence UCI utilisé dans le démonstrateur UCI. Ce n’est pas un modèle de décision bancaire opérationnelle. Les mesures, résultats et seuils enregistrés ne sont pas modifiés.

## Indicateurs de qualité

Les cartes sont alimentées en lecture seule depuis `data/processed/uci_taiwan/quality_report.json`, produit par l’ETL du dataset. Les valeurs affichées incluent 30 000 lignes, 25 colonnes, 67 variables du modèle, 0 cellule manquante, 35 profils identiques hors identifiant et 180 000 lignes client-période. L’équilibre de cible est calculé à partir des comptes du rapport source.

## Diagnostic des routes et du serveur

L’interface appelait `/api/uci/experiments?week=...`, route ajoutée au serveur courant. Un contrôle sur serveur isolé lié à loopback a renvoyé HTTP 200 et les lignes de la campagne. La réponse « Route inconnue » observée sur le port habituel provenait d’un ancien serveur dont le code déjà chargé ne contenait pas cette route. Un processus Python déjà lancé ne recharge pas `src/web/app.py` après modification.

Le serveur courant expose `/api/uci/version` avec le build `uci-premium-2026-12-21`. L’interface affiche maintenant un avertissement si ce point d’accès manque ou annonce une autre version. Au démarrage, `src/web/app.py` signale explicitement un port déjà occupé et accepte `SMART_BANKING_PORT` pour lancer le code courant sur un port alternatif. Exemple PowerShell ` $env:SMART_BANKING_PORT='8001'; .\.venv\Scripts\python.exe -m src.web.app `.

La route historique des campagnes reste disponible pour compatibilité, bien qu’elle ne soit plus appelée par l’interface. Une route en lecture seule `/api/uci/quality` expose les métriques ETL visuelles.

## Préservation et tests

- Aucune donnée, cible, mesure, seuil, modèle ML, base PostgreSQL, rapport Power BI ou parcours synthétique n’a été modifié.
- Aucune campagne ML ni aucun entraînement n’a été lancé.
- Le parcours UCI a été parcouru dans Edge headless, sur un serveur HTTP temporaire en loopback utilisant le `Handler` courant. Les pages du dashboard, portefeuille, clients, détail client, scoring vierge, SHAP, historique, reporting, synthèse modèle, comparaison, qualité, limites, aide et section technique dépliée ont été capturées.
- Suite complète `.venv\Scripts\python.exe -m pytest -q` : **80 réussis, 8 ignorés, 7 avertissements**, aucun échec. Les avertissements sont les dépréciations déjà signalées de `xlrd` et SHAP.
- Le scoring n’a pas été soumis. Le détail SHAP affiché provient d’une analyse préexistante consultée en lecture seule.
- Les captures de cette passe sont dans `docs/screenshots/uci_rose_amethyst_20261222/`. Les anciennes captures sont conservées sous leur ancien dossier.
- La sauvegarde préalable historique de l’interface demeure sous `reports/ui_uci_pre_fintech_redesign_20261221/`.


## Retouche Rose & Amethyst du 22 décembre 2026

Seules les règles CSS de présentation et les couleurs du générateur des figures OOF ont été modifiées. Les graphiques ont été rerendus depuis les mêmes prédictions OOF archivées. Les contrôles ROC-AUC, Average Precision et Brier contre le résumé de semaine 8 ont réussi à la tolérance initiale de 1e-6. Les captures de toutes les pages sont dans `docs/screenshots/uci_rose_amethyst_20261222/`. Aucune fonctionnalité, page, API, donnée ou modèle n’a été modifié dans cette retouche.
