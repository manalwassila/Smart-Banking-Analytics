# Refonte UX/UI UCI — Amethyst Luxe

Date de validation : 22 décembre 2026

## Périmètre

La refonte concerne exclusivement l'interface web UCI. Elle remplace la composition antérieure par une page d'accueil avec une bannière éditoriale, une grille Bento à proportions différenciées, des panneaux graphiques contrastés et des formulaires plus lisibles. Les pages portefeuille, clients, profil client, évaluation, facteurs SHAP, historique, reporting, performances du modèle et aide conservent leurs routes et composants fonctionnels.

Palette utilisée : prune `#35143D`, violet `#873EBD`, rose `#C94F94`, lilas `#F4D4E7`, fond `#FFF8FC` et blanc. La typographie associe une serif de système pour les titres à une sans-serif pour les contrôles et données. Des animations légères sont désactivées quand le système demande une réduction des mouvements. La mise en page s'adapte aux vues étroites.

## Discordance serveur / interface

Le contrôle de version côté navigateur compare maintenant le build de l'API et celui inscrit dans le HTML servi. Le serveur dérive les deux de `APP_BUILD`, injecte cette valeur dans `data-ui-build` et conserve les réponses sans cache. Le bandeau reste actif en cas de réelle différence. Il ne s'agit donc pas de masquer le diagnostic.

Build attendu : `amethyst-luxe-2026-12-22`.

## Préservation

Aucun dataset, modèle ML, seuil, route métier, requête de scoring, structure PostgreSQL, rapport Power BI, valeur scientifique ni résultat d'entraînement n'a été modifié. Les figures ROC, précision-rappel et calibration ont été redessinées depuis les prédictions OOF archivées ; leurs métriques ont été comparées au résumé existant. Aucun entraînement ni enregistrement d'évaluation métier n'a été réalisé.

## Sauvegarde et preuves

Sauvegarde avant refonte : `reports/ui_uci_pre_amethyst_luxe_20261222/`.

Captures navigateur : `docs/screenshots/amethyst_luxe_ux_20261222/`. Le dossier comprend les pages principales, des vues détaillées de client et d'historique, les sections de performances/qualité, l'aide et une vue mobile. Les fichiers correspondent à la version servie par le gestionnaire HTTP local du dépôt et ont été contrôlés visuellement. Le dernier essai de capture automatisée a rencontré un délai d'attente de Chromium lors de l'initialisation DevTools ; il n'a pas remplacé les captures précédentes.

## Tests

`tests/test_uci_redesign.py` : 9 tests réussis après la refonte.

`\.venv\\Scripts\\python.exe -m pytest -q` : 80 réussis, 8 ignorés, 7 avertissements, en 78,97 s. Les avertissements concernent `xlrd` déprécié et SHAP PendingDeprecationWarning. Aucun échec.

