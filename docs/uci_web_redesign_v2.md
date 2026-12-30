# Refonte métier UCI — version 2

## Périmètre

La refonte porte sur le parcours web UCI uniquement. Elle conserve le parcours synthétique, le dataset UCI, le modèle Random Forest candidat, ses variables et son seuil, les API de scoring et les écritures d’analyses existantes. Aucun modèle n’a été réentraîné et aucune donnée source n’a été modifiée. Power BI n’a pas été modifié.

Les fichiers frontend/backend modifiés ont été copiés avant modification dans `reports/ui_redesign_backup_20261215/`. Les copies frontend (`index.html`, `styles.css`, `app.js`) et backend (`uci_api.py`, `app.py`) ont été comparées aux sources par SHA-256 au moment de la sauvegarde. `app.py` est sauvegardé, mais n’a pas été modifié.

## Nouvelle navigation

- **Pilotage** : Tableau de bord, Analyse du portefeuille.
- **Gestion clients** : Portefeuille clients ; la fiche client 360° s’ouvre depuis une ligne du portefeuille.
- **Gestion du risque** : Évaluation du risque, Facteurs de vigilance, Historique des évaluations.
- **Reporting** : Rapports et indicateurs, avec accès au projet Power BI local.
- **Espace secondaire** : Supervision & gouvernance, Aide et informations.

La mention « Analyste risque » est une identité d’espace de travail de démonstration ; elle ne représente pas une authentification. L’application reste présentée comme un démonstrateur académique.

## Contenu et précautions

- Le tableau de bord présente les 30 000 clients, les 6 636 défauts observés, le taux calculé à partir des données, les clients sans défaut observé et la limite moyenne en TWD.
- Les montants moyens facturés/remboursés sont tracés sur les six périodes déclarées. Aucun historique mensuel de défaut n’est construit.
- Les regroupements de portefeuille sont descriptifs. Les effectifs sont affichés avec les taux pour contextualiser les segments.
- Les codes documentés d’éducation, situation matrimoniale, sexe et statut sont traduits. Les codes observés sans définition suffisante restent signalés comme non documentés ; aucune identité ou donnée personnelle absente du jeu n’est créée.
- La fiche client présente l’historique source des six périodes, sans exposer les 67 variables modèle.
- Le nouveau profil est guidé en quatre étapes avant le résultat, avec validation de champs et calcul des variables dérivées côté service existant.
- Le score est affiché comme probabilité brute non calibrée. Le seuil 0,23738 est conservé et qualifié d’expérimental. Les explications SHAP ne sont pas causales.
- Les métriques, plis OOF, comparaisons de calibration et détails techniques sont dans Supervision & gouvernance. Le holdout antérieurement consulté n’est pas qualifié de test indépendant.
- Aucun accès Power BI Service n’est simulé ; le rapport est identifié comme un projet Power BI Desktop local.

## Backend additif

`src/web/uci_api.py` ajoute à la réponse de `/api/uci/dashboard` des agrégats calculés depuis `uci_taiwan.clients`, `uci_taiwan.outcomes` et `uci_taiwan.monthly_history` : tranches d’âge avec taux et effectifs, intervalles de limites de crédit avec effectifs, et fréquences des statuts de paiement. Les agrégats n’altèrent aucune table.

Le processus Python déjà ouvert conserve l’ancien module en mémoire. **Après avoir copié les fichiers, il faut redémarrer le serveur applicatif pour rendre ces trois agrégats visibles** : arrêter le processus qui sert le port 8000, puis exécuter depuis la racine du dépôt :

```powershell
.venv\Scripts\python.exe -m src.web.app
```

L’interface statique peut être rafraîchie sans redémarrage, mais les nouvelles séries d’âge, de limites et de statuts resteront indisponibles tant que le processus serveur n’aura pas rechargé `src.web.uci_api`.

## Vérifications effectuées

- Inspection réelle dans Edge des pages Tableau de bord, Analyse du portefeuille, Portefeuille clients, Fiche client 360°, Évaluation du risque, Facteurs de vigilance, Historique, Rapports, Supervision & gouvernance et Aide.
- Le tableau de bord a affiché 30 000 clients, 6 636 défauts, 22,12 % et 167 484 TWD de limite moyenne.
- Le profil client 1 a affiché ses six périodes et les valeurs sources.
- Deux évaluations authentiques du client 1 ont été déclenchées via le parcours applicatif pendant cette séance. Elles utilisent les valeurs réelles du profil et sont enregistrées par le service existant ; elles ne sont ni OOF ni fictives. Les enregistrements préexistants ont été conservés.
- L’interface a présenté le résultat brut à 71,54 %, avec le seuil candidat inchangé à 0,23738, et les contributions SHAP individuelles.
- Les tests unitaires spécifiques au redesign passent : `2 passed`.
- `node --check web/uci/app.js` et `python -m py_compile src/web/uci_api.py` passent.
- La suite complète a été exécutée dans l’environnement de travail : 65 passés, 6 ignorés, 2 échecs de connexion PostgreSQL (`ConnectionTimeout`) sur les tests UCI dépendants de la base. Dans Edge, le processus applicatif de l’utilisateur a effectivement servi les données PostgreSQL. Cette différence d’accès entre environnements empêche de confirmer ici les nouvelles requêtes SQL directement depuis pytest.
- Le serveur déjà ouvert n’a pas été arrêté. Les nouvelles requêtes SQL de segments n’ont donc pas encore été exécutées par un processus Python rechargé.

## Captures réelles

Les captures PNG générées depuis la fenêtre Edge sont dans `docs/screenshots/redesign_v2/` : `dashboard.png`, `portfolio.png`, `clients.png`, `client_profile.png`, `risk_evaluation.png`, `scoring_form.png`, `scoring_result.png`, `risk_factors.png`, `history.png`, `history_detail.png`, `reporting.png`, `governance.png`, `help.png`.

Les captures ont été prises avec le processus applicatif qui était déjà ouvert. Les panneaux fondés sur les trois nouveaux champs d’agrégation peuvent donc être vides sur `dashboard.png` et `portfolio.png` ; refaire ces deux captures après le redémarrage sera nécessaire pour illustrer les segments complétés.

## Fichiers de cette refonte

- `web/uci/index.html`
- `web/uci/styles.css`
- `web/uci/app.js`
- `src/web/uci_api.py`
- `tests/test_uci_redesign.py`
- `docs/uci_web_redesign_v2.md`
- `docs/screenshots/redesign_v2/*.png`
- Sauvegarde préalable : `reports/ui_redesign_backup_20261215/`

