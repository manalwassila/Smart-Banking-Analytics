# Parcours web UCI Taiwan isolé

> État de validation : voir le [rapport de vérification finale](FINAL_HANDOFF_UCI.md). Après redémarrage manuel du serveur par l'utilisateur, Historique affiche les analyses persistées et le détail d'une analyse s'ouvre. L'exécution complète des tests a été confirmée manuellement par l'utilisateur : 69 réussis, 7 warnings, 37,49 s; elle n'a pas été relancée ici.

## Activation et lancement

Le parcours synthétique historique reste à `/`. Le parcours UCI distinct est `/uci` et les routes `/api/uci/*`. Il est contrôlé par `UCI_DEMO_ENABLED=1` dans `.env`; `.env.example` conserve la valeur désactivée par défaut. PostgreSQL doit être disponible sur l'URL configurée.

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.web.app
```

Puis ouvrir `http://127.0.0.1:8000/uci`. Le serveur écoute sur loopback uniquement. N'exposez pas cette démonstration sur un réseau public : aucune authentification, TLS ou isolation multi-utilisateur n'est fournie.

## Service ML

`src/ml/uci_taiwan_service.py` vérifie le SHA-256 du modèle candidat contre son manifeste avant chargement et vérifie l'ordre des 67 variables contre le pipeline. L'API accepte soit l'identifiant d'un client UCI existant, soit les 23 colonnes source UCI (5 descripteurs client, 6 statuts et 12 montants mensuels). Le service calcule les 44 dérivées et envoie les 67 features au pipeline. La cible n'est jamais acceptée comme entrée.

Le candidat sélectionné produit des probabilités brutes non calibrées. Le seuil 0,23738 est exploratoire. La sortie ne constitue pas une décision d'octroi. SHAP expose la décomposition TreeSHAP du score brut RF sur les variables transformées; elle ne s'applique pas à une probabilité calibrée et n'est pas causale.

## Routes

- `GET /api/uci/health`, `/dashboard`, `/clients?q=&page=&size=&default=`, `/clients/{id}`, `/clients/{id}/score`.
- `POST /api/uci/score` avec `{"source": {23 variables UCI}}`.
- `GET /api/uci/shap/global`, `/performance`, `/errors`, `/history`, `/history/{uuid}`.
- `GET /uci`, `/uci/app.js`, `/uci/styles.css`, `/uci/figures/{nom}`.

Toutes les lectures analytiques utilisent le schéma PostgreSQL `uci_taiwan`. Les prédictions de validation OOF restent dans `uci_taiwan.predictions` sous le contexte `oof_nested_grouped_v1`; les nouvelles analyses d'interface vont dans `uci_taiwan.app_analyses`, sans les mélanger aux OOF. Les résultats applicatifs gardent le payload source pour l'audit de démonstration; cette conservation n'est pas adaptée à de vraies données personnelles.

## Pages

Le parcours comporte les sections Vue d'ensemble, Clients, Fiche client, Smart Risk Scoring, Explainable AI, Performance ML, Historique des analyses et À propos. Les KPI, profils, performances et historiques sont lus depuis PostgreSQL ou les artefacts d'expérimentation versionnés. Les graphiques de performance proviennent des fichiers réels de l'évaluation nested OOF.

Le dataset est le UCI Default of Credit Card Clients (Taiwan); les montants ne sont pas convertis ni présentés comme des MAD. Les colonnes démographiques sensibles sont conservées car elles figurent dans RF-B; aucune conclusion d'équité n'est revendiquée. L'évaluation d'équité, la validation externe, l'approbation de l'encadrant et le hardening sécurité restent nécessaires avant tout usage au-delà du PFA.

## Parcours de démonstration vérifié

1. Dans **Clients**, rechercher l'identifiant `1`; la liste se réduit à un client. Ouvrir **Détails** pour consulter son profil et ses six mois de statut, facturation et paiement.
2. Cliquer **Lancer l'analyse**, puis **Analyser client**. Le parcours vérifié a affiché une probabilité RF brute de 71,54 %, le seuil exploratoire 0,23738, la classe indicative et les contributions SHAP du score brut.
3. Présenter les valeurs comme une démonstration expérimentale, jamais comme une probabilité calibrée ou une décision d'octroi. La réponse de scoring a traversé la persistance PostgreSQL.
4. Après redémarrage du serveur, **Historique** a affiché deux analyses persistées et l'ouverture du détail a fonctionné. La capture de présentation correspondante est `docs/screenshots/uci_07_history.jpg`.

Les captures réelles des huit sections et du scénario de scoring/SHAP sont dans `docs/screenshots/uci_*.jpg`. `uci_07_history_before_restart.jpg` est une capture de diagnostic antérieure au redémarrage; ne pas inclure cette image dans les diapositives finales. L'attribution requise pour le dataset figure dans le README et renvoie à la [fiche officielle UCI](https://archive.ics.uci.edu/dataset/350/default) (CC BY 4.0).
