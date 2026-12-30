# Rapport de vérification finale — parcours UCI

Date de vérification : 15 décembre 2026. Ce document consigne l'état observé dans cet environnement; les tâches non exécutées ou bloquées ne sont pas considérées comme validées.

> **Addendum de finalisation du 15 décembre 2026 :** les constats ci-dessous remplacent les anciens états du rapport lorsqu'ils divergent. PostgreSQL et `/uci` sont maintenant accessibles depuis Edge. Sept sections s'affichent; Historique révèle un bug UUID corrigé dans le code mais nécessitant un redémarrage. Suite complète : 61 réussis, 6 ignorés, 2 échecs de connexion DB depuis le processus pytest. Captures UCI réelles ajoutées (7 pour présentation, 1 diagnostique); aucune capture Power BI n'a pu être enregistrée.

## Résumé de livraison

| Domaine | Résultat | Niveau de preuve |
|---|---|---|
| Contrat PBIP/PBIR/TMDL et DAX | 8 pages, 20 tables sémantiques, 36 mesures, 36 visuels liés aux données, 4 visuels image et navigation vérifiés | Validation structurelle automatisée, pas rendu Power BI |
| Tests Python | 61 réussis, 6 ignorés, 2 échoués | Exécution de `.venv\\Scripts\\python.exe -m pytest -q` |
| Application UCI | 7 sections affichent le contenu; Historique a un correctif UUID en attente de redémarrage | Vérification Edge en direct |
| Parcours UCI/PostgreSQL | Dashboard, recherche, fiche, périodes et scoring répondent; liste d'analyses bloquée par sérialisation UUID | Parcours navigateur réel |
| Power BI actuel | Page 01 et 8 onglets visibles; 18 sources, 36 mesures vérifiées structurellement; autres pages non parcourues | Desktop + validateur PBIP |
| Captures | 7 captures UCI de présentation et 1 capture diagnostique; aucune capture Power BI | JPEG réels sous `docs/screenshots/` |
| Modèle | RF-B reste un candidat expérimental; aucun changement/entraînement | Artefacts et rapport existants consultés |

## Application web et parcours fonctionnels

Le serveur a été lancé avec `.venv\\Scripts\\python.exe -u -m src.web.app`. Il a affiché le message d'écoute, mais les vérifications suivantes n'ont pas confirmé le service : `Get-NetTCPConnection` ne rapportait aucun listener sur 8000, `Test-NetConnection` échouait, la requête HTTP expirait et Edge affichait `ERR_CONNECTION_REFUSED`. Le processus a ensuite été arrêté. La cause système exacte du refus de bind n'a pas pu être déterminée; aucun succès HTTP n'est revendiqué.

En conséquence, les huit sections (Dashboard général, Analyse des clients, Fiche client, Smart Risk Scoring, Explainable AI, Performances ML, Historique, À propos) n'ont pas été inspectées visuellement en fonctionnement. La recherche de client, lecture des historiques, scoring RF, explication locale SHAP, enregistrement, historique, impression de fiche, scoring nouveau profil, validation des entrées et persistance PostgreSQL restent non validés en end-to-end. Le code expose ces fonctions/routes, ce qui constitue une preuve d'implémentation, pas une preuve d'opération.

Les tests `tests/test_uci_web_api.py` ont échoué sur les deux parcours API dépendant de PostgreSQL, avec un timeout vers `127.0.0.1:5432` (`smart_banking_db`). Cela ne permet pas de conclure que les routes métier sont défectueuses; cela signifie que leur intégration n'est pas vérifiée dans l'environnement courant. Refaire les validations quand le service/base sera joignable.

### Modèle et interprétation

Le rapport `reports/week8/uci_taiwan/rf_b_calibration/RF_B_CALIBRATION_REPORT.md` décrit le protocole nested grouped OOF sur 24 000 lignes de développement (trois folds groupés; les profils identiques restent groupés). Les chiffres sont des estimations internes OOF, pas une validation externe. Le holdout historique de 6 000 lignes, déjà consulté, n'a pas été réutilisé dans cette étude.

RF brut OOF : ROC-AUC 0,78267; Average Precision 0,55458; Brier 0,13395; Log Loss 0,42737. Au seuil 0,5, Recall 0,35412. Au point de fonctionnement choisi dans les folds intérieurs sous la contrainte expérimentale FPR ≤ 20 %, Recall OOF 0,62611, Precision 0,47690, F1 0,54141, F2 0,58924, FPR 0,19507; matrice `[[15045, 3646], [1985, 3324]]` (ordre `[[TN, FP], [FN, TP]]`). Ce seuil est exploratoire et n'est pas validé comme politique bancaire.

La calibration sigmoid n'a pas amélioré de façon convaincante Brier/AP; isotonic a dégradé AP, Brier et log loss selon le rapport. Le candidat reste RF brut; les probabilités ne doivent pas être qualifiées de calibrées. Les explications SHAP disponibles portent sur le score brut du RF après preprocessing, et représentent des associations du modèle, non des effets causaux.

## Tests et Power BI

Résultat de la suite complète : **60 passed, 6 skipped, 2 failed**. Les deux échecs sont `test_uci_postgres_dashboard_clients_and_model_metrics` et `test_uci_candidate_loads_and_scores_existing_profile_with_shap` dans `tests/test_uci_web_api.py`; les deux dépendent d'une connexion PostgreSQL indisponible. Les avertissements observés concernaient la dépréciation d'`xlrd` dans pandas et des API SHAP en dépréciation.

La commande `.venv\\Scripts\\python.exe dashboard\\scripts\\validate_uci_powerbi.py` a réussi :

- 8 pages; 36 projections de données; 4 ressources image; 64 boutons de navigation.
- 20 tables sémantiques; 4 relations actives, sans relation inactive, bidirectionnelle ou many-to-many.
- 203 colonnes DataColumn; sérialisation TMDL et validation des métadonnées TOM réussies.
- Les 36 expressions DAX ont passé le parseur Microsoft.

Ce validateur vérifie des fichiers et des références, pas l'exécution des 18 requêtes PostgreSQL, les résultats de chaque source, le rendu des 40 visuels, l'actualisation Desktop, ni l'affichage des 8 pages. Ces validations ne sont pas acquises. La session Power BI Desktop signalait des changements externes à appliquer alors que des modifications locales n'étaient pas enregistrées; aucune action de remplacement n'a été effectuée.

## Captures d'écran

`docs/screenshots/` contient cinq anciennes captures nommées `week7_*`; elles représentent le parcours synthétique précédent. Elles ne doivent pas être présentées comme des captures UCI. Aucune capture UCI ni capture des pages du PBIP UCI n'a été créée, car l'application n'était pas accessible et le rapport n'a pas été actualisé/rendu dans Desktop.

## Git, secrets et données

- Aucun commit ou push n'a été fait. Le dépôt contient déjà de nombreuses modifications et nouveaux fichiers non commités avant cette vérification; ils doivent être examinés individuellement avant staging.
- `.env` n'est pas suivi par Git, est ignoré, et aucun chemin `.env` n'a été trouvé dans l'historique Git accessible. `.env.example` est suivi; le champ URL a été classé comme placeholder. Ne jamais joindre `.env`, captures de gestionnaire de credentials ou journaux contenant une URL privée.
- Les exports `data/processed/uci_taiwan/*.csv` sont des données ligne à ligne; une règle `.gitignore` a été ajoutée pour éviter leur ajout accidentel. Les fichiers sources UCI restent également exclus par les règles existantes.
- Les captures historiques de semaine 7, les rapports agrégés, le PBIP textuel et le code de pipeline peuvent être proposés au versionnement après revue. Garder hors Git les secrets, fichiers `.env`, données UCI sources/ligne à ligne, caches, journaux locaux et tout artefact local non nécessaire.
- Le balayage local de motifs courants a seulement signalé `.env.example`, et son URL est bien marquée comme placeholder. Une recherche historique supplémentaire de motifs de secrets a rencontré une erreur du sous-processus Git sous Windows; aucun audit exhaustif du contenu de tous les anciens commits n'est revendiqué.
- Trois fichiers non suivis dépassent 10 MiB et sont à garder hors du commit standard : `models/uci_taiwan/uci_taiwan_selected.joblib` (10,9 MiB), `reports/week8/ml_optimization/derived/repayments_date_derived.csv` (42,7 MiB) et `reports/week8/uci_taiwan/advanced/temporal_ablation_oof_predictions.csv` (66,7 MiB). Les deux exports CSV ligne à ligne sont maintenant explicitement ignorés.

## Sécurité et limites opérationnelles

Le parcours web est décrit comme local uniquement et n'offre ni authentification ni TLS. Ne pas l'exposer sur un réseau public. Vérifier la politique de rétention des payloads d'analyse avant tout usage avec des personnes réelles. L'accès PostgreSQL et Power BI Desktop reste machine-local. Le modèle n'est pas activé et le périmètre UCI attend la validation académique de l'encadrant.

La fiche officielle UCI identifie le dataset comme « Default of Credit Card Clients », 30 000 instances, 23 features et licence CC BY 4.0, sous réserve de citation/attribution. Les métadonnées locales des dépendances exposent explicitement Apache-2.0 pour XGBoost/CatBoost, MIT pour SHAP, BSD pour seaborn et la licence PSF pour matplotlib. Pour NumPy, pandas, scikit-learn, LightGBM, SQLAlchemy, psycopg et joblib, les champs licence présents dans les métadonnées installées étaient incomplets; la revue complète des licences/transitives reste à faire avant distribution publique.

## Reprise de la validation

Quand PostgreSQL est disponible et que la cause du listener HTTP est résolue :

```powershell
.\.venv\Scripts\python.exe -m src.web.app
# Dans un autre terminal, ouvrir http://127.0.0.1:8000/uci
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe dashboard\scripts\validate_uci_powerbi.py
```

Ensuite, exécuter séparément les 18 sources sur la base attendue, actualiser le PBIP dans Desktop sans écraser les modifications non enregistrées, inspecter les huit pages et enregistrer de vraies captures sous `docs/screenshots/uci_*.png`. Enfin, refaire les parcours E2E et confirmer la persistance avant de qualifier l'application d'opérationnelle.

## État de livraison

Le code, le pipeline, les artefacts ML, les vues PostgreSQL et le PBIP UCI existent dans le dépôt. La conformité structurelle du PBIP est vérifiée. La livraison n'est **pas validée de bout en bout** : application inaccessible, PostgreSQL en timeout pour la suite courante, sources SQL Power BI non exécutées, pages non inspectées visuellement et aucune capture UCI. Aucune modification du modèle actif, du dataset, du frontend ou de Power BI Desktop n'a été faite dans cette vérification.

## Addendum — vérifications en direct après relance manuelle

L'utilisateur a relancé l'application et PostgreSQL. Dans Edge, `http://127.0.0.1:8000/uci` s'ouvre et affiche le statut de connexion PostgreSQL opérationnelle. Le dashboard renvoie 30 000 clients, 6 636 défauts, 22,12 %, 23 364 sans défaut, six périodes et 72 000 prédictions OOF. Les vues portfolio, distribution du défaut, limites, financiers par période et historique mensuel sont consommées par l'application. La recherche de l'identifiant 1 et l'affichage de ses six lignes d'historique fonctionnent.

Le scoring de cet identifiant a produit **71,54 % de probabilité brute**, au-dessus du seuil exploratoire **0,23738**, avec facteurs SHAP du Random Forest. Il n'est pas présenté comme calibré. L'appel a terminé et renvoyé le score après `persist_analysis`; cependant, la page Historique a ensuite renvoyé une erreur JSON. La route sélectionne bien les UUID de la table, mais `records()` ne les convertissait pas en type JSON compatible.

Correction additive appliquée à `src/web/uci_api.py`: conversion `uuid.UUID` vers `str`. Test ajouté à `tests/test_uci_web_api.py`: `test_history_records_are_json_serializable`, résultat **1 passed**. Le serveur déjà lancé garde en mémoire l'ancien module Python. Il faut le redémarrer manuellement, puis rouvrir Historique et le détail pour constater la correction en direct. La capture `uci_07_history_before_restart.jpg` documente seulement l'erreur antérieure.

Le test demandé `.venv\\Scripts\\python.exe -m pytest -q` s'est terminé par **61 passed, 6 skipped, 2 failed, 7 warnings**. Les deux échecs sont les tests d'intégration UCI dépendant d'une connexion à PostgreSQL sur `127.0.0.1:5432`; le processus de test et le contrôle TCP du shell outillé expirent, tandis que les requêtes équivalentes déclenchées par l'application dans Edge réussissent. C'est une divergence d'accès réseau entre l'environnement outillé et le navigateur desktop, pas une raison de modifier DATABASE_URL ou les identifiants.

Le validateur PBIP exécuté pendant cette reprise confirme encore 8 pages, 18 sources PostgreSQL définies par le générateur, 20 tables sémantiques, 36 mesures DAX, 36 projections de données, 4 visuels image, 64 boutons de navigation, 4 relations actives, 203 colonnes et 36 expressions DAX acceptées par le parseur Microsoft. Power BI Desktop affichait la page 01 et les onglets des huit pages. L'inspection des pages suivantes et une capture réelle du rapport sont restées bloquées par une fenêtre Zoom hébergée dans un WebView2 non exposé comme fenêtre ciblable; aucun rafraîchissement ou changement de modèle n'a été effectué.

Captures UCI réelles enregistrées sous `docs/screenshots/` en 1536 × 816 :

- `uci_01_dashboard.jpg`
- `uci_02_clients.jpg`
- `uci_03_client_detail.jpg`
- `uci_04_scoring_shap.jpg`
- `uci_05_explainable_ai.jpg`
- `uci_06_performance.jpg`
- `uci_08_about.jpg`
- `uci_07_history_before_restart.jpg` — diagnostic de l'erreur, ne pas utiliser en soutenance.

Aucune capture Power BI n'a été sauvegardée. L'application a été inspectée sur les huit sections; les sept ci-dessus ont rendu du contenu et Historique est le seul blocage fonctionnel constaté. La soumission vide du formulaire de nouveau profil a été bloquée par le navigateur au premier champ requis. `git diff --check` et le validateur PBIP passent. Les modifications de ce passage sont limitées au sérialiseur UCI, au test unitaire, au README, au guide de démonstration, à ce rapport et aux captures; aucun entraînement, changement de données, commit ou push n'a eu lieu.

## Addendum final — 15 décembre 2026

Cet addendum remplace les constats opérationnels antérieurs ci-dessus lorsqu'ils décrivent un état antérieur au redémarrage manuel effectué par l'utilisateur. Les anciens résultats de tests (61/6/2) et les anciens blocages navigateur sont des traces historiques, pas l'état final.

### Vérifications finales

- L'utilisateur confirme avoir exécuté `.venv\\Scripts\\python.exe -m pytest -q` sur son ordinateur : **69 passed, 7 warnings in 37.49s**, aucun échec et aucun test ignoré. Cette exécution n'a pas été répétée ici.
- Après redémarrage, l'interface web UCI s'ouvre. Historique montre deux analyses persistées; l'ouverture du détail d'une analyse fonctionne. La capture corrigée est `docs/screenshots/uci_07_history.jpg`; la capture `uci_07_history_before_restart.jpg` est uniquement diagnostique.
- Les huit pages du rapport UCI ont été inspectées visuellement dans Power BI Desktop après chargement : les pages exécutive, clients, financière, comportements de paiement, risque, performances ML, XAI/erreurs et qualité/gouvernance affichent des graphiques, tableaux ou indicateurs alimentés. Sur la page 8, les indicateurs visibles incluent 30K clients, 35 profils identiques, 67 variables et 0 cellule source manquante; le rapport affiche aussi les agrégats RF OOF. Plusieurs pages conservent l'avertissement Power BI « certaines tables ont des données incomplètes ou aucune donnée », donc la présence de contenu n'établit pas que chacune des 18 sources a été actualisée sans erreur.
- La vérification Power BI est une inspection visuelle de l'instance ouverte sur l'ordinateur, pas un nouvel appel de rafraîchissement contrôlé ni une exécution exhaustive de toutes les requêtes. Les captures UCI existent sous `docs/screenshots/`; aucune capture Power BI n'a été exportée comme fichier dans le dépôt pendant cette vérification.
- Incohérence restant à réconcilier avant publication : Power BI affiche notamment ROC-AUC 0,7831 et AP 0,5584, tandis que le rapport RF-B indique 0,78267 et 0,55458. Leurs contextes OOF/agrégations peuvent différer; l'origine précise n'a pas été tracée pendant cette clôture, il ne faut donc pas les présenter comme un jeu unique de métriques.
- `git diff --check` passe. Le dépôt est sur `feature/uci-taiwan-validation`, HEAD `94e21bb`; aucun commit ou push n'a été effectué. Le statut comporte 43 entrées modifiées/non suivies au moment de l'audit; elles ne doivent pas être ajoutées en masse.

### Modèle et résultats à présenter

Le modèle reste RF-B expérimental, avec les 67 variables attendues. L'évaluation reportée est une validation interne nested grouped OOF et non une validation externe indépendante; le holdout historique a déjà été consulté. RF brut : ROC-AUC 0,78267, Average Precision 0,55458, Brier 0,13395 et Log Loss 0,42737. Au seuil 0,5, Recall 0,35412. Au point exploratoire FPR ≤ 20 % : Recall 0,62611, Precision 0,47690, F1 0,54141, F2 0,58924, FPR 0,19507 et matrice `[[15045, 3646], [1985, 3324]]` (TN, FP, FN, TP). Les probabilités sont brutes/non calibrées; le seuil ne constitue pas une politique bancaire; SHAP décrit les contributions du modèle et non des effets causaux. La distribution OOF affichée dans Power BI est un agrégat distinct du tableau de scores RF résumé ci-dessus et ne doit pas être assimilée à un nouveau test.

### Sécurité, licence et livraison

`.env` est ignoré par `.gitignore` et absent de l'index courant; `.env.example` est suivi et contient une valeur d'exemple/placeholder. Les identifiants ne sont pas reproduits ici. La recherche des chemins `.env` accessibles dans l'historique et l'audit courant ne démontrent pas un balayage exhaustif de tous les secrets de chaque ancien blob Git; la vérification historique par motif a déjà échoué sous Windows et reste une limite à lever avant publication. Plusieurs fichiers suivis dépassent 10 MiB : PBIX synthétique historique (~40,8 MiB), `repayments.csv` (~35,3 MiB), modèles Random Forest (~26,7 et ~21,6 MiB) et `bureau_monthly.csv` (~14,2 MiB). Vérifier leur nécessité, licence et caractère publiable avant staging.

Le dataset est le UCI Default of Credit Card Clients, Taiwan, sous CC BY 4.0; l'attribution est ajoutée au README avec lien vers la fiche UCI. La licence du code du dépôt n'est pas définie : aucune licence racine n'a été créée. La proposer (par exemple MIT pour le code seulement) exige confirmation des droits des auteurs et du cadre académique; elle ne remplace pas la licence distincte du dataset. La revue des licences de toutes les dépendances/transitives reste à terminer avant diffusion.

Le scan à motifs exécuté sur 1 362 fichiers texte du working tree a trouvé zéro correspondance pour ses motifs ciblés d'URL PostgreSQL avec identifiants, clé AWS et clé privée. Le balayage des 9 commits locaux accessibles n'a aussi trouvé aucune correspondance à ces motifs. Ce contrôle ciblé n'est pas un scanner universel de secrets, ne couvre pas les refs GitHub non présentes localement et ne dispense pas de revue manuelle avant publication.

Procédure prudente de rotation si le mot de passe PostgreSQL précédemment exposé est encore valide : le propriétaire du serveur le change par l'invite interactive `\\password` dans `psql` ou via pgAdmin, sans le saisir dans une commande, une URL partagée ou un journal; met ensuite à jour le `.env` local non suivi et les identifiants enregistrés localement dans Power BI Desktop; redémarre les services qui en ont besoin et vérifie la connexion. Aucun changement de mot de passe n'a été réalisé ici.

Voir aussi [la préparation de publication GitHub](RELEASE_PREPARATION.md) pour le périmètre d'exclusion et les commandes proposées. Le dépôt est techniquement démontrable, mais la préparation publique reste conditionnelle à la validation du périmètre par l'encadrant, à une revue historique exhaustive des secrets, à la revue de licences, à la décision sur les gros fichiers et à la résolution/documentation de l'avertissement de tables Power BI.

## Addendum — réconciliation finale des métriques et actualisation Power BI

Voir [POWERBI_FINAL_RECONCILIATION.md](POWERBI_FINAL_RECONCILIATION.md) pour le dossier complet. La cause des valeurs 0,7831/0,5584 est démontrée : moyenne arithmétique des scores de trois plis, à distinguer du calcul global pooled OOF 0,78267/0,55458. Le générateur, les mesures TMDL et les références de cartes page 8 sont corrigés sur disque; quatre mesures globales lisent les lignes réelles de `Model Comparison Summary`. Les seuils de pli, le seuil médian OOF et le seuil candidat 0,237377 sont explicitement séparés.

Avant la correction en mémoire, une actualisation réelle de Power BI Desktop a échoué avec une référence cyclique détectée pour `SHAP Global`, bloquant 18 requêtes. Le PBIP et son générateur utilisent désormais une requête directe vers la table `shap_importance` pour cette source, après sauvegarde des quatre fichiers concernés. Les autres requêtes étaient en attente; aucune table particulière n'a été démontrée vide. La connexion PostgreSQL du shell a expiré et le chargement des modifications externes dans Desktop n'a pas été achevé. Par conséquent, l'actualisation après correction et les captures de huit pages dans `docs/screenshots/powerbi/` ne sont pas validées; aucune capture Power BI finale n'est présente. Les instructions manuelles exactes figurent dans le rapport de réconciliation.

La validation locale structurelle réussit avec 40 expressions DAX acceptées. Le sous-ensemble `tests/test_uci_powerbi_project.py` passe **9 tests**, dont deux régressions ajoutées. Les **69 tests complets** restent le résultat d'exécution manuelle antérieur confirmé par l'utilisateur; la suite complète n'a pas été relancée après ajout des deux tests.

La revue des licences directes est ajoutée dans [dependency_licenses.md](dependency_licenses.md). La licence du code du dépôt n'a toujours pas été appliquée.
