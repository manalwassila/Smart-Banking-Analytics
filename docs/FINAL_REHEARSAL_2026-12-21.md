# Recette finale pré-soutenance — 21 décembre 2026

## Conclusion de recette

Les sources et endpoints des deux applications passent les contrôles automatisés. Les vues PostgreSQL sont alimentées et les validateurs de structure Power BI passent. Deux anomalies de cohérence web ont été corrigées. La recette visuelle Power BI Desktop reste incomplète, car aucune actualisation des deux PBIP ni inspection visuelle après authentification PostgreSQL n’a pu être réalisée dans cette session. Il ne faut donc pas décrire Power BI comme actualisé ou graphiquement validé.

RF-B reste la référence expérimentale UCI. Il n’est pas activé comme modèle métier. Aucun entraînement n’a été lancé et aucun dataset ou artefact de modèle n’a été changé.

## Architecture et composants définitifs

| Parcours | Données et stockage | Traitement et modèles | Application et BI |
|---|---|---|---|
| Synthétique | 50 000 dossiers synthétiques dans les tables `public`; 14 vues décisionnelles dans `bi` | ETL Python, modèles semaine 5 Logistic Regression calibrée, Random Forest et XGBoost. Le modèle final d’application est la Logistic Regression documentée dans le paquet semaine 5. SHAP est exposé sur le modèle final. | Serveur HTTP Python dans `src/web/app.py`, interface HTML/CSS/JavaScript sous `web/`, historique PostgreSQL facultatif, PBIP `dashboard/Smart_Banking_Analytics_Project/`. |
| UCI Taiwan | 30 000 clients de la source UCI, historique de six mois, schéma `uci_taiwan`, neuf tables de base et 18 vues | ETL et variables dérivées dans `src/data_pipeline/uci_taiwan_etl.py`; RF-B/sklearn, 67 variables, probabilités brutes et seuil candidat exploratoire. Explications SHAP locales et globales. | Même serveur Python avec API isolée `src/web/uci_api.py`, interface UCI sous `web/uci/`, PBIP `dashboard/Smart_Banking_Analytics_UCI_Project/`. |

Les vues PostgreSQL ont été comptées en lecture seule. Aucune migration n’a été lancée. Les 14 vues `bi` et les 18 vues UCI ne sont pas vides. Le modèle UCI rapporte 30 000 clients, 6 636 défauts observés et un taux observé de 22,12 %. Ces indicateurs décrivent la cible du dataset historique, pas les performances de RF-B.

## Corrections de l’interface

### Formulaire synthétique

La recette headless a mis en évidence le rejet de valeurs préremplies provenant du dataset synthétique. Des champs d’argent utilisaient `step=100`, tandis que les données contiennent des montants qui ne sont pas des multiples de 100. Le formulaire interdisait aussi un solde moyen négatif alors que cette variable est admise par le contrat d’entrée du modèle. Le taux d’intérêt hypothétique prérempli pouvait lui aussi échouer à cause du pas décimal.

Dans `web/index.html`, les champs monétaires et le taux hypothétique utilisent maintenant `step="any"`. Le solde moyen du compte n’a plus de minimum zéro. Les contrôles métier du serveur demeurent applicables. Un test de régression vérifie ces règles. Le formulaire prérempli est valide en test statique HTML après cette correction. La soumission interactive dans le navigateur headless n’a pas été confirmée.

### État de persistance UCI

L’API UCI ne transmettait pas le résultat du stockage à l’interface. Celle-ci affichait donc toujours « Analyse enregistrée automatiquement », y compris dans une instance de capture configurée sans écriture. `src/web/uci_api.py` inclut maintenant le retour de persistance dans le résultat de `score_client` et `score_new`. `web/uci/app.js` affiche un message de succès seulement lorsque `persistence.stored` vaut `true` et signale que l’enregistrement n’est pas confirmé dans les autres cas.

### Précision du statut du modèle

Le nom historique `uci-rf-b-calibrated-candidate` est conservé pour la compatibilité des lignes d’historique. Le manifeste indique que la méthode est `raw`, que `probability_calibrated` vaut `false` et que le candidat n’est pas actif. La présentation utilise « RF-B brut (probabilité non calibrée) » et précise le statut expérimental. Aucun changement de modèle n’a été effectué.

## Vérification réelle de la persistance

Les appels réels des deux parcours ont été testés avec des profils existants, puis les lignes temporaires ont été relues par UUID. Les lignes propres à ces essais ont ensuite été supprimées par leur UUID exact. Les comptes historiques avant et après sont restés identiques, soit 2 lignes dans `public.web_analysis_history` et 4 lignes dans `uci_taiwan.app_analyses`.

| Parcours | Identifiant de test | Vérification |
|---|---|---|
| Synthétique | client `100001`, analyse `ff43511f-253d-48c0-b352-2f9ac003acb6` | POST `/api/analyze`, réponse indiquant `stored=true`, puis relecture PostgreSQL par UUID. |
| UCI formulaire API | profil source du client UCI 1, analyse `dd96663a-5378-48e4-a12a-03a616370cb1` | POST `/api/uci/score`, ligne retrouvée et vérification que la probabilité est brute et non calibrée. |
| UCI interface | client UCI `1`, analyse `1c4a9369-0b09-4f6b-b3f9-ed66df352edc` | Capture réelle du résultat SHAP après enregistrement. La ligne temporaire a été retirée à la fin du test. |

Les UUID cités servent de traces de recette. Ils ne figurent plus dans les tables d’historique après nettoyage.

## État Power BI

Les validations exécutées le 21 décembre donnent les résultats suivants :

- UCI : 8 pages, 36 visuels de données, 4 visuels image, 64 boutons de navigation, 20 tables sémantiques, 3 tables automatiques de dates, 6 relations actives et 61 expressions DAX acceptées par le parseur Microsoft.
- Synthétique : 29 tables, 28 relations et 142 expressions DAX acceptées. Le modèle contient 23 relations actives, 5 inactives et 3 bidirectionnelles. Ces chiffres décrivent son modèle TMDL, pas l’état d’actualisation des visuels.
- Les vues PostgreSQL correspondant aux sources sont non vides. Les validations PBIR/TMDL/TOM ne déclenchent pas Power BI Desktop et ne certifient pas une actualisation visuelle.

Aucun processus Power BI Desktop n’était ouvert. Les captures de la page Power BI actualisée sont donc absentes. La source UCI SHAP a auparavant fait l’objet d’une correction de référence cyclique décrite dans `docs/POWERBI_FINAL_RECONCILIATION.md`. Cette correction attend encore le rechargement des fichiers externes dans Desktop et un rafraîchissement réussi.

Pages exactes à actualiser et capturer :

| Projet | Onglets |
|---|---|
| Synthétique | `01 Vue globale du portefeuille`, `02 Analyse descriptive des clients`, `03 Risque de crédit`, `04 Performance Machine Learning`, `05 Explainable AI / SHAP`, `06 Analyse des remboursements`. |
| UCI | `01 Vue exécutive`, `02 Analyse des clients`, `03 Analyse financière`, `04 Comportements de paiement`, `05 Analyse du risque`, `06 Performances Machine Learning`, `07 IA explicable et erreurs`, `08 Qualité et gouvernance`. |

Les commandes de validation, pages à ouvrir et réserves détaillées sont consignées dans [`rapport_figures/final/FIGURES_INDEX.md`](../rapport_figures/final/FIGURES_INDEX.md).

## Résultats RF-B exacts par protocole

Matrice écrite dans l’ordre `[[TN, FP], [FN, TP]]`. Les seuils et estimands diffèrent d’un protocole à l’autre. Les résultats internes ne sont pas une validation indépendante, et le holdout historique déjà consulté ne doit pas être présenté comme un nouveau test.

| Protocole | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | Average Precision | Specificity | FPR | Matrice de confusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Semaine 8, nested grouped OOF, RF brut, seuils internes optimisant F2 sous FPR interne ≤ 20 % | 0,765375 | 0,476901 | 0,626107 | 0,541412 | 0,589236 | 0,782674 | 0,554583 | 0,804933 | 0,195067 | `[[15045, 3646], [1985, 3324]]` |
| Semaine 9, nested grouped OOF, objectif Recall sous FPR interne ≤ 20 % | 0,764750 | 0,476103 | 0,632322 | 0,543204 | 0,593382 | 0,785210 | 0,561284 | 0,802365 | 0,197635 | `[[14997, 3694], [1952, 3357]]` |
| Semaine 9 étendue, objectif Precision/Recall/F1 avec contrainte de FPR | 0,793000 | 0,531364 | 0,567337 | 0,548012 | 0,559242 | 0,785210 | 0,561284 | 0,857096 | 0,142904 | `[[16020, 2671], [2297, 3012]]` |
| Semaine 10, baseline RF-B appariée au protocole ciblé | 0,793000 | 0,531364 | 0,567337 | 0,548012 | 0,559242 | 0,785210 | 0,561284 | 0,857096 | 0,142904 | `[[16020, 2671], [2297, 3012]]` |

Les valeurs semaine 8 viennent de `reports/week8/uci_taiwan/rf_b_calibration/summary.json`. Les valeurs semaine 9 primaire et étendue viennent respectivement de `reports/week9/uci_taiwan/pooled_outer_metrics.csv` et `reports/week9/uci_taiwan/extended_optimization/comparative_metrics.csv`. La ligne semaine 10 RF-B vient de `reports/week10/uci_taiwan/targeted_optimization/comparative_metrics.csv`. Les écarts S8 et S9 reflètent des seuils et objectifs de sélection distincts.

### Résultat ciblé semaine 10

Le meilleur rappel global du tableau semaine 10 appartient à LightGBM global : Accuracy 0,781626, Precision 0,505770, Recall 0,588247, F1 0,543742, F2 0,569551, ROC-AUC 0,786369, AP 0,556165, Specificity 0,836552, FPR 0,163448 et matrice `[[15636, 3055], [2186, 3123]]`. Le rappel sans retard historique est 0,085725 contre 0,041485 pour RF-B. La précision recule et les campagnes ne démontrent pas d’amélioration robuste et simultanée de la précision, du rappel et du F1. LightGBM à deux experts dépasse la contrainte externe de 20 % sur 2 plis sur 3. Aucune substitution de RF-B n’est justifiée.

## Tests et preuves d’exécution

- Suite complète : `76 passed, 7 warnings in 71.40s` après les corrections du formulaire et de l’état de persistance.
- Les warnings restants concernent `xlrd` déprécié par pandas et des méthodes de couleurs SHAP dépréciées. Aucun test n’a échoué.
- `node --check web/uci/app.js`, compilation Python et `git diff --check` passent.
- `dashboard/scripts/validate_uci_powerbi.py` passe. Les validateurs TMDL/TOM des deux projets passent.
- Les routes GET des deux applications ont répondu HTTP 200 pendant la recette headless. Les figures d’application capturées sont des pages locales actuelles. La vérification visuelle ne couvre pas chaque état d’interaction avec un navigateur GUI.
- Aucun commit ni push n’a été fait. Aucun entraînement n’a été lancé. Aucun fichier source, dataset ou modèle ML n’a été supprimé ou remplacé.

## Figures disponibles et limites

Les 33 images lisibles et non vides sont dans `rapport_figures/final/`. Les fichiers graphiques scientifiques ont été copiés sans modification. Les 19 vues actuelles des applications sont des captures Edge headless en 1600 × 1000. Deux captures synthétiques de résultats et simulation proviennent de la semaine 7 et sont nommées comme historiques. La capture UCI de résultat comporte le scoring client et SHAP local.

Le manifeste `rapport_figures/final/FIGURES_INDEX.csv` et sa version lisible `FIGURES_INDEX.md` donnent le nom exact, le chemin absolu, l’origine, une légende académique et l’état. Quatorze captures Power BI Desktop restent indisponibles, six pour le rapport synthétique et huit pour UCI. Aucune capture de ces rapports n’a été simulée ou fabriquée.

## Actions manuelles avant soutenance

1. Dans Power BI Desktop, ouvrir et authentifier le PBIP synthétique, actualiser, parcourir les six onglets et capturer chaque page.
2. Répéter avec le PBIP UCI. Confirmer l’actualisation de SHAP Global, les KPI OOF pooled 0,78267 et 0,55458 sur la page de gouvernance et la séparation des métriques par pli.
3. Ouvrir les deux parcours dans un navigateur interactif. Parcourir la liste clients, le formulaire, le résultat, SHAP, la simulation et l’historique. Les tests API et captures headless ont confirmé une grande partie des parcours, mais le navigateur graphique n’a pas été piloté dans cette session.
4. Si une nouvelle analyse est créée pendant la répétition, vérifier l’indication de stockage avant de la présenter. Ne pas présenter les probabilités UCI comme calibrées ni RF-B comme activé.
