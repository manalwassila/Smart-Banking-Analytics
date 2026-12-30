# Semaine 8 — Gate d'acquisition Home Credit et plan expérimental

## Statut

**L'acquisition est suspendue ; aucun fichier Home Credit n'a été téléchargé.** La règle spécifique de la compétition indique qu'après acceptation des règles les données ne peuvent être utilisées qu'aux fins de la compétition. Elle remplace la règle générale qui mentionne aussi l'éducation et la recherche. La compétition est maintenant close/late submission. Le projet Smart Banking Analytics n'est pas une soumission à cette compétition. La page Data affiche par ailleurs une licence soumise aux règles de compétition, pas une licence de redistribution ouverte.

Sources officielles : [Kaggle Home Credit Default Risk — Data](https://www.kaggle.com/competitions/home-credit-default-risk/data), [Rules](https://www.kaggle.com/competitions/home-credit-default-risk/rules), [Overview](https://www.kaggle.com/competitions/home-credit-default-risk/overview). La page Kaggle demande une session connectée pour accéder aux fichiers/règles complètes.

Un article de recherche utilisant ce jeu indique que les règles interdisaient la publication de la recherche et que les auteurs avaient obtenu une autorisation spécifique de Home Credit. Cela ne prouve pas que toute étude académique exige la même démarche juridique, mais confirme qu'il ne faut pas déduire une autorisation du seul fait que les fichiers sont accessibles après acceptation Kaggle. [Article INFORMS, note sur l'autorisation de Home Credit](https://pubsonline.informs.org/doi/full/10.1287/msom.2022.1108).

### Comment accepter les règles Kaggle

Si l'accès reste disponible : se connecter au compte Kaggle, ouvrir la page de la compétition, sélectionner **Rules** ou **Data**, lire les règles puis utiliser **Join Competition / I Understand and Accept** si le bouton est proposé. Une acceptation peut débloquer l'accès au concours, mais ne lève pas la restriction spécifique à son usage. Pour le projet académique distinct, il faut une autorisation écrite du détenteur Home Credit qui couvre au minimum : entraînement local, évaluations, présentation des résultats, conservation/usage d'artefacts et publication ou partage éventuel d'agrégats/modèles. La licence/redistribution des CSV bruts doit être traitée séparément. Sans cette autorisation, pas de téléchargement ni d'entraînement.

## Phase 1 — Protection effectuée

- Branche dédiée créée : `feature/home-credit-migration`.
- `main` est inchangée et pointe toujours sur `94e21bbb60a2f063bee4f08054fc8a800f5bbe11`.
- La nouvelle branche part du même commit `94e21bb` et conserve les fichiers locaux modifiés/non suivis déjà présents. Aucun stash/reset/clean n'a été utilisé.
- `.gitignore` exclut maintenant `data/home_credit/`, `data/external/home_credit/` et `reports/week8/home_credit/derived/`, pour empêcher l'ajout accidentel des données brutes et des extractions ligne à ligne.
- Aucun commit ni push n'a été créé.
- Les 47 tests n'ont pas été modifiés ; aucun test n'a été lancé puisque le code applicatif n'a pas changé.

## Ressources vérifiées sur le poste

Lecture système au moment de la vérification : **15,73 GiB RAM installée**, **5,04 GiB disponibles**, **12 processeurs logiques**, **7,72 GiB libres sur C:**. Le premier fichier `application_train.csv` est annoncé autour de 166 MB sur la page Kaggle ; il serait léger comparé à l'ensemble, mais la contrainte de licence s'applique déjà à ce premier fichier. Toute acquisition future doit refaire le contrôle d'espace juste avant chaque téléchargement. Pour l'ensemble relationnel de 2,68 GB, garder au moins 10–15 GiB libres pour archive, extraction, staging et index est préférable. Traiter les tables progressivement et par lots ; ne pas tout charger dans pandas.

Environnement courant : scikit-learn, XGBoost et SHAP présents ; LightGBM, CatBoost et Optuna absents. Rien n'a été installé.

## Audit de préparation réalisable sans les données

Le protocole envisagé respecte la définition officielle non entièrement révélée de TARGET : `1` signifie difficultés de paiement au sens de Home Credit (retard de plus de X jours sur au moins un des Y premiers versements du prêt échantillonné), X et Y restant inconnus. Les rapports devront utiliser le libellé « payment difficulties » et ne pas assimiler la cible à un défaut à 30/60/90 jours ni à la cible synthétique précédente.

Les tables prévues et leurs clés logiques sont application (`SK_ID_CURR`), bureau (`SK_ID_CURR`, `SK_ID_BUREAU`), bureau mensuel (`SK_ID_BUREAU`), demande précédente (`SK_ID_PREV`), POS/cash, cartes et versements (`SK_ID_PREV`, `SK_ID_CURR`). Seuls des agrégats ramenés à une ligne par `SK_ID_CURR` seront joints à l'application. Les IDs ne seront jamais des prédicteurs.

Les filtres point-in-time conservateurs envisagés sont : décisions antérieures `DAYS_DECISION < 0`, offsets bureau/échéance/paiement strictement négatifs, mois historiques `MONTHS_BALANCE < 0` (exclusion du mois 0 ambigu). Aucun champ d'état/somme historique ne sera retenu sans vérifier la fenêtre et le contrat de données. Les dates sont relatives : aucune validation calendaire ne sera revendiquée.

Les premiers modèles prévus après acquisition autorisée : DummyClassifier, régression logistique, Random Forest, XGBoost, HistGradientBoosting, ExtraTrees ; LightGBM/CatBoost uniquement après autorisation d'installation et si ressources adaptées. Baseline majoritaire obligatoire. Le déséquilibre sera géré par comparaison de poids de classes et, si justifié, sur-échantillonnage entraînement uniquement. Les features engineering s'appuieront seulement sur les champs présents dans le dictionnaire officiel : montants demande/crédit/annuité/revenu, ratios calculables, compteurs de bureau, demandes antérieures, échéances payées, soldes POS/carte et leurs fenêtres strictement antérieures. Aucun taux APR, montant d'épargne ou dépense mensuelle ne sera inventé.

### Protocole d'évaluation

1. Après validation du droit d'usage et acquisition du seul fichier principal + dictionnaire, faire audit de schéma, classe, valeurs manquantes, doublons et ressources sans faire d'optimisation.
2. Figer une partition stratifiée train/validation/test interne à partir de `application_train`, avant sélection de variables/modèles. Les dates absolues étant absentes, ce sera un holdout stratifié et non temporel. `application_test.csv` reste inutilisé pour les métriques, car il n'a pas de TARGET.
3. Développer au moyen d'une CV stratifiée sur le train. Les transformations, feature selection, pondération/rééchantillonnage et éventuels encodages supervisés restent dans les folds ; l'assemblage historique est limité aux offsets pré-demande.
4. Comparer d'abord les features application seules, puis chaque groupe historique en ablation. Accroître l'optimisation seulement pour les modèles qui progressent de façon stable.
5. Sélectionner calibration (sigmoid/isotonic) et seuil sur validation. Le test interne verrouillé est évalué une seule fois.
6. Rapporter Accuracy, Precision, Recall, F1, F2, ROC-AUC, PR-AUC, Balanced Accuracy, Brier, confusion, seuil, durée fit/inférence, variables et hyperparamètres ; comparer à Dummy majoritaire. Ajouter ROC/PR, calibration, learning curves et SHAP du modèle retenu.

La baseline majoritaire devrait avoir environ 91,9 % d'accuracy compte tenu de la distribution publiée (8,07 % positifs), donc le seuil Accuracy >85 % est non discriminant. ROC-AUC >0,80 est un stretch ; le seuil réel sera décidé à partir de PR-AUC, du rappel/précision, calibration et contraintes métier explicites, sans garantie sur leurs valeurs.

## Ce qui reste bloqué

Sans accord du propriétaire, le fichier `application_train.csv` lui-même ne peut pas être acquis au titre de cette tâche. Par conséquent, pas d'audit mesuré de TARGET/missingness/doublons, pas de feature engineering exécuté, pas d'entraînement, de métrique, de graphique ROC/PR ou SHAP. Aucun chiffre d'expérience Home Credit n'est revendiqué ou simulé.

**Prochaine condition requise :** fournir l'autorisation écrite applicable au projet académique par Home Credit (ou une licence qui couvre explicitement cet usage et les sorties souhaitées). Ensuite seulement, contrôler le stockage à nouveau, télécharger `application_train.csv` et son dictionnaire en premier, vérifier empreintes et entêtes, puis demander/valider chaque table historique séparément selon son utilité et la licence.
