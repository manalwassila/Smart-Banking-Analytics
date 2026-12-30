# Semaine 8 — Étude de faisabilité du remplacement par Home Credit Default Risk

**État : étude documentaire uniquement.** Aucun fichier Home Credit n'a été téléchargé. Aucun CSV courant, modèle, schéma, vue SQL, rapport Power BI, backend, test ou application n'a été modifié. Aucun commit ni push.

## 1. Avis exécutif

Home Credit Default Risk est une amélioration crédible pour **l'évaluation prédictive sur un dataset relationnel documenté**, et un choix pertinent pour remplacer le jeu synthétique dans un prototype académique de scoring de difficultés de paiement. Les historiques sont rattachés à la demande courante par clés explicites (`SK_ID_CURR`, `SK_ID_PREV`, `SK_ID_BUREAU`) et les variables temporelles sont des offsets relatifs à la demande. Cela permet de définir des filtres strictement pré-intake qui sont plus défendables que ceux du jeu actuel.

Ce n'est cependant pas un remplacement « plug and play », ni un jeu qui documente un défaut standard avec horizon complètement défini : la cible officielle est **payment difficulties** et la documentation masque les seuils `X` et `Y`. Elle mesure donc un proxy métier propriétaire. La compétition est parrainée par Home Credit Group, le jeu n'est pas marocain, les règles Kaggle ne confèrent pas une licence ouverte générale et la page Data dit que les fichiers sont soumis aux règles de compétition. Une autorisation/lecture des règles reste nécessaire avant tout téléchargement, usage dans cette application ou redistribution.

**Recommandation :** préparer une migration isolée après approbation de l'usage et du stockage. Conserver la version synthétique sur sa branche ; ne pas concaténer les deux populations ni renommer la cible Home Credit en `default` sans qualification. Pour l'évaluation, le split final doit être un holdout aléatoire stratifié des lignes labellisées, car les dates disponibles sont relatives et ne fournissent pas un calendrier pour un test out-of-time. `application_test.csv` n'a pas TARGET : ce n'est pas un test mesurable.

## 2. Provenance, droits et cible

La page de la compétition identifie **Home Credit Group** comme hôte et décrit les fichiers comme les demandes du jeu d'échantillon et les informations des crédits antérieurs. Le concours date de 2018, est clos aux soumissions tardives et son métrique de classement est l'aire sous la courbe ROC. La page Kaggle indique dix fichiers CSV, environ **2,68 GB**, et « License: Subject to Competition Rules ». [Page officielle de la compétition](https://www.kaggle.com/competitions/home-credit-default-risk/overview), [Data](https://www.kaggle.com/competitions/home-credit-default-risk/data), [règles](https://www.kaggle.com/competitions/home-credit-default-risk/rules).

Les règles spécifiques indiquent que, après acceptation, la donnée de compétition ne peut être utilisée **que dans le cadre de la compétition** (elles remplacent la règle générale d'usage). La page Data n'affiche pas une licence ouverte comme CC BY/ODC. En conséquence, ce rapport ne présume pas que l'intégration dans une application distincte, un dashboard redistribué, un dépôt public ou le partage des CSV/exports soit autorisé. Il faut vérifier les règles actuellement applicables, le propriétaire des données et les limites de redistribution avant acquisition et publication. [Règles spécifiques Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/rules).

La cible est définie dans le dictionnaire associé à la compétition comme `1` si le client a eu des difficultés de paiement, sous la forme d'un paiement en retard de **plus de X jours sur au moins un des Y premiers versements** du prêt de l'échantillon ; `0` sinon. La documentation ne publie pas X ou Y. Il ne faut donc pas la présenter comme un seuil réglementaire « 30/60/90 DPD », ni comme équivalente au `TARGET` synthétique du projet, ni comme probabilité de défaut avec horizon explicite. [Write-up Kaggle citant le dictionnaire de la compétition](https://www.kaggle.com/competitions/home-credit-default-risk/writeups/nyanp-pseudo-data-augmentation-27th-place-short-wr), [dictionnaire de colonnes consultable](https://huggingface.co/datasets/jamirc/home_credit_default_risk/blob/main/HomeCredit_columns_description.csv).

Le domaine documenté est l'activité de crédit de Home Credit et des bureaux auxquels ses demandes sont liées. Aucune source consultée ne démontre une provenance marocaine. Le projet ne doit pas afficher ces clients ou montants comme marocains ou en MAD. Les unités de chaque variable doivent être reprises du dictionnaire officiel, et les montants rester sans symbole de devise si celui-ci n'est pas documenté.

## 3. Fichiers, tables et variables

Il y a **7 tables logiques** : application, bureau, bureau mensuel, demandes antérieures, POS/cash mensuel, cartes de crédit mensuelles et versements. Elles sont livrées en 8 fichiers de données train/test + 2 fichiers auxiliaires (dictionnaire et template de soumission). L'inventaire ci-dessous rapporte les nombres de lignes/colonnes mesurés dans un miroir public du dataset ; la taille totale de 2,68 GB est également indiquée par Kaggle. Les nombres exacts devront être confirmés par en-têtes et compteurs après acquisition autorisée. [Page Data Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data), [inventaire d'un miroir avec tailles mesurées](https://github.com/Bhaavan-Myneni/home-credit-default-risk/blob/main/docs/data_inventory.md).

| Fichier | Observations × colonnes | Grain et contenu |
|---|---:|---|
| `application_train.csv` | 307 511 × 122 | Prêt courant, dont `SK_ID_CURR` et TARGET |
| `application_test.csv` | 48 744 × 121 | Prêts courants sans cible observable |
| `bureau.csv` | 1 716 428 × 17 | Crédit antérieur par emprunteur déclaré au bureau |
| `bureau_balance.csv` | 27 299 925 × 3 | État mensuel d'un crédit bureau (`SK_ID_BUREAU`) |
| `previous_application.csv` | 1 670 214 × 37 | Demandes antérieures Home Credit (`SK_ID_PREV`) |
| `POS_CASH_balance.csv` | 10 001 358 × 8 | Historique mensuel de prêts POS/cash antérieurs |
| `credit_card_balance.csv` | 3 840 312 × 23 | Historique mensuel des cartes antérieures |
| `installments_payments.csv` | 13 605 401 × 8 | Échéance prévue, paiement/montant observé d'une échéance antérieure |
| `HomeCredit_columns_description.csv` | 219 × 5 | Dictionnaire des champs |
| `sample_submission.csv` | 48 744 × 2 | Modèle de fichier de soumission, pas des labels réels |

Les six fichiers historiques totalisent à eux seuls environ **58,1 millions de lignes** ; additionnés aux applications train et test (356 255 lignes), le périmètre atteint environ **58,5 millions de lignes**. La structure officielle indique que les historiques portent sur les crédits antérieurs liés aux prêts de l'échantillon. Les tables sont à un grain plus fin que l'application : il faut agréger avant toute jointure à un score « une ligne par application ». [Description des fichiers Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data), [grains et clés de l'inventaire](https://github.com/Bhaavan-Myneni/home-credit-default-risk/blob/main/docs/data_inventory.md).

### Couverture métier réelle

- **Demande et capacité d'emprunt :** `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `AMT_INCOME_TOTAL`, type contrat (cash/revolving), acompte de certaines demandes précédentes, durée de demandes antérieures, données de famille/logement/emploi. Aucun taux contractuel annualisé de la demande actuelle, dépenses mensuelles, encours d'épargne ni salaire mensuel marocain équivalent n'est démontré par les champs de base.
- **Signaux externes :** `EXT_SOURCE_1/2/3` sont des scores anonymisés/normalisés décrits comme sources externes ; leur interprétation et unités ne sont pas fournies. Les compteurs d'interrogations au bureau avant la demande sont séparés par fenêtre (heure/jour/semaine/mois/trimestre/année).
- **Bureau :** statut actif/clos, dates relatives, arriérés et soldes/crédits auprès d'autres institutions, plus `bureau_balance` mensuel et catégories d'état.
- **Demandes et crédits antérieurs Home Credit :** montants demandés/accordés, statut approuvé/annulé/refusé, motif, modalités, durée et offsets de décision/décaissement/échéances.
- **Remboursements historiques :** échéance attendue, date de comptabilisation du paiement et montants prévu/payé. Une ligne peut représenter un paiement ou une échéance manquée.
- **POS/cash et cartes :** statuts mensuels, encours, limites, montants tirés/payés et jours de retard.

Le nouveau jeu ne contient pas des clients identifiables, une géographie marocaine attestée, une devise assurée en MAD, les champs `CREDIT_TYPE` du dataset actuel au même sens, `SAVINGS_MAD`, dépenses mensuelles, taux annuel actuel, ou scénario d'approbation marocain. Ces variables ne doivent être ni imputées à partir de l'imagination, ni renommées par analogie.

## 4. Temps et Data Leakage

Le dictionnaire indique les dates comme des offsets par rapport à la demande courante, par exemple `DAYS_CREDIT`, `DAYS_DECISION`, `DAYS_INSTALMENT`, `DAYS_ENTRY_PAYMENT` et `MONTHS_BALANCE`. Les descriptions des tables établissent que bureau, demandes, paiements, POS et cartes concernent les crédits précédents. Cette documentation donne une base solide pour un filtre temporel au niveau application.

Protocole de construction prévu :

1. Les tables des demandes antérieures sont filtrées sur `DAYS_DECISION < 0` ; toute date de décaissement/échéance rattachée est également vérifiée avant de dériver des signaux observés.
2. Bureau est filtré avec les offsets d'événement/mise à jour pré-application ; `bureau_balance`, POS et cartes sont filtrées à `MONTHS_BALANCE < 0`. La ligne 0 est exclue de la première version conservatrice.
3. Pour les versements, exiger que l'échéance et, si observé, l'entrée de paiement précèdent l'application (`DAYS_INSTALMENT < 0`, `DAYS_ENTRY_PAYMENT < 0`). Les échéances manquées dont le dû est antérieur peuvent être utilisées uniquement si la documentation de la ligne et sa visibilité à date sont validées.
4. Agréger chaque historique au grain de l'application avant jointure ; contrôler les cardinalités et interdire les jointures directes qui multiplieraient les applications.
5. Exclure TARGET et `sample_submission.TARGET` de toute transformation de features. Aucun target encoding supervisé sans OOF fold-safe.

Risques résiduels : la cible masque les seuils/horizon ; les offsets relatifs permettent des fenêtres rétrospectives mais pas une date calendaire, une origine de population ou un test temporel. Les statuts d'anciens contrats peuvent être reconstruits postérieurement au défaut si on ne vérifie pas leurs offsets. `DAYS_*` contient des sentinelles (`365243` notamment dans l'application) et des manquants ; il faut documenter chaque sentinelle et ne pas la convertir naïvement en date. Les lignes 0 sont ambiguës. L'identifiant `SK_ID_CURR` est un identifiant technique de prêt courant, pas une feature ; les fichiers ne garantissent pas un identifiant personne stable pour construire un group split par client.

Le `application_test.csv` officiel est un jeu caché de labels destiné à la compétition. Sans autorisation distincte pour les labels, il ne peut produire Accuracy/Precision/Recall/F1/F2/AUC. Il ne doit pas remplacer le holdout local. Le split final recommandé est un échantillon stratifié figé à partir de `application_train`, séparé avant feature selection, calibration, tuning et seuil. Comme les dates sont relatives, ce split est indépendant des décisions de modélisation mais **pas une validation out-of-time**. Les CV de développement sont stratifiées sur le train, puis agrégation OOF sans contamination inter-fold.

## 5. Équilibre des classes et objectifs

Les décomptes publiés sur `application_train` sont 24 825 positifs / 282 686 négatifs : **8,07 % de TARGET=1**. À confirmer par contrôle local des CSV autorisés. La prédiction constante `TARGET=0` aurait déjà environ **91,93 % d'accuracy**. Ainsi l'objectif Accuracy >85 % n'est pas informatif et peut être dépassé par un modèle inutilisable qui ne retrouve aucun positif. Le baseline sans signal de PR-AUC/AP est la prévalence (≈0,0807). ROC-AUC et PR-AUC, rappel/precision au seuil, F2, matrices de confusion et calibration doivent piloter l'évaluation. [Décomptes publiés dans l'analyse empirique Home Credit](https://thesis.lib.nycu.edu.tw/bitstreams/08d91c9e-3915-4053-ad4c-af95255b7217/download#page=26).

L'objectif ROC-AUC >0,80 est une ambition haute, pas une promesse : la compétition elle-même utilisait ROC-AUC et des équipes en haut du classement ont publié des scores privés proches de 0,804, avec du multi-table feature engineering et de l'ensembling. Ces scores de leaderboard et leurs validations ne sont pas une preuve du niveau attendu sur le test interne, en particulier si les procédures ont été optimisées par soumissions répétées. Une plage de travail prudente pour une première validation interne est **0,75–0,79 ROC-AUC**, avec >0,80 comme objectif stretch si le split, les agrégations et l'implémentation le soutiennent. Pas de garantie pour Recall >75 % et Precision >50 % à un seuil choisi sans coûts métier ; montrer leurs compromis et le PR-AUC plutôt que promettre leur réalisation simultanée. [Métrique et hôte officiels](https://www.kaggle.com/competitions/home-credit-default-risk/overview), [scores finaux/récits de solutions du concours](https://kaggle-bible.vercel.app/competitions/home-credit-default-risk/).

## 6. Plan d'entraînement proposé

### Comparaison modèle

| Modèle | Rôle et traitement prévu |
|---|---|
| Logistic Regression | Baseline interprétable, encodage one-hot/standardisation dans pipeline ; éventuellement scorecard/WoE si développé en parallèle, sans target leakage. |
| Random Forest | Référence non linéaire sur application et agrégats, profondeur/feuilles contrôlées, `class_weight` évalué. |
| XGBoost | Disponible dans l'environnement courant ; poids de classe, profondeur, learning rate, subsampling et régularisation optimisés sur CV train uniquement. |
| HistGradientBoosting | Disponible via scikit-learn ; baseline boosting CPU après réduction des catégorielles/encodage adapté. |
| LightGBM | Non installé actuellement ; très adapté aux tables tabulaires et aux jeux de features denses/creux, seulement après décision explicite d'ajout de dépendance. |
| CatBoost | Non installé actuellement ; option pour catégorielles natives, à comparer après installation autorisée et contrôle version/temps. |

À ce jour, scikit-learn, XGBoost et SHAP sont disponibles dans `.venv`; CatBoost, LightGBM et Optuna ne le sont pas. Ne pas installer de dépendance avant l'autorisation de migration. CPU/GPU : une carte GPU n'est pas requise pour un baseline ; LightGBM, sklearn et modèles tree CPU sont possibles.

### Features et anti-fuite

- Application seulement : `AMT_CREDIT / AMT_INCOME_TOTAL`, `AMT_ANNUITY / AMT_INCOME_TOTAL`, `AMT_GOODS_PRICE / AMT_CREDIT`, ratios par membre du foyer si les dénominateurs sont positifs, indicateurs de manquants, transformations log robustes des montants positifs, moyennes/combinaisons de `EXT_SOURCE_*` en vérifiant l'échelle et les manquants. Aucune formule ne suppose un taux d'intérêt non fourni.
- Bureau : nombre de comptes antérieurs, comptes actifs/clos, âge/récence, soldes/dette/arriéré et statistiques robustes ; bureau_balance : proportion d'états DPD par fenêtre strictement pré-intake.
- Demandes antérieures : compteurs/statuts avant l'application, taux approbation/refus, montants et modalités observés antérieurement.
- Paiements/installments : retard calendaire relatif, taux de retard, retard maximal, ratio payé/dû et paiements manquants agrégés depuis les seules lignes antérieures ; vérification exacte des signes et fenêtres.
- POS/cartes : derniers snapshots strictement avant l'application et agrégats récents/anciens ; exclusion du mois 0.
- Pas de concaténation client-histoire brute au train. Toutes les normalisations, imputations, sélection de variables, encodages target-aware et resampling sont ajustés dans les folds train. Tout target encoding ou features calculées par modèle doivent être OOF.

### Déséquilibre, tuning, calibration, seuil et SHAP

1. Baseline non pondérée, comparaison `class_weight`/`scale_pos_weight`, et éventuellement random oversampling uniquement dans les folds d'entraînement. Ne jamais rééchantillonner validation/test ; ne lancer SMOTE qu'après validation métier et contrôle de plausibilité des lignes mixtes.
2. Démarrer avec budget modéré (environ 10–15 essais ciblés par famille prometteuse) et une CV stratifiée fixe ; passer à 30–50 trials sur XGBoost/LightGBM/CatBoost uniquement si les gains CV sont stables et le coût calcul raisonnable. Optuna est absent actuellement ; RandomizedSearchCV peut aussi rester dans scikit-learn.
3. Agrégations et ensembles n'avancent que si l'ablation sur folds OOF apporte un gain reproductible sur ROC-AUC/PR-AUC et F2 ou la contrainte métier prédéfinie.
4. Calibration sigmoid puis isotonic comparées sur validation indépendante du train, avec Brier/log-loss, reliability plot et calibration par groupe/période quand accessible.
5. Seuil choisi une seule fois sur validation et reporting de Precision/Recall/Accuracy/F1/F2/FPR/FNR/confusion. Le test gelé n'influence aucun seuil.
6. SHAP calculé après sélection sur un échantillon explicite du test figé ou validation, expliquer sortie du modèle (et préciser si sortie calibrée), contrôler cohérence avec les features, ne pas confondre contribution et causalité.
7. Rapport final : test interne une fois; bootstrap CI; stabilité en sous-groupes; PR-AUC contre prévalence; test de calibration; limites d'absence de date absolue et d'identifiant personne. Aucune sélection post-hoc sur le test.

## 7. Compatibilité avec le projet existant

| Composant actuel | Éléments réutilisables | Adaptations nécessaires |
|---|---|---|
| ETL Python | Contrôles de fichiers, validation de schéma, logging, pipeline et rapport qualité | Les 9 CSV actuels et relations one-to-one ne correspondent pas aux 7 grains Home Credit. Créer un import isolé, préservation des clés et agrégation multi-niveaux ; ne pas faire de join direct. |
| Data Warehouse | Pattern dimension/faits, `dim_model`, résultats, métriques et SHAP | Nouveau modèle en étoiles autour d'une demande courante. Ajouter faits raw par table/grain ou staging `hcdr`, dimensions descriptives sans PII, facts agrégés par `SK_ID_CURR`. Garder la cible intitulée « difficultés de paiement ». |
| PostgreSQL | PostgreSQL et import transactionnel; types, contrôles d'intégrité, historisation de prédiction | Schéma actuel à 9 tables (`clients`, `financial_profiles`, `credit_applications`, `assets`, `insurance`, etc.) ne peut pas représenter proprement les millions de lignes historiques. Créer schéma isolé et PK/FK sur IDs Home Credit, index des IDs/offsets ; estimer l'espace après prototype. |
| 14 vues SQL | Garder les vues de modèle, prédiction, métriques, explication et les agrégats de portefeuille après refonte | `dim_client`, profils MAD, typologies de crédit locales et agrégats de remboursements supposent les colonnes actuelles. Réécrire leurs contrats et 14 vues (ne pas conserver silencieusement des vues vides/fallacieuses). |
| ML / SHAP | `FinalCreditRiskModel`/versioning, pipeline, calibration, seuil, model comparison, SHAP framework | Remplacer features 12 + mapping d'intake ; nouveau manifest et split ; compatibilité SHAP avec modèle sparse/CatBoost/LightGBM ; adapter API, plots, noms d'explication et rapport de validation. |
| Six pages Power BI | Design, thème, layout, navigation, filtres, DAX génériques de volume/métriques | Remapper sources et labels : Overview, Clients, Crédit, ML, SHAP, Remboursements peuvent rester en structure ; page clients devient dossiers anonymisés; page financement profile perd épargne/dépenses; page remboursements passe au grain « installment précédent » et temps relatif. Refondre devises, types de prêt et mesures de défaut. |
| Application web | CSS/design, pages, historique analysé, versionnage, API shape générale, aide humaine | Le backend valide 12 champs qui n'existent pas sous ces noms ; adapter recherche/dossier, formulaire de scoring et contexte; ajouter l'adaptateur Home Credit. Ne pas montrer un prêt Home Credit comme client marocain. Les données/anonymisées sont dossiers historiques, pas des personnes que l'utilisateur peut modifier. |
| Simulation crédit | Layout et calculateur pédagogique découplable | Ne pas déduire une mensualité ou un taux absent. `AMT_ANNUITY` donne une annuité observée de la demande, mais le dataset ne donne pas nécessairement APR/taux ni dépenses mensuelles/épargne. Garder un simulateur hypothétique séparé avec hypothèses explicitement saisies, ou remplacer par un affichage explicatif des montants originaux. |
| Historique analyses | Stockage JSONB/version de modèle, affichage des analyses | Migrer le schéma de `financial_context` (montants et devise actuels) vers `model_input_snapshot` versionné, limiter les champs conservés et garder la provenance/licence associée. Pas de données brutes de plusieurs tables dans un historique par défaut. |
| Tests automatisés | Harness pytest, contrats API, validations de schéma SQL, TMDL/PBIR, checks SHAP | Ajouter fixtures synthétiques de format Home Credit (pas de vraie donnée), nouvelles assertions de clés/grains/anti-leakage, tests de migration/vues, contrats API et pages ; actualiser les attentes et garder la suite actuelle tant qu'elle est fonctionnelle. Réaliser les tests complets avant bascule. |

La simulation de crédit existante applique des formules en MAD et une hypothèse de taux utilisateur. Ce contexte n'est pas transférable automatiquement. L'UI peut garder son design, mais certains chiffres et récits métier devront être clairement qualifiés ou remplacés.

## 8. Ressources et espace

### Taille prévue

Kaggle annonce **2,68 GB** pour les 10 CSV; un inventaire public mesuré chiffre les fichiers décompressés à environ 2,50 GiB. Le volume de travail inclut ensuite les fichiers originaux conservés, éventuelles copies temporaires, parquet dérivés, PostgreSQL et index. Pour une migration reproductible, réserver **au moins 10–15 GiB libres** avant acquisition et de préférence un emplacement de données distinct de l'arbre Git (fichiers bruts exclus du commit).

### Besoins RAM/CPU (estimations de conception)

- **16 GiB RAM** constitue un plancher pour un traitement par lots/SQL et des agrégations étagées, pas pour charger les 58 M de lignes en DataFrame simultanément.
- **32 GiB RAM ou plus** est recommandé pour pandas, agrégations multi-tables, calcul SHAP par lot et tuning confortable. Le volume mémoire dépend fortement de l'inférence de types CSV, des chaînes et des copies pandas.
- **4–8 cœurs CPU** suffisent pour un prototype ; 8–16 cœurs réduisent les temps d'agrégation/tuning. GPU non requis.
- L'ETL doit lire/agréger table par table, convertir catégories et types numériques explicitement, stocker des intermédiaires Parquet/SQL et éviter les copies inutiles. CatBoost/LightGBM peuvent accélérer des essais tabulaires mais restent CPU/RAM dépendants.

### Poste courant, mesuré sans modifier de fichiers

Environ **15,7 GiB RAM installée**, **5,2 GiB disponibles** au relevé, **12 processeurs logiques** et **8,0 GiB libres sur C:**. La limite est aujourd'hui la mémoire disponible et surtout l'espace disque : ne pas télécharger encore. Avant une acquisition ultérieure, libérer de l'espace ou sélectionner un volume adapté, confirmer autorisation Kaggle, et garder une marge pour staging et base. Il s'agit d'un instantané système susceptible de changer.

## 9. Plan de migration réversible (non commencé)

**Condition préalable à chaque étape : autorisation explicite après validation de l'usage des données.** Ce rapport n'ouvre pas la migration.

1. **Branche et sauvegarde** : à l'autorisation, créer `codex/week8-home-credit-migration` depuis l'état validé courant. Protéger branche/tag et artefacts actuels; aucune suppression de `data/raw`, modèles Week 5, rapports ou PBIP.
2. **Configuration isolée** : `data_source=home_credit`, chemins hors Git, version de schéma et manifeste (hash, source, licence/règles acceptées, date, noms et tailles); chemin synthétique reste default pendant développement.
3. **Acquisition contrôlée** : télécharger uniquement les fichiers nécessaires, conserver le dictionnaire, vérifier empreinte, licences, archives, colonnes, volumes, IDs, classes et données manquantes ; ne jamais commit les données.
4. **ETL sans perte de grain** : zone raw read-only; staging PostgreSQL dédié, validations de clés et couverture, agrégations point-in-time vers table application; data lineage du champ source à la feature; n'exposer au BI que facts/dims contractés.
5. **Protocole ML indépendant** : figer test stratifié dans `application_train` avant EDA supervisée; développement train avec CV stratifiée; agrégations pré-application only; comparer les modèles avec pipeline identique; calibrer et seuil sur validation; évaluer test une fois.
6. **Backend shadow** : charger un nouveau manifest et adaptateur de features derrière configuration/feature flag, garder Week 5 disponible sur la version actuelle, ne pas mélanger les probabilités sur deux cibles différentes. Adapter explicitement formulaire/scoring/history/simulation.
7. **PostgreSQL/BI** : ajouter nouveau schéma, vues, mesures et relations sur branche; pages Power BI dupliquées ou contrat testable avant remplacement. Mesures marquées `payment difficulty`, devise inconnue/non-MAD, populations distinctes.
8. **Validation** : exécuter les 47 tests préexistants + tests nouveaux; test local des routes, persistance, requêtes SQL, 14 contrats de vues révisés, 6 pages PBIR/TMDL et DAX, SHAP, scénarios et historique. Contrôle visuel utilisateur du PBIP avant finalisation.
9. **Décision de promotion** : rédiger métriques détaillées, résultats de tests, droits de données, environnement/ressources, biais/limites et procédure rollback. Garder dataset synthétique versionné sur l'ancienne branche. Aucune activation en production sans autorisation et amélioration démontrée sur la cible Home Credit, sans la présenter comme une cible marocaine.

## 10. Recommandation finale

Le dataset est scientifiquement préférable au jeu actuel pour étudier un modèle de ranking de **difficultés de paiement sur des dossiers Home Credit** : il apporte plus d'observations, un dictionnaire, des clés relationnelles et des offsets pré-demande documentés. Il ne résout pas toute incertitude : la cible cache sa fenêtre métier, les dates ne sont pas calendaires, aucun test labellisé externe n'est livré, les unités/pays ne s'alignent pas avec le cas marocain, et les règles d'usage/redistribution nécessitent examen. La validation peut être rigoureuse au sein des échantillons sans être prospective ou externe.

**Avis : faisable sous conditions, recommandé comme dataset principal de la démonstration ML si l'usage est autorisé et si le projet est requalifié en benchmark Home Credit.** Il ne faut pas le vendre comme une amélioration de performance sur des clients marocains, ni fusionner les populations. Aucun changement ne doit être commencé avant l'autorisation de migration. La version actuelle reste intacte.
