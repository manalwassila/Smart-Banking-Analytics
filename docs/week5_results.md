# Semaine 5 — résultats de l'exécution

Exécution de `src/ml/train_week5.py --n-iter 6`, puis `src/ml/explain_week5.py`. Les CSV et pipelines de semaine 4 sont conservés. Le test temporel a déjà été consulté en semaine 4 : les métriques finales ne sont donc pas une validation indépendante ni une preuve de performance bancaire réelle. Le dataset reste synthétique.

## Protocole

Les dates uniques sont partagées chronologiquement en train 30 085 (2023-01-01–2024-10-18), validation 9 890 (2024-10-19–2025-05-25) et test 10 025 (2025-05-26–2025-12-30). RandomizedSearchCV utilise six candidats par famille, un score F2 et trois plis expanding-window groupés par date, exclusivement dans le train. Une première fenêtre de validation sert à ajuster les calibrateurs; la fenêtre tardive sert à les comparer, sélectionner modèle et seuil. Le test est évalué une fois après verrouillage de ces choix. Les transformations restent dans les pipelines.

Le déséquilibre est géré par `class_weight` ou `scale_pos_weight`. SMOTE n'a pas été utilisé : les pondérations prennent déjà en charge la prévalence, et aucune synthèse de points n'est justifiée pour les données synthétiques temporelles.

## Meilleurs hyperparamètres et overfitting

| Modèle | Paramètres retenus | F2 moyen CV | Écart-type F2 CV | Écart F2 train – validation CV | Temps search/refit |
|---|---|---:|---:|---:|---:|
| Logistic Regression | `C=10`, `penalty=l1`, `solver=saga`, `class_weight=balanced` | 0,4785 | 0,0085 | 0,0169 | 15,28 s |
| Random Forest | `n_estimators=300`, `max_depth=12`, `min_samples_split=20`, `min_samples_leaf=10`, `max_features=sqrt`, `class_weight=balanced` | 0,4486 | 0,0059 | 0,1879 | 26,19 s |
| XGBoost | `n_estimators=300`, `learning_rate=0,03`, `max_depth=3`, `min_child_weight=5`, `subsample=0,9`, `colsample_bytree=0,8`, `gamma=0,2`, `reg_alpha=0,5`, `reg_lambda=5`, `scale_pos_weight=5,36732` | 0,5035 | 0,0111 | 0,0728 | 6,24 s |

Les temps incluent la recherche et le refit, et dépendent de la machine. L'écart CV de RF reste important; celui de XGBoost est plus faible mais visible. LR est le plus stable par cet indicateur. `scale_pos_weight` est choisi dans une petite grille de multiplicateurs du ratio négatifs/positifs du train (environ 4,29), sans consulter validation/test.

## Comparaison baseline semaine 4 / optimisé semaine 5

Les deux lignes d'un modèle sont calculées sur la même fenêtre tardive de validation. Les métriques « baseline S4 » utilisent les pipelines sauvegardés de semaine 4 au seuil 0,5. La version semaine 5 utilise son calibrateur et le seuil choisi sous le plafond expérimental FPR de 20 %.

| Modèle | Version | Seuil | Accuracy | Precision défaut | Recall défaut | F1 | F2 | ROC-AUC | PR-AUC | Brier | FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LR | S4 baseline | 0,500 | 0,7231 | 0,3499 | 0,5376 | 0,4239 | 0,4855 | 0,6934 | 0,3772 | 0,2148 | 0,2336 |
| LR | S5 optimisé | 0,225 | 0,7496 | 0,3796 | 0,5068 | 0,4341 | 0,4749 | 0,6934 | 0,3771 | 0,1388 | 0,1936 |
| RF | S4 baseline | 0,500 | 0,7726 | 0,4105 | 0,4585 | 0,4332 | 0,4480 | 0,6936 | 0,3751 | 0,1875 | 0,1539 |
| RF | S5 optimisé | 0,195 | 0,7470 | 0,3749 | 0,5019 | 0,4292 | 0,4701 | 0,6959 | 0,3828 | 0,1382 | 0,1957 |
| XGBoost | S4 baseline | 0,500 | 0,7350 | 0,3637 | 0,5319 | 0,4320 | 0,4868 | 0,6877 | 0,3750 | 0,2035 | 0,2176 |
| XGBoost | S5 optimisé | 0,205 | 0,7483 | 0,3777 | 0,5068 | 0,4328 | 0,4743 | 0,6988 | 0,3842 | 0,1379 | 0,1952 |

Le calibrage améliore nettement le Brier sur la fenêtre tardive pour les trois modèles, mais le choix du seuil réduit un peu le recall par rapport au baseline. RF récupère du recall/F2 au prix d'une accuracy et précision plus basses. La sélection finale est presque à égalité en F2 entre LR (0,47494) et XGBoost (0,47434); le très léger écart favorable à LR, sa plus faible variance train/validation et son interprétabilité directe motivent le choix préliminaire. Ce choix n'est pas robuste à une autre fenêtre temporelle.

## Calibration et seuil

Brier et Log Loss sur la fenêtre tardive d'évaluation, au seuil 0,5 (le seuil n'affecte pas ces scores probabilistes) :

| Modèle | Calibrateur | Brier | Log Loss |
|---|---|---:|---:|
| LR | Aucun | 0,2148 | 0,6250 |
| LR | Sigmoid / Platt | **0,1388** | **0,4435** |
| LR | Isotonic | 0,1393 | 0,4506 |
| RF | Aucun | 0,2014 | 0,5945 |
| RF | Sigmoid / Platt | **0,1382** | **0,4415** |
| RF | Isotonic | 0,1390 | 0,4441 |
| XGBoost | Aucun | 0,2405 | 0,6811 |
| XGBoost | Sigmoid / Platt | **0,1379** | **0,4406** |
| XGBoost | Isotonic | 0,1388 | 0,4491 |

Sigmoid est retenu par Brier pour les trois. Les courbes de calibration et les résultats par seuil sont dans `reports/week5/`. Le seuil final LR est **0,225**, maximisant F2 sous la contrainte de projet `FPR validation <= 0,20` (seuils testés de 0,05 à 0,95 par pas de 0,005). Sur validation : précision 0,3796, recall 0,5068, F2 0,4749, FPR 0,1936, FNR 0,4932. Ce plafond expérimental n'a pas de validation bancaire/métier; il ne doit pas être présenté comme une règle d'octroi.

## Résultat du test final

Après choix du modèle, du calibrateur et du seuil sur validation, le test a été évalué une fois. Résultats : Accuracy 0,7506; précision défaut 0,3809; recall 0,5207; F1 0,4400; F2 0,4851; ROC-AUC 0,7033; PR-AUC 0,3675; Brier 0,1380; Log Loss 0,4400. Matrice `[[TN, FP], [FN, TP]]` : `[[6543, 1596], [904, 982]]`. Donc **904 défauts sur 1 886** ne sont pas détectés; le FPR test est 19,61 %. Le test a déjà été consulté en semaine 4, et ce chiffre ne constitue pas une mesure indépendante.

## SHAP et erreurs

Permutation SHAP a expliqué 160 lignes de la validation tardive avec 30 lignes de fond prises sur la période d'entraînement. Les cinq principales contributions moyennes absolues (sur le score de probabilité) sont `CREDIT_TYPE` 0,0727, revenu mensuel 0,0305, dette existante 0,0250, montant demandé 0,0197 et durée 0,0186. Les plots globaux, summary/beeswarm/bar et waterfalls, les codebooks de catégories, et les contributions locales sont sous `reports/week5/`. Contributions associatives et approximatives, non causales.

Les exemples faible, intermédiaire, élevé, faux positif et faux négatif proviennent de validation. Le dossier élevé est un défaut détecté (probabilité 0,5601), avec type de crédit Immobilier (+0,2704), montant demandé (+0,1209) et autres paiements (+0,0902) parmi ses principaux facteurs. Le faux positif est distinct (probabilité 0,7250), avec type Immobilier (+0,2855), dette existante (+0,2340) et montant demandé (+0,1838). Pour le faux négatif (probabilité 0,0849), type Personnel (−0,0407), dette existante (−0,0274) et source Pension (−0,0255) réduisent le score malgré le défaut observé.

Sur les 5 467 lignes de la validation tardive : 4 098 correctes, 858 faux positifs et **511 faux négatifs**. Rappel par genre : F 48,0 %, M 53,1 %; FPR respectifs 19,4 % et 19,4 %. Par âge, le rappel varie de 46,2 % (<=25) à 58,6 % (46–55). Ce sont des descriptions du jeu synthétique et non des preuves de biais dans une population bancaire. Le détail est dans `validation_group_error_rates.csv`.

## Service, version et PostgreSQL

Le pipeline final `models/week5/final_model.joblib` contient prétraitement, LR, calibrateur, seuil, variables, hyperparamètres, bandes de risque et version `week5-1.0.0-d9cd68cbba`. Le service local valide les entrées, score une demande, peut produire SHAP et peut tenter un enregistrement lorsqu'un identifiant et `DATABASE_URL` sont fournis. Les bandes `<0,10`, `[0,10;0,30[` et `>=0,30` sont configurables et expérimentales; aucune décision automatique.

Le DDL additif `database/week5_ml_schema.sql` a été appliqué réellement à la base locale existante `smart_banking_db`. Le cluster PostgreSQL 18.4, trouvé arrêté dans `C:\Program Files\PostgreSQL\18\data`, n'a pas pu démarrer sur 5432 (échec de liaison du socket); il a été lancé sur 5433 par option ponctuelle, sans réinitialisation ni modification persistante du fichier de configuration. L'import des neuf tables brutes a inséré les lignes manquantes et préservé les 50 000 clients identiques déjà présents. Le type BOOLEAN existant pour les indicateurs de remboursements a été conservé et l'importeur traduit les valeurs CSV `0/1`.

Le stockage ML a inséré puis relu avant commit **1 modèle, 2 partitions métriques, 15 492 prédictions** (5 467 validation et 10 025 test) et **60 contributions SHAP**. Des requêtes `psql` après commit ont confirmé ces comptes et les métriques associées. L'URL a été passée en mémoire pendant l'exécution; aucun secret ni `.env` n'a été enregistré. Le démarrage sur 5433 est temporaire et doit être reproduit après l'arrêt de PostgreSQL; voir [la procédure et les comptes vérifiés](database.md). Le test reste celui déjà consulté en semaine 4.

## Tests et reproduction

Suite relancée après les derniers ajustements : **19 tests réussis en 20,60 s**, avec trois avertissements de dépréciation issus des graphiques SHAP de la dépendance. `pip check` ne signale aucune dépendance cassée. Les contrôles couvrent le chargement, prédictions, probabilités, seuils, niveaux de risque, entrées invalides, noms SHAP, partitions chronologiques, cohérence métrique, versionnement, schéma additif et validation hors ligne PostgreSQL.

Commandes du cycle semaine 5 :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe src\ml\train_week5.py --n-iter 6
.\.venv\Scripts\python.exe src\ml\explain_week5.py
.\.venv\Scripts\python.exe src\ml\store_week5_results.py
.\.venv\Scripts\python.exe -m pytest -q
```
