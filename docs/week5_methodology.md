# Semaine 5 — optimisation, calibration et explicabilité

## Périmètre et prudence d'interprétation

Ce travail poursuit les modèles de référence de semaine 4 sans remplacer le dataset ni écraser leurs fichiers. Les nouveaux pipelines et résultats sont isolés dans `models/week5/` et `reports/week5/`. Les CSV sources sont lus uniquement. Les résultats sont des expériences sur un jeu synthétique; ils ne caractérisent pas les clients d'une banque réelle et ne justifient aucune décision de crédit automatisée.

## Optimisation et validation temporelle

Le découpage externe reste identique au baseline : les dates uniques sont rangées chronologiquement en environ 60 % train, 20 % validation et 20 % test. Une validation croisée expanding-window à trois plis, groupée par date, est créée exclusivement dans le train externe. `RandomizedSearchCV` évalue un petit ensemble reproductible de six candidats par famille sur F2, sans test et sans mélange temporel. Les transformations de prétraitement restent dans les pipelines, donc chaque pli ajuste imputation/encodage sur son entraînement uniquement.

La grille LR couvre C, class_weight et L2/LBFGS; Random Forest couvre le nombre d'arbres, profondeur, split/leaf, max_features et pondération; XGBoost couvre nombre d'arbres, learning rate, profondeur, min_child_weight, subsample, colsample, gamma et régularisation. Les espaces sont déclarés dans `src/ml/train_week5.py` et six configurations au plus sont essayées par algorithme (option `--n-iter`). Le déséquilibre est traité par `class_weight` ou `scale_pos_weight` dans les modèles; SMOTE n'est pas appliqué, car les modèles et validations temporelles sont pondérés et une synthèse d'observations peut altérer la sémantique du petit dataset. Aucun suréchantillonnage hors pipeline n'est fait.

## Calibration et choix du seuil

La validation externe est divisée chronologiquement : une première fenêtre ajuste les calibrateurs (aucune donnée de test), puis la fenêtre ultérieure compare probabilités non calibrées, sigmoid/Platt et isotonic via Brier score. Les seuils sont ensuite étudiés sur cette fenêtre tardive; le seuil opérationnel expérimental maximise F2 sous la contrainte de projet d'un taux de faux positifs validation inférieur ou égal à 20 %. Les égalités préfèrent précision puis seuil plus élevé. Ce plafond rend visible le coût en fausses alertes, mais n'est pas approuvé par une équipe métier et ne doit pas être repris comme politique de crédit. La table CSV contient précision, recall, F1, F2, FPR et FNR pour la grille de seuils.

Les probabilités de tous les modèles candidats sont évaluées avant et après calibration sur la fenêtre d'évaluation tardive avec Brier score, log loss et courbes de calibration. Le calibrateur retenu est celui qui minimise Brier sur cette fenêtre, après son ajustement dans la fenêtre précédente. Cette évaluation sert à la sélection; elle n'est donc pas une validation indépendante.

## Modèle final, test et limite méthodologique

Le modèle, la méthode de calibration et le seuil sont sélectionnés sur validation. Le pipeline sélectionné est ensuite mesuré une seule fois sur le test chronologique préservé. Le jeu test avait déjà été consulté durant la semaine 4 : les métriques semaine 5 sur ce test ne sont donc pas une évaluation externe indépendante. Le modèle final est sérialisé avec le pipeline complet, le calibrateur, la liste des variables, le seuil expérimental et les niveaux de risque configurables.

## SHAP et erreurs

Les graphiques et exemples SHAP sont calculés sur un échantillon fixe de 160 demandes de la fenêtre tardive de validation; le fond de 30 profils provient uniquement des dates du train. `PermutationExplainer` travaille sur les colonnes brutes (numériques et catégories codées de façon réversible) afin de restituer les noms métier originaux. Les contributions expliquent les variations du score du modèle, pas des effets causaux. Les cas faible/intermédiaire/élevé ainsi qu'un faux positif et un faux négatif sont exportés avec leurs principaux facteurs et waterfalls.

L'analyse d'erreurs et des groupes utilise la validation seulement. Elle détaille les faux négatifs, faux positifs, rappel et faux positifs par type de crédit, source de revenu, revenu, âge, genre, éducation et emploi, en excluant les groupes de moins de 30 lignes. Les écarts observés ne constituent pas une preuve de biais bancaire sur une population réelle.

## Service de prédiction

`src/ml/prediction_service.py` fournit un service Python local (pas d'API web). Il exige exactement les variables autorisées, renvoie la probabilité, la classe selon le seuil et un niveau de risque indicatif (`faible < 0,10`, `intermédiaire < 0,30`, `élevé >= 0,30`). Une option génère des contributions SHAP approximatives. Le service est un outil d'aide à l'analyse humaine; il n'accepte ni ne refuse un dossier.

## PostgreSQL

`database/week5_ml_schema.sql` ajoute le registre des modèles, métriques, prédictions et explications, avec contraintes, clés étrangères et index. `src/ml/store_week5_results.py` valide les artefacts hors ligne, puis peut les charger transactionnellement avec `--load`. Les insertions sont append-only et idempotentes sur les clés métier; aucune ligne existante n'est mise à jour ni supprimée. L'intégration réelle exige une base préexistante avec le schéma de base et un `DATABASE_URL`. À ce jour, la connexion locale sur `localhost:5432` ne répond pas : seul le contrôle/paquet hors ligne est vérifié.

## Fichiers générés

- `models/week5/`: modèle final, trois modèles optimisés, fond SHAP et codebook catégorie.
- `reports/week5/`: recherche d'hyperparamètres, comparaison avant/après, métriques validation/test, analyse des seuils, calibration, métriques d'erreur/groupes, SHAP et exemples.
- `docs/week5_results.md`: résultats chiffrés de l'exécution actuelle.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe src\ml\train_week5.py --n-iter 6
.\.venv\Scripts\python.exe src\ml\explain_week5.py
.\.venv\Scripts\python.exe src\ml\store_week5_results.py
.\.venv\Scripts\python.exe -m pytest -q
```

Pour écrire dans PostgreSQL, configurer `.env` à partir de `.env.example`, vérifier la base et son schéma existants, puis exécuter `src\ml\store_week5_results.py --load`. La commande n'a pas été exécutée avec le serveur actuellement indisponible.
