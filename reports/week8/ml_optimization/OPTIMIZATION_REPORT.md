# Optimisation — phase complémentaire de la semaine 8

## Ressources et dépendances

Python `.venv` 3.11.9, scikit-learn 1.9.1, pandas 3.1.2, XGBoost 3.2.0, SHAP 0.51.0, sqlparse 0.6.1. Optuna et imbalanced-learn absents; CatBoost/LightGBM absents. Poste : 12 processeurs logiques, 15,73 Go de RAM (environ 4 Go disponibles au début), 3,77 Go libres sur C:. Calculs séquentiels, CPU uniquement, un worker; aucun CSV source copié ou modifié. Le temps cumulé de fit mesuré par famille est 252 s (Random Forest 221 s, Logistic Regression 7 s, XGBoost 24 s); inférence du modèle choisi environ 0,0023 ms par ligne sur le test historique, mesure indicative. Le pic mémoire n’a pas été mesuré.

## Recherche niveau 1

Logistic Regression, Random Forest et XGBoost; A/B; pondération positive activée/désactivée; 3 réglages par strate, donc **12 trials par famille** (36 réglages au total), 3 plis expanding-window groupés par date, soit 108 évaluations train/validation de fold. Les hyperparamètres, scores d’entraînement et de validation par fold, écarts-types et temps sont dans `hyperparameter_search_results.csv`. Seed 42, PR-AUC comme score de recherche. La recherche demeure bornée, pas exhaustive.

Dummy majorité et probabilité a priori comparés dans `dummy_baselines_validation.csv` : accuracy 81,05 %, mais recall défaut nul. La pondération testée ne dépasse pas le F2 du meilleur modèle non pondéré. Over/undersampling et SMOTE/SMOTENC non exécutés (imbalanced-learn absent et profils synthétiques non vérifiés). Calibration sigmoid apprise sur le segment précoce de validation, seuil sur son segment tardif. Sur le segment tardif, probabilités brutes : Brier 0,138698 / log loss 0,443391; sigmoid : 0,138708 / 0,443450; isotonic : 0,139128 / 0,450296. L’isotonic dégrade aussi PR-AUC (0,3561) et dépasse FPR 20 % au seuil comparable. Le non calibré et sigmoid sont proches; sigmoid est conservé pour cohérence avec le baseline. Aucun ensemble n’est testé dans cette passe.

## Critère et sélection

Règle fixée avant l’évaluation du test : F2 maximal sur validation tardive, avec FPR ≤20 %; remplacement exigeant F2 au moins +0,01, PR-AUC supérieur, Brier ne se dégradant pas de plus de 0,005 et respect du FPR. Comparaison sur les mêmes 5 467 demandes.

Le meilleur candidat est **A Logistic Regression non pondérée**, C=10, calibrage sigmoid, seuil 0,220. Validation : F2=0,4763, PR-AUC=0,3782, ROC-AUC=0,6924, Brier=0,13871, FPR=19,86 %. Référence semaine 5 : F2=0,4749, PR-AUC=0,3771, ROC-AUC=0,6934, Brier=0,13882, FPR=19,36 %. Gain F2 +0,0014 (0,14 point) et ROC-AUC légèrement inférieur; le seuil de +0,01 n’est pas atteint. Le meilleur B XGBoost augmente PR-AUC mais baisse F2, voir l’ablation. Le modèle semaine 5 reste actif; aucun modèle candidat n’est sauvegardé comme version utilisable.

Les points de fonctionnement sont détaillés dans `threshold_operating_points.csv`. Sous FPR ≤10 %, le F2 tombe à 0,347 (recall 32,9 %); sous 20 %, F2=0,476 (recall 51,1 %); sous 30 %, F2=0,500 (recall 58,5 %). Le F2 sans contrainte monte à 0,555 au prix d’un FPR de 73,3 %, tandis que maximiser le recall seul prédit presque tous les dossiers comme défaut. Aucun coût hypothétique n’est présenté comme coût bancaire réel.

Le test historique avait déjà été consulté lors des phases précédentes. Ses métriques figurent à titre descriptif uniquement et ne déterminent aucun choix.
