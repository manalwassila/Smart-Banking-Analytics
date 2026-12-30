# Rapport — phase complémentaire d’amélioration avancée de la semaine 8

## A. Dataset

Neuf CSV, 1 282 500 lignes, 50 000 clients/demandes, 102 variables documentées et 9 438 défauts (`TARGET=1`, 18,876 %). Qualité par table/variable : `data_quality_summary.json`, `feature_audit.csv`, distributions dans `categorical_distributions.csv`. Aucune ligne complète dupliquée et aucun manquant dans les tables d’entrée du modèle; 18 009 valeurs manquantes se trouvent dans `decision_scenarios`, exclue. Les répétitions de clé dans les historiques mensuels sont attendues. Trois identités des montants agrégés sont exactes sur les CSV. Valeurs négatives conservées et auditées; leur interprétation demeure prudente.

12 variables baseline et 10 dérivées comparées; 12 features baseline restent autorisées. Les historiques, snapshots enrichis, champs post-décision et scénarios ont été écartés pour date as-of non prouvée, sémantique/formule incertaine, identifiant ou fuite. Le générateur de données n’étant pas documenté, le bruit de TARGET ne peut pas être isolé.

## B. Entraînement

Logistic Regression, Random Forest et XGBoost; sets A/B; stratégies pondérée/non pondérée; 12 trials par famille (36 réglages au total), 3 plis temporels expanding-window (108 évaluations de fold), seed 42, CPU séquentiel, un worker. `hyperparameter_search_results.csv` contient paramètres, scores train/CV et écarts. Le fit cumulé chronométré a pris 252 s : Random Forest 221 s, Logistic Regression 7 s et XGBoost 24 s. Optuna et imbalanced-learn absents; CatBoost/LightGBM non installés. Dummy majorité et a priori inclus. La baseline majorité a 81,05 % d’accuracy mais ne détecte aucun défaut. Aucun SMOTE/over/undersampling.

Train : 30 085 (2023-01-01–2024-10-18); validation : 9 890 (2024-10-19–2025-05-25); test historique : 10 025 (2025-05-26–2025-12-30). Calibration sigmoid sur segment précoce de validation; choix du seuil sur la fenêtre tardive. Le test historique a déjà été consulté lors des phases antérieures.

## C. Résultats

Meilleur candidat de validation : **A Logistic Regression non pondérée**, C=10, seuil 0,220. Accuracy 74,63 %, precision 37,54 %, recall 51,06 %, F1 43,27 %, F2 47,63 %, ROC-AUC 69,24 %, PR-AUC 37,82 %, balanced accuracy 65,60 %, spécificité 80,14 %, MCC 0,280, Brier 0,13871, log loss 0,44345, FPR 19,86 %, FNR 48,94 %. Matrice TN=3 551, FP=880, FN=507, TP=529.

Semaine 5 sur les mêmes 5 467 observations, seuil 0,225 : accuracy 74,96 %, precision 37,96 %, recall 50,68 %, F1 43,41 %, F2 47,49 %, ROC-AUC 69,34 %, PR-AUC 37,71 %, Brier 0,13882, log loss 0,44351, FPR 19,36 %. Matrice TN=3 573, FP=858, FN=511, TP=525. Le candidat trouve 4 défauts de plus, avec 22 fausses alertes supplémentaires. Gain F2 +0,0014, contre +0,01 exigé.

Le meilleur candidat B XGBoost non pondéré donne F2=0,4745, PR-AUC=0,3969, ROC-AUC=0,7046 et Brier=0,13695. Il améliore la discrimination et Brier mais pas le F2. Le test historique affiche des chiffres descriptifs dans `final_test_metrics.csv`; par exemple, le candidat A au seuil 0,220 obtient F2=0,4900 contre 0,4851 pour semaine 5. Ce test avait déjà été consulté, n’est pas indépendant, et n’a déterminé aucune sélection.

## D. Décision

Seuil exploratoire du meilleur candidat : 0,220; FPR de validation 19,86 %. Le gain F2 reste très inférieur au gate préétabli et l’ROC-AUC recule légèrement. Aucun nouveau modèle n’est intégré ou sauvegardé comme version active; le modèle semaine 5 reste utilisé.

Calibration sur la validation tardive distincte : raw Brier/log loss 0,138698/0,443391; sigmoid 0,138708/0,443450; isotonic 0,139128/0,450296. Les scores raw et sigmoid sont proches; isotonic dégrade PR-AUC et franchit la limite FPR au seuil commun. Le modèle semaine 5 conserve son sigmoid et le seuil 0,225. Le détail par méthode est dans `calibration_comparison.csv`.

Compromis de seuil : FPR ≤10 % donne recall 32,9 % et F2 0,347; FPR ≤20 % donne recall 51,1 % et F2 0,476; FPR ≤30 % donne recall 58,5 % et F2 0,500. Sans contrainte FPR, F2=0,555 mais FPR=73,3 %. Les erreurs n’ont pas de coût bancaire réel validé; aucun coût n’est supposé. Détails : `threshold_operating_points.csv`.

## E. Intégration technique

Application inchangée; version semaine 5 `week5-1.0.0-d9cd68cbba`, seuil 0,225 reste active. Historique PostgreSQL et rapport Power BI inchangés. La validation TMDL a vérifié 29 tables, 28 relations et 142 expressions DAX; tests PBIR inclus dans pytest. Aucun refresh ni inspection Power BI Desktop. Le script BI n’a pas pu se connecter à PostgreSQL (timeout), état opérationnel non confirmé dans cet environnement; aucune migration/modification n’a été tentée.

SHAP LinearExplainer porte sur le score brut avant sigmoid; ce n’est pas une décomposition exacte de la probabilité calibrée ni une relation causale. Figures et explications dans `figures/`, importance globale dans `shap_global_importance.csv`. Suite `.venv` : **47 tests réussis**, trois avertissements SHAP de dépréciation. Branche `feature/ml-advanced-optimization`; aucun commit ni push.

## F. Conclusion scientifique

Douze trials par famille ne constituent pas une preuve d’un plafond intrinsèque des données. Dans cette recherche, les ratios améliorent PR-AUC, mais ni ratios ni boosting n’améliorent assez le F2 face au baseline semaine 5. Sans méthode de génération documentée, il est impossible de séparer manque de signal et bruit de cible. Une validation externe indépendante est nécessaire avant toute interprétation réelle; l’outil ne doit pas prendre automatiquement des décisions de crédit.

## Complément scientifique — 13 décembre 2026

L’audit élargi, le statut des techniques restantes et la décision de poursuite sont consignés dans [SCIENTIFIC_DIAGNOSTIC.md](SCIENTIFIC_DIAGNOSTIC.md). L’étude documentaire des benchmarks externes, sans téléchargement, se trouve dans [REFERENCE_DATASETS.md](REFERENCE_DATASETS.md). La recherche XGBoost B de 30 réglages temporels est dans `xgboost_b_30trial_search.csv`; son meilleur CV AP est 0,36435 ± 0,01281. L’évaluation finale de ce réglage, de ROS/RUS et des ensembles n’a pas été achevée; aucun résultat de ces méthodes n’est revendiqué. La validation mensuelle uniquement (sans test) est dans `validation_monthly_performance.csv`. Les modèles actifs et composants downstream n’ont pas été modifiés. Les 47 tests existants réussissent.


## Addendum — résultats de la poursuite contrôlée

La comparaison des expériences supplémentaires est dans `advanced_experiment_results.csv`. Sur la validation tardive commune de 5 467 dossiers, XGBoost B (30 configurations), Random Oversampling, Random Undersampling, Soft Voting, Weighted Voting et stacking temporel atteignent respectivement F2 0,47353; 0,47581; 0,47390; 0,46790; 0,47245; 0,46561. Aucun ne bat de façon pertinente le baseline semaine 5 (F2 0,47494) ni le gate +0,01. CatBoost, LightGBM, SMOTE/SMOTENC et Optuna restent non exécutés, faute de paquets disponibles hors ligne.

L’ablation point-in-time constitue le résultat déterminant : B + bureau et remboursements strictement antérieurs à la demande, plus l’historique crédit antérieur et les ratios déterministes, atteint F2 0,77677, PR-AUC 0,80759, ROC-AUC 0,92301, Brier 0,07365, FPR 17,40 %. Il franchit le gate sur la même période de validation. Cette amélioration est conditionnelle : il s’agit de données synthétiques, et la documentation ne prouve pas que les tables historiques étaient disponibles telles quelles au moment de l’octroi. Le détail des filtres, de la couverture, des ablations, des périodes, des courbes d’apprentissage et de SHAP est dans `SCIENTIFIC_DIAGNOSTIC.md` et les fichiers `point_in_time_*`.

Un artefact candidat isolé et une route opt-in sans persistance sont préparés. Le modèle semaine 5 reste actif; la migration SQL est un fichier préparatoire non exécuté. Les tables Power BI dédiées au candidat n’altèrent pas les tables S6 existantes. Aucun dataset externe n’a été téléchargé; le téléchargement comparatif nécessite encore l’autorisation explicite demandée. Aucun test n’a été utilisé pour la sélection. Aucun commit/push n’a été effectué.

## Décision finale après audit de disponibilité

Le candidat PIT atteint F2=0,77677 et ROC-AUC=0,92301 sur la validation tardive (5 467 demandes) et passe le gate interne. Toutefois, le dataset de 50 000 clients est synthétique; les fichiers n’apportent ni générateur auditable ni journaux `available_at`/capture/ingestion. Les filtres de dates démontrent seulement que les événements enregistrés ont une date antérieure, pas que les valeurs étaient effectivement accessibles au moment de l’octroi. Le segment tardif a aussi servi à sélectionner le seuil et comparer les groupes; il ne constitue pas une confirmation prospective indépendante. Donc absence de fuite sémantique et disponibilité ne sont pas suffisamment démontrées pour intégration.

Le rapport complet est `FINAL_CANDIDATE_AUDIT.md`. Le modèle semaine 5 reste actif et préservé comme solution de repli; le candidat reste isolé dans `models/week8_optimized/`. L’API candidate et les tables Power BI dédiées ont été retirées. Aucune migration semaine 8 n’a été appliquée à PostgreSQL. Le benchmark externe est annulé et aucun jeu n’a été téléchargé. Aucun commit/push n’a été fait.

## Poursuite ciblée — comparaison A à E et modèles scikit-learn

La matrice complète de 43 candidats et contrôles, incluant variantes pondérées, métriques, hyperparamètres, variables et confusions, est dans `week8_all_candidates_metrics.csv`. Les nouveaux arbres ExtraTrees/HistGradientBoosting ont été testés sans nouvelle dépendance; les contrôles A/B et expériences XGBoost/resampling/ensembles antérieurs ont été réutilisés. L’analyse des 48 champs et les 10 variables à risque élevé sont dans `feature_availability_audit_48.csv`.

Le meilleur seuil à FPR≤20 % est E/HistGradientBoosting (F2 0,7793; Accuracy 0,8447; Recall 0,8649; Precision 0,5583; ROC-AUC 0,9284; PR-AUC 0,8130; 709 FP, 140 FN). D*/HGB reste proche. Ces ensembles sont expérimentaux parce que la disponibilité des historiques et snapshots financiers n’est pas auditée. Le sous-ensemble des trois champs documentés à l’intake ne dépasse pas F2=0,4694. Le modèle actif semaine 5 et les systèmes aval restent inchangés.

Le rapport final détaillé est `WEEK8_FINAL_CANDIDATES_REPORT.md`. Aucun dataset externe n’a été téléchargé; aucun commit/push n’a été fait.

## Audit qualité des données — 13 décembre 2026

Le rapprochement reproductible confirme 365 716 incohérences de `PAYMENT_DELAY_DAYS` parmi les remboursements strictement antérieurs à la demande. Toutes sont des lignes avec `DUE_DATE = PAYMENT_DATE` et une valeur source négative de −1 à −10; hors de ce motif, les valeurs correspondent aux dates. Le générateur et l'origine de cette convention ne sont pas présents dans le dépôt. Une différence calendaire dérivée est archivée séparément, mais demeure non approuvée comme feature. Les 12 entrées actives ont également été revues : trois sont sémantiquement des champs de demande sans journal de saisie, et neuf sont des snapshots financiers sans date as-of.

Voir [DATA_PROVENANCE_AND_QUALITY_AUDIT.md](DATA_PROVENANCE_AND_QUALITY_AUDIT.md), [source_data_quality_findings.json](source_data_quality_findings.json), [audit des 12 variables actives](active_model_12_availability.csv), [associations historiques descriptives](source_target_associations_descriptive.csv) et la couche dérivée non destructive dans `derived/repayments_date_derived.csv`. Aucun réentraînement ni changement du modèle actif n'a été justifié.
