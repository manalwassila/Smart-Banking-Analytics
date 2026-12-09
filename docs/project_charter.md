# Cadrage — Smart Banking Analytics

## Problématique pédagogique

Étudier si des caractéristiques disponibles lors de la demande de crédit permettent de repérer, dans un dataset synthétique marocain, les dossiers associés à `TARGET = 1` (défaut observé dans le scénario simulé). Le résultat attendu est un prototype expérimental d'aide à l'analyse, et non un système réel d'octroi ou de refus.

## Objectifs des semaines 1 à 4

1. Documenter l'origine connue, la structure, les définitions et les limites des neuf tables.
2. Décrire la qualité, les distributions, le déséquilibre et les contrôles temporels sans supprimer automatiquement les valeurs extrêmes.
3. Produire un jeu de données d'entraînement reproductible, un schéma SQL de référence et un import non destructif vers PostgreSQL.
4. Comparer des modèles de référence Logistic Regression, Random Forest et XGBoost avec les mêmes partitions temporelles et les mêmes métriques.

## Cible et unité d'analyse

- Une ligne de `credit_applications.csv` représente une demande principale, identifiée par `SK_ID_CURR`.
- `TARGET = 1` représente un défaut observé dans le scénario synthétique ; `TARGET = 0` signifie qu'aucun défaut n'y est observé. Ce label n'est ni une décision d'octroi ni une probabilité.
- La date de coupure opérationnelle retenue pour ce baseline est l'instant de soumission de la demande, avant tarification/décision et avant tout remboursement.

## Features de référence et hypothèses temporelles

Le baseline utilise le type, montant demandé et durée de la demande, ainsi que les variables brutes de `financial_profiles` listées dans `src/ml/train_model.py`. Le projet traite le profil financier comme une photographie déclarée à l'ouverture du dossier. Cette hypothèse correspond à l'usage voulu dans le scénario, mais les CSV ne fournissent pas de date de validité du profil ; cette disponibilité n'est donc pas prouvable observation par observation.

Les champs de taux et de mensualité estimée, les ratios de demande dont la formule ou le moment de calcul n'est pas spécifié, les tables de remboursement, bureau, historique, actifs, assurance et les scénarios de décision sont exclus du baseline. Leurs horodatages de disponibilité ou leur statut de données post-décision ne sont pas suffisamment établis. `TARGET`, `TARGET_LABEL`, l'identifiant et la date brute ne sont jamais des features.

## Critères d'évaluation

Même séparation temporelle pour les trois modèles : premières 60 % des dates uniques pour l'entraînement, 20 % suivantes pour la validation, et 20 % les plus récentes comme test final. La date reste un métadonnée de partitionnement, pas une feature. Les transformations sont ajustées dans les pipelines sur l'entraînement seulement. Baseline de seuil 0,5, sans optimisation de seuil ni recherche avancée.

Mesures : Accuracy, Precision, Recall de la classe défaut, F1, ROC-AUC, PR-AUC et matrice de confusion ; temps d'entraînement et écarts train-validation comme signaux préliminaires d'overfitting. Le rappel de la classe défaut est un critère important, mais il ne suffit pas seul à choisir un modèle. Aucun résultat synthétique ne démontre une performance bancaire réelle.

## Dataset : provenance connue et limites

Les fichiers `data/raw/README.md` et `dataset_summary.json` décrivent un dataset marocain entièrement synthétique, annoncé comme ne contenant aucune donnée bancaire ou identité réelle. La provenance externe, le générateur, ses paramètres, sa graine et une procédure de validation indépendante ne sont pas présents dans le dépôt ; ils ne sont pas supposés ici.

Si le cahier des charges exige une source publique ou académique réelle, le dataset actuel ne satisfait pas cette exigence : il n'est pas public/observé selon les informations disponibles, et son origine n'est pas traçable. Il faut faire confirmer ce point par l'encadrant avant de présenter les métriques comme une expérience académique sur des données empiriques. Le dataset n'est pas remplacé dans ce projet.

## Limites et usage responsable

- Données, labels et scénarios artificiels : les relations apprises peuvent refléter les règles de génération.
- Les variables sensibles et les catégories personnelles ne sont pas incluses dans le baseline ; aucune analyse de fairness n'est prétendue.
- Les profils financiers sont sans colonne d'instantané ; les historiques exigent des agrégations strictement antérieures à la coupure.
- Les ratios doivent être accompagnés de leurs formules métier et unités validées.
- Aucun score ne doit être utilisé pour accorder, tarifer ou refuser un crédit réel.
