# Feature engineering — phase complémentaire de la semaine 8

## Jeux comparés

- **A — baseline :** les 12 features de semaine 5, avec l’hypothèse déclarée que le snapshot financier est disponible à l’intake; aucune date as-of ne la prouve.
- **B — ratios :** A plus 10 calculs déterministes : revenu du ménage, engagements mensuels, revenu disponible, dette/revenu annuel, engagements/revenu, montant demandé/revenu annuel, épargne/montant demandé, solde/revenu, part de revenu additionnel et dépenses/revenu.
- **C — historiques point-in-time :** exclus faute de règle as-of démontrée; les remboursements peuvent être postérieurs à la demande.
- **D — sélection optimisée :** non créée; A/B sont évalués par validation temporelle et ne franchissent pas le gain requis.

Formules : `feature_definitions.csv`; pipeline reproductible : `src/ml_optimization/run_optimization.py`. Divisions par zéro et infinis deviennent manquants, imputation ajustée dans les folds. Aucun taux hypothétique ni champ post-décision n’est utilisé.

## Ablation après recherche niveau 1

Les 12 trials par famille (A/B, pondération activée/désactivée) donnent le meilleur F2 de validation à **A Logistic Regression non pondérée** : F2=0,4763, PR-AUC=0,3782, ROC-AUC=0,6924, Brier=0,13871. Le meilleur B en F2 est XGBoost non pondéré : F2=0,4745, PR-AUC=0,3969, ROC-AUC=0,7046 et Brier=0,13695. B augmente la PR-AUC et baisse le Brier, mais baisse le F2 d’environ 0,0018 face au meilleur A; face au modèle semaine 5, le gain maximal est seulement +0,0014 sur A.

**Décision :** les dix indicateurs restent expérimentaux et ne sont pas intégrés. La liste active demeure la allowlist A de semaine 5.
