# Analyse des erreurs — phase complémentaire de la semaine 8

Analyse sur la fenêtre tardive de validation (5 467 demandes), candidat Logistic Regression A non pondéré, seuil 0,220. Le test historique n’est pas utilisé pour cette analyse.

- Vrais positifs : 529; faux négatifs : 507.
- Vrais négatifs : 3 551; faux positifs : 880.
- Recall défaut : 51,06 %; FPR : 19,86 %.

À population identique, le modèle semaine 5 compte TP=525, FN=511, TN=3 573 et FP=858. Le candidat détecte 4 défauts de plus, avec 22 fausses alertes supplémentaires. Il manque encore 48,94 % des défauts de cette fenêtre.

`false_negative_analysis.csv` et `false_positive_analysis.csv` contiennent les profils des erreurs; leurs identifiants sont synthétiques et ne servent pas de prédicteurs. `subgroup_evaluation.csv` compare les types de crédit avec au moins 100 demandes. Les attributs démographiques ou sensibles sans date as-of ne sont pas employés; ces résumés ne démontrent aucune causalité et ne remplacent pas une évaluation d’équité complète.
