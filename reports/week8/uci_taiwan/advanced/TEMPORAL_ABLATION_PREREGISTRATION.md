# Préenregistrement — dernière ablation temporelle UCI (Semaine 8)

## Question, cible et référence gelée

Question : les résumés séquentiels supplémentaires des six mois historiques améliorent-ils réellement la prévision de défaut du mois suivant sur le benchmark UCI? Le jeu reste exclusivement UCI Taiwan; aucune migration, aucun changement des données synthétiques, aucun accès au holdout historique.

Référence gelée : Random Forest régularisé, ensemble B (23 sources + 44 transformations existantes; 67 variables), hyperparamètres déjà trouvés (`n_estimators=250`, `max_depth=6`, `min_samples_leaf=20`, `min_samples_split=10`, `max_features=0.6`, `class_weight=None`, seed modèle 42). L'évaluation principale utilise les trois plis groupés par profil exact, seed de split 2026, sur les 24 000 lignes développement.

## Convention temporelle à respecter

La documentation UCI donne l'ordre **chronologique ancien → récent** `PAY_6, PAY_5, PAY_4, PAY_3, PAY_2, PAY_0` pour avril → septembre 2005; même ordre pour les montants `BILL_AMT6..1` et `PAY_AMT6..1`. Le champ est nommé `PAY_0` pour septembre, et non `PAY_1`. UCI documente `-1` comme paiement à temps et les valeurs positives comme nombre de mois de retard; la documentation sommaire ne définit pas clairement tous les codes zéro/négatifs. Les transformations de sévérité ne compteront comme retard que les codes strictement positifs, sans attribuer de signification financière supplémentaire aux codes 0 ou -2. Les transformations de ratio paiement/facturation demeurent descriptives : elles ne sont pas interprétées comme couverture contractuelle mensuelle.

Source consultée : [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default), variables X6–X23 et définition du TARGET.

## Découpage des candidats

- **A** : 23 variables UCI sources; ID et TARGET exclus.
- **B** : A + 44 transformations row-locales existantes (catalogue à 67 variables).
- **C** : B + uniquement les nouvelles caractéristiques temporelles définies dans le runner et absentes de B.
- **D** : B + au plus 8 caractéristiques parmi le bloc nouveau, sélectionnées par Mutual Information sur le seul apprentissage extérieur de chaque pli. Pour le pli interne servant au choix du seuil, la sélection est refaite uniquement sur son apprentissage interne, sans lire les étiquettes de sa partition de calibration.

## Modèles et procédure

Comparer Random Forest, LightGBM, XGBoost et HistGradientBoosting avec les configurations déjà archivées, threads limités à un. Même population, plis, encodage et traitement des valeurs manquantes pour A–D. Pas de nouvelle recherche d'hyperparamètres. Rééchantillonnage absent.

Pour chaque pli extérieur, réserver à l'intérieur de l'entraînement une partition groupée pour le seuil. Sélectionner un seuil brut respectant FPR ≤20 % sur cette partition; ajuster et évaluer sur le pli extérieur. Tous les calculs de seuil, sélection D, prétraitements, éventuel early stopping et transformations apprises restent confinés au train du pli extérieur. Le holdout de 6 000 clients est exclu de chaque opération.

## Métrique principale, règle de décision et garde-fous

Métrique principale : Average Precision (AP/PR-AUC) OOF agrégée. Objectif préenregistré pour remplacer la référence : gain apparié moyen d'au moins **+0,010 AP** face à RF-B, et borne basse de l'IC bootstrap groupé apparié 95 % strictement supérieure à 0. Un candidat ne peut être retenu que si le ROC-AUC ne baisse pas de plus de 0,005, le Brier ne s'aggrave pas de plus de 0,005, le rappel au seuil FPR≤20 % ne baisse pas de plus de 2 points et le FPR OOF reste rapporté sans garantie hors échantillon.

IC : bootstrap apparié par profil exact, en rééchantillonnant les groupes entiers dans les prédictions OOF; 1 000 répétitions prévues. Ces IC sont conditionnels aux prédictions et plis observés et ne remplacent pas une cohorte prospective. Le résultat de sélection ne sera jamais présenté comme une validation indépendante.

Métriques descriptives : Accuracy, Precision, Recall, F1, F2, ROC-AUC, AP, Brier, matrices de confusion au seuil 0,5 et au seuil interne à contrainte FPR. Rapporter les résultats par pli, l'ablation A–D, les écarts train-validation disponibles, SHAP exploratoire et les erreurs OOF.

## Décision attendue

Si aucun candidat ne passe tous les critères, conserver RF-B en tant que référence du benchmark, conclure l'optimisation UCI et ne pas produire de nouvel artefact candidat. Même en cas de gain, ne pas modifier l'application, PostgreSQL ou Power BI : la validation du changement de problématique par l'encadrant reste un prérequis.
