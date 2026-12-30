# Semaine 8 — dernière analyse ciblée UCI Taiwan et plan de migration

**Statut :** analyse OOF terminée; pas de nouvelle recherche d'hyperparamètres; migration définitive non lancée. Le benchmark demeure isolé du dataset synthétique actif. Le holdout historique de 6 000 lignes, déjà consulté lors d'une phase précédente, n'a pas été utilisé ici pour sélectionner, réentraîner, analyser les erreurs ou calculer une métrique.

## Décision exécutive

Le meilleur candidat selon le critère de classement retenu dans la validation groupée, l'Average Precision (AP), est le **Random Forest régularisé** : AP OOF 0,55759 et ROC-AUC 0,78486 sur les 24 000 lignes de développement. Il devance LightGBM de criblage de seulement 0,00050 AP. Les plages d'incertitude par bootstrap groupé se recouvrent largement et les plis ne classent pas systématiquement les deux modèles dans le même ordre. Cette première place est donc un choix de champion expérimental, **pas une supériorité fiable démontrée**.

Je conserve ce candidat dans `models/uci_taiwan/advanced/uci_taiwan_grouped_cv_winner.joblib`, accompagné de son manifeste. Il s'agit d'un réajustement sur les seuls 24 000 dossiers de développement avec les paramètres déjà retenus; aucun nouvel essai ni score de test n'a été produit. Le seuil de 0,5 est conservé comme seuil conventionnel, pas comme seuil métier optimisé. L'artefact est isolé et ne remplace pas le modèle actif.

**Conclusion scientifique :** aucune amélioration fiable supplémentaire n'est établie avec le jeu et les transformations déjà essayés. La limitation observée tient surtout à la faible séparabilité des profils présentant peu ou pas de retards historiques, aux erreurs de décision dues au seuil, et à l'absence de date individuelle permettant une validation sur des cohortes futures. Les résultats ne démontrent pas que la cible est bruitée; ils montrent seulement qu'une partie importante des résultats reste indéterminée à partir des variables observées.

## Protocole et périmètre des chiffres

- 24 000 dossiers de développement, validation croisée à trois plis stratifiée et groupée par profil identique sur les 23 variables sources. Aucun profil exact ne traverse deux plis.
- Le jeu réservé historique de 6 000 dossiers est exclu. Ce holdout avait été consulté antérieurement et n'est donc pas une nouvelle validation indépendante.
- Les résultats OOF sont issus de la même campagne ayant comparé plusieurs modèles/configurations; ils comportent un biais possible de sélection. Les intervalles bootstrap ci-dessous sont conditionnels aux prédictions OOF déjà sauvegardées et n'incluent ni incertitude d'ajustement ni incertitude de sélection.
- Aucun timestamp propre à chaque client n'existe dans ce dataset. Les six mois sont des périodes relatives communes; l'évaluation ne peut pas mesurer le transport vers une cohorte future.

## Erreurs au seuil 0,5

Les matrices ci-dessous agrègent les prédictions OOF du développement. Ordre : `[[TN, FP], [FN, TP]]`.

| Candidat | AP | ROC-AUC | Accuracy | Precision | Recall | F1 | F2 | Matrice de confusion |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Random Forest régularisé, sélectionné par AP | 0,55759 | 0,78486 | 82,24 % | 69,33 % | 35,34 % | 46,81 % | 39,18 % | `[[17 861, 830], [3 433, 1 876]]` |
| LightGBM criblage | 0,55709 | 0,78724 | 82,19 % | 68,13 % | 36,64 % | 47,65 % | 40,37 % | `[[17 781, 910], [3 364, 1 945]]` |

Pour la forêt sélectionnée, **3 433 des 5 309 défauts de la portion OOF sont manqués** au seuil 0,5; 830 non-défaillants sont signalés à tort. Cela fait environ 80 % des erreurs de classification de type faux négatif. LightGBM gagne 81 vrais positifs et produit 80 faux positifs de plus, tout en ayant un AP inférieur de 0,00050. Ce compromis ne justifie pas de prétendre qu'un modèle est globalement meilleur dans tous les usages.

### Profils difficiles

Analyse descriptive réalisée en joignant les seules prédictions OOF aux caractéristiques des lignes de développement, sans publier de lignes client individuelles.

- **Retard historique absent :** 1 826 faux négatifs de la forêt proviennent des 1 830 défauts dont aucun des six codes historiques ne dépasse zéro. Le modèle détecte seulement 4 de ces 1 830 défauts au seuil 0,5. Ce sous-groupe représente 53 % des faux négatifs de la forêt. Les caractéristiques historiques de retard sont dominantes, mais ne permettent naturellement pas de détecter la majorité de ces dossiers.
- **Retard courant récent marqué :** pour `PAY_0 = 2`, 591 des 655 dossiers non-défaillants sont classés positifs (FPR de sous-groupe 90,2 %); pour `PAY_0 = 3`, 53 des 57 non-défaillants sont classés positifs. Ces valeurs décrivent des faux positifs dans des groupes à risque élevé, pas une preuve de mauvaise qualité de la cible : le modèle ne peut pas déterminer avec certitude lesquels de ces profils ne feront pas défaut le mois suivant.
- **Retard répétitif :** le rappel OOF de la forêt progresse avec le nombre de mois historiques en retard, de 0,2 % pour zéro retard à 88,8 % pour six mois. La FPR augmente également fortement, jusqu'à 78,5 % pour six mois de retard. Le signal sépare des groupes de risque, mais leurs issues restent hétérogènes.
- **Utilisation et limite :** les erreurs sont plus fréquentes lorsque le ratio moyen relevé/limite est bas; le rappel est 17,5 % pour un ratio entre 0 et 0,25, contre 49,2 % entre 0,75 et 1. Les rappels sont également plus faibles dans les quartiles de limite supérieurs. Ce sont des associations descriptives, non des effets causaux ni des recommandations de crédit.
- Les erreurs les plus proches du seuil comprennent des clients défaillants avec retards répétés, tandis que des faux négatifs de faible score ont souvent zéro retard historique. Cette distinction motive une analyse d'incertitude/coût et de variables disponibles, pas une modification de TARGET.

Les tableaux reproductibles sont dans `advanced/oof_error_confusion_summary.csv`, `advanced/oof_error_subgroup_summary.csv` et `advanced/error_probability_profile_summary.csv`.

## Stabilité et incertitude

| Candidat / mesure | Pli 1 | Pli 2 | Pli 3 | Moyenne OOF | IC bootstrap 95 % groupé* |
|---|---:|---:|---:|---:|---:|
| Random Forest — AP | 0,5693 | 0,5432 | 0,5713 | 0,55759 | [0,5430; 0,5736] |
| LightGBM — AP | 0,5730 | 0,5397 | 0,5691 | 0,55709 | [0,5417; 0,5731] |
| Random Forest — ROC-AUC | 0,7875 | 0,7804 | 0,7877 | 0,78486 | [0,7777; 0,7922] |
| LightGBM — ROC-AUC | 0,7902 | 0,7811 | 0,7909 | 0,78724 | [0,7799; 0,7944] |

\* 1 000 rééchantillonnages bootstrap des profils sources exacts, à partir des prédictions OOF sauvegardées. Les intervalles des deux modèles se chevauchent presque entièrement; ils ne constituent pas un test comparatif d'hypothèse et ne corrigent pas le biais de sélection parmi les candidats.

La variation inter-plis (AP environ 0,028–0,032 entre le plus bas et le plus haut pli) est beaucoup plus large que l'écart AP moyen entre les deux champions. Le résultat varie donc selon les profils écartés du pli d'apprentissage. Les taux de faux négatifs à 0,5 sont également élevés et homogènes entre plis. À titre de politique distincte, LightGBM avec seuil appris à l'intérieur de chaque pli sous contrainte FPR≤20 % obtient en moyenne un rappel de 63,6 %, précision de 47,4 %, F2 de 59,5 % et FPR externe de 20,1 %; le seuil appris ne garantit pas exactement 20 % sur un autre échantillon. Ces seuils ne changent pas ROC-AUC ni AP.

## Historiques financiers : transformations couvertes et pistes résiduelles

Les 67 caractéristiques déjà étudiées comprennent les 23 sources, les montants de relevés et paiements rapportés à la limite, des sommes/moyennes/maxima/écarts-types, des ratios paiements/relevés, le nombre et la sévérité des retards, le statut récent et son écart au statut le plus ancien, ainsi que des variations mensuelles absolues et relatives des relevés et montants payés. Le Feature Engineering large a été évalué; son amélioration face aux variables brutes est faible et instable. Les niveaux de retard récents et cumulés dominent permutation et SHAP.

Des transformations séquentielles **ne figurent pas dans le catalogue actuel** et demeurent des hypothèses, pas des gains établis : pente robuste et volatilité des soldes/paiements sur six mois; nombre de mois consécutifs en retard; durée depuis le premier/dernier retard et transitions de sévérité; persistance ou aggravation des retards; tendances séparées sur fenêtres récentes et anciennes; variation d'utilisation de limite; transformations `log1p` signées pour les montants très asymétriques. Toute nouvelle dérivation doit respecter le sens documentaire des colonnes mensuelles, être définie avant sélection, rester row-local et être évaluée dans une validation groupée imbriquée. Aucun ordre temporel de remboursement ou taux de couverture contractuelle ne doit être inventé à partir de colonnes dont l'alignement contractuel n'est pas documenté.

La seule prochaine expérience qui serait justifiable, si l'encadrant veut prolonger le benchmark, est une **ablation pré-enregistrée et bornée** d'un bloc unique de variables séquentielles (tendances, persistance et transition), comparée au modèle gelé sur les mêmes plis groupés, avec incertitude appariée. Pas de nouvelle recherche d'hyperparamètres ni de réutilisation du holdout. La répétition des balayages déjà réalisés n'est pas recommandée.

## Modèle UCI conservé

La forêt aléatoire régularisée a été réajustée sur le seul ensemble de développement, 24 000 lignes, après sa première place au classement AP OOF. Paramètres déjà évalués : `n_estimators=250`, `max_depth=6`, `min_samples_leaf=20`, `min_samples_split=10`, `max_features=0.6`, `class_weight=None`, graine modèle 42 (graine de partitionnement groupé 2026). Prétraitement du pipeline : imputation médiane et indicateurs de manque pour variables numériques; imputation modale et one-hot encoding pour variables catégorielles; les statistiques d'imputation et l'encodeur sont ajustés sur les seules données de développement. Seuil emballé : 0,5.

Artefact : `models/uci_taiwan/advanced/uci_taiwan_grouped_cv_winner.joblib` (754 580 octets) et manifeste `models/uci_taiwan/advanced/model_manifest.json`. Ce modèle est un **candidat de benchmark isolé**, pas le modèle actif; sa performance OOF reste la référence de sélection et le refit final ne reçoit aucun score de validation/test supplémentaire. L'ancien artefact UCI reste intact.

## Plan de migration, à exécuter seulement après validation de l'encadrant

### 0. Porte de décision académique

Obtenir l'accord explicite de l'encadrant sur le changement d'objet : défaut de paiement de carte de crédit à Taïwan le mois suivant, et non risque de défaut d'un prêt bancaire marocain. Les résultats UCI ne doivent pas être présentés comme marocains, comparés numériquement aux scores synthétiques comme s'ils partageaient une cible, ni vendus comme validation du modèle métier. Tant que cette porte n'est pas franchie, le modèle existant reste actif et le candidat UCI demeure isolé.

### 1. Sauvegarde et environnement isolé

- Créer, à l'autorisation, une branche dédiée depuis l'état courant; conserver la branche et les données synthétiques comme version de repli. Ne supprimer aucun historique, fichier brut ni schéma.
- Ajouter une configuration de source explicite `dataset_profile=uci_taiwan_credit_card`, distincte de celle du dataset synthétique. Conserver la source UCI, son attribution CC BY 4.0, ses empreintes et le manifeste du modèle.
- Préparer un mode de retour arrière vérifiable vers la version active; pas de bascule automatique.

### 2. Données et PostgreSQL

- Créer un schéma isolé, par exemple `uci_taiwan`, plutôt que de charger ces dossiers dans `credit_applications`, `credit_history` ou les tables métier existantes. Garder les noms des variables sources et les métadonnées de définition/unité; documenter explicitement les périodes relatives et l'absence de date de demande individuelle.
- Séparer les lignes avec cible des entrées utilisées pour la simulation/scoring : TARGET ne doit jamais être exposée comme champ de saisie ou prédicteur. Les réponses de modèle historisées doivent référencer le dataset, la version de modèle, le seuil et le contexte (`benchmark`, `simulation`), sans se mélanger aux prédictions du modèle actif.
- Charger la table source dans une table de staging, vérifier 30 000 lignes, unicité de l'identifiant, valeurs catégorielles, cible, empreinte, puis publier par transaction une table de référence versionnée. Garder les tables/schémas du dataset actuel inchangés pendant la validation.
- Recréer les vues BI utiles sous le schéma isolé; ne pas faire croire que les six périodes communes sont six observations longitudinales client.

### 3. Backend et application web

- Ajouter un mode/drapeau explicite « benchmark UCI Taiwan » utilisant le manifeste du candidat, tout en gardant le design visuel partagé. Les champs du formulaire doivent correspondre exactement aux variables UCI et à leurs codes documentés; ne pas réutiliser les champs MAD, produits ou durées du simulateur marocain.
- Présenter la sortie comme probabilité expérimentale de défaut carte le mois suivant dans ce dataset. Garder le seuil, la définition cible, la provenance et l'avertissement de transport visibles. L'historique de simulation doit être séparé par `dataset_profile` et `model_version`.
- Calculer les 44 dérivées dans un module partagé/versionné identique à l'entraînement; tester l'égalité de transformations entre batch et requête en ligne, notamment les catégories inconnues, dénominateurs nuls et valeurs manquantes.
- SHAP doit expliquer uniquement le candidat UCI et ses variables UCI, sans réutiliser les textes d'explication conçus pour le modèle marocain.

### 4. Power BI

- Conserver une copie intacte du PBIP actif et préparer un PBIP UCI distinct ou un modèle sémantique isolé.
- Revoir les six pages selon les données disponibles : profil/démographie, limites et soldes, historiques de retard, remboursements, qualité/équilibre des classes et performance de validation. Supprimer/remplacer les indicateurs de portefeuille marocain, monnaie MAD, types de crédit, échéanciers et vues de recouvrement non définis dans le dataset UCI.
- Afficher la prévalence UCI de 22,12 %, les définitions des horizons, le protocole OOF groupé, les limites de validation et les mesures de classement séparément des métriques à seuil. Ne pas présenter un refresh visuel comme preuve de validation du modèle.

### 5. Vérification, publication et retour arrière

- Ajouter des tests de contrat de schéma, de transformation, de sérialisation, de cohérence Python/PostgreSQL, de scoring batch/en ligne, d'isolation de TARGET et de séparation de l'historique; vérifier les 47 tests existants sans les altérer.
- Valider les vues SQL, le modèle sémantique Power BI et chaque parcours de l'application dans un environnement isolé. Aucune migration de production avant revue de l'encadrant et validation explicite de la demande de bascule.
- À l'autorisation de bascule seulement, garder une sauvegarde, appliquer par étapes réversibles, comparer les comptes de lignes et versions; si une vérification échoue, revenir à la configuration et aux tables actives précédentes.

## État des actions

- Nouvelles optimisations : **aucune**.
- Holdout : **non utilisé** dans cette analyse ni dans le refit final.
- Dataset actif, CSV bruts, application, PostgreSQL, Power BI, seuil actif et modèle actif : **inchangés**.
- Tests : aucun test modifié ni exécuté dans ce travail.
- Commit/push : aucun.

