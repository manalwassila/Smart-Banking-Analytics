# Index des figures — Smart Banking Analytics

Dossier préparé pour le rapport PFA LaTeX. Les images originales des rapports et de `docs/screenshots/` ont été copiées. Aucune figure scientifique source n’a été écrasée. Les captures Power BI sont des vues d’écran de Power BI Desktop, et les images de l’application sont des captures navigateur sans données d’essai nouvellement soumises.

## Fichiers exacts attendus par LaTeX

| Nom | Chemin relatif | Légende académique proposée | Chapitre | Provenance et protocole |
|---|---|---|---|---|
| `synthetic-calibration.png` | `figures/synthetic-calibration.png` | Courbe de calibration de la régression logistique sur le parcours synthétique | Intelligence artificielle | `reports/week5/calibration_validation.png`, validation semaine 5 |
| `roc_pr_outer.png` | `figures/roc_pr_outer.png` | Courbes ROC et précision-rappel agrégées sur les plis externes UCI | Intelligence artificielle | `reports/week9/uci_taiwan/figures/roc_pr_outer.png`, campagne imbriquée groupée semaine 9 |
| `week7_shap_global_importance.png` | `figures/week7_shap_global_importance.png` | Importance globale des variables selon SHAP sur le parcours synthétique | Intelligence artificielle | Capture réelle du parcours synthétique conservée dans `docs/screenshots/`, semaine 7 |
| `history_detail_shap.png` | `figures/history_detail_shap.png` | Détail d’une évaluation UCI enregistrée avec explication locale SHAP | Application UCI | Capture de l’historique et de son détail, client 6077, RF-B brut, sans nouvelle évaluation |
| `powerbi-synthetique.png` | `figures/powerbi-synthetique.png` | Vue exécutive du rapport Power BI synthétique | Business Intelligence | Capture de la page 1 du rapport ouvert dans Power BI Desktop, recadrage du canevas uniquement |
| `powerbi-uci.png` | `figures/powerbi-uci.png` | Vue exécutive du rapport Power BI UCI Taiwan | Business Intelligence | Capture de la page 1 du PBIP UCI chargé depuis le dépôt, recadrage du canevas uniquement |
| `uci_dashboard_final.png` | `figures/uci_dashboard_final.png` | Tableau de bord du parcours web UCI sous l’identité Amethyst Luxe | Application UCI | Capture navigateur du build `amethyst-luxe-2026-12-22` |
| `client_detail.png` | `figures/client_detail.png` | Profil détaillé d’un client UCI | Application UCI | Capture navigateur de l’interface UCI Amethyst Luxe |
| `uci_scoring_final.png` | `figures/uci_scoring_final.png` | Estimation RF-B et facteurs SHAP d’une évaluation UCI existante | Application UCI | Détail historique déjà enregistré, estimation brute 64,45 %, seuil expérimental 0,23738 |
| `week7_scoring_three_models.png` | `figures/week7_scoring_three_models.png` | Comparaison des probabilités individuelles de trois modèles sur le parcours synthétique | Intelligence artificielle | Capture conservée de la semaine 7, résultats du parcours synthétique |
| `week7_scenario_simulation.png` | `figures/week7_scenario_simulation.png` | Simulation bancaire What-if sur le parcours synthétique | Application synthétique | Capture conservée de la semaine 7, scénario préexistant |
| `history.png` | `figures/history.png` | Historique des évaluations UCI enregistrées | Application UCI | Capture navigateur de l’interface Amethyst Luxe |
| `model_comparison.png` | `figures/model_comparison.png` | Comparaison des modèles et métriques visibles dans la supervision UCI | Intelligence artificielle | Capture navigateur de la page de performances UCI |

## Application web UCI

| Nom | Chemin relatif | Légende | Chapitre | Provenance |
|---|---|---|---|---|
| `uci_dashboard.png` | `04_Application_UCI/uci_dashboard.png` | Vue d’ensemble du portefeuille UCI et indicateurs descriptifs | Application UCI | Capture Amethyst Luxe |
| `uci_portfolio.png` | `04_Application_UCI/uci_portfolio.png` | Analyse du portefeuille et des expositions | Application UCI | Capture Amethyst Luxe |
| `uci_clients.png` | `04_Application_UCI/uci_clients.png` | Liste filtrable des clients UCI | Application UCI | Capture Amethyst Luxe |
| `uci_client_detail.png` | `04_Application_UCI/uci_client_detail.png` | Détail d’un profil client UCI | Application UCI | Capture Amethyst Luxe |
| `uci_scoring_form.png` | `04_Application_UCI/uci_scoring_form.png` | Formulaire d’évaluation d’un profil | Application UCI | Capture sans soumission de nouvelle évaluation |
| `uci_scoring_result_shap.png` | `04_Application_UCI/uci_scoring_result_shap.png` | Résultat RF-B et contributions SHAP locales issus de l’historique | Application UCI | Évaluation préexistante de la capture d’historique |
| `uci_shap_global.png` | `04_Application_UCI/uci_shap_global.png` | Importance globale SHAP des variables du parcours UCI | Application UCI | Capture Amethyst Luxe |
| `uci_history.png` | `04_Application_UCI/uci_history.png` | Historique des évaluations UCI | Application UCI | Données déjà présentes dans l’application |
| `uci_model_performance.png` | `04_Application_UCI/uci_model_performance.png` | Synthèse des performances et matrice de confusion OOF de RF-B | Application UCI | Capture de la page de performances |
| `uci_model_comparison.png` | `04_Application_UCI/uci_model_comparison.png` | Comparaison présentée par l’interface UCI | Application UCI | Capture de la page comparaison |
| `uci_model_technical.png` | `04_Application_UCI/uci_model_technical.png` | Courbes et détails techniques des résultats expérimentaux | Application UCI | Capture de la section technique |
| `uci_data_quality.png` | `04_Application_UCI/uci_data_quality.png` | Indicateurs de qualité et de gouvernance des données | Application UCI | Capture Amethyst Luxe |
| `uci_reporting.png` | `04_Application_UCI/uci_reporting.png` | Espace de reporting et analyses disponibles | Application UCI | Capture Amethyst Luxe |

## Application web synthétique

| Nom | Chemin relatif | Légende | Chapitre | Provenance |
|---|---|---|---|---|
| `synthetic_dashboard.png` | `05_Application_Synthetique/synthetic_dashboard.png` | Tableau de bord synthétique en plein écran | Application synthétique | Capture navigateur réelle du parcours synthétique, données de démonstration déjà disponibles |
| `scoring_three_models_week7.png` | `05_Application_Synthetique/scoring_three_models_week7.png` | Résultats comparatifs de la régression logistique, Random Forest et XGBoost | Application synthétique | Capture archivée semaine 7 |
| `shap_global_week7.png` | `05_Application_Synthetique/shap_global_week7.png` | Importance globale SHAP dans le parcours synthétique | Application synthétique | Capture archivée semaine 7 |
| `simulation_whatif_week7.png` | `05_Application_Synthetique/simulation_whatif_week7.png` | Simulation de scénario What-if | Application synthétique | Capture archivée semaine 7 |
| `fiche_synthese_week7.png` | `05_Application_Synthetique/fiche_synthese_week7.png` | Fiche de synthèse des indicateurs du parcours synthétique | Application synthétique | Capture archivée semaine 7, distincte d’un tableau de bord interactif |

La version courante de la page de prédictions et de l’explication SHAP synthétiques demande d’abord une analyse. Aucun nouveau scoring n’a été soumis pour remplir ces pages, afin de préserver l’historique. Les visuels disponibles pour le résultat comparatif, SHAP et What-if proviennent donc des captures réelles conservées de la semaine 7.

## Power BI UCI Taiwan

| Nom | Chemin relatif | Légende | Chapitre |
|---|---|---|---|
| `uci_01_vue_executive.png` | `06_PowerBI_UCI/uci_01_vue_executive.png` | Vue exécutive du portefeuille UCI | Business Intelligence |
| `uci_02_analyse_clients.png` | `06_PowerBI_UCI/uci_02_analyse_clients.png` | Segmentation descriptive des clients UCI | Business Intelligence |
| `uci_03_analyse_financiere.png` | `06_PowerBI_UCI/uci_03_analyse_financiere.png` | Factures, remboursements et indicateurs financiers en TWD | Business Intelligence |
| `uci_04_comportements_paiement.png` | `06_PowerBI_UCI/uci_04_comportements_paiement.png` | Comportements de paiement par période et par statut | Business Intelligence |
| `uci_05_analyse_risque.png` | `06_PowerBI_UCI/uci_05_analyse_risque.png` | Risque observé et classification RF-B | Business Intelligence |
| `uci_06_performances_ml.png` | `06_PowerBI_UCI/uci_06_performances_ml.png` | Performances OOF, courbes ROC, précision-rappel et calibration | Business Intelligence |
| `uci_07_ia_explicable_erreurs.png` | `06_PowerBI_UCI/uci_07_ia_explicable_erreurs.png` | Importance SHAP et erreurs de classification | Business Intelligence |
| `uci_08_qualite_gouvernance.png` | `06_PowerBI_UCI/uci_08_qualite_gouvernance.png` | Registre des modèles et indicateurs de qualité des données | Business Intelligence |

## Power BI synthétique

| Nom | Chemin relatif | Légende | Chapitre |
|---|---|---|---|
| `synthetique_01_vue_globale.png` | `07_PowerBI_Synthetique/synthetique_01_vue_globale.png` | Vue globale du portefeuille synthétique | Business Intelligence |
| `synthetique_02_analyse_clients.png` | `07_PowerBI_Synthetique/synthetique_02_analyse_clients.png` | Analyse descriptive des clients synthétiques | Business Intelligence |
| `synthetique_03_risque_credit.png` | `07_PowerBI_Synthetique/synthetique_03_risque_credit.png` | Analyse du risque de crédit synthétique | Business Intelligence |
| `synthetique_04_performance_ml.png` | `07_PowerBI_Synthetique/synthetique_04_performance_ml.png` | Métriques documentées de validation ML | Business Intelligence |
| `synthetique_05_explainable_shap.png` | `07_PowerBI_Synthetique/synthetique_05_explainable_shap.png` | Importance globale et contributions SHAP disponibles | Business Intelligence |
| `synthetique_06_remboursements.png` | `07_PowerBI_Synthetique/synthetique_06_remboursements.png` | Analyse des remboursements synthétiques | Business Intelligence |

## Figures scientifiques archivées

| Nom | Chemin relatif | Légende académique | Chapitre | Provenance et protocole |
|---|---|---|---|---|
| `uci_target_distribution_week8.png` | `01_Data_Engineering/uci_target_distribution_week8.png` | Distribution de la cible du dataset UCI Taiwan | Data Engineering | Analyse exploratoire, semaine 8 |
| `uci_spearman_correlation_week8.png` | `01_Data_Engineering/uci_spearman_correlation_week8.png` | Corrélations de Spearman sur les données d’entraînement UCI | Data Engineering | Variables d’entraînement, semaine 8 |
| `uci_roc_historical_holdout_week8.png` | `02_Machine_Learning/uci_roc_historical_holdout_week8.png` | Courbe ROC du holdout historique | Intelligence artificielle | Semaine 8, test historique de 6 000 lignes, à distinguer des estimations OOF |
| `uci_precision_recall_historical_holdout_week8.png` | `02_Machine_Learning/uci_precision_recall_historical_holdout_week8.png` | Courbe précision-rappel du holdout historique | Intelligence artificielle | Semaine 8, test historique de 6 000 lignes |
| `uci_calibration_historical_holdout_week8.png` | `02_Machine_Learning/uci_calibration_historical_holdout_week8.png` | Calibration mesurée sur le holdout historique | Intelligence artificielle | Semaine 8, test historique de 6 000 lignes |
| `uci_confusion_historical_holdout_week8.png` | `02_Machine_Learning/uci_confusion_historical_holdout_week8.png` | Matrice de confusion du holdout historique | Intelligence artificielle | Semaine 8, test historique de 6 000 lignes |
| `uci_roc_oof_advanced_week8.png` | `02_Machine_Learning/uci_roc_oof_advanced_week8.png` | Courbe ROC OOF des modèles avancés UCI | Intelligence artificielle | Semaine 8, protocole OOF avancé |
| `uci_precision_recall_oof_advanced_week8.png` | `02_Machine_Learning/uci_precision_recall_oof_advanced_week8.png` | Courbe précision-rappel OOF des modèles avancés UCI | Intelligence artificielle | Semaine 8, même campagne avancée que la ROC OOF |
| `uci_learning_curve_advanced_week8.png` | `02_Machine_Learning/uci_learning_curve_advanced_week8.png` | Courbe d’apprentissage de l’optimisation avancée | Intelligence artificielle | Semaine 8 |
| `uci_roc_pr_outer_week9.png` | `02_Machine_Learning/uci_roc_pr_outer_week9.png` | Courbes ROC et précision-rappel sur les plis externes | Intelligence artificielle | Semaine 9, CV groupée imbriquée |
| `uci_confusion_outer_week9.png` | `02_Machine_Learning/uci_confusion_outer_week9.png` | Matrices de confusion externes comparées à RF-B | Intelligence artificielle | Semaine 9 |
| `uci_recall_fpr_week9.png` | `02_Machine_Learning/uci_recall_fpr_week9.png` | Comparaison du rappel sous contrôle du taux de faux positifs | Intelligence artificielle | Semaine 9, candidats et RF-B |
| `uci_precision_recall_extended_week9.png` | `02_Machine_Learning/uci_precision_recall_extended_week9.png` | Courbes précision-rappel de l’optimisation étendue | Intelligence artificielle | Semaine 9, campagne étendue distincte |
| `uci_targeted_outer_curves_week10.png` | `02_Machine_Learning/uci_targeted_outer_curves_week10.png` | Courbes de l’optimisation ciblée des clients difficiles | Intelligence artificielle | Semaine 10, plis externes |
| `uci_confusion_outer_week10.png` | `02_Machine_Learning/uci_confusion_outer_week10.png` | Matrice de confusion de la campagne ciblée | Intelligence artificielle | Semaine 10, plis externes |
| `synthetic_shap_beeswarm_week5.png` | `03_SHAP/synthetic_shap_beeswarm_week5.png` | Distribution des contributions SHAP du modèle synthétique | Intelligence artificielle | Semaine 5 |
| `synthetic_shap_global_bar_week5.png` | `03_SHAP/synthetic_shap_global_bar_week5.png` | Importance moyenne absolue SHAP du modèle synthétique | Intelligence artificielle | Semaine 5 |
| `synthetic_shap_summary_week5.png` | `03_SHAP/synthetic_shap_summary_week5.png` | Résumé des contributions SHAP synthétiques | Intelligence artificielle | Semaine 5 |
| `synthetic_shap_waterfall_week5.png` | `03_SHAP/synthetic_shap_waterfall_week5.png` | Exemple d’explication locale SHAP du parcours synthétique | Intelligence artificielle | Semaine 5, exemple documenté |
| `uci_shap_global_importance_week8.png` | `03_SHAP/uci_shap_global_importance_week8.png` | Importance globale SHAP du modèle UCI | Intelligence artificielle | Semaine 8 |
| `uci_shap_waterfall_week8.png` | `03_SHAP/uci_shap_waterfall_week8.png` | Explication locale SHAP d’un profil UCI | Intelligence artificielle | Semaine 8 |
| `uci_shap_advanced_week8.png` | `03_SHAP/uci_shap_advanced_week8.png` | Résumé SHAP de la campagne UCI avancée | Intelligence artificielle | Semaine 8, campagne avancée |
| `uci_shap_global_raw_week8.png` | `03_SHAP/uci_shap_global_raw_week8.png` | Importance globale SHAP du modèle brut UCI | Intelligence artificielle | Semaine 8, modèle brut |

## Vérifications et limites de capture

Les 13 noms attendus par LaTeX sont présents dans `figures/`. Les images Power BI proviennent des pages réellement ouvertes dans Desktop. Le rapport synthétique a affiché une alerte d’objets calculés à son ouverture. L’actualisation locale de ces objets a fait apparaître ses six pages, sans enregistrer le projet. Le PBIP UCI a été réouvert depuis le dépôt après ses modifications de définition PBIR du 21 décembre, puis ses huit pages ont été capturées. Aucun enregistrement n’a été effectué depuis Power BI Desktop.

La capture d’évaluation UCI utilise un dossier existant de l’historique et sa sortie SHAP. Aucun scoring de test n’a été soumis. Dans le parcours synthétique web, la comparaison, l’explication SHAP et la simulation archivées sont des captures de semaine 7. Les pages courantes de prédiction, explication et simulation demandent d’abord une analyse, donc aucun nouveau cas n’a été créé.

Les captures Power BI UCI montrent réellement quelques valeurs abrégées en K et des visuels de la version rendue par Desktop. Ces images ne corrigent pas ces éléments de présentation. Les fichiers source du rapport restent inchangés par ce travail.

Les figures sources de validation historique semaine 8 sont rangées et nommées avec la mention `historical_holdout`. Elles ne doivent pas être confondues avec les estimations OOF des semaines 8 à 10. Le fichier source `reports/week5/shap_waterfall_faux_positif.png` est vide et a été écarté. Les images copiées sont non vides.

## Inventaire final

Le dossier contient 69 fichiers image PNG valides. Les 13 noms LaTeX demandés lors de la préparation initiale sont conservés. Une capture complémentaire `figures/uci_scoring_form.png` a été ajoutée pour correspondre au fichier source LaTeX corrigé. La répartition initiale demeure de 13 fichiers LaTeX exacts, 2 figures Data Engineering, 13 figures Machine Learning, 8 figures SHAP, 13 captures web UCI, 5 captures et résultats synthétiques, 8 captures Power BI UCI et 6 captures Power BI synthétiques. Les dimensions des captures Power BI brutes et des vues web sont de 1536 × 816 ou 1536 × 864. Les deux vues Power BI réutilisées par LaTeX sont recadrées au canevas, en 1114 × 646 et 1134 × 646.


### Figure complémentaire pour le source LaTeX

| `uci_scoring_form.png` | `figures/uci_scoring_form.png` | Formulaire UCI réel pour une évaluation client existant ou un nouveau profil | Application UCI | Capture de `docs/screenshots/amethyst_luxe_ux_20261222/scoring.png`, sans nouvelle évaluation soumise |
