# Spécification de rapport Power BI — six pages

## Cadre visuel commun

Format 16:9. Arrière-plan gris bleuté clair, cartes blanches, navigation supérieure ou latérale (boutons signets vers les six pages), titres marine et accent bleu clair. Vert = faible, orange = intermédiaire, rouge = élevé; ajouter libellés/icônes pour ne pas dépendre uniquement de la couleur. Bandeau visible sur chaque page : « Données synthétiques — prototype expérimental d’aide à la décision humaine — aucune décision de crédit automatisée ». Thème : `../theme/smart_banking_theme.json`.

Slicers synchronisés si leur sémantique est claire : période de demande, type de crédit, emploi; pour les vues de prédictions, partition et version modèle. Ne pas relier les faits entre eux par une relation many-to-many. Afficher les mesures et nombres distincts, et préciser toujours « observé » ou « prédit ».

## Page 1 — Vue globale du portefeuille

- Bandeau haut : cartes Clients, Demandes, Montant total demandé (MAD), Montant moyen demandé, Revenu mensuel moyen, Taux de défaut observé.
- Milieu gauche : barres du nombre de demandes par type de crédit (`fact_credit_application`). Milieu droite : courbe des demandes par mois d’`application_date`.
- Bas gauche : histogramme des montants demandés (classes configurées dans Power BI, sans prétendre à une segmentation métier). Bas droite : table de détail agrégée par mois/type.
- Source : `fact_credit_application`, `dim_client`; employer distinct count par dossier/client.

## Page 2 — Analyse descriptive des clients

- Cartes Clients et revenu moyen; histogramme âge (tranches calculées dans Power BI, tranches descriptives).
- Barres : situation professionnelle, source de revenu, logement. Histogrammes : revenu, dette existante, épargne.
- Scatter : revenu mensuel vs dette existante, taille montant demandé, couleur défaut observé uniquement pour décrire les données.
- Slicers démographiques et de période. Note : les groupes décrivent le jeu synthétique et servent à auditer les écarts; ils ne recommandent pas une décision.
- Source : `v_customer_financial_profile` ou étoile `dim_client` + `fact_credit_application`.

## Page 3 — Risque de crédit

- Cartes séparées : taux observé dans le portefeuille, dossiers prédits, dossiers classés à risque.
- Distribution/histogramme de `probability_default`; colonnes par bande indicative (`faible <0,10`, `intermédiaire [0,10;0,30[`, `élevé >=0,30`) seulement pour le modèle enregistré et libellées expérimentales.
- Barres par type et contexte : moyenne probabilité prédite et taux observé sur dossiers scorés en visuels distincts.
- Scatter revenu/dette avec couleur de la probabilité, segment par contexte et modèle.
- Courbe temporelle à partir de la date de demande; tableau détaillé `sk_id_curr`, date, type, TARGET observé, score, classe prédite, contexte, version.
- Source : `fact_credit_prediction`; distinguer vérité observée du score/classe calculés.

## Page 4 — Performance Machine Learning

- Matrice/colonnes métriques par modèle et partition, avec un slicer partition (validation/test). La base est actuellement peuplée pour le seul modèle final; les trois modèles et la comparaison avant/après doivent provenir de `reports/week5/before_after_validation.csv`/`model_selection_validation.csv`, à importer séparément via chemin local paramétré.
- Visuals comparatifs Accuracy, precision défaut, recall défaut, F1, F2, ROC-AUC, PR-AUC, Brier; afficher `partition`/`version` dans titre ou tooltip.
- Matrice de confusion dérivée des prédictions filtrées. Afficher FP et FN en nombres et en taux.
- Carte modèle final : Logistic Regression, version et seuil issus de `dim_model`, calibration sigmoid; carte d’alerte « test consulté antérieurement en semaine 4 ».
- Une moyenne de métriques n’est pas une mesure de modèle : garder le contexte filtre sur un modèle + une partition.

## Page 5 — Explainable AI / SHAP

- Barres importance globale issues de `reports/week5/shap_global_importance.csv` (160 explications validation; fichier local, pas toute la population).
- Sélecteur dossier limité aux identifiants réellement présents dans `fact_prediction_explanation`; table détail feature, valeur, contribution et direction.
- Graphique en barres divergentes des contributions positives/négatives pour le dossier sélectionné; afficher score et contexte.
- Table des exemples FP/FN de validation, issue de `reports/week5/validation_error_cases.csv` ou filtre sur prédictions si cohortes équivalentes vérifiées.
- Utiliser des filtres/interactions pour qu’aucun dossier sans explication enregistrée ne reçoive un faux SHAP. Mention « contribution associative, non causale ».

## Page 6 — Analyse des remboursements

- Cartes nombre échéances, montant payé MAD, retards, taux de retard, paiements partiels.
- Courbe mensuelle échéances/retards et montants, basée sur `v_repayment_monthly` (mois de date d’échéance).
- Barres retards par client/type de crédit historique si enrichissement validé; table historique depuis `fact_credit_history`.
- Source `fact_repayment`, `fact_credit_history`, `fact_bureau_monthly`, liés à la dimension client. Ne pas joindre directement les faits pour des sommes; ils sont historiques et non disponibles au moment de la prédiction du modèle final.

## Construction manuelle dans Power BI Desktop

1. Installer/ouvrir Power BI Desktop si absent, puis `Accueil > Obtenir des données > PostgreSQL`.
2. Serveur `127.0.0.1:5433`, base `smart_banking_db`; authentification avec un login PostgreSQL de lecture seule. Choisir Import Mode.
3. Sélectionner les vues du schéma `bi` ou appliquer les requêtes de `../power_query/README.md`. Ajouter un paramètre local `ProjectRoot` pour les CSV de comparaison semaine 5; ne pas laisser un chemin d’un autre ordinateur codé en dur.
4. Charger les objets documentés dans `../model/semantic_model.md`. Créer les relations 1:* à sens unique; créer et marquer une dimension calendrier. Ne jamais relier directement deux tables de faits.
5. Ajouter les mesures de `../dax/measures.dax`, importer le thème `../theme/smart_banking_theme.json`, puis construire les six pages selon ce document.
6. Tester que chaque slicer filtre les faits attendus, vérifier les comptes distincts et les sommes par rapport aux requêtes de validation SQL.
7. Sauvegarder comme `dashboard/Smart_Banking_Analytics.pbip` ou `.pbix`, puis relancer une actualisation contrôlée. Ces étapes n’ont pas été exécutées dans cet environnement car Power BI Desktop n’est pas détecté.
