# Guide du projet Power BI UCI Taiwan

## Ouvrir et actualiser

Ouvrir `dashboard/Smart_Banking_Analytics_UCI_Project/Smart_Banking_Analytics_UCI.pbip` avec Power BI Desktop. Le projet se connecte à `127.0.0.1:5432`, base `smart_banking_db`, schéma PostgreSQL `uci_taiwan`. Il ne contient aucun identifiant PostgreSQL : à la première actualisation, fournir les identifiants dans la boîte de dialogue Power BI Desktop (source PostgreSQL, niveau base de données), puis choisir **Actualiser**. Les partitions sont en mode Import ; une actualisation recharge les tables/vues PostgreSQL.

Power BI Desktop et le service PostgreSQL doivent être disponibles sur le poste. Une publication au service Power BI nécessitera une passerelle PostgreSQL configurée, des identifiants gérés hors du PBIP et une validation de sécurité. La connexion a été construite pour le poste local ; elle n'est pas une configuration de passerelle cloud.

## Modèle et grains

Toutes les sources sont dans `uci_taiwan`. Le dataset UCI reste isolé du schéma synthétique.

| Table sémantique | Source PostgreSQL | Grain / rôle |
|---|---|---|
| Client Profile | `v_client_profile` | Une ligne par client, cible observée comprise |
| Monthly History | `monthly_history` | Six lignes par client ; période UCI, statut, facture et paiement |
| OOF Predictions | `v_oof_predictions` | Une ligne par client et variante (3 × 24 000 lignes) |
| Model Metrics | `v_model_metric_detail` | Mesures détaillées OOF agrégées et par pli |
| Model Comparison Summary | `v_model_metric_comparison` | Une ligne par méthode de calibration sur OOF groupé |
| Model Fold Metrics | `v_model_metric_folds` | Une ligne par méthode et pli (3 × 3) |
| Model Registry | `v_model_registry_bi` | Une ligne par modèle/version de résultat |
| SHAP Global / Top 20 | `v_shap_global`, `v_shap_global_top20` | Importance absolue globale du score brut RF |
| Autres sources de portefeuille | vues `v_portfolio`, `v_default_distribution`, `v_credit_limit_profile`, `v_monthly_payment_history`, `v_payment_financials`, `v_risk_profiles`, `v_prediction_errors`, `v_payment_status_distribution`, `v_data_quality_summary` | Agrégats au grain indiqué par la vue |

Relations actives à sens unique : `Monthly History[id]` → `Client Profile[id]`, `OOF Predictions[id]` → `Client Profile[id]`, et `OOF Predictions[model_key]` / `Model Metrics[model_key]` → `Model Registry[model_key]`. Les tables de faits ne sont pas reliées entre elles ; cette structure évite de multiplier les clients par six historiques ou par les trois variantes OOF. Les vues agrégées restent autonomes pour éviter de les joindre au grain client.

Les contrôles SQL avant génération ont vérifié 30 000 clients et identifiants uniques, 6 636 défauts observés (22,12 %), 180 000 lignes mensuelles, 30 000 cibles, 67 features par client et 0 cellule nulle dans les champs sources contrôlés. Les 35 profils strictement répétés selon le rapport ETL sont conservés ; les profils démographiques seuls ne sont pas uniques et ne sont pas décomptés comme doublons source. Les quantités monétaires n'ont pas d'unité ISO attestée dans le dataset : le rapport ne les présente pas comme MAD.

## Mesures DAX

Les 31 mesures incluent : total clients, défauts/non-défauts, taux observé, limites moyenne/totale, facturé/payé, ratio paiement/facturation, clients en retard, nombre moyen de mois en retard, TP/TN/FP/FN OOF, Accuracy, Precision, Recall, F1, F2, FPR, Specificity, ROC-AUC, Average Precision, Brier, Log Loss, seuil, valeurs manquantes, profils répétés et nombre de features.

Les mesures de confusion et leurs cartes filtrent explicitement la variante RF brute et utilisent la classe prédite par seuil interne propre au pli stockée avec chaque OOF. Les tableaux de comparaison affichent, eux, les métriques agrégées calculées sur les probabilités OOF et le seuil médian issu des données internes, selon les rapports déjà enregistrés. `threshold_basis` rend cette distinction visible. Ne pas comparer directement ces deux règles de seuil comme si elles étaient identiques ; le seuil candidat de démonstration (0,23738) n'est pas déclaré validé par ces visuels.

Les métriques concernent la validation imbriquée groupée, pas une validation externe indépendante. Les données OOF couvrent trois variantes (raw, sigmoid, isotonic), 24 000 prédictions chacune. Les performances de calibration sont des résultats expérimentaux ; aucun modèle n'est activé par ce rapport.

## Pages et visuels

Rapport au format 16:9, 8 pages et 40 visuels liés aux données (dont les filtres slicer). Le thème UCI reprend la palette bleu nuit `#0B1120`, bleu royal `#2563EB`, cyan `#06B6D4`, vert `#10B981`, blanc et gris clair `#F1F5F9` :

1. **Executive Banking Overview** : cartes de portefeuille, défauts, indicateurs financiers et segmentation d'âge ; filtre démographique.
2. **Customer Analytics** : âge, éducation, situation matrimoniale, limites et taux observés ; filtre sexe. Les écarts sont descriptifs, pas causaux ou une preuve d'équité.
3. **Financial Analytics** : évolution des factures/paiements sur périodes documentées, totaux, ratio et filtre de période.
4. **Payment Behavior Analytics** : statut de paiement et distributions client-période ; périodes UCI telles que fournies par l'ETL, sans dates ajoutées.
5. **Credit Risk Analytics** : taux observés par segments et profils OOF (probabilité, classe, cible, groupe de confusion) ; filtre de variante. Une classe prédite n'est pas une décision de crédit.
6. **Machine Learning Performance** : comparaison RF brut/sigmoid/isotonic, mesures agrégées OOF, métriques de classification par seuils internes de pli et détail par modèle/seuil/confusion.
7. **Explainable AI and Error Analysis** : top 20 SHAP global, population d'erreurs et lignes TP/TN/FP/FN via filtre. SHAP explique le score brut RF et n'établit pas de causalité.
8. **Data Quality and Governance** : tailles, features, erreurs source, doublons conservés, manifeste/version et métriques ; filtre modèle.

Les identifiants et probabilités sont présents dans une table de détails d'analyse. Restreindre l'accès de diffusion à cette page au public autorisé ; les identifiants du dataset UCI ne sont pas des identifiants marocains.

## Contrôles et limites

### Actualisation PostgreSQL : conversion JSON des retards

`Client Profile[positive_delay_month_count]` est un entier dans le modèle sémantique. La vue `uci_taiwan.v_client_profile` lit cette valeur dans `features.feature_values` (JSONB), où les 30 000 nombres entiers sont sérialisés avec une décimale (`0.0` à `6.0`). Un cast direct du texte JSON en `integer` échouait avec PostgreSQL `22P02`. La vue convertit désormais d'abord en `numeric` et ne produit un entier que si la valeur est exactement égale à sa troncature ; une valeur fractionnaire ou d'un autre type devient `NULL`, sans arrondi ni perte silencieuse. Les autres variables JSON décimales restent des `numeric`, et leurs `NULL` existants sont conservés.

Après application de cette définition de vue, les 18 requêtes `SELECT *` des partitions Power BI ont été exécutées intégralement sur PostgreSQL. Les 18 ont réussi, dont `v_payment_status_distribution` et `v_data_quality_summary` ; leurs HRESULT antérieurs étaient compatibles avec l'annulation en cascade déclenchée par l'échec de Client Profile, et aucune erreur SQL indépendante n'a été reproduite. Le générateur effectue maintenant ce précontrôle complet avant de modifier les fichiers PBIP, car `COUNT(*)` seul ne force pas PostgreSQL à évaluer chaque expression de vue.

`python dashboard/scripts/build_uci_powerbi.py` reconstruit uniquement ce projet isolé depuis le schéma live ; la migration SQL additive est `database/uci_taiwan_bi.sql`. `python dashboard/scripts/validate_uci_powerbi.py` vérifie les JSON, les références de champs, le TMDL/TOM et les expressions DAX avec les assembleurs Microsoft locaux.

Inspection Power BI Desktop effectuée le 15 décembre 2026 : le PBIP s'ouvre, le modèle sémantique charge, les huit onglets et les visuels de la première page sont présents. L'actualisation a atteint la source `127.0.0.1:5432;smart_banking_db`, puis a demandé les identifiants PostgreSQL dans Power BI. Aucune donnée n'a été rafraîchie dans Desktop ; les valeurs visuelles restent donc vides tant que ces identifiants ne sont pas renseignés. Les contrôles SQL faits par le générateur confirment les volumes de référence, mais ne prouvent pas le rendu des données après actualisation.

Étape manuelle restante : dans Power BI Desktop, choisir **Actualiser**, sélectionner l'authentification **Base de données**, entrer les identifiants PostgreSQL existants pour `127.0.0.1:5432`, puis actualiser. Vérifier alors les valeurs 30 000 / 6 636 / 22,12 %, les visuels des huit pages et les interactions. Aucune capture de page avec données actualisées n'est fournie : la base n'a pas été authentifiée dans Desktop. Les visuels utilisent les onglets natifs comme navigation ; il n'y a pas de drill-through individuel SHAP, car les valeurs SHAP locales par observation ne sont pas exposées dans les tables décisionnelles.
