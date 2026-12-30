# Réconciliation finale Power BI UCI

Vérification du 15 décembre 2026. Aucun entraînement ni changement de dataset/modèle. Les fichiers du PBIP touchés ont été sauvegardés avant modification sous `reports/audit_backups/powerbi_metric_reconciliation_20261215/`.

## Écart ROC-AUC et Average Precision : cause démontrée

Les deux KPI de la page « 08 Qualité et gouvernance » utilisaient `AVERAGE` sur les métriques par pli. Cela répond à « moyenne des scores de pli », alors que le rapport RF-B calcule ROC-AUC et Average Precision une fois sur les 24 000 scores OOF concaténés. Ces statistiques ne sont pas égales en général, car les comparaisons de rang entre plis n'entrent pas dans une moyenne de scores par pli.

Recalcul indépendant du fichier `reports/week8/uci_taiwan/rf_b_calibration/oof_predictions.csv` avec scikit-learn :

| Pli | Lignes évaluées | ROC-AUC | Average Precision |
|---:|---:|---:|---:|
| 1 | 8 000 | 0,78509944 | 0,56527024 |
| 2 | 8 001 | 0,77837163 | 0,54102044 |
| 3 | 7 999 | 0,78593051 | 0,56890871 |
| Moyenne arithmétique des plis | — | **0,78313386** | **0,55839980** |
| OOF concaténé (24 000) | 24 000 | **0,78267356** | **0,55458347** |

Les moyennes expliquent exactement les anciens KPI Power BI arrondis (0,7831 et 0,5584). Les valeurs concaténées reproduisent le rapport RF-B (0,78267 et 0,55458). Le fichier contient 24 000 identifiants distincts pour RF brut; aucune duplication de profil entre les lignes OOF n'a été introduite par l'agrégation. Les statistiques par pli et pooled sont toutes deux valides mais répondent à des estimands différents.

Les métriques de probabilité globales du rapport sont Brier **0,13395** et Log Loss **0,42737**. Les métriques du point d'exploitation sous la contrainte expérimentale FPR ≤ 20 % sont Recall **0,62611**, Precision **0,47690**, F1 **0,54141**, F2 **0,58924**, FPR **0,19507**. Il ne s'agit pas d'un test externe indépendant.

## Seuils : bases conservées distinctes

Les seuils de sélection internes par pli RF brut dans `fold_metrics.csv` sont 0,23495103, 0,22026057 et 0,22678330. Le seuil médian descriptif du rapport OOF est 0,22678330. Le seuil fixe du candidat d'application provient du manifeste du candidat et vaut 0,23737743 (affichage arrondi antérieur : 0,23738). Ce seuil candidat, ajusté dans une partition groupée distincte du développement, n'est pas le seuil d'évaluation OOF de chaque pli. Les seuils internes par pli restent dans `Model Fold Metrics` et le seuil synthèse OOF dans `Model Comparison Summary`; aucune mesure n'a remplacé ces valeurs par le seuil candidat fixe.

## Correction des mesures implémentée dans le PBIP

Les mesures de moyenne par pli ont été conservées sous leurs noms explicites. Quatre mesures de métriques globales ont été ajoutées dans `Key Measures.tmdl`; chacune lit la colonne de la table `Model Comparison Summary`, filtre le modèle `uci-rf-b-nested-oof-raw` et la partition `nested_grouped_oof`, puis prend `MAX` sur la ligne unique. Ce n'est pas une constante codée en dur. Les cartes ROC-AUC et AP de la page 8 utilisent maintenant les deux mesures globales. Les cartes ont des libellés « OOF global » afin de distinguer ce résultat de la moyenne par pli. Brier et Log Loss sont exposés de la même façon comme mesures globales disponibles.

Le même calcul a été ajouté au générateur `dashboard/scripts/build_uci_powerbi.py`. Le PBIP n'a pas été régénéré.

## Avertissement d'actualisation et sources PostgreSQL

Une actualisation a été lancée dans Power BI Desktop. Le dialogue réel a signalé : **18 requêtes bloquées** par l'erreur `SHAP Global — Une référence cyclique a été détectée au cours de l'évaluation`; les requêtes restantes étaient en attente. L'erreur se situe dans l'évaluation de la source Power Query `SHAP Global`, qui naviguait vers `uci_taiwan.v_shap_global`. La définition SQL du dépôt pour cette vue est une simple projection de `uci_taiwan.shap_importance`, sans référence à elle-même. La connexion SQLAlchemy depuis le shell de cet environnement a expiré avant de pouvoir comparer la définition réelle du serveur à celle du dépôt.

Comme correction de contournement, le PBIP et le générateur ont été modifiés pour charger `SHAP Global` directement depuis la table `uci_taiwan.shap_importance` via une requête SQL explicite (`Value.NativeQuery`), sans naviguer par la vue de présentation. Cette requête renvoie les mêmes trois colonnes attendues. C'est une modification locale, non encore validée par un rafraîchissement réussi; elle demande de recharger les changements externes du projet dans Desktop, puis de relancer l'actualisation. Le clic Desktop « accepter les modifications externes » n'a pas pu être achevé via l'interface d'automatisation, et aucune sauvegarde du modèle Desktop n'a été faite.

Les 18 sources BI déclarées par le générateur sont :

1. `v_client_profile`
2. `monthly_history`
3. `v_oof_predictions`
4. `v_model_metric_detail`
5. `v_model_registry_bi`
6. `v_shap_global` (contournée localement pour l'actualisation)
7. `v_shap_global_top20`
8. `v_portfolio`
9. `v_default_distribution`
10. `v_credit_limit_profile`
11. `v_monthly_payment_history`
12. `v_payment_financials`
13. `v_risk_profiles`
14. `v_prediction_errors`
15. `v_payment_status_distribution`
16. `v_model_metric_comparison`
17. `v_model_metric_folds`
18. `v_data_quality_summary`

Le modèle contient aussi une source distincte `app_analyses` pour l'historique web. L'erreur d'actualisation globale ne fournit aucun statut individuel exploitable pour ces autres sources; elle ne permet pas de les qualifier de vides ou d'incomplètes individuellement. Les tables vides ne doivent pas être alimentées artificiellement. La bannière générique avant et après l'échec ne suffit pas à identifier les objets vides.

## Validation et intervention restante

- `dashboard/scripts/validate_uci_powerbi.py` : réussi; 8 pages, 36 visuels liés aux données, 4 images, 64 boutons, 20 tables, 4 relations; les 40 expressions DAX passent le parseur Microsoft.
- `tests/test_uci_powerbi_project.py` : **9 passed**; deux tests de régression ajoutés pour les métriques globales et la source SHAP directe.
- `git diff --check` : réussi.
- Rafraîchissement Desktop : **échec confirmé avant application des fichiers modifiés**; aucune actualisation réussie n'est revendiquée.
- Captures Power BI finales dans `docs/screenshots/powerbi/` : **non disponibles**. Le rapport visible dans Desktop est un cache antérieur et ne constitue pas une preuve après correction.

### Étapes à faire dans Power BI Desktop

1. Dans le PBIP ouvert, fermer le dialogue « Actualiser » avec **Fermer**.
2. Cliquer **Accepter les modifications externes** pour recharger les TMDL/PBIR sauvegardés. Si le bandeau persiste, fermer le PBIP sans enregistrer d'état de cache partiellement actualisé, puis rouvrir `dashboard/Smart_Banking_Analytics_UCI_Project/Smart_Banking_Analytics_UCI.pbip`.
3. Vérifier que le modèle expose 40 mesures et que les cartes page 8 s'intitulent « ROC-AUC OOF global RF-B brut » et « Average Precision OOF global RF-B brut ».
4. Cliquer **Accueil → Actualiser**. En cas d'erreur, relever la table nommée et le message exact; la connexion de cette session à PostgreSQL a expiré, et les identifiants ne doivent pas être modifiés.
5. Après réussite, vérifier sur la page 8 les valeurs 0,78267 et 0,55458; comparer ensuite au tableau `Model Comparison Summary` avec clé raw et partition `nested_grouped_oof`. Confirmer que la table par plis reste distincte.
6. Parcourir les huit onglets et capturer chaque page après chargement complet, puis enregistrer `01_vue_executive.png` à `08_qualite_gouvernance.png` dans `docs/screenshots/powerbi/`. Ne présenter les captures comme après correction qu'une fois cet actualisation réussi.
