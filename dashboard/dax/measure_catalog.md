# Catalogue des mesures DAX

Définitions détaillées dans `measures.dax`. Toutes les divisions utilisent `DIVIDE`; les comptes de clients/demandes utilisent `DISTINCTCOUNT` pour éviter le gonflement par les faits à plusieurs lignes.

| Mesure | Définition / formule | Unité | Interprétation |
|---|---|---|---|
| Clients | distinct count client | clients | clients retenus après filtres |
| Demandes | distinct count dossier dans le fait demande | dossiers | demandes présentes dans le dataset |
| Montant total demandé | somme montant demande | MAD | volume demandé, non montant accordé |
| Montant moyen demandé | moyenne montant demandé | MAD/dossier | taille moyenne des demandes |
| Revenu mensuel moyen | moyenne revenu mensuel | MAD/mois | descriptif du profil financier |
| Taux de défaut observé | dossiers TARGET=1 / dossiers | % | défaut labelisé dans le dataset synthétique |
| Dossiers évalués | distinct dossiers présents dans les prédictions filtrées | dossiers | couverture du modèle selon les filtres actifs |
| Couverture prédictions | dossiers évalués / demandes | % | part des demandes évaluées; le contexte/modèle peut filtrer le numérateur |
| Taux de défaut prédit | classes prédites positives / lignes de prédiction | % | proportion classée risque par le seuil expérimental |
| Probabilité moyenne | moyenne probability_default | % | score moyen du modèle, pas taux observé |
| Taux de retard | paiements marqués tardifs / échéances | % | comportement de remboursement historique |
| Taux faux positifs | FP/(FP+TN) | % | part des non-défauts observés signalés positifs |
| Taux faux négatifs | FN/(FN+TP) | % | part des défauts observés manqués |
| Accuracy/Precision/Recall/F1/F2/ROC-AUC/PR-AUC/Brier/LogLoss enregistrés | valeur de `fact_model_metrics` | ratio/score | afficher avec modèle et partition explicites |
| Seuil du modèle | seuil de la version sélectionnée | probabilité | seuil expérimental enregistré |

Les mesures de performance en base sont au grain modèle-partition et doivent être filtrées sur une seule partition, généralement par slicer `partition_name`. Les métriques et matrices qui agrègent les lignes de prédictions changent avec le contexte, le modèle et la période. La couverture peut dépasser/interagir avec le dénominateur si le contexte de prédiction s'applique uniquement aux prédictions ; utilisez les mesures dans une carte accompagnée de son contexte. Pour un calcul de couverture cohérent, créer un slicer contexte dédié sans propager le contexte au fait demande.
