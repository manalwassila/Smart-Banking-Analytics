# Dictionnaire de données

Le fichier [`data_dictionary.csv`](data_dictionary.csv) décrit chaque colonne des neuf CSV : type SQL, définition, unité, formule documentée ou inconnue, disponibilité par rapport au point de prédiction et usage dans le baseline.

Régénération :

```powershell
python src/data_pipeline/build_data_dictionary.py
```

Le type vient du schéma PostgreSQL de référence. Les formules sont marquées comme non documentées lorsque le dépôt ne les établit pas. Dans le CSV courant, `HOUSEHOLD_EXPENSE_RATIO` est exactement égal, à quatre décimales, à `TOTAL_MONTHLY_COMMITMENTS_MAD / HOUSEHOLD_MONTHLY_INCOME_MAD`. Les engagements totaux sont eux-mêmes égaux à `MONTHLY_EXPENSES_MAD + OTHER_MONTHLY_PAYMENTS_MAD`. Le précédent contrôle comparait à tort ce ratio aux seules dépenses mensuelles. Cette identité est vérifiée sur les données présentes, sans preuve indépendante sur leur générateur ni horodatage de validité.

Les valeurs temporelles sont prudentes : l'instant de prédiction est l'intake de demande ; les tables sans date de validité ne sont pas présumées disponibles avant cet instant. Les profils financiers constituent l'exception du baseline sous une hypothèse de snapshot à l'intake, signalée comme non vérifiable sans horodatage.
