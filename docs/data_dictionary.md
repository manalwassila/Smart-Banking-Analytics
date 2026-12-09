# Dictionnaire de données

Le fichier [`data_dictionary.csv`](data_dictionary.csv) décrit chaque colonne des neuf CSV : type SQL, définition, unité, formule documentée ou inconnue, disponibilité par rapport au point de prédiction et usage dans le baseline.

Régénération :

```powershell
python src/data_pipeline/build_data_dictionary.py
```

Le type vient du schéma PostgreSQL de référence. Les formules sont marquées comme non documentées lorsque le dépôt ne les établit pas. Les identités de revenu total, revenu disponible et ratio d'épargne ci-dessous ont été comparées aux données locales actuelles. Le ratio de dépenses du foyer ne correspond pas au ratio simple dépenses mensuelles / revenu du foyer et demeure à clarifier.

Les valeurs temporelles sont prudentes : l'instant de prédiction est l'intake de demande ; les tables sans date de validité ne sont pas présumées disponibles avant cet instant. Les profils financiers constituent l'exception du baseline sous une hypothèse de snapshot à l'intake, signalée comme non vérifiable sans horodatage.
